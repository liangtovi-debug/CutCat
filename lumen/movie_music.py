"""Local rhythm assessment and beat-constrained visual draft timing."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from math import ceil

import numpy as np

from .asr import _cancelled
from .audio_beat import SAMPLE_RATE, _decode_mono_pcm, detect_beats_from_pcm
from .model import Clip, Media
from .movie_model_plan import _fingerprint
from .quick_movie import _allocation

NO_BEATS = 'No reliable musical beat was found. Select a music file or a video with clear music and try again.'
NO_FIT = 'The music beats cannot fit these shots at the requested duration. Try a longer duration or another music source.'


SHORT_SOUNDTRACK = 'The soundtrack ends before the target duration. Choose a longer soundtrack or request a shorter edit.'


class SoundtrackTooShort(ValueError):
    def __init__(self, target_frames):
        super().__init__(SHORT_SOUNDTRACK)
        self.target_frames = target_frames


class MusicFitError(ValueError):
    """The measured cuts cannot fit the selected shots."""


class NoReliableBeatError(ValueError):
    """No usable pulse in the examined sources."""


@dataclass(frozen=True)
class MusicPulse:
    bpm: float
    regularity: float
    # Project frames and relative accent strength (not a downbeat/phrase prediction).
    beats: tuple[tuple[int, float], ...]
    available: int
    media: Media = field(repr=False)
    fingerprint: tuple = field(repr=False)
    evidence: dict | None = field(default=None, repr=False, compare=False)


_BASS_BLOCK = SAMPLE_RATE // 100  # 10 ms analysis / timestamp step
_BASS_TAPS = np.arange(-192, 193, dtype=np.float64)
_BASS_KERNEL = np.zeros(385, dtype=np.float64)
for _cutoff, _sign in ((110., 1), (42., -1)):
    _width = 2 * _cutoff / SAMPLE_RATE
    _BASS_KERNEL += _sign * _width * np.sinc(_width * _BASS_TAPS)
_BASS_KERNEL *= np.hanning(_BASS_KERNEL.size)
_BASS_KERNEL = _BASS_KERNEL.astype(np.float32)
_BASS_KERNEL.setflags(write=False)


def _bass_pulse(pcm, fps):
    """Track actual low-frequency attacks, insulated from speech and offbeat hats."""
    empty = (0., 0., ())
    if len(pcm) < SAMPLE_RATE or not np.isfinite(pcm).all():
        return empty
    y = np.convolve(pcm, _BASS_KERNEL, mode='same')
    blocks = len(y) // _BASS_BLOCK
    rms = np.sqrt(np.mean(y[:blocks*_BASS_BLOCK].reshape(blocks, _BASS_BLOCK)**2, axis=1))
    rise = np.maximum(0., np.diff(rms))
    floor = max(.0001, float(np.quantile(rise, .9)) * 2.5, float(np.max(rise)) * .12)
    peaks = np.flatnonzero((rise[1:-1] >= floor) & (rise[1:-1] >= rise[:-2])
                           & (rise[1:-1] > rise[2:])) + 1
    kept = []
    for index in peaks:
        if kept and index - kept[-1] < 22:
            if rise[index] > rise[kept[-1]]:
                kept[-1] = index
        else:
            kept.append(index)
    if len(kept) < 6:
        return empty
    gaps = np.diff(kept)
    intervals = gaps[(gaps >= 33) & (gaps <= 93)]
    if len(intervals) < 5:
        return empty
    # Find the largest cluster of actually observed neighbors (65–180 BPM).
    # Use a histogram to keep the cadence vote bounded regardless of duration.
    counts = np.bincount(intervals, minlength=94)
    nearby = np.convolve(counts, np.ones(7, dtype=np.int64), mode='same')
    center = intervals[int(np.argmax(nearby[intervals]))]
    step = float(np.median(intervals[np.abs(intervals - center) <= 3]))
    regular = np.abs(gaps - step) <= max(3, .08 * step)
    confidence = float(np.mean(regular))
    if np.count_nonzero(regular) < 5 or confidence < .75:
        return empty
    indices = np.asarray(kept)[np.r_[False, regular] | np.r_[regular, False]]
    found = {}
    for i in indices:
        frame = round((int(i) + 1) * _BASS_BLOCK * fps / SAMPLE_RATE)
        strength = float(np.max(rms[i+1:i+4]))
        found[frame] = max(strength, found.get(frame, 0.))
    if len(found) < 6:
        return empty
    scale = max(found.values())
    return round(60 * SAMPLE_RATE / (_BASS_BLOCK * step), 1), confidence, tuple(
        (f, s / scale) for f, s in sorted(found.items()))


def assess_music(pcm, fps):
    """Prefer repeated measured drum hits, without changing the marker detector."""
    broad = _broadband_pulse(pcm, fps)
    bass = _bass_pulse(pcm, fps)
    # A low drum can disambiguate the beat phase when both hear the same
    # tempo. A conflicting reliable tempo is not a reason to change the grid.
    if bass[2] and (not broad[2] or abs(bass[0] - broad[0]) <= .10 * broad[0]):
        return bass
    return broad


def _broadband_pulse(pcm, fps):
    """Conservative pulse estimate: require repeated observed intervals, never extrapolate."""
    bpm, times = detect_beats_from_pcm(pcm)
    if len(times) < 5 or bpm <= 0:
        return 0., 0., ()
    step = 60 / bpm
    gaps = np.diff(times)
    regular = np.abs(gaps - step) <= max(.045, .14 * step)
    # Full-step repetitions are required. Sporadic transients or missing
    # beats are not treated as permission to synthesize a clock.
    confidence = float(np.mean(regular))
    if np.count_nonzero(regular) < 4 or confidence < .60:
        return 0., 0., ()
    found = {}
    # Flux uses a forward window: refine the timestamp against the original
    # local waveform, and read the short attack energy for accent ranking.
    for index, when in enumerate(times):
        if not ((index > 0 and regular[index-1]) or (index < len(regular) and regular[index])):
            continue
        left = max(0, round((when-.016)*SAMPLE_RATE))
        right = min(len(pcm), round((when+.064)*SAMPLE_RATE))
        samples = pcm[left:right]
        n = len(samples)//80
        if not n:
            continue
        levels = np.sqrt(np.mean(samples[:n*80].reshape(n,80)**2,axis=1))
        strength = float(max(levels))
        if strength <= .0001:
            continue
        first = next(i for i,v in enumerate(levels) if v >= strength*.20)
        frame = round((left+80*first+40)*fps/SAMPLE_RATE)
        found[frame] = max(found.get(frame,0.), strength)
    if len(found) < 5:
        return 0., 0., ()
    scale = max(found.values())
    return bpm, confidence, tuple((f, s/scale) for f,s in sorted(found.items()))


def prepare_music(project, picked, explicit, *, cancel, progress, rhythm=None):
    """Analyze at most eight local sources, first two minutes per source."""
    if rhythm is not None:
        from .movie_rhythm import measured_profile
        return (measured_profile(project, explicit, rhythm, cancel, progress),)
    from pathlib import Path
    sources = explicit or tuple(m for m in project.media if m.id in picked and m.has_audio)
    profiles = []
    for i, media in enumerate(sources[:8]):
        _cancelled(cancel)
        if (abs(media.audio_offset) <= 120 and Path(media.path).is_absolute()
                and Path(media.path).is_file()):
            before, = _fingerprint([media])
            try:
                if media.audio_offset:
                    from .audio_timing import compile_audio_timing
                    limit = min(project.media_frames(media), int(120 * project.fps))
                    scan = Clip('music-scan', media.id, project.audio_tracks[0], 0, 0, limit)
                    timing = compile_audio_timing(scan, project.fps, media.audio_offset,
                                                  pad_tail=False)
                    pcm = (np.empty(0, np.float32) if timing.silent else
                           _decode_mono_pcm(media.path, 0, float(limit / project.fps), timeout=16,
                                            cancel=cancel, local_only=True,
                                            source_filters=timing.filters))
                else:
                    pcm = _decode_mono_pcm(media.path, 0, min(120,media.duration), timeout=16,
                                           cancel=cancel, local_only=True)
            except (OSError, RuntimeError):
                _cancelled(cancel)
            else:
                bpm, confidence, beats = assess_music(pcm,project.fps)
                if before != _fingerprint([media])[0]:
                    raise ValueError('A video changed or is unavailable. Import it again.')
                if beats:
                    available = min(project.media_frames(media), int(len(pcm)*project.fps/SAMPLE_RATE))
                    profiles.append(MusicPulse(bpm,confidence,beats,available,media,before))
        progress((i+1)/min(8,len(sources)))
    if not profiles:
        raise NoReliableBeatError(NO_BEATS)
    return tuple(profiles)


def paced_lengths(caps, end, pace):
    if pace == 'steady' or len(caps)<3:
        return _allocation(caps,end)
    # Allocate the slow introduction, mid-tempo build and denser climax.
    # Caps are hard shot boundaries; short shots cannot be stretched.
    n=len(caps)
    points=[(i+.5)/n for i in range(n)]
    weights=[4 if x<.20 else 2 if x<.56 else 1 for x in points]
    if pace=='relax':
        weights.reverse()
    lo,hi=0,end
    while lo<hi:
        mid=(lo+hi+1)//2
        if sum(min(c,max(1,mid*w)) for c,w in zip(caps,weights))<=end:
            lo=mid
        else:
            hi=mid-1
    out=[min(c,max(1,lo*w)) for c,w in zip(caps,weights)]
    while sum(out)<end:
        i=min((i for i,v in enumerate(out) if v<caps[i]),key=lambda i:(out[i]/weights[i],i))
        out[i]+=1
    return out


def music_shot_limits(profiles, fps, candidate_count):
    """Return [first target second, upper shot count] steps, with no source data.

    At most one soundtrack can supply cuts. Clamp its grid to the possible end
    (a shorter soundtrack still needs the usual confirmation). Actual lengths
    and spacing can lower the count further; fit_music is the final authority.
    """
    grids = [(p.available, sorted({f for f, _ in p.beats if 0 < f < p.available}))
             for p in profiles if p.available > 0]
    steps = []
    for second in range(1, 121):
        target = int(second * fps)
        limit = min(candidate_count, max(
            (min(end, bisect_left(beats, end) + 1)
             for available, beats in grids if (end := min(available, target)) > 0),
            default=0))
        if not steps or limit != steps[-1][1]:
            steps.append([second, limit])
        if limit == candidate_count:
            break
    return steps


def _section_targets(sections, nominal, end, fps):
    """Warp nominal cut goals, never alter the set of measured attacks.

    A reliable high-energy interval receives up to twice the cut density.
    Other intervals keep unit weight. The inverse of the integrated weight
    maps each nominal cut to its preferred time; source caps remain hard.
    """
    if len(nominal) < 4:
        return ()
    regions = []
    left = 0
    area = 0.
    for start, stop, role, energy, confidence in sections:
        if start >= end:
            break
        stop = min(end, stop)
        if role != 'high' or confidence < .75 or energy < .60 or stop-start < float(fps):
            continue
        if start > left:
            regions.append((left, start, area, 1.))
            area += start - left
        weight = 1. + energy
        regions.append((start, stop, area, weight))
        area += weight * (stop-start)
        left = stop
    if not regions:
        return ()
    if left < end:
        regions.append((left, end, area, 1.))
        area += end-left
    out = []
    index = position = 0
    for duration in nominal:
        position += duration
        at = position * area / end
        while index+1 < len(regions) and regions[index+1][2] <= at:
            index += 1
        left, right, before, weight = regions[index]
        out.append(min(right, left + (at-before) / weight))
    return tuple(out)


def fit_music(profiles, lengths, budget, fps, *, pace='steady', allow_short_soundtrack=False, cancel=None):
    """Keep the model's order; select measured cut locations and favor stronger accents."""
    desired_end = min(sum(lengths), budget)
    if len(lengths) < 2 or desired_end < len(lengths):
        raise MusicFitError(NO_FIT)
    if not allow_short_soundtrack and profiles and all(p.available < desired_end for p in profiles):
        raise SoundtrackTooShort(desired_end)
    best = None
    for pulse in profiles:
        end = min(desired_end, pulse.available)
        if end < len(lengths) or (end < desired_end and not allow_short_soundtrack):
            continue
        nominal = paced_lengths(lengths,end,pace)
        minimum = [min(n,max(1,ceil(float(fps)*.30))) for n in nominal]
        grid = [(frame, accent) for frame,accent in pulse.beats if 0 < frame < end]
        if len(grid) < len(lengths)-1:
            continue
        # The detector scales against the whole scanned source. Restore the
        # relative weight within the draft so unused audio cannot weaken
        # matching cut points before the requested end.
        peak = max(accent for _, accent in grid)
        if peak > 0:
            grid = [(frame, accent / peak) for frame, accent in grid]
        # A confident energy transition is a *secondary* preference only:
        # never add a frame to the attack list or authorize a synthetic beat.
        targets = ()
        enhanced = pulse.evidence is not None
        if enhanced:
            _cancelled(cancel)
            accents = {left for left, _, role, _, confidence in pulse.evidence.get('sections', ())
                       if confidence >= .75 and role in ('high', 'build', 'release') and 0 < left < end}
            grid = [(frame, weight + (.05 if frame in accents else 0.)) for frame, weight in grid]
            # Protect the background worker from pathological dense input.
            comparisons_left = 2_000_000
            targets = _section_targets(pulse.evidence.get('sections', ()), nominal, end, fps)
        states = {0: (0.,())}
        for i,(cap,wanted,short) in enumerate(zip(lengths,nominal,minimum)):
            following = {}
            if targets:
                wanted = targets[i] - (targets[i-1] if i else 0)
            endpoints = ([(f,0.) for f in sorted({min(end,p+cap) for p in states})]
                         if i == len(lengths)-1 else grid)
            # Use stronger measured accents at changes in cutting density.
            # These are editorial accents, not a guessed verse/chorus label.
            boundaries=(.20,.56) if pace=='build' else (.44,.80)
            boundary = pace!='steady' and any((i+.5)/len(lengths)<b<=(i+1.5)/len(lengths)
                                               for b in boundaries)
            accent_weight=.55 if boundary else .24
            previous_frames = sorted(states)
            for target, accent in endpoints:
                choose = None
                alignment = ((target-targets[i])/max(1., float(fps)))**2 if targets else 0.
                first = bisect_left(previous_frames,target-cap)
                stop = bisect_right(previous_frames,target-short)
                if enhanced:
                    _cancelled(cancel)
                    comparisons_left -= max(0, stop-first)
                    if comparisons_left < 0:
                        raise MusicFitError(NO_FIT)
                for previous in previous_frames[first:stop]:
                    cost,cuts = states[previous]
                    elapsed = target-previous
                    penalty = ((elapsed-wanted)/max(1.,float(fps)))**2
                    candidate = (cost+penalty+alignment-accent_weight*accent, cuts+(target,))
                    if choose is None or candidate < choose:
                        choose = candidate
                if choose is not None:
                    following[target] = choose
            states = following
            if not states:
                break
        if states:
            # Never truncate an enhanced edit with an explicit target length.
            close = [(end-f,cost,cuts)
                     for f,(cost,cuts) in states.items()
                     if end-f <= (0 if pulse.evidence is not None and not allow_short_soundtrack
                                  else max(float(fps),end*.20))]
            if not close:
                continue
            shortfall,cost,cuts = min(close)
            score = desired_end - end + shortfall,cost-.4*pulse.regularity
            if best is None or score < best[0]:
                best = score,pulse,cuts
    if best is None:
        raise MusicFitError(NO_FIT)
    _,pulse,cuts = best
    return pulse,tuple(b-a for a,b in zip((0,*cuts),cuts))
