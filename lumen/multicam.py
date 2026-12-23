"""Local multi-camera synchronization, optional clock correction and editable cut lists."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary
from .model import Clip, Project
from .timing import ClipTimeMap, parse_speed, round_half_up

RATE = 8000
SAMPLE_SECONDS = 24
PREVIEW_SIZE = (192, 108)
SELECT_CAMERAS = 'Select 2 to 8 local video sources in the media bin.'
NO_OVERLAP = 'No shared camera interval. Adjust the offsets.'
INVALID_CUTS = 'Switches must start at frame 0 and stay inside the shared interval.'
NO_AUDIO = 'Choose a camera with audio for the master track.'


def cameras(project, media_ids):
    by_id = {m.id: m for m in project.media if m.has_video and not m.compound_id}
    if (not 2 <= len(media_ids) <= 8 or len(set(media_ids)) != len(media_ids)
            or any(mid not in by_id for mid in media_ids)):
        raise ValueError(SELECT_CAMERAS)
    inputs = tuple(by_id[mid] for mid in media_ids)
    if any(m.path.startswith(('//', chr(92)*2)) or not Path(m.path).is_absolute() for m in inputs):
        raise ValueError(SELECT_CAMERAS)
    return inputs


@dataclass(frozen=True)
class Sync:
    offset: int | None
    correlation: float
    reason: str


def correlate(reference, target, fps, reference_offset=0., target_offset=0.):
    """FFT cross-correlation normalized by energy in each actual overlap.

    Positive lag means skip earlier frames on the target. Camera clocks can
    differ from embedded audio origins. Do not claim a match for silence,
    weak peaks or repeated/repetitive audio with competing alignments.
    """
    limit = RATE * SAMPLE_SECONDS
    a = np.asarray(reference[:limit], dtype=np.float64)
    b = np.asarray(target[:limit], dtype=np.float64)
    if min(a.size, b.size) < RATE or not np.isfinite(a).all() or not np.isfinite(b).all():
        return Sync(None, 0., 'short')
    a = a - a.mean()
    b = b - b.mean()
    if min(np.mean(a*a), np.mean(b*b)) < 1.e-9:
        return Sync(None, 0., 'silent')
    n = 1 << (a.size + b.size - 2).bit_length()
    cross = np.fft.irfft(np.fft.rfft(b, n) * np.fft.rfft(a, n).conj(), n)
    minimum = max(RATE, min(a.size, b.size) // 2)
    lags = np.arange(max(-12 * RATE, minimum-a.size), min(12 * RATE, b.size-minimum)+1)
    left, right = np.maximum(-lags, 0), np.maximum(lags, 0)
    spans = np.minimum(a.size-left, b.size-right)
    def energy(x, start):
        sums = np.concatenate(([0.], np.cumsum(x*x)))
        return sums[start + spans] - sums[start]
    ea, eb = energy(a, left), energy(b, right)
    denominator = np.sqrt(ea*eb)
    scores = np.divide(np.abs(cross[lags]), denominator,
                       where=(ea > 1.e-9 * spans) & (eb > 1.e-9 * spans),
                       out=np.zeros_like(denominator))
    peak = int(scores.argmax())
    score = min(1., float(scores[peak]))
    rival = scores[np.abs(lags - lags[peak]) > RATE // 20].max(initial=0.)
    if score < .3 or score - rival < .08:
        return Sync(None, score, 'ambiguous')
    lag = Fraction(int(lags[peak]), RATE) + Fraction(str(target_offset)) - Fraction(str(reference_offset))
    return Sync(round_half_up(lag * fps), score, 'matched')


def _run(cmd, cancel, *, timeout=25):
    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError
    result = subprocess.run_cancellable([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                                        '-protocol_whitelist', 'file,pipe', *cmd],
                                       timeout=timeout, check_cancel=check, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL)
    return result.stdout if result.returncode == 0 else b''


def suggest_offsets(project, inputs, cancel, progress):
    suggestions = [Sync(0, 1., 'reference')]
    reference = None
    for index, media in enumerate(inputs):
        if cancel.is_set():
            raise InterruptedError
        raw = b''
        if media.has_audio:
            try:
                raw = _run(['-i', media.path, '-t', str(SAMPLE_SECONDS), '-map', '0:a:0', '-vn',
                            '-ac', '1', '-ar', str(RATE), '-f', 'f32le', 'pipe:1'], cancel)
            except (OSError, subprocess.SubprocessError):
                if cancel.is_set():
                    raise
        samples = np.frombuffer(raw, dtype='<f4')
        if index == 0:
            reference = samples
        elif samples.size and reference.size:
            suggestions.append(correlate(reference, samples, project.fps, inputs[0].audio_offset, media.audio_offset))
        else:
            suggestions.append(Sync(None, 0., 'missing'))
        progress((index+1) / len(inputs))
    return tuple(suggestions)


# Full-duration analysis uses a single bounded PCM extraction per camera. The
# seven small windows are sampled on the audio clock, not by approximate seeks
# into long GOPs. No waveform or correction is stored in the original project.
CLOCK_HZ = 2_000
ANCHORS = 7
MIN_CLOCK_SECONDS = 40
_MAX_DRIFT = Fraction(1, 500)  # 2,000 ppm
_CORE = 3 * CLOCK_HZ // 2


@dataclass(frozen=True)
class ClockCheck:
    reason: str
    matches: int = 0
    offset: int | None = None
    speed: Fraction = Fraction(1)
    drift_frames: float = 0.


def _clock_windows(media, centers, offset, radius, cancel):
    if not media.has_audio:
        return None
    width = _CORE + 2*radius
    origin = Fraction(str(media.audio_offset))
    starts = [round_half_up((t + offset - origin)*CLOCK_HZ) - width//2 for t in centers]
    if starts[0] < 0:
        return None
    # Normalize the same audio PTS and offset as compile_audio_timing. Trim
    # *after* resampling and check the aggregate byte count: a truncated last
    # window must never slide the later samples into an earlier position.
    split = ''.join(f'[branch{k}]' for k in range(ANCHORS))
    filters = [f'[0:a:0]asetpts=PTS-STARTPTS,aresample={CLOCK_HZ}:async=1:first_pts=0,'
               f'aformat=sample_fmts=flt:channel_layouts=mono,asplit={ANCHORS}{split}']
    for k, start in enumerate(starts):
        filters.append(f'[branch{k}]atrim=start_sample={start}:end_sample={start+width},'
                       f'asetpts=N/SR/TB[win{k}]')
    outputs = ''.join(f'[win{k}]' for k in range(ANCHORS))
    filters.append(f'{outputs}concat=n={ANCHORS}:v=0:a=1[clock]')
    try:
        raw = _run(['-filter_complex_threads','1','-i',media.path,
                    '-filter_complex',';'.join(filters),'-map','[clock]','-vn',
                    '-f','f32le','pipe:1'], cancel, timeout=120)
    except (OSError, subprocess.SubprocessError):
        if cancel.is_set():
            raise InterruptedError
        return None
    if len(raw) != width*ANCHORS*4:
        return None
    samples = np.frombuffer(raw, dtype='<f4').reshape(ANCHORS, width)
    return tuple((origin + Fraction(start,CLOCK_HZ), row) for start,row in zip(starts,samples))


def _match_clock(first, second):
    """Measure one absolute camera-time pair with a normalized matched filter."""
    t0, a = first
    t1, b = second
    a, b = a.astype(np.float64), b.astype(np.float64)
    if len(a) != _CORE or len(b) <= len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    a -= a.mean()
    if min(a.var(), b.var()) < 1e-9:
        return None
    # Testing candidate clock slopes prevents a 2,000 ppm drift from
    # smearing a narrow-band transient across six samples in one template.
    n = 1 << (len(b)+len(a)+10).bit_length()
    spectrum = np.fft.rfft(b,n)
    sums = np.concatenate(([0.], np.cumsum(b)))
    squares = np.concatenate(([0.], np.cumsum(b*b)))
    x = np.arange(len(a))
    peaks = []
    for ppm in range(-2000,2001,500):
        size = round(len(a)*(1+ppm/1_000_000))
        kernel = np.interp(np.linspace(0,len(a)-1,size),x,a)
        kernel -= kernel.mean()
        var = squares[size:]-squares[:-size] - (sums[size:]-sums[:-size])**2/size
        norm = np.sqrt(np.maximum(0.,var)*np.dot(kernel,kernel))
        corr = np.fft.irfft(spectrum*np.fft.rfft(kernel,n).conj(),n)[:len(var)]
        score = np.divide(np.abs(corr),norm,where=(var>size*1e-9)&(norm>0),out=np.zeros_like(corr))
        peak = int(score.argmax())
        peaks.append((score[peak],peak+(size-1)/2,score))
    best, center, _ = max(peaks,key=lambda p:p[0])
    # A second alignment with comparable strength indicates a repetitive
    # signal. Never accept a decision based solely on the tallest peak.
    # Distinct nearby pitch periods (e.g. 9 ms in voiced speech) can
    # masquerade as sub-frame drift. Reject rivals beyond the fit budget.
    half = round(CLOCK_HZ*.0025)
    for _,_,score in peaks:
        index = round(center-(len(b)-len(score))/2)
        rival = max(score[:max(0,index-half)].max(initial=0.),
                    score[index+half:].max(initial=0.))
        if best < .5 or best-rival < .12:
            return None
    return float(t0)+(len(a)-1)/(2*CLOCK_HZ), float(t1)+center/CLOCK_HZ


def _fit_clock(points, offset, fps, span):
    valid = [(p[0],p[1]-p[0]) for p in points if p is not None]
    count = len(valid)
    uncertain = ClockCheck('uncertain',count)
    if (len(points)!=ANCHORS or count < 5 or points[0] is None or points[-1] is None
            or valid[-1][0]-valid[0][0] < .8*float(span/fps)):
        return uncertain
    times,delays = np.asarray(valid).T
    if not np.isfinite(times).all() or not np.isfinite(delays).all():
        return uncertain
    centered = times-times.mean()
    slope = float(np.dot(centered,delays-delays.mean())/np.dot(centered,centered))
    intercept = float(delays.mean()-slope*times.mean())
    residual = float(np.max(np.abs(delays-(intercept+slope*times))))
    drift = slope*span
    if (abs(slope) > float(_MAX_DRIFT) or residual > .0025
            or abs(intercept-offset/float(fps)) > 1.0):
        return uncertain
    if abs(drift) < max(1.25,.008*float(fps)):
        shift = round_half_up(Fraction(str(float(np.median(delays))))*fps)
        if abs(drift)<.5 and abs(shift-offset)>=1:
            return ClockCheck('offset',count,shift)
        return ClockCheck('stable',count)
    # Bound rational source positions for project persistence and editing.
    speed = Fraction(1.+slope).limit_denominator(500_000)
    adjusted = round_half_up(Fraction(str(intercept))*fps)
    if abs(float(speed)-(1.+slope))*float(times[-1])*float(fps) > .05:
        return uncertain
    return ClockCheck('drift',count,adjusted,speed,drift)


def clock_signature(inputs, expected=None):
    """Bind one measured correction to the files actually compared."""
    from .color_picker_source import _source_identity
    try:
        found = tuple(_source_identity(m.path) for m in inputs)
        if expected is None or found == expected:
            return found
    except (ValueError, OSError, RuntimeError):
        pass
    raise ValueError('A selected local file changed while being read.')


def measure_clocks(project, inputs, offsets, cancel, progress):
    """Report optional corrections only for unambiguous linear clock drift."""
    start,end = shared_interval(project,inputs,offsets)
    span = end-start
    if span < MIN_CLOCK_SECONDS*project.fps:
        return tuple(ClockCheck('short') for _ in inputs)
    centers = tuple((start + span*(Fraction(3,40)+Fraction(17*k,20*(ANCHORS-1))))/project.fps
                    for k in range(ANCHORS))
    radius = min(12*CLOCK_HZ,round_half_up((Fraction(1,2)+centers[-1]*_MAX_DRIFT)*CLOCK_HZ))
    result = []
    for i,(media,offset) in enumerate(zip(inputs,offsets)):
        if cancel.is_set():
            raise InterruptedError
        windows = _clock_windows(media,centers,offset/project.fps,0 if i==0 else radius,cancel)
        if i == 0:
            reference = windows
            result.append(ClockCheck('reference' if reference else 'missing'))
        elif windows is None or reference is None:
            result.append(ClockCheck('missing'))
        else:
            points = []
            for k,pair in enumerate(zip(reference,windows)):
                if cancel.is_set():
                    raise InterruptedError
                points.append(_match_clock(*pair))
                progress((i+(k+1)/ANCHORS)/len(inputs))
            result.append(_fit_clock(points,offset,project.fps,span))
        progress((i+1)/len(inputs))
    return tuple(result)


def _rates(inputs, speeds):
    if speeds is None:
        return (Fraction(1),)*len(inputs)
    if (len(speeds)!=len(inputs) or not speeds or speeds[0]!=1
            or any(not isinstance(n,Fraction) or abs(n-1)>_MAX_DRIFT for n in speeds)):
        raise ValueError(NO_OVERLAP)
    return tuple(parse_speed(n) for n in speeds)


def shared_interval(project, inputs, offsets, *, speeds=None):
    if (len(inputs) != len(offsets) or not offsets or offsets[0] != 0
            or any(type(n) is not int for n in offsets)):
        raise ValueError(NO_OVERLAP)
    rates = _rates(inputs,speeds)
    start = max(math.ceil(-o/r) for o,r in zip(offsets,rates))
    end = min(math.floor((project.media_frames(m)-o)/r) for m,o,r in zip(inputs,offsets,rates))
    if start >= end:
        raise ValueError(NO_OVERLAP)
    return start, end


def _preview_seek(media, fps, frame):
    """Sample the same CFR timestamp as FFmpeg's project-rate fps filter.

    The filter rounds each native PTS to the nearest project tick. The
    last picture rounded to this tick or earlier wins. Seeking directly
    to a repeated project tick would incorrectly select the next picture.
    """
    native = Fraction(media.fps_num,media.fps_den)
    if native<=0:
        raise ValueError('Cannot inspect media.')
    index = math.ceil((frame+Fraction(1,2))*native/fps)-1
    return max(Fraction(0),(index-Fraction(1,2))/native)


def preview_frames(project, inputs, offsets, frame, cancel, progress, *, speeds=None):
    rates = _rates(inputs,speeds)
    start, end = shared_interval(project, inputs, offsets, speeds=rates)
    if not 0 <= frame < end-start:
        raise ValueError(INVALID_CUTS)
    width, height = PREVIEW_SIZE
    result = []
    for index, (media, offset) in enumerate(zip(inputs, offsets)):
        source_frame = math.floor((start+frame)*rates[index]+offset)
        seek = float(_preview_seek(media,project.fps,source_frame))
        pixels = _run(['-ss', f'{seek:.9f}', '-i', media.path, '-map', '0:V:0',
                       '-an', '-vf', f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
                       f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1', '-frames:v', '1',
                       '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'], cancel)
        if len(pixels) != width * height * 3:
            raise ValueError('Cannot inspect media.')
        result.append(pixels)
        progress((index+1) / len(inputs))
    return tuple(result)


def build_multicam_draft(project, media_ids, offsets, switches, master, *, speeds=None):
    """Cut pictures to V1 with muted camera sound. One uninterrupted A1 master."""
    inputs = cameras(project, media_ids)
    rates = _rates(inputs,speeds)
    start, end = shared_interval(project, inputs, offsets, speeds=rates)
    duration = end - start
    if (not switches or switches[0][0] != 0
            or any(type(f) is not int or type(i) is not int or not 0 <= i < len(inputs)
                   or not 0 <= f < duration for f, i in switches)
            or any(a[0] >= b[0] for a, b in zip(switches, switches[1:]))):
        raise ValueError(INVALID_CUTS)
    if master is not None and (type(master) is not int or not 0 <= master < len(inputs) or not inputs[master].has_audio):
        raise ValueError(NO_AUDIO)
    draft = Project(name='Multicam draft', width=project.width, height=project.height,
                    fps_num=project.fps_num, fps_den=project.fps_den, media=deepcopy(list(inputs)),
                    caption_style=deepcopy(project.caption_style))
    def timing(first,stop,index):
        speed = rates[index]
        return ClipTimeMap((start+first)*speed+offsets[index],
                           (start+stop)*speed+offsets[index], speed)
    for k, (frame, index) in enumerate(switches):
        stop = switches[k+1][0] if k+1 < len(switches) else duration
        mapping = timing(frame,stop,index)
        piece = Clip(uuid4().hex, inputs[index].id, draft.video_tracks[0], frame,
                     mapping.source_in, stop-frame, muted=True, time_map=mapping)
        piece.grade.input_encoding = inputs[index].input_encoding
        draft.clips.append(piece)
    if master is not None:
        mapping = timing(0,duration,master)
        draft.clips.append(Clip(uuid4().hex, inputs[master].id, draft.audio_tracks[0],
                                0, mapping.source_in, duration, time_map=mapping))
    draft.validate()
    return draft
