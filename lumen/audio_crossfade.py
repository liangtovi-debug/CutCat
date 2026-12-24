"""Audio Crossfade model & validation for smooth click-free transitions between adjacent audio cuts."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .timing import round_half_up, sample_boundary


AUDIO_CROSSFADE_CURVES = ('qsin', 'tri', 'log')
MAX_AUDIO_CROSSFADES = 256
MAX_CROSSFADE_FRAMES = 300


@dataclass(frozen=True)
class AudioCrossfade:
    """Equal-power, linear, or logarithmic crossfade bridging two adjacent clips on one track."""
    id: str
    track: int
    left_clip_id: str
    right_clip_id: str
    duration_frames: int = 12
    curve: str = 'qsin'
    mode: str = 'legacy'  # Absent in pre-overlap projects. Never reinterpret their sound.

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'track': self.track,
            'left_clip_id': self.left_clip_id,
            'right_clip_id': self.right_clip_id,
            'duration_frames': self.duration_frames,
            'curve': self.curve,
            'mode': self.mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioCrossfade:
        if not isinstance(data, dict):
            raise ValueError('Invalid audio crossfade entry')
        required = {'id', 'track', 'left_clip_id', 'right_clip_id', 'duration_frames'}
        if not required <= set(data):
            raise ValueError('Audio crossfade requires id, track, left_clip_id, right_clip_id and duration_frames')
        if 'mode' in data and (
                set(data) != required | {'curve', 'mode'} or
                type(data['track']) is not int or type(data['duration_frames']) is not int or
                not all(type(data[key]) is str for key in ('id', 'left_clip_id', 'right_clip_id', 'curve', 'mode'))):
            raise ValueError('Invalid audio crossfade entry')
        return cls(
            id=str(data['id']),
            track=int(data['track']),
            left_clip_id=str(data['left_clip_id']),
            right_clip_id=str(data['right_clip_id']),
            duration_frames=int(data['duration_frames']),
            curve=str(data.get('curve', 'qsin')),
            mode=data.get('mode', 'legacy'),
        )


def crossfade_filter_curve(curve: str) -> str:
    if curve not in AUDIO_CROSSFADE_CURVES:
        raise ValueError('Audio crossfade curve must be qsin, tri, or log')
    return curve


def validate_audio_crossfades(project) -> None:
    items = getattr(project, 'audio_crossfades', [])
    if not isinstance(items, list) or len(items) > MAX_AUDIO_CROSSFADES:
        raise ValueError('Audio crossfades must be a list of at most 256 entries')
    clips_by_id = {c.id: c for c in project.clips}
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    windows = {}
    legacy = set()
    for xf in items:
        if not isinstance(xf, AudioCrossfade):
            raise ValueError('Invalid audio crossfade')
        if type(xf.id) is not str or not xf.id.strip() or xf.id in seen_ids:
            raise ValueError('Invalid or duplicate audio crossfade id')
        seen_ids.add(xf.id)
        if (type(xf.track) is not int or type(xf.left_clip_id) is not str
                or type(xf.right_clip_id) is not str):
            raise ValueError('Invalid audio crossfade entry')
        if xf.curve not in AUDIO_CROSSFADE_CURVES:
            raise ValueError('Audio crossfade curve must be qsin, tri, or log')
        left = clips_by_id.get(xf.left_clip_id)
        right = clips_by_id.get(xf.right_clip_id)
        if left is None or right is None or left.id == right.id:
            raise ValueError('Audio crossfade references unknown clips')
        if left.track != xf.track or right.track != xf.track:
            raise ValueError('Audio crossfade clips must share the crossfade track')
        if left.end != right.start:
            raise ValueError('Audio crossfade requires directly adjacent clips')
        if (type(xf.duration_frames) is not int
                or not 1 <= xf.duration_frames <= min(MAX_CROSSFADE_FRAMES, left.duration, right.duration)):
            raise ValueError('Audio crossfade duration out of range for adjacent clips')
        pair = (left.id, right.id)
        if pair in seen_pairs:
            raise ValueError('Duplicate audio crossfade on the same cut')
        seen_pairs.add(pair)
        if xf.mode not in ('overlap', 'legacy'):
            raise ValueError('Unknown audio crossfade mode')
        if xf.mode == 'legacy':
            legacy.update(pair)
        if xf.mode == 'overlap':
            first, end = overlap_bounds(xf, left.end, project.fps)
            for clip in (left, right):
                windows.setdefault(clip.id, []).append((first, end))
    if windows:
        media = {m.id: m for m in project.media}
        for key, spans in windows.items():
            if key in legacy:
                raise ValueError('Remove the adjacent legacy fade before adding an overlap.')
            if len(spans) > 1 and min(spans)[1] > max(spans)[0]:
                raise ValueError('Audio crossfades cannot overlap each other.')
            c = clips_by_id[key]
            overlap_plan(c, media[c.media_id], project.fps, items)


def find_adjacent_audio_cut(project, frame: int, *, track: int | None = None, tolerance: int = 12,
                            selected=None):
    """Find the closest directly-adjacent pair ``(left, right)`` near ``frame``."""
    best = None
    ambiguous = False
    best_dist = tolerance + 1
    by_track: dict[int, list] = {}
    for clip in project.clips:
        if track is not None and clip.track != track:
            continue
        by_track.setdefault(clip.track, []).append(clip)
    for clips in by_track.values():
        ordered = sorted(clips, key=lambda c: c.start)
        for left, right in zip(ordered, ordered[1:]):
            if selected is not None and selected not in (left.id, right.id):
                continue
            if left.end == right.start:
                dist = abs(left.end - frame)
                if dist < best_dist:
                    best_dist = dist
                    best = (left, right)
                    ambiguous = False
                elif dist == best_dist:
                    ambiguous = True
    return None if ambiguous else best


def has_overlap(project):
    return any(x.mode == 'overlap' for x in getattr(project, 'audio_crossfades', ()))


def overlap_bounds(xf, cut, fps):
    """Round the two global half-frame positions once, even for one-frame fades."""
    return tuple(round_half_up(Fraction((2 * cut + sign * xf.duration_frames) * 24000, 1) / fps)
                 for sign in (-1, 1))


def participants(project, first, stop):
    """Include an off-screen neighbour only for the part of its audio handle in use."""
    extra = set()
    if has_overlap(project):
        lo = sample_boundary(first, project.fps)
        hi = sample_boundary(stop, project.fps)
        clips = {c.id: c for c in project.clips}
        for xf in project.audio_crossfades:
            if xf.mode == 'overlap':
                a, b = overlap_bounds(xf, clips[xf.left_clip_id].end, project.fps)
                if a < hi and b > lo:
                    extra.update((xf.left_clip_id, xf.right_clip_id))
    return tuple(c for c in project.clips if c.id in extra or c.start < stop and c.end > first)


HANDLES = 'Not enough continuous audio on both sides of this cut. Trim the sources or shorten the crossfade.'
MANUAL = 'Remove the conflicting manual fade before applying this audio crossfade.'
UNSUPPORTED = 'Crossfade needs two original, normal-speed audio clips without voice presets.'
MUTED = 'Unmute both clips before adding an audio crossfade.'


def overlap_plan(clip, media, fps, transitions):
    """Translate a clip by exact output samples, keeping its original source grid.

    Values are (source start, source stop, extra head, extra tail, fades).
    On fractional-rate timelines round the original onset exactly as in
    compile_audio_timing. Do not independently round an extended source frame.
    """
    early = late = 0
    fades = []
    start = sample_boundary(clip.start, fps)
    stop = sample_boundary(clip.end, fps)
    for xf in transitions:
        if xf.mode != 'overlap' or clip.id not in (xf.left_clip_id, xf.right_clip_id):
            continue
        outgoing = xf.left_clip_id == clip.id
        first, last = overlap_bounds(xf, clip.end if outgoing else clip.start, fps)
        if outgoing:
            late = last - stop
            if clip.fade_out or sample_boundary(clip.start + clip.fade_in, fps) > first:
                raise ValueError(MANUAL)
        else:
            early = start - first
            if clip.fade_in or sample_boundary(clip.end - clip.fade_out, fps) < last:
                raise ValueError(MANUAL)
        fades.append(('out' if outgoing else 'in', first, last - first, xf.curve))
    if not fades:
        return None
    if (not media.has_audio or not clip.source_audio_enabled or media.compound_id
            or clip.speed != 1 or clip.audio_preset or clip.source_out - clip.timing.source_in != clip.duration):
        raise ValueError(UNSUPPORTED)
    if clip.audio_gain_keyframes:
        from .audio_gain import MAX_AUDIO_GAIN_SAMPLE
        if clip.audio_gain_keyframes[-1].sample + early > MAX_AUDIO_GAIN_SAMPLE:
            raise ValueError('Audio gain key sample must be an integer within the supported range.')
        if stop - start + early + late > MAX_AUDIO_GAIN_SAMPLE:
            raise ValueError('Audio gain automation exceeds the supported output sample budget.')
    offset = Fraction(str(media.audio_offset))
    origin = round_half_up((clip.timing.source_in / fps - offset) * 48000)
    source_start, source_stop = origin - early, origin + stop - start + late
    if not late:
        # At a fractional frame rate the original source selection may be
        # one sample shorter than the timeline. A head edit never reads past
        # the original tail. The existing silent bed still fills that sample.
        source_stop = min(source_stop, round_half_up((clip.source_out / fps - offset) * 48000))
    if source_start < 0 or source_stop > round_half_up((Fraction(str(media.duration)) - offset) * 48000):
        raise ValueError(HANDLES)
    return source_start, source_stop, early, late, fades


SOURCE_CHANGED = 'Audio source changed. Re-import the source before applying this crossfade.'


def publication_guard(project, *, frame_window=None):
    """Reject replacement of checked audio between preflight and publication."""
    if not has_overlap(project):
        return None
    from .color_picker_source import _source_identity

    endpoints = {key for xf in project.audio_crossfades if xf.mode == 'overlap'
                 for key in (xf.left_clip_id, xf.right_clip_id)}
    clips = project.clips if frame_window is None else participants(project, *frame_window)
    used = {c.media_id for c in clips if c.id in endpoints and not c.muted}
    paths = tuple(m.path for m in project.media if m.id in used)

    def identities():
        try:
            return tuple(_source_identity(path) for path in paths)
        except (ValueError, OSError, RuntimeError) as exc:
            raise ValueError(SOURCE_CHANGED) from exc

    before = identities()

    def check():
        if identities() != before:
            raise ValueError(SOURCE_CHANGED)

    return check


def verify_overlap_sources(project, media_map, *, check_cancel, clips=None):
    """Prove real handles in the first audio stream. No seeking, padding or gap filling.

    Decode only through the last required source sample per file, once per
    operation. A conservative bound prevents an unbounded scan. In particular
    a long picture stream is not evidence of an equally long audio stream.
    """
    if not has_overlap(project):
        return
    from pathlib import Path
    from .audio_analysis import CONTAINERS, _run
    from .media import ffmpeg_binary, ffprobe_binary
    import json
    import time

    deadline = time.monotonic() + 30

    class Budget:
        @staticmethod
        def check():
            check_cancel()
            if time.monotonic() >= deadline:
                raise ValueError('Audio crossfade source verification timed out.')

    required = {}
    endpoints = {key for xf in project.audio_crossfades if xf.mode == 'overlap'
                 for key in (xf.left_clip_id, xf.right_clip_id)}
    for clip in project.clips if clips is None else clips:
        if clip.id not in endpoints or clip.muted:
            continue
        item = media_map[clip.media_id]
        plan = overlap_plan(clip, item, project.fps, project.audio_crossfades)
        if plan:
            path = Path(item.path).expanduser().resolve(strict=True)
            if not path.is_file():
                raise ValueError(HANDLES)
            required[path] = max(required.get(path, 0), plan[1])
    for path, limit in required.items():
        Budget.check()
        before = path.stat()
        options = ['-v', 'error', '-protocol_whitelist', 'file', '-format_whitelist', CONTAINERS]
        raw, errors = _run([ffprobe_binary(), *options, '-select_streams', 'a:0',
                            '-show_entries', 'stream=codec_name,duration_ts,time_base', '-of', 'json', str(path)],
                           Budget, 8192, 65536)
        streams = json.loads(raw).get('streams', [])
        if errors or len(streams) != 1:
            raise ValueError(HANDLES)
        stream = streams[0]
        if 'duration_ts' not in stream and not stream.get('codec_name', '').startswith('pcm_'):
            # Without a presentation bound a decoded final frame may just be codec padding.
            raise ValueError(HANDLES)
        if 'duration_ts' in stream:
            try:
                length = int(stream['duration_ts']) * Fraction(stream['time_base'])
            except (TypeError, ValueError, KeyError, ZeroDivisionError) as exc:
                raise ValueError(HANDLES) from exc
            if round_half_up(length * 48000) < limit:
                raise ValueError(HANDLES)
        # Reject discontinuous clocks: aselect latches the first discontinuity.
        # One sample accounts for resampler timestamp rounding, never inserted PCM.
        chain = ('asetpts=PTS-STARTPTS,aresample=48000:async=0,asettb=1/48000,'
                 f'atrim=end_sample={limit},'
                 "aselect='st(0,max(ld(0),not(lte(abs(pts-ld(1)),1))));"
                 "st(1,ld(1)+samples_n);not(ld(0))',"
                 f'atrim=start_sample={limit - 1}:end_sample={limit},asetpts=PTS-STARTPTS')
        last, errors = _run([ffmpeg_binary(), '-nostdin', '-xerror', *options, '-vn', '-sn', '-dn',
                             '-i', str(path), '-map', '0:a:0', '-af', chain, '-ar', '48000', '-ac', '2',
                             '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1'], Budget, 8, 65536)
        after = path.stat()
        if errors or len(last) != 8 or any(getattr(before, k) != getattr(after, k) for k in
                                           ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')):
            raise ValueError(HANDLES)
