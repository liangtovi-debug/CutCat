"""A bounded edit-point proxy, not the frame-exact composite or final mix.

Open seekable local inputs through FFmpeg; Qt only receives the short MP4.
"""
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading

from .beauty import has_active_beauty
from .clip_mask import has_active_mask, has_active_spatial_key
from .model import Clip, Grade, Media
from .timing import sample_boundary

_SCRUB_CACHE_LOCK = threading.Lock()
_SCRUB_FRAME_CACHE: OrderedDict[tuple, bytes] = OrderedDict()
_SCRUB_CACHE_MAX = 256
_SCRUB_BURST_FRAMES = 8

_CRISP_CACHE_LOCK = threading.Lock()
_CRISP_FRAME_CACHE: OrderedDict[tuple, bytes] = OrderedDict()
_CRISP_CACHE_MAX = 16
_CRISP_MAX_LONG_EDGE = 3840

_PROXY_CACHE_LOCK = threading.Lock()
_PROXY_CACHE_DIR: TemporaryDirectory | None = None
_MUSIC_PROXY_CACHE: OrderedDict[tuple, tuple[Path, tuple]] = OrderedDict()
_MUSIC_PROXY_CACHE_MAX = 12


def _crisp_cache_get(key: tuple) -> bytes | None:
    with _CRISP_CACHE_LOCK:
        val = _CRISP_FRAME_CACHE.get(key)
        if val is not None:
            _CRISP_FRAME_CACHE.move_to_end(key)
        return val


def _crisp_cache_put(key: tuple, data: bytes) -> None:
    with _CRISP_CACHE_LOCK:
        _CRISP_FRAME_CACHE[key] = data
        _CRISP_FRAME_CACHE.move_to_end(key)
        while len(_CRISP_FRAME_CACHE) > _CRISP_CACHE_MAX:
            _CRISP_FRAME_CACHE.popitem(last=False)


def _scrub_cache_get(key: tuple) -> bytes | None:
    with _SCRUB_CACHE_LOCK:
        val = _SCRUB_FRAME_CACHE.get(key)
        if val is not None:
            _SCRUB_FRAME_CACHE.move_to_end(key)
        return val


def _scrub_cache_put(key: tuple, data: bytes) -> None:
    with _SCRUB_CACHE_LOCK:
        _SCRUB_FRAME_CACHE[key] = data
        _SCRUB_FRAME_CACHE.move_to_end(key)
        while len(_SCRUB_FRAME_CACHE) > _SCRUB_CACHE_MAX:
            _SCRUB_FRAME_CACHE.popitem(last=False)


def clear_realtime_caches() -> None:
    with _SCRUB_CACHE_LOCK:
        _SCRUB_FRAME_CACHE.clear()
    with _CRISP_CACHE_LOCK:
        _CRISP_FRAME_CACHE.clear()
    with _PROXY_CACHE_LOCK:
        _MUSIC_PROXY_CACHE.clear()


def _is_grade_active(grade) -> bool:
    if not getattr(grade, 'enabled', False):
        return False
    neutral = Grade(input_encoding=grade.input_encoding)
    return grade != neutral


def _apply_live_grade_rgb24(pixels: bytes, width: int, height: int, grade) -> bytes:
    """Apply real CutCat float32 Grade onto a 640x360 RGB24 scrub frame in ~15 ms."""
    import numpy as np
    from .color import apply_grade
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    f32 = arr.astype(np.float32) * (1.0 / 255.0)
    graded = apply_grade(f32, grade)
    out = np.clip(np.rint(graded * 255.0), 0.0, 255.0).astype(np.uint8)
    return out.tobytes()


def _apply_live_beauty_rgb24(pixels: bytes, width: int, height: int, beauty) -> bytes:
    """Apply real CutCat Wink portrait beauty onto a scrub RGB24 frame."""
    from .beauty import apply_beauty_rgb24
    return apply_beauty_rgb24(pixels, width, height, beauty)


def _apply_live_transform_rgb24(pixels: bytes, width: int, height: int, transform, project_width: int, project_height: int) -> bytes:
    """Apply ClipTransform (mirror -> scale -> rotation -> translation) onto a preview RGB24 frame."""
    if transform is None or transform.is_identity():
        return pixels
    import math
    import numpy as np
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    if transform.mirror_x:
        arr = np.ascontiguousarray(arr[:, ::-1, :])
    if transform.mirror_y:
        arr = np.ascontiguousarray(arr[::-1, :, :])
    sx = width / max(1.0, float(project_width))
    sy = height / max(1.0, float(project_height))
    tx = float(transform.x) * sx
    ty = float(transform.y) * sy
    scale = float(transform.scale)
    rot_deg = float(transform.rotation)
    if abs(tx) < 1e-3 and abs(ty) < 1e-3 and abs(scale - 1.0) < 1e-4 and abs(rot_deg) < 1e-3:
        return arr.tobytes()
    try:
        import cv2
        cx, cy = width * 0.5, height * 0.5
        # Positive ClipTransform.rotation is clockwise in Qt/FFmpeg; cv2 positive is CCW.
        mat = cv2.getRotationMatrix2D((cx, cy), -rot_deg, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        warped = cv2.warpAffine(
            arr, mat, (width, height),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return warped.tobytes()
    except Exception:
        from PIL import Image
        im = Image.fromarray(arr, mode='RGB')
        rad = math.radians(rot_deg)
        c, s = math.cos(rad) / max(1e-4, scale), math.sin(rad) / max(1e-4, scale)
        cx, cy = width * 0.5, height * 0.5
        dx, dy = cx + tx, cy + ty
        a, b = c, s
        d, e = -s, c
        cc = cx - a * dx - b * dy
        ff = cy - d * dx - e * dy
        out = im.transform((width, height), Image.Transform.AFFINE, (a, b, cc, d, e, ff), resample=Image.Resampling.BICUBIC)
        return out.tobytes()


def _crisp_geometry(project, max_long_edge: int = _CRISP_MAX_LONG_EDGE):
    """Full native project resolution (capped safely at 4K) using high-precision Lanczos scaling."""
    pw, ph = max(2, int(project.width)), max(2, int(project.height))
    longest = max(pw, ph)
    if longest > max_long_edge:
        factor = Fraction(max_long_edge, longest)
        width = max(2, int(pw * factor) // 2 * 2)
        height = max(2, int(ph * factor) // 2 * 2)
    else:
        width = max(2, pw // 2 * 2)
        height = max(2, ph // 2 * 2)
    fitted_w = f"'max(2,trunc(min({width},{height}*dar)/2)*2)'"
    fitted_h = f"'max(2,trunc(min({height},{width}/dar)/2)*2)'"
    spatial = (
        f'scale=w={fitted_w}:h={fitted_h}:flags=lanczos+accurate_rnd+full_chroma_int,'
        f'setsar=1,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2'
    )
    return width, height, spatial


def crisp_still_cached(project, frame, *, max_long_edge: int = _CRISP_MAX_LONG_EDGE) -> bool:
    """Return True if the full-resolution crisp raw frame for `frame` is already cached in RAM."""
    from .color_picker_source import _source_identity
    span = _scrub_video_span(project, frame)
    if span is None:
        return False
    try:
        identity = _source_identity(span.media.path)
    except Exception:
        return False
    offset, _ = _scrub_sampling(project, span, frame)
    width, height, _ = _crisp_geometry(project, max_long_edge)
    return _crisp_cache_get((identity, offset, (width, height))) is not None


def _scrub_sampling(project, span, frame):
    source_position = span.clip.timing.source_in + (frame - span.clip.start) * span.clip.speed
    offset = max(Fraction(0), source_position / project.fps)
    # A normal-speed burst uses the fps filter; retimed single frames do not.
    # Even at the same source time these are different sampling operations.
    sample_fps = project.fps if span.clip.speed == 1 else None
    return offset, sample_fps


def _scrub_key(identity, offset, size, sample_fps):
    return identity, offset, size, sample_fps


def scrub_frame_cached(project, frame) -> bool:
    """Return True if the raw scrub frame for `frame` is already warm in RAM."""
    from .color_picker_source import _source_identity
    span = _scrub_video_span(project, frame)
    if span is None:
        return False
    try:
        identity = _source_identity(span.media.path)
    except Exception:
        return False
    offset, sample_fps = _scrub_sampling(project, span, frame)
    if project.height > project.width:
        width, height, _ = _proxy_geometry(project, 360, 640)
    else:
        width, height, _ = _proxy_geometry(project, 640, 360)
    return _scrub_cache_get(_scrub_key(identity, offset, (width, height), sample_fps)) is not None

QUICK_PREVIEW_SECONDS = 8
MAX_QUICK_SPANS = 8
_STAGE = 'quick_source_playback'
_MUSIC_STAGE = 'quick_music_proxy_playback'
_MUSIC_PROXY_COLOR_FIELDS = ('color_range', 'color_space', 'color_transfer', 'color_primaries')
_MUSIC_PROXY_COLOR_VALUES = ('tv', 'bt709', 'bt709', 'bt709')
_MUSIC_PROXY_COLOR_UNSUPPORTED = ('The quick music proxy requires explicitly tagged limited-range Rec.709 video. '
                                  'Use Build full timeline preview for this project/range.')
_MUSIC_COLOR_OPTIONS = ('-color_range', 'tv', '-colorspace', 'bt709',
                        '-color_trc', 'bt709', '-color_primaries', 'bt709')


class MusicProxyColorUnavailable(ValueError):
    pass

_UNSUPPORTED = 'Quick preview requires consecutive, unprocessed video clips without overlapping layers.'


@dataclass(frozen=True)
class QuickSpan:
    clip: Clip
    media: Media
    start: int
    end: int


def _plain_video(project, clip, media):
    return (media is not None and media.has_video and not getattr(media, 'compound_id', '')
            and project.is_video_track(clip.track) and clip.speed == 1
            and clip.grade.input_encoding == 'rec709' and (not clip.grade.enabled or clip.grade == Grade())
            and not clip.effects and not clip.stabilization.enabled and not clip.restoration.enabled
            and not has_active_beauty(clip) and not has_active_mask(clip) and not has_active_spatial_key(clip)
            and getattr(clip, 'frame_interpolation', 'none') == 'none'
            and clip.transform.is_identity() and clip.composite.is_legacy() and not clip.motion_keyframes
            and clip.source_audio_enabled and not clip.gain_db and not clip.muted
            and not clip.fade_in and not clip.fade_out and not clip.audio_gain_keyframes
            and media.input_encoding == 'rec709'
            and media.color_transfer not in ('smpte2084', 'arib-std-b67')
            and media.color_primaries not in ('bt2020', 'smpte432', 'smpte431'))


def quick_spans(project, frame, *, one_frame=False):
    """Plan contiguous hard cuts from the playhead, with no filesystem work.

    A gap/limit ends the window. An unsupported element inside the window
    rejects it rather than silently dropping picture, titles, or sound.
    """
    fps = project.fps
    if (type(frame) is not int or frame < 0 or not 1 <= fps <= 60
            or project.video_transitions or project.master_gain_db):
        return ()
    limit = frame + (1 if one_frame else int(QUICK_PREVIEW_SECONDS * fps))
    clips = sorted((c for c in project.clips if c.start < limit and c.end > frame),
                   key=lambda clip: clip.start)
    media_by_id = {m.id: m for m in project.media}
    spans = []
    cursor = frame
    for clip in clips:
        if clip.start > cursor:
            break
        if spans and clip.start < cursor:
            return ()
        if len(spans) == MAX_QUICK_SPANS:
            break
        media = media_by_id.get(clip.media_id)
        if not _plain_video(project, clip, media):
            return ()
        end = min(clip.end, limit)
        spans.append(QuickSpan(clip, media, cursor, end))
        cursor = end
    if (any(c.start < cursor and c.end > frame for c in project.captions)
            or any(o.enabled and o.start < cursor and o.end > frame for o in project.overlays)
            or any(ec.enabled and ec.start < cursor and ec.end > frame for ec in getattr(project, 'effect_clips', ()))):
        return ()
    return tuple(spans)


def quick_bounds(project, frame):
    spans = quick_spans(project, frame)
    return (frame, spans[-1].end) if spans else (0, 0)


def _source_paths(spans):
    return tuple(dict.fromkeys(span.media.path for span in spans))


def quick_frame_available(project, frame):
    return bool(quick_spans(project, frame, one_frame=True))


def _scrub_video_span(project, frame):
    """Find the topmost video clip at ``frame`` for fast visual scrubbing."""
    fps = project.fps
    if type(frame) is not int or frame < 0 or not 1 <= fps <= 120:
        return None
    media_by_id = {m.id: m for m in project.media}
    candidates = [
        clip for clip in project.clips
        if project.is_video_track(clip.track) and clip.start <= frame < clip.end
        and (media := media_by_id.get(clip.media_id)) is not None and media.has_video
        and not getattr(media, 'compound_id', '')
    ]
    if not candidates:
        return None
    v_order = {tid: idx for idx, tid in enumerate(project.video_tracks)}
    clip = max(candidates, key=lambda c: (v_order.get(c.track, c.track), c.start, c.id))
    return QuickSpan(clip, media_by_id[clip.media_id], frame, frame + 1)


def scrub_frame_available(project, frame):
    return _scrub_video_span(project, frame) is not None


def _proxy_video_spans(project, frame):
    """Contiguous video cuts from ``frame`` for fast music-accompanied proxy playback."""
    fps = project.fps
    if type(frame) is not int or frame < 0 or not 1 <= fps <= 60:
        return ()
    limit = frame + int(QUICK_PREVIEW_SECONDS * fps)
    media_by_id = {m.id: m for m in project.media}
    v_order = {tid: idx for idx, tid in enumerate(project.video_tracks)}
    video_clips = sorted(
        (c for c in project.clips
         if project.is_video_track(c.track) and c.start < limit and c.end > frame
         and c.speed == 1
         and (m := media_by_id.get(c.media_id)) is not None and m.has_video
         and not getattr(m, 'compound_id', '')),
        key=lambda c: (c.start, -v_order.get(c.track, c.track)),
    )
    spans = []
    cursor = frame
    while cursor < limit and len(spans) < MAX_QUICK_SPANS:
        covering = [c for c in video_clips if c.start <= cursor < c.end]
        if not covering:
            break
        clip = max(covering, key=lambda c: (v_order.get(c.track, c.track), c.start, c.id))
        next_edges = [limit, clip.end] + [c.start for c in video_clips if c.start > cursor and v_order.get(c.track, c.track) > v_order.get(clip.track, clip.track)]
        end = min(next_edges)
        spans.append(QuickSpan(clip, media_by_id[clip.media_id], cursor, end))
        cursor = end
    return tuple(spans)


def _restoration_intersects(project, start, end):
    return any(
        project.is_video_track(clip.track) and clip.start < end and start < clip.end
        and clip.restoration.enabled
        and any((clip.restoration.deblock, clip.restoration.denoise, clip.restoration.sharpen))
        for clip in project.clips
    )


def _music_proxy_requires_composite(project, spans, start, end):
    """Only use the raw music route when it can retain the window's edits."""
    if (project.master_gain_db or project.video_transitions
            or _restoration_intersects(project, start, end)
            or any(c.start < end and start < c.end for c in project.captions)
            or any(o.enabled and o.start < end and start < o.end for o in project.overlays)
            or any(ec.enabled and ec.start < end and start < ec.end for ec in getattr(project, 'effect_clips', ()))):
        return True
    videos = sorted((c for c in project.clips if project.is_video_track(c.track)
                     and c.start < end and start < c.end), key=lambda c: c.start)
    # The proxy can concatenate hard cuts, not composite layers or skip a
    # covering clip that is absent from its speed-one candidate list.
    if (len(videos) != len(spans)
            or any(left.end > right.start for left, right in zip(videos, videos[1:]))
            or {c.id for c in videos} != {span.clip.id for span in spans}):
        return True
    for span in spans:
        clip = span.clip
        if (_is_grade_active(clip.grade) or clip.effects or clip.stabilization.enabled
                or has_active_beauty(clip) or has_active_mask(clip) or has_active_spatial_key(clip)
                or getattr(clip, 'frame_interpolation', 'none') != 'none'
                or not clip.transform.is_identity() or not clip.composite.is_legacy()
                or clip.motion_keyframes):
            return True
        if (span.media.has_audio and clip.source_audio_enabled and not clip.muted
                and (clip.gain_db or clip.fade_in or clip.fade_out
                     or clip.audio_gain_keyframes or clip.audio_mix_anchor is not None)):
            return True
    _, music, _ = _music_proxy_inputs(project, spans, start, end)
    return any(c.speed != 1 or c.gain_db or c.fade_in or c.fade_out
               or c.audio_gain_keyframes or c.audio_mix_anchor is not None for c in music)


def music_proxy_bounds(project, frame):
    if project.width % 2 != 0 or project.height % 2 != 0:
        return (0, 0)
    spans = _proxy_video_spans(project, frame)
    if not spans:
        return (0, 0)
    if not all(span.media.input_encoding == span.clip.grade.input_encoding == 'rec709'
               and tuple(getattr(span.media, key) for key in _MUSIC_PROXY_COLOR_FIELDS) == _MUSIC_PROXY_COLOR_VALUES
               for span in spans):
        return (0, 0)
    end = spans[-1].end
    _, music, _ = _music_proxy_inputs(project, spans, frame, end)
    return (frame, end) if music and not _music_proxy_requires_composite(project, spans, frame, end) else (0, 0)


def _probe_music_proxy_color(path, guard, *, output=False):
    """Validate actual contract metadata before exposing a raw proxy to Qt."""
    from .color_picker_source import _run
    from .color_source import source_color_from_stream
    from .media import ffprobe_binary

    fields = 'stream=pix_fmt,' + ','.join(_MUSIC_PROXY_COLOR_FIELDS) + ':stream_side_data'
    if output:
        fields += ':format=duration'
    value = _run([ffprobe_binary(), '-v', 'error', '-select_streams', 'V:0',
                  '-show_entries', fields, '-of', 'json', '-protocol_whitelist', 'file,pipe', str(path)],
                 65536, guard, guard.deadline)
    try:
        record = json.loads(value)
        stream, = record['streams']
        color = source_color_from_stream(stream)
        if (color.pixel_format != 'yuv420p'
                or tuple(getattr(color, key) for key in _MUSIC_PROXY_COLOR_FIELDS) != _MUSIC_PROXY_COLOR_VALUES
                or output and not record.get('format')):
            raise ValueError('Raw proxy color is not explicit limited-range Rec.709 YUV420P.')
    except (TypeError, ValueError, KeyError) as exc:
        raise MusicProxyColorUnavailable(_MUSIC_PROXY_COLOR_UNSUPPORTED) from exc
    guard.check()


def _music_proxy_inputs(project, spans, start, end):
    media_by_id = {m.id: m for m in project.media}
    audio_clips = tuple(
        c for c in project.clips
        if project.is_audio_track(c.track) and not c.muted and c.start < end and c.end > start
        and (m := media_by_id.get(c.media_id)) is not None and m.has_audio
    )
    paths = tuple(dict.fromkeys(
        [span.media.path for span in spans] + [media_by_id[c.media_id].path for c in audio_clips]
    ))
    return media_by_id, audio_clips, paths


def _plain_music_window(project, start, end):
    spans = _proxy_video_spans(project, start)
    if not spans or spans[-1].end != end:
        return ()
    if (_music_proxy_requires_composite(project, spans, start, end)
            or any(not _plain_video(project, span.clip, span.media) or span.clip.audio_mix_anchor is not None
                   for span in spans)):
        return ()
    _, music, paths = _music_proxy_inputs(project, spans, start, end)
    return paths if music else ()


def music_proxy_handoff_bounds(project, previous):
    """Continue only through an adjacent unprocessed window with known sources."""
    if not isinstance(previous, SourcePlaybackSnapshot) or previous.stage != _MUSIC_STAGE:
        return (0, 0)
    if project.video_transitions or project.master_gain_db:
        return (0, 0)
    start = previous.identity.end_frame
    bounds = music_proxy_bounds(project, start)
    if bounds == (0, 0):
        return bounds
    current = _plain_music_window(project, previous.identity.start_frame, start)
    following = _plain_music_window(project, *bounds)
    return bounds if following and set(following).issubset(current) else (0, 0)


def capture_music_proxy_playback(project, start, end, *, cancel=None):
    """Fast proxy MP4 with video cuts + background music tracks for beat-sync editing."""
    from .range_preview import RangePreviewError, RangePreviewIdentity, _guard
    from .final_frame_preview import project_signature
    from .color_picker_source import _run, _source_identity
    from .media import ffmpeg_binary, ffprobe_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    guard = _guard(cancel, 30)
    guard.check()
    spans = _proxy_video_spans(project, start)
    if not spans or spans[-1].end != end:
        raise RangePreviewError(_UNSUPPORTED)
    if _restoration_intersects(project, start, end):
        raise RangePreviewError('Quick music preview cannot bypass active picture restoration.')
    if _music_proxy_requires_composite(project, spans, start, end):
        raise RangePreviewError('Quick music preview cannot bypass processed picture or audio.')
    if music_proxy_bounds(project, start) != (start, end):
        raise MusicProxyColorUnavailable(_MUSIC_PROXY_COLOR_UNSUPPORTED)
    fps = project.fps
    fps_expr = f'{fps.numerator}/{fps.denominator}'
    time_base = f'{fps.denominator}/{fps.numerator}'
    total_samples = sample_boundary(end, fps, 48000) - sample_boundary(start, fps, 48000)
    media_by_id, audio_clips, all_paths = _music_proxy_inputs(project, spans, start, end)
    sources = tuple(_source_identity(p) for p in all_paths)
    paths = {raw: resolved[0] for raw, resolved in zip(all_paths, sources)}
    for source in _source_paths(spans):
        _probe_music_proxy_color(paths[source], guard)
    signature = project_signature(project)
    _, _, spatial = _proxy_geometry(project, 960, 540)
    command = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_complex_threads', '2']
    filters = []
    idx = 0
    for i, span in enumerate(spans):
        frames = span.end - span.start
        samples = sample_boundary(span.end, fps, 48000) - sample_boundary(span.start, fps, 48000)
        offset = max(Fraction(0), (span.clip.timing.source_in + span.start - span.clip.start) / fps)
        duration = Fraction(frames, 1) / fps
        source_fps = Fraction(span.media.fps_num, span.media.fps_den)
        margin = min(Fraction(1), max(2 / fps, 2 / source_fps)) if source_fps > 0 else 2 / fps
        command += ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS,
                    '-threads', '2', '-ss', _n(offset), '-t', _n(duration + margin), '-i', paths[span.media.path]]
        filters.append(f'[{idx}:V:0]fps={fps_expr}:start_time=0,trim=end_frame={frames},'
                       f'{spatial},format=yuv420p,setparams=range=limited:color_primaries=bt709:'
                       f'color_trc=bt709:colorspace=bt709[v{i}]')
        has_v_audio = span.media.has_audio and span.clip.source_audio_enabled and not span.clip.muted
        audio = (f'[{idx}:a:0]aresample=48000:async=1:first_pts=0,'
                 'aformat=sample_rates=48000:channel_layouts=stereo,apad'
                 if has_v_audio else 'anullsrc=r=48000:cl=stereo')
        filters.append(f'{audio},atrim=end_sample={samples},asetpts=N/SR/TB[va{i}]')
        idx += 1
    count = len(spans)
    v_concat = ''.join(f'[v{i}]' for i in range(count))
    va_concat = ''.join(f'[va{i}]' for i in range(count))
    filters += [f'{v_concat}concat=n={count}:v=1:a=0,settb={time_base},setpts=N[v]',
                f'{va_concat}concat=n={count}:v=0:a=1[amix0]']
    mix_labels = ['[amix0]']
    for j, aclip in enumerate(audio_clips, start=1):
        amedia = media_by_id[aclip.media_id]
        seg_start = max(start, aclip.start)
        seg_end = min(end, aclip.end)
        seg_samples = sample_boundary(seg_end, fps, 48000) - sample_boundary(seg_start, fps, 48000)
        delay_ms = round((seg_start - start) / fps * 1000)
        offset = max(Fraction(0), (aclip.timing.source_in + (seg_start - aclip.start) * aclip.speed) / fps)
        duration = Fraction(seg_end - seg_start, 1) / fps
        command += ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS,
                    '-threads', '2', '-ss', _n(offset), '-t', _n(duration + Fraction(1, 2)), '-i', paths[amedia.path]]
        delay_filter = f',adelay={delay_ms}|{delay_ms}' if delay_ms > 0 else ''
        filters.append(
            f'[{idx}:a:0]aresample=48000:async=1:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo,'
            f'apad,atrim=end_sample={seg_samples},asetpts=N/SR/TB{delay_filter},'
            f'apad,atrim=end_sample={total_samples}[amix{j}]'
        )
        mix_labels.append(f'[amix{j}]')
        idx += 1
    if len(mix_labels) == 1:
        filters.append('[amix0]anull[a]')
    else:
        filters.append(f'{"".join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[a]')

    cache_key = (signature, start, end, sources)
    with _PROXY_CACHE_LOCK:
        cached = _MUSIC_PROXY_CACHE.get(cache_key)
    if cached is not None:
        cached_path, stored_identity = cached
        identity = RangePreviewIdentity(signature, start, end, sources, stored_identity)
        snapshot = SourcePlaybackSnapshot(cached_path, identity, None, _MUSIC_STAGE)
        if verify_source_playback(snapshot, project, cancel=cancel):
            with _PROXY_CACHE_LOCK:
                if _MUSIC_PROXY_CACHE.get(cache_key) == cached:
                    _MUSIC_PROXY_CACHE.move_to_end(cache_key)
            return snapshot
        # The cached path isn't proof that the previous encoded bytes remain.
        # Remove only the entry and require a fresh user attempt.
        with _PROXY_CACHE_LOCK:
            if _MUSIC_PROXY_CACHE.get(cache_key) == cached:
                _MUSIC_PROXY_CACHE.pop(cache_key)
        raise RangePreviewError('A quick preview source changed.')

    global _PROXY_CACHE_DIR
    with _PROXY_CACHE_LOCK:
        if _PROXY_CACHE_DIR is None:
            _PROXY_CACHE_DIR = TemporaryDirectory(prefix='cutcat-quick-cache-')
        cache_root = Path(_PROXY_CACHE_DIR.name)

    import uuid
    output = cache_root / f'quick_{uuid.uuid4().hex[:10]}.mp4'
    from .color_output import detect_hardware_h264_encoder
    hw_enc = detect_hardware_h264_encoder(ffmpeg_binary())
    v_enc = (
        ['-c:v', hw_enc, '-pix_fmt', 'yuv420p']
        if hw_enc else
        ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-threads:v', '4']
    )
    full_cmd = command + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                          '-fps_mode', 'passthrough', '-enc_time_base:v', time_base,
                          *v_enc, *_MUSIC_COLOR_OPTIONS,
                          '-c:a', 'aac', '-ac', '2', '-ar', '48000', '-movflags', '+faststart', str(output)]
    try:
        try:
            _run(full_cmd, 65536, guard, guard.deadline)
            output_identity = _source_identity(output)
            _probe_music_proxy_color(output, guard, output=True)
        except Exception:
            guard.check()
            if not hw_enc:
                raise
            # Graceful fallback to ultrafast CPU x264 if GPU rejects proxy parameters.
            output.unlink(missing_ok=True)
            cpu_cmd = command + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                                 '-fps_mode', 'passthrough', '-enc_time_base:v', time_base,
                                 '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-threads:v', '4',
                                 *_MUSIC_COLOR_OPTIONS, '-c:a', 'aac', '-ac', '2', '-ar', '48000', '-movflags', '+faststart', str(output)]
            _run(cpu_cmd, 65536, guard, guard.deadline)
            output_identity = _source_identity(output)
            _probe_music_proxy_color(output, guard, output=True)
        guard.check()
        if any(_source_identity(p) != orig for p, orig in zip(all_paths, sources)):
            raise RangePreviewError('A quick preview source changed while building.')
        probe_out = json.loads(_run([ffprobe_binary(), '-v', 'error', '-show_entries',
            'stream=codec_type,codec_name,nb_frames,sample_rate,channels', '-of', 'json',
            '-protocol_whitelist', 'file,pipe', str(output)], 65536, guard, guard.deadline))
        video = [v for v in probe_out.get('streams', []) if v.get('codec_type') == 'video']
        audio = [a for a in probe_out.get('streams', []) if a.get('codec_type') == 'audio']
        if (len(video) != 1 or video[0].get('codec_name') != 'h264'
                or video[0].get('nb_frames') != str(end - start)
                or len(audio) != 1 or audio[0].get('codec_name') != 'aac'
                or audio[0].get('sample_rate') != '48000' or audio[0].get('channels') != 2):
            raise RangePreviewError('The quick preview output did not match its frame/audio contract.')
        record = RangePreviewIdentity(signature, start, end, sources, output_identity)
        snapshot = SourcePlaybackSnapshot(output, record, None, _MUSIC_STAGE)
        if not verify_source_playback(snapshot, project, cancel=cancel):
            raise RangePreviewError('A quick preview source changed while building.')
        with _PROXY_CACHE_LOCK:
            _MUSIC_PROXY_CACHE[cache_key] = (output, record.output_identity)
            _MUSIC_PROXY_CACHE.move_to_end(cache_key)
            while len(_MUSIC_PROXY_CACHE) > _MUSIC_PROXY_CACHE_MAX:
                _, (old_path, _) = _MUSIC_PROXY_CACHE.popitem(last=False)
                try:
                    old_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return snapshot
    except Exception:
        output.unlink(missing_ok=True)
        raise


def capture_scrub_frame(project, frame, *, cancel=None, beauty_override=None, beauty_clip_id=None, bypass_adjustments=False):
    """Ultra-fast RAM-cached, burst-prefetched scrub frame with real-time live grading & beauty."""
    from .range_preview import RangePreviewError, _guard
    from .color_picker_source import _run, _source_identity
    from .media import ffmpeg_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    guard = _guard(cancel, 5)
    span = _scrub_video_span(project, frame)
    if span is None:
        raise RangePreviewError(_UNSUPPORTED)
    identity = _source_identity(span.media.path)
    offset, sample_fps = _scrub_sampling(project, span, frame)
    if project.height > project.width:
        width, height, spatial = _proxy_geometry(project, 360, 640)
    else:
        width, height, spatial = _proxy_geometry(project, 640, 360)
    size = (width, height)
    length = width * height * 3

    cache_key = _scrub_key(identity, offset, size, sample_fps)
    pixels = _scrub_cache_get(cache_key)
    if pixels is None:
        burst = _SCRUB_BURST_FRAMES if sample_fps is not None else 1
        hdr_chain = ''
        trc = getattr(span.media, 'color_transfer', '')
        if trc in ('arib-std-b67', 'smpte2084'):
            from .color_source import MATRICES, PRIMARIES_ZSCALE
            p = PRIMARIES_ZSCALE.get(getattr(span.media, 'color_primaries', ''), '2020')
            m = MATRICES.get(getattr(span.media, 'color_space', ''), '2020_ncl')
            r = 'full' if getattr(span.media, 'color_range', '') == 'pc' else 'limited'
            hdr_chain = (
                f'zscale=t=linear:npl=100:pin={p}:tin={trc}:min={m}:rin={r}:p={p}:m=gbr:r=full,'
                'format=gbrpf32le,tonemap=tonemap=hable:desat=0.0,'
                f'zscale=pin={p}:tin=linear:min=gbr:rin=full:p=709:t=709:m=gbr:r=full,'
            )
        vf = (f'fps={sample_fps.numerator}/{sample_fps.denominator},{hdr_chain}{spatial}'
              if sample_fps is not None else f'{hdr_chain}{spatial}')
        raw = _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
            '-format_whitelist', SAFE_INPUT_FORMATS, '-threads', '4', '-ss', _n(offset), '-i', identity[0],
            '-map', '0:V:0', '-an', '-filter_threads', '2', '-vf', vf, '-frames:v', str(burst),
            '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'],
            length * burst, guard, guard.deadline)
        guard.check()
        if len(raw) < length or _source_identity(span.media.path) != identity:
            raise RangePreviewError('The quick frame is unavailable or its source changed.')
        decoded_count = len(raw) // length
        for i in range(decoded_count):
            chunk = raw[i * length:(i + 1) * length]
            sample_offset = offset + i / sample_fps if sample_fps is not None else offset
            _scrub_cache_put(_scrub_key(identity, sample_offset, size, sample_fps), chunk)
        pixels = raw[:length]

    if not bypass_adjustments:
        if _is_grade_active(span.clip.grade):
            try:
                pixels = _apply_live_grade_rgb24(pixels, width, height, span.clip.grade)
            except Exception:
                pass
        use_override = beauty_override is not None and (beauty_clip_id is None or span.clip.id == beauty_clip_id)
        active_beauty = beauty_override if use_override else getattr(span.clip, 'beauty', None)
        if active_beauty is not None and active_beauty.is_active():
            try:
                pixels = _apply_live_beauty_rgb24(pixels, width, height, active_beauty)
            except Exception:
                pass
        if not span.clip.transform.is_identity():
            try:
                pixels = _apply_live_transform_rgb24(pixels, width, height, span.clip.transform, project.width, project.height)
            except Exception:
                pass
    return width, height, pixels


def capture_crisp_still_frame(
    project,
    frame,
    *,
    cancel=None,
    beauty_override=None,
    beauty_clip_id=None,
    bypass_adjustments: bool = False,
    max_long_edge: int = _CRISP_MAX_LONG_EDGE,
):
    """Decode and process a full-resolution crisp still frame for paused inspection, grading & beauty."""
    from .range_preview import RangePreviewError, _guard
    from .color_picker_source import _run, _source_identity
    from .media import ffmpeg_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    guard = _guard(cancel, 12)
    span = _scrub_video_span(project, frame)
    if span is None:
        raise RangePreviewError(_UNSUPPORTED)
    identity = _source_identity(span.media.path)
    offset, _ = _scrub_sampling(project, span, frame)
    width, height, spatial = _crisp_geometry(project, max_long_edge)
    size = (width, height)
    length = width * height * 3

    cache_key = (identity, offset, size)
    pixels = _crisp_cache_get(cache_key)
    if pixels is None:
        hdr_chain = ''
        trc = getattr(span.media, 'color_transfer', '')
        if trc in ('arib-std-b67', 'smpte2084'):
            from .color_source import MATRICES, PRIMARIES_ZSCALE
            p = PRIMARIES_ZSCALE.get(getattr(span.media, 'color_primaries', ''), '2020')
            m = MATRICES.get(getattr(span.media, 'color_space', ''), '2020_ncl')
            r = 'full' if getattr(span.media, 'color_range', '') == 'pc' else 'limited'
            hdr_chain = (
                f'zscale=t=linear:npl=100:pin={p}:tin={trc}:min={m}:rin={r}:p={p}:m=gbr:r=full,'
                'format=gbrpf32le,tonemap=tonemap=hable:desat=0.0,'
                f'zscale=pin={p}:tin=linear:min=gbr:rin=full:p=709:t=709:m=gbr:r=full,'
            )
        vf = f'{hdr_chain}{spatial}'
        raw = _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
            '-format_whitelist', SAFE_INPUT_FORMATS, '-threads', '4', '-ss', _n(offset), '-i', identity[0],
            '-map', '0:V:0', '-an', '-filter_threads', '2', '-vf', vf, '-frames:v', '1',
            '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'],
            length, guard, guard.deadline)
        guard.check()
        if len(raw) < length or _source_identity(span.media.path) != identity:
            raise RangePreviewError('The crisp still frame is unavailable or its source changed.')
        pixels = raw[:length]
        _crisp_cache_put(cache_key, pixels)

    if not bypass_adjustments:
        if _is_grade_active(span.clip.grade):
            try:
                pixels = _apply_live_grade_rgb24(pixels, width, height, span.clip.grade)
            except Exception:
                pass
        use_override = beauty_override is not None and (beauty_clip_id is None or span.clip.id == beauty_clip_id)
        active_beauty = beauty_override if use_override else getattr(span.clip, 'beauty', None)
        if active_beauty is not None and active_beauty.is_active():
            try:
                pixels = _apply_live_beauty_rgb24(pixels, width, height, active_beauty)
            except Exception:
                pass
        if not span.clip.transform.is_identity():
            try:
                pixels = _apply_live_transform_rgb24(pixels, width, height, span.clip.transform, project.width, project.height)
            except Exception:
                pass
    return width, height, pixels


def _proxy_geometry(project, max_width, max_height):
    factor = min(Fraction(1), Fraction(max_width, project.width), Fraction(max_height, project.height))
    width = max(2, int(project.width * factor) // 2 * 2)
    height = max(2, int(project.height * factor) // 2 * 2)
    # Fit the display aspect ratio into even dimensions before setting SAR=1.
    # FFmpeg 7.x has no scale=reset_sar option.
    fitted_w = f"'max(2,trunc(min({width},{height}*dar)/2)*2)'"
    fitted_h = f"'max(2,trunc(min({height},{width}/dar)/2)*2)'"
    return width, height, (f'scale=w={fitted_w}:h={fitted_h},setsar=1,'
                           f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2')


def capture_quick_frame(project, frame, *, cancel=None):
    """Read only a low-res near-seek still; return owned RGB bytes, no disk cache."""
    from .range_preview import RangePreviewError, _guard
    from .color_picker_source import _run, _source_identity
    from .media import ffmpeg_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    guard = _guard(cancel, 5)
    spans = quick_spans(project, frame, one_frame=True)
    if not spans:
        raise RangePreviewError(_UNSUPPORTED)
    span, = spans
    identity = _source_identity(span.media.path)
    offset = (span.clip.timing.source_in + frame - span.clip.start) / project.fps
    width, height, spatial = _proxy_geometry(project, 480, 270)
    length = width * height * 3
    pixels = _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-format_whitelist', SAFE_INPUT_FORMATS, '-threads', '2', '-ss', _n(offset), '-i', identity[0],
        '-map', '0:V:0', '-an', '-filter_threads', '2', '-vf', spatial, '-frames:v', '1',
        '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'],
        length, guard, guard.deadline)
    guard.check()
    if len(pixels) != length or _source_identity(span.media.path) != identity:
        raise RangePreviewError('The quick frame is unavailable or its source changed.')
    return width, height, pixels


def _proxy_command(project, spans, paths, output):
    from .media import ffmpeg_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    fps = project.fps
    fps_expr = f'{fps.numerator}/{fps.denominator}'
    time_base = f'{fps.denominator}/{fps.numerator}'
    _, _, spatial = _proxy_geometry(project, 960, 540)
    command = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_complex_threads', '2']
    filters = []
    for i, span in enumerate(spans):
        frames = span.end - span.start
        samples = sample_boundary(span.end, fps, 48000) - sample_boundary(span.start, fps, 48000)
        offset = (span.clip.timing.source_in + span.start - span.clip.start) / fps
        # Decode a little past the cut for CFR conversion, but never the full
        # clip. The frame/sample filters enforce the exact window length.
        duration = Fraction(frames, 1) / fps
        source_fps = Fraction(span.media.fps_num, span.media.fps_den)
        margin = min(Fraction(1), max(2 / fps, 2 / source_fps)) if source_fps > 0 else 2 / fps
        command += ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS,
                    '-threads', '2', '-ss', _n(offset), '-t', _n(duration + margin), '-i', paths[span.media.path]]
        filters.append(f'[{i}:V:0]fps={fps_expr}:start_time=0,trim=end_frame={frames},'
                       f'{spatial},format=yuv420p[v{i}]')
        audio = (f'[{i}:a:0]aresample=48000:async=1:first_pts=0,'
                 'aformat=sample_rates=48000:channel_layouts=stereo,apad'
                 if span.media.has_audio else 'anullsrc=r=48000:cl=stereo')
        filters.append(f'{audio},atrim=end_sample={samples},asetpts=N/SR/TB[a{i}]')
    count = len(spans)
    video = ''.join(f'[v{i}]' for i in range(count))
    audio = ''.join(f'[a{i}]' for i in range(count))
    # Concatenate A/V independently so audio rounding never inserts a frozen or
    # duplicate picture at a hard cut. Regenerate one CFR clock after the join.
    filters += [f'{video}concat=n={count}:v=1:a=0,settb={time_base},setpts=N[v]',
                f'{audio}concat=n={count}:v=0:a=1[a]']
    return command + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                      '-fps_mode', 'passthrough', '-enc_time_base:v', time_base,
                      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-threads:v', '2',
                      '-c:a', 'aac', '-ac', '2', '-ar', '48000', '-movflags', '+faststart', str(output)]


@dataclass(frozen=True)
class SourcePlaybackSnapshot:
    path: Path
    identity: object
    _directory: TemporaryDirectory | None
    stage: str = _STAGE

    def close(self):
        if self._directory is not None:
            self._directory.cleanup()


def capture_source_playback(project, start, end, *, cancel=None):
    from .range_preview import RangePreviewError, RangePreviewIdentity, _guard
    from .final_frame_preview import project_signature
    from .color_picker_source import _run, _source_identity
    from .media import ffprobe_binary

    guard = _guard(cancel, 30)
    guard.check()
    spans = quick_spans(project, start)
    if not spans or spans[-1].end != end:
        raise RangePreviewError(_UNSUPPORTED)
    signature = project_signature(project)
    sources = _source_paths(spans)
    identities = tuple(_source_identity(path) for path in sources)
    inputs = {key: identity[0] for key, identity in zip(sources, identities)}
    directory = TemporaryDirectory(prefix='cutcat-quick-preview-')
    try:
        output = Path(directory.name) / 'preview.mp4'
        _run(_proxy_command(project, spans, inputs, output), 65536, guard, guard.deadline)
        raw = _run([ffprobe_binary(), '-v', 'error', '-show_entries',
                    'stream=codec_type,codec_name,nb_frames,sample_rate,channels', '-of', 'json',
                    '-protocol_whitelist', 'file,pipe', str(output)], 65536, guard, guard.deadline)
        streams = json.loads(raw).get('streams', [])
        videos = [s for s in streams if s.get('codec_type') == 'video']
        audios = [s for s in streams if s.get('codec_type') == 'audio']
        if (len(videos) != 1 or videos[0].get('codec_name') != 'h264'
                or videos[0].get('nb_frames') != str(end - start)
                or len(audios) != 1 or audios[0].get('codec_name') != 'aac'
                or audios[0].get('sample_rate') != '48000' or audios[0].get('channels') != 2):
            raise RangePreviewError('The quick preview output did not match its frame/audio contract.')
        guard.check()
        if identities != tuple(_source_identity(path) for path in sources) or signature != project_signature(project):
            raise RangePreviewError('Project or source dependencies changed during range preparation.')
        record = RangePreviewIdentity(signature, start, end, identities, _source_identity(output))
        return SourcePlaybackSnapshot(output, record, directory)
    except BaseException:
        directory.cleanup()
        raise


def verify_source_playback(snapshot, project, *, cancel=None):
    from .range_preview import _guard
    from .final_frame_preview import project_signature
    from .color_picker_source import _source_identity
    guard = _guard(cancel, 10)
    guard.check()
    if not isinstance(snapshot, SourcePlaybackSnapshot):
        return False
    record = snapshot.identity
    if snapshot.stage == _MUSIC_STAGE:
        if music_proxy_bounds(project, record.start_frame) != (record.start_frame, record.end_frame):
            return False
        spans = _proxy_video_spans(project, record.start_frame)
        _, music, paths = _music_proxy_inputs(project, spans, record.start_frame, record.end_frame)
        if not music:
            return False
    elif snapshot.stage == _STAGE:
        spans = quick_spans(project, record.start_frame)
        paths = _source_paths(spans)
    else:
        return False
    if (not spans or record.project_signature != project_signature(project)
            or spans[-1].end != record.end_frame):
        return False
    try:
        valid = (tuple(_source_identity(path) for path in paths) == record.dependencies
                 and _source_identity(snapshot.path) == record.output_identity)
    except (OSError, ValueError):
        return False
    guard.check()
    return valid
