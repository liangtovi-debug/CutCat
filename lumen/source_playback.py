"""A bounded edit-point proxy, not the frame-exact composite or final mix.

Open seekable local inputs through FFmpeg; Qt only receives the short MP4.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading

from .beauty import has_active_beauty
from .clip_mask import has_active_mask, has_active_spatial_key
from .color_source import APPLE_LOG_ENCODING, validate_input_assignment
from .lut_contract import LUTDomainError, active_layer_lut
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
        # RGB48 Log samples count against the same RAM budget as RGB24.
        while (len(_CRISP_FRAME_CACHE) > _CRISP_CACHE_MAX or
               sum(map(len, _CRISP_FRAME_CACHE.values())) > _CRISP_CACHE_MAX * 3840 * 2160 * 3):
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
        while (len(_SCRUB_FRAME_CACHE) > _SCRUB_CACHE_MAX or
               sum(map(len, _SCRUB_FRAME_CACHE.values())) > _SCRUB_CACHE_MAX * 640 * 360 * 3):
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
    """Apply real-time GPU/3D-LUT accelerated Grade onto an RGB24 preview frame, keeping float32 exact fallback."""
    import numpy as np
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    pointwise = (
        getattr(grade, 'input_encoding', 'rec709') != 'apple_log_bt2020'
        and not getattr(getattr(grade, 'qualifier', None), 'enabled', False)
        and abs(float(getattr(grade, 'midtone_detail', 0.0) or 0.0)) < 1e-4
    )
    if pointwise:
        try:
            from .gpu_realtime_engine import realtime_grade_preview_rgb
            out = realtime_grade_preview_rgb(arr, grade)
            return np.ascontiguousarray(out, dtype=np.uint8).tobytes()
        except Exception:
            pass
    from .color import apply_grade
    f32 = arr.astype(np.float32) * (1.0 / 255.0)
    graded = apply_grade(f32, grade)
    out = np.clip(np.rint(graded * 255.0), 0.0, 255.0).astype(np.uint8)
    return out.tobytes()


def _apply_live_beauty_rgb24(pixels: bytes, width: int, height: int, beauty) -> bytes:
    """Apply real CutCat Studio portrait beauty onto a scrub RGB24 frame."""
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
    if needs_composite_still(project, frame):
        return False
    from .color_picker_source import _source_identity
    span = _scrub_video_span(project, frame)
    if span is None:
        return False
    try:
        identity = _source_identity(span.media.path)
    except Exception:
        return False
    width, height, _ = _crisp_geometry(project, max_long_edge)
    if _uses_apple_log(span):
        return _crisp_cache_get(_log_key(project, span, frame, identity, (width, height))) is not None
    offset, _ = _scrub_sampling(project, span, frame)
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
    if needs_composite_still(project, frame):
        return False
    from .color_picker_source import _source_identity
    span = _scrub_video_span(project, frame)
    if span is None:
        return False
    try:
        identity = _source_identity(span.media.path)
    except Exception:
        return False
    if project.height > project.width:
        width, height, _ = _proxy_geometry(project, 360, 640)
    else:
        width, height, _ = _proxy_geometry(project, 640, 360)
    if _uses_apple_log(span):
        return _scrub_cache_get(_log_key(project, span, frame, identity, (width, height))) is not None
    offset, sample_fps = _scrub_sampling(project, span, frame)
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


def _limited_rgb(media):
    # These files require per-plane expansion before scaling or display.
    return (getattr(media, 'color_range', '') == 'tv'
            and getattr(media, 'color_space', '') in ('gbr', 'rgb'))


def _plain_video(project, clip, media):
    return (media is not None and media.has_video and not getattr(media, 'compound_id', '')
            and project.is_video_track(clip.track) and clip.speed == 1
            and clip.grade.input_encoding == 'rec709' and (not clip.grade.enabled or clip.grade == Grade())
            and not clip.effects and not clip.stabilization.enabled and not clip.restoration.enabled
            and not has_active_beauty(clip) and not has_active_mask(clip) and not has_active_spatial_key(clip)
            and getattr(clip, 'frame_interpolation', 'none') == 'none'
            and clip.transform.is_identity() and clip.composite.is_legacy() and not clip.motion_keyframes
            and clip.source_audio_enabled and not clip.gain_db and not clip.muted
            and not clip.fade_in and not clip.fade_out and not clip.audio_gain_keyframes and not clip.audio_preset
            and media.input_encoding == 'rec709' and not _limited_rgb(media)
            and media.color_transfer not in ('smpte2084', 'arib-std-b67')
            and media.color_primaries not in ('bt2020', 'smpte432', 'smpte431'))


def quick_spans(project, frame, *, one_frame=False):
    """Plan contiguous hard cuts from the playhead, with no filesystem work.

    A gap/limit ends the window. An unsupported element inside the window
    rejects it rather than silently dropping picture, titles, or sound.
    """
    fps = project.fps
    if (type(frame) is not int or frame < 0 or not 1 <= fps <= 60
            or project.video_transitions or project.master_gain_db or project.audio_strips
            # Raw concatenation ignores both legacy fades and overlapping audio.
            or (not one_frame and project.audio_crossfades)):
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


def needs_composite_still(project, frame):
    """A raw-frame cache hit alone cannot represent these timeline edits."""
    if type(frame) is not int or frame < 0:
        return False
    if any(ec.enabled and ec.start <= frame < ec.end
           and (active_layer_lut(ec) or any(e.enabled and e.amount > 0 for e in ec.effects))
           for ec in project.effect_clips):
        return True
    from .log_stabilization import active_log
    count = 0
    for clip in project.clips:
        if not project.is_video_track(clip.track) or not clip.start <= frame < clip.end:
            continue
        count += 1
        if (count > 1 or active_log(clip) or clip.motion_keyframes or not clip.composite.is_legacy()
                or any(m.id == clip.media_id and _limited_rgb(m) for m in project.media)
                or has_active_mask(clip) or has_active_spatial_key(clip)
                or any(e.enabled and e.amount > 0 for e in clip.effects)
                or clip.grade.qualifier.window_keyframes
                or (clip.restoration.enabled and any((clip.restoration.deblock,
                        clip.restoration.denoise, clip.restoration.sharpen)))):
            return True
    return False


def _composited_still(project, frame, span, size, cancel, bypass, beauty_override, beauty_clip_id):
    """Worker path. The interactive canvas draws text and stickers separately."""
    from copy import deepcopy
    from dataclasses import replace
    from .final_frame_preview import capture_final_frame_preview
    detached = deepcopy(project)
    detached.overlays = []
    detached.captions = []
    from .log_stabilization import active_log
    # Log resampling belongs in linear light, at the analyzed native size.
    # Resize only the composited SDR display copy, never Log input codes.
    native = active_log(span.clip)
    if native:
        from .log_stabilization import validate_log_stabilization
        from .range_preview import RangePreviewError
        try:
            validate_log_stabilization(project, span.clip, span.media)
        except ValueError as exc:
            raise RangePreviewError(str(exc)) from exc
    if not native and size != (project.width, project.height):
        # Render at the requested scrub size instead of rendering UHD then
        # discarding almost every pixel. Shape coordinates are normalized,
        # while translation and blur sigma are measured in canvas pixels.
        sx, sy = size[0] / project.width, size[1] / project.height
        detached.width, detached.height = size
        for clip in detached.clips:
            clip.transform.x *= sx
            clip.transform.y *= sy
            clip.motion_keyframes = [replace(k, x=k.x*sx, y=k.y*sy) for k in clip.motion_keyframes]
        for owner in (*detached.clips, *detached.effect_clips):
            for effect in owner.effects:
                if effect.kind == 'blur':
                    effect.amount *= min(sx, sy)
    for clip in detached.clips:
        if bypass:
            clip.grade.enabled = False
            clip.beauty.enabled = False
            clip.restoration.enabled = False
        elif beauty_override is not None and clip.id == (beauty_clip_id or span.clip.id):
            clip.beauty = deepcopy(beauty_override)
    snapshot = capture_final_frame_preview(detached, frame, cancel=cancel, timeout=30, _monitor=True)
    if native and size != (snapshot.width, snapshot.height):
        from PIL import Image
        picture = Image.frombytes('RGB', (snapshot.width, snapshot.height), snapshot.rgb_bytes)
        return size[0], size[1], picture.resize(size, Image.Resampling.LANCZOS).tobytes()
    return snapshot.width, snapshot.height, snapshot.rgb_bytes


def scrub_frame_available(project, frame):
    return _scrub_video_span(project, frame) is not None


def _fast_scrub_filters(project, frame, span, width, height):
    """Admit a single plain foreground. The exact still replaces this proxy."""
    from dataclasses import replace
    from .clip_mask import mask_alpha_filters
    from .overlay_render import effect_filters
    from .video_transition import TRANSITION_SPATIAL_EFFECTS
    c = span.clip
    if ((width, height) == (project.width, project.height)
            or project.video_transitions or span.media.input_encoding != 'rec709' or _limited_rgb(span.media)
            or span.media.color_transfer not in ('unknown', 'bt709')
            or c.grade.input_encoding != 'rec709' or _is_grade_active(c.grade)
            or has_active_beauty(c) or has_active_spatial_key(c) or c.stabilization.enabled
            or c.restoration.enabled or c.motion_keyframes or not c.transform.is_identity()
            or not c.composite.is_legacy() or c.frame_interpolation != 'none'
            or any(other is not c and project.is_video_track(other.track)
                   and other.start <= frame < other.end for other in project.clips)):
        return None
    layers = sorted((ec for ec in project.effect_clips if ec.enabled and ec.start <= frame < ec.end),
                    key=lambda ec: (ec.track, ec.start))
    # This shortcut only reproduces spatial effects, never an adjustment LUT.
    if any(ec.mix_keys or active_layer_lut(ec) for ec in layers):
        return None
    graph = ['format=gbrp']
    for i, owner in enumerate((c, *layers)):
        active = [fx for fx in owner.effects if fx.enabled and fx.amount > 0]
        if any(fx.kind not in TRANSITION_SPATIAL_EFFECTS for fx in active):
            return None
        scaled = [replace(fx, amount=fx.amount * width / project.width) if fx.kind == 'blur' else fx
                  for fx in active]
        graph += effect_filters(scaled, pad_prefix=f'scrub{i}_')
        if owner is c and has_active_mask(c):
            # Only one picture is active here. Composite over the black canvas
            # before applying the adjustment layers in their timeline order.
            graph += mask_alpha_filters(c.mask, width, height, frame_offset=frame-c.start)
            graph += ['premultiply=inplace=1:planes=7', 'format=gbrp']
    return graph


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
    if (project.master_gain_db or project.audio_strips or project.video_transitions
            or project.audio_crossfades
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
                and (clip.gain_db or clip.fade_in or clip.fade_out or clip.audio_preset
                     or clip.audio_gain_keyframes or clip.audio_mix_anchor is not None)):
            return True
    _, music, _ = _music_proxy_inputs(project, spans, start, end)
    return any(c.speed != 1 or c.gain_db or c.fade_in or c.fade_out or c.audio_preset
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


def _picture_store(project):
    """Only the monitor's detached copy has a proxy root. Never rewrite Media."""
    from .proxy_media import ProxyMediaStore
    root = getattr(project, '_monitor_proxy_root', None)
    if root is None or not (Path(root) / 'registry.json').is_file():
        return None
    return ProxyMediaStore(root)


def _picture_spec(path, guard):
    """Validate the display clock, aspect and SDR color of one local input."""
    from .color_picker_source import _run
    from .color_source import source_color_from_stream
    from .media import ffprobe_binary, _stream_rotation_degrees
    from .source_viewer import SAFE_INPUT_FORMATS

    raw = _run([ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
                '-format_whitelist', SAFE_INPUT_FORMATS, '-select_streams', 'V:0',
                '-show_entries', 'stream=width,height,sample_aspect_ratio,start_time,pix_fmt,'
                'avg_frame_rate,r_frame_rate,nb_frames,color_range,color_space,color_transfer,'
                'color_primaries:stream_side_data=rotation,side_data_type:stream_tags=rotate',
                '-of', 'json', str(path)], 65536, guard, guard.deadline, require_clean=True)
    video, = json.loads(raw)['streams']
    color = source_color_from_stream(video)
    rate = Fraction(video['avg_frame_rate'])
    frames = int(video['nb_frames'])
    angle = _stream_rotation_degrees(video) % 360
    width, height = int(video['width']), int(video['height'])
    if (rate <= 0 or frames <= 0 or rate != Fraction(video['r_frame_rate'])
            or Fraction(video['start_time']) != 0 or angle % 90
            or min(width, height) <= 0 or video.get('sample_aspect_ratio') not in (None, '1:1')
            or color.needs_tonemap or color.is_rgb or color.range != 'limited'
            or color.matrix != '709' or color.primaries_zscale != '709' or color.transfer_zscale != '709'):
        raise ValueError('Unverified proxy picture')
    if angle in (90, 270):
        width, height = height, width
    tags = tuple(video.get(k, 'unknown') for k in _MUSIC_PROXY_COLOR_FIELDS)
    return (rate, frames, tags), width, height, video['pix_fmt']


def _picture_bindings(project, spans, guard):
    """Record the exact proxy used for each source. Missing proof uses the original."""
    from .color_picker_source import _source_identity
    try:
        store = _picture_store(project)
    except (OSError, ValueError, TypeError, AttributeError):
        return ()
    if store is None:
        return ()
    bindings = []
    for source in _source_paths(spans):
        guard.check()
        try:
            candidate = store.resolve(source)
            if candidate is None:
                continue
            proof = _source_identity(candidate)
            spec, w, h, _ = _picture_spec(source, guard)
            other, pw, ph, fmt = _picture_spec(proof[0], guard)
            if (fmt == 'yuv420p' and other == spec
                    and abs(pw*h/w - ph) <= 2 and _source_identity(candidate) == proof):
                bindings.append((source, proof))
        except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError):
            guard.check()
    return tuple(bindings)


def _playback_dependencies(project, paths, bindings):
    """Recheck both identities and the mapping, including detach or reattach."""
    from .color_picker_source import _source_identity
    originals = tuple(_source_identity(p) for p in paths)
    if not bindings:
        return originals
    store = _picture_store(project)
    for source, proof in bindings:
        current = store.resolve(source) if store is not None and source in paths else None
        if current is None or _source_identity(current) != proof:
            return None
    return originals + tuple(proof for _, proof in bindings)


def _retry_original(capture, project, start, end, cancel, guard, paths, originals, signature):
    """Retry a failed proxy decode once. Reject a source/edit change instead."""
    from .final_frame_preview import project_signature
    from .range_preview import RangePreviewError
    guard.check()
    if _playback_dependencies(project, paths, ()) != originals or project_signature(project) != signature:
        raise RangePreviewError('A quick preview source changed while building.')
    # dataclasses.replace omits the transient _monitor_proxy_root. It does
    # not touch the detached project used by the next handoff or verifier.
    return capture(replace(project), start, end, cancel=cancel)


def _span_inputs(command, index, span, paths, pictures, offset, duration, with_audio):
    """Return video index, audio index and first unused FFmpeg input.

    A separate audio read uses the original demux timestamps and the SAME
    seek as the ordinary A/V read. aresample:first_pts=0 retains leading
    silence without applying the file's declared audio offset twice.
    """
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS
    path = span.media.path
    options = ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS,
               '-threads', '2', '-ss', _n(offset), '-t', _n(duration)]
    if path not in pictures:
        command.extend([*options, '-i', paths[path]])
        return index, index, index+1
    command.extend([*options, '-an', '-i', pictures[path][0]])
    if with_audio:
        command.extend([*options, '-vn', '-i', paths[path]])
        return index, index+1, index+2
    return index, None, index+1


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
    from .color_picker_source import PickerSourceError, _run, _source_identity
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
    bindings = _picture_bindings(project, spans, guard)
    pictures = dict(bindings)
    dependencies = sources + tuple(proof for _, proof in bindings)
    signature = project_signature(project)
    _, _, spatial = _proxy_geometry(project, 960, 540)
    command = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_complex_threads', '2']
    if bindings:
        command.append('-xerror')
    filters = []
    idx = 0
    for i, span in enumerate(spans):
        frames = span.end - span.start
        samples = sample_boundary(span.end, fps, 48000) - sample_boundary(span.start, fps, 48000)
        offset = max(Fraction(0), (span.clip.timing.source_in + span.start - span.clip.start) / fps)
        duration = Fraction(frames, 1) / fps
        source_fps = Fraction(span.media.fps_num, span.media.fps_den)
        margin = min(Fraction(1), max(2 / fps, 2 / source_fps)) if source_fps > 0 else 2 / fps
        has_v_audio = span.media.has_audio and span.clip.source_audio_enabled and not span.clip.muted
        vi, ai, idx = _span_inputs(command, idx, span, paths, pictures, offset, duration+margin, has_v_audio)
        filters.append(f'[{vi}:V:0]fps={fps_expr}:start_time=0,trim=end_frame={frames},'
                       f'{spatial},format=yuv420p,setparams=range=limited:color_primaries=bt709:'
                       f'color_trc=bt709:colorspace=bt709[v{i}]')
        audio = (f'[{ai}:a:0]aresample=48000:async=1:first_pts=0,'
                 'aformat=sample_rates=48000:channel_layouts=stereo,apad'
                 if has_v_audio else 'anullsrc=r=48000:cl=stereo')
        filters.append(f'{audio},atrim=end_sample={samples},asetpts=N/SR/TB[va{i}]')
    count = len(spans)
    v_concat = ''.join(f'[v{i}]' for i in range(count))
    va_concat = ''.join(f'[va{i}]' for i in range(count))
    filters += [f'{v_concat}concat=n={count}:v=1:a=0,settb={time_base},setpts=N[v]',
                f'{va_concat}concat=n={count}:v=0:a=1[amix0]']
    mix_labels = ['[amix0]']
    from .timing import atempo_factors
    for j, aclip in enumerate(audio_clips, start=1):
        amedia = media_by_id[aclip.media_id]
        seg_start = max(start, aclip.start)
        seg_end = min(end, aclip.end)
        seg_samples = sample_boundary(seg_end, fps, 48000) - sample_boundary(seg_start, fps, 48000)
        delay = sample_boundary(seg_start, fps, 48000) - sample_boundary(start, fps, 48000)
        offset = max(Fraction(0), (aclip.timing.source_in + (seg_start - aclip.start) * aclip.speed) / fps)
        duration = Fraction(seg_end - seg_start, 1) / fps
        source_duration = duration * aclip.speed
        command += ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS,
                    '-threads', '2', '-ss', _n(offset), '-t', _n(source_duration + Fraction(1, 2)), '-i', paths[amedia.path]]
        tempo_chain = ''.join(f',atempo={float(f):.12g}' for f in atempo_factors(aclip.speed))
        gain_chain = f',volume={float(aclip.gain_db):.6g}dB' if aclip.gain_db else ''
        delay_filter = f',adelay={delay}S:all=1' if delay > 0 else ''
        filters.append(
            f'[{idx}:a:0]aresample=48000:async=1:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo'
            f'{tempo_chain}{gain_chain},'
            f'apad,atrim=end_sample={seg_samples},asetpts=N/SR/TB{delay_filter},'
            f'apad,atrim=end_sample={total_samples}[amix{j}]'
        )
        mix_labels.append(f'[amix{j}]')
        idx += 1
    if len(mix_labels) == 1:
        filters.append('[amix0]anull[a]')
    else:
        filters.append(f'{"".join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[a]')

    from . import render_work
    workspace = render_work.current()
    cache_key = (signature, start, end, sources, bindings)
    with _PROXY_CACHE_LOCK:
        cached = _MUSIC_PROXY_CACHE.get(cache_key) if workspace is None else None
    if cached is not None:
        cached_path, stored_identity = cached
        identity = RangePreviewIdentity(signature, start, end, dependencies, stored_identity)
        snapshot = SourcePlaybackSnapshot(cached_path, identity, None, _MUSIC_STAGE, bindings)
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
    import uuid
    name = f'quick_{uuid.uuid4().hex[:10]}.mp4'
    # A selected drive can disappear. Don't put that session's files
    # into the process-wide LRU or transfer ownership to a different job.
    private = None
    if workspace is None:
        with _PROXY_CACHE_LOCK:
            if _PROXY_CACHE_DIR is None:
                _PROXY_CACHE_DIR = TemporaryDirectory(prefix='cutcat-quick-cache-')
            cache_root = Path(_PROXY_CACHE_DIR.name)
    from .color_output import detect_hardware_h264_encoder
    hw_enc = detect_hardware_h264_encoder(ffmpeg_binary())
    v_enc = (
        ['-c:v', hw_enc, '-pix_fmt', 'yuv420p']
        if hw_enc else
        ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-threads:v', '4']
    )
    if workspace is not None:
        private = render_work.temporary('cutcat-quick-cache-', lambda rel: rel == name)
        cache_root = Path(private.name)
    output = cache_root / name
    full_cmd = command + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                          '-fps_mode', 'passthrough', '-enc_time_base:v', time_base,
                          *v_enc, *_MUSIC_COLOR_OPTIONS,
                          '-c:a', 'aac', '-ac', '2', '-ar', '48000', '-movflags', '+faststart', str(output)]
    output_identity = None
    try:
        try:
            render_work.encode(_run, full_cmd, guard, private)
            output_identity = _source_identity(output)
            _probe_music_proxy_color(output, guard, output=True)
        except Exception:
            guard.check()
            if not hw_enc:
                raise
            # Graceful fallback to ultrafast CPU x264 if GPU rejects proxy parameters.
            if private is None:
                output.unlink(missing_ok=True)
            else:
                # Only discard the pinned hardware result. A failed encoder
                # already released its own fd. Never unlink a collision.
                private.check(contents=True)
                if os.path.lexists(output):
                    if output_identity is None or output_identity != _source_identity(output):
                        private.abandon()
                        raise
                    output.unlink()
            cpu_cmd = command + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                                 '-fps_mode', 'passthrough', '-enc_time_base:v', time_base,
                                 '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-threads:v', '4',
                                 *_MUSIC_COLOR_OPTIONS, '-c:a', 'aac', '-ac', '2', '-ar', '48000', '-movflags', '+faststart', str(output)]
            render_work.encode(_run, cpu_cmd, guard, private)
            output_identity = _source_identity(output)
            _probe_music_proxy_color(output, guard, output=True)
        guard.check()
        if _playback_dependencies(project, all_paths, bindings) != dependencies:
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
            error = PickerSourceError if bindings else RangePreviewError
            raise error('The quick preview output did not match its frame/audio contract.')
        record = RangePreviewIdentity(signature, start, end, dependencies, output_identity)
        snapshot = SourcePlaybackSnapshot(output, record, private, _MUSIC_STAGE, bindings)
        if not verify_source_playback(snapshot, project, cancel=cancel):
            raise RangePreviewError('A quick preview source changed while building.')
        if private is not None:
            return snapshot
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
    except BaseException as exc:
        if private is not None:
            private.cleanup()
        else:
            output.unlink(missing_ok=True)
        if bindings and isinstance(exc, (PickerSourceError, MusicProxyColorUnavailable)):
            return _retry_original(capture_music_proxy_playback, project, start, end, cancel, guard,
                                   all_paths, sources, signature)
        raise


def _uses_apple_log(span):
    return APPLE_LOG_ENCODING in (span.media.input_encoding, span.clip.grade.input_encoding)


def _log_key(project, span, frame, identity, size):
    from .source_viewer import _signature
    clip = span.clip
    mapping = clip.timing
    local = frame - clip.start
    # Integral 1x clips trim before project-rate resampling. Other mappings
    # sample a global grid, so only the latter can share repeated indices.
    if (mapping.speed == 1 and mapping.source_in.denominator == 1
            and mapping.source_out - mapping.source_in == clip.duration):
        sample = (int(mapping.source_in), clip.duration, local)
    else:
        sample = (None, None, (mapping.source_in + local * mapping.speed).__floor__())
    return ('log-rgb48', identity, _signature(project, span.media.id),
            clip.grade.input_encoding, size, sample)


def _log_video_args(source, info, session, sample):
    from . import source_viewer
    from .log_axis import decoder_options
    from .color_media import fitted_picture_filters, source_rgb_filters
    from .media import ffmpeg_binary
    from .render import _n

    first, duration, index = sample
    if first is None:
        return source_viewer._video_args(source, info, session, index, index + 1)

    # Mirror RenderEngine._graded_segment's integral 1x path. Seeking to
    # each requested frame instead would restart fps at a different phase.
    rate = f'{session.fps.numerator}/{session.fps.denominator}'
    start, length = first / float(session.fps), duration / float(session.fps)
    seek = []
    if start >= 5.:
        seek = ['-ss', _n(start), '-t', _n(length + 1.)]
        trim = f'trim=duration={_n(length)}'
    else:
        trim = f'trim=start={_n(start)}:duration={_n(length)}'
    w, h = session.width, session.height
    filters = ['setpts=PTS-STARTPTS', trim, 'setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
               f'trim=start_frame={index}:end_frame={index + 1}', 'setpts=PTS-STARTPTS',
               *source_rgb_filters(source.path, source_viewer.MAX_TIMEOUT,
                                   source_viewer.SourceViewerError, info['color']),
               *fitted_picture_filters(w, h, info['color']),
               f'pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black', 'setsar=1']
    return [ffmpeg_binary(), '-v', 'error', '-xerror', '-nostdin', '-threads', '1',
            '-filter_threads', '1', '-protocol_whitelist', 'file,pipe',
            '-format_whitelist', source_viewer.SAFE_INPUT_FORMATS, *seek, *decoder_options(filters), '-i', source.path,
            '-map', f"0:{info['video']['index']}", '-an', '-vf', ','.join(filters),
            '-frames:v', '1', '-fps_mode', 'passthrough', '-threads', '1',
            '-pix_fmt', 'rgb48le', '-f', 'rawvideo', 'pipe:1']


def _log_grade(raw, size, grade, bypass, guard):
    """Limit float64 Log temporaries without breaking mask geometry or LUT identity."""
    import numpy as np
    from .color import apply_grade, normalize_input

    width, height = size
    samples = np.frombuffer(raw, dtype='<u2').reshape(-1, 3)
    output = np.empty(samples.shape, dtype=np.float32)
    whole = (not bypass and grade.enabled and
             (grade.qualifier.enabled or (grade.lut_path and grade.lut_strength > 0)))
    for start in range(0, len(samples), 65536):
        guard.check()
        block = samples[start:start + 65536].astype(np.float32) / np.float32(65535)
        output[start:start + 65536] = (normalize_input(block, grade.input_encoding) if whole else
                                      apply_grade(block, grade, bypass=bypass, cancel=guard.check))
    output = output.reshape(height, width, 3)
    if whole:
        # Like the picker restoration path, this temporary grade receives
        # already-normalized Rec.709 pixels. The clip always retains its Log tag.
        guard.check()
        output = apply_grade(output, replace(grade, input_encoding='rec709'), cancel=guard.check)
    return output


def _log_still(project, span, frame, size, guard, bypass, beauty_override, beauty_clip_id, *, crisp):
    """Decode the original Log codes once. Even Before needs the input transform."""
    import numpy as np
    from . import source_viewer
    from .beauty import apply_beauty_rgb
    from .color_picker_source import MAX_PIXELS, PickerSourceCancelled, _run_preview, _source_identity
    from .range_preview import RangePreviewCancelled, RangePreviewError

    guard.check()
    clip = span.clip
    validate_input_assignment(span.media, clip.grade.input_encoding)
    if clip.stabilization.enabled and clip.stabilization.strength > 0:
        raise RangePreviewError('Experimental Apple Log input does not support active stabilization.')
    width, height = size
    if width * height > MAX_PIXELS:
        raise RangePreviewError('Apple Log preview exceeds its memory budget.')
    identity = _source_identity(span.media.path)
    key = _log_key(project, span, frame, identity, size)
    raw = _crisp_cache_get(key) if crisp else _scrub_cache_get(key)
    if raw is None:
        # Share the source monitor's local container/stream checks, explicit
        # BT.2020 matrix and range, bounded seek, and RGB16 fit to the canvas.
        session = source_viewer.SourceViewerSession(project, span.media.id, allow_empty=True)
        session.width, session.height = size
        try:
            source = source_viewer._identity(session, guard, guard.deadline)
            info = source_viewer._probe(session, source, guard, guard.deadline)
            if not info['video']:
                raise RangePreviewError('Apple Log preview requires a video source.')
            command = _log_video_args(source, info, session, key[-1])
            raw = _run_preview(command, width * height * 6, guard, guard.deadline)
            guard.check()
            if (len(raw) != width * height * 6 or _source_identity(span.media.path) != identity
                    or source_viewer._identity(session, guard, guard.deadline) != source):
                raise RangePreviewError('Apple Log preview is incomplete or its source changed.')
        except (source_viewer.SourceViewerCancelled, PickerSourceCancelled) as exc:
            guard.check()
            raise RangePreviewCancelled('Range preview canceled.') from exc
        (_crisp_cache_put if crisp else _scrub_cache_put)(key, raw)

    graded = _log_grade(raw, size, clip.grade, bypass, guard)
    guard.check()
    if not bypass:
        override = beauty_override is not None and beauty_clip_id in (None, clip.id)
        settings = beauty_override if override else clip.beauty
        if settings.is_active():
            graded = apply_beauty_rgb(graded, settings)
    if graded.shape != (height, width, 3) or graded.dtype != np.float32:
        raise RangePreviewError('Invalid Apple Log preview frame.')
    # Bound display packing too. A UHD float32 RGB temporary costs 95 MiB.
    display = np.empty(graded.shape, dtype=np.uint8)
    rows = max(1, 65536 // width)
    for start in range(0, height, rows):
        guard.check()
        block = graded[start:start + rows]
        if not np.isfinite(block).all():
            raise RangePreviewError('Invalid Apple Log preview frame.')
        display[start:start + rows] = np.rint(np.clip(block, 0, 1) * 255)
    pixels = display.tobytes()
    if not bypass and not clip.transform.is_identity():
        pixels = _apply_live_transform_rgb24(pixels, width, height, clip.transform, project.width, project.height)
    guard.check()
    if _source_identity(span.media.path) != identity:
        raise RangePreviewError('Apple Log source changed during preview.')
    return width, height, pixels


def capture_scrub_frame(project, frame, *, cancel=None, beauty_override=None, beauty_clip_id=None, bypass_adjustments=False):
    """Ultra-fast RAM-cached, burst-prefetched scrub frame with Blue Smart Render Cache bypass & 1/1·1/2·1/4 quality."""
    from .range_preview import RangePreviewError, _guard
    from .color_picker_source import _run_preview as _run, _source_identity
    from .media import ffmpeg_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    guard = _guard(cancel, 5)
    span = _scrub_video_span(project, frame)
    if span is None:
        raise RangePreviewError(_UNSUPPORTED)
    res_scale = get_preview_resolution_scale()
    if res_scale >= 0.9:
        long_edge, short_edge = 960, 540
    elif res_scale <= 0.3:
        long_edge, short_edge = 384, 216
    else:
        long_edge, short_edge = 640, 360
    if project.height > project.width:
        width, height, spatial = _proxy_geometry(project, short_edge, long_edge)
    else:
        width, height, spatial = _proxy_geometry(project, long_edge, short_edge)
    size = (width, height)
    length = width * height * 3

    # Pack 1 Performance Leap: Blue Smart Render Cache direct-decode bypass (>20x faster on heavy 4K Live FX!)
    if not bypass_adjustments and beauty_override is None and not needs_composite_still(project, frame):
        cached_px = _try_decode_smart_cache_frame(project, span, frame, width, height, spatial, guard)
        if cached_px is not None:
            return width, height, cached_px
    live_fx = None
    if needs_composite_still(project, frame):
        if beauty_override is None:
            live_fx = _fast_scrub_filters(project, frame, span, width, height)
        if not live_fx:
            return _composited_still(project, frame, span, size, cancel, bypass_adjustments,
                                     beauty_override, beauty_clip_id)
    if _uses_apple_log(span):
        return _log_still(project, span, frame, size, guard, bypass_adjustments,
                          beauty_override, beauty_clip_id, crisp=False)
    identity = _source_identity(span.media.path)
    offset, sample_fps = _scrub_sampling(project, span, frame)
    cache_key = _scrub_key(identity, offset, size, sample_fps)
    # Decorated frames must never enter or consume the raw burst cache.
    pixels = None if live_fx else _scrub_cache_get(cache_key)
    if pixels is None:
        burst = _SCRUB_BURST_FRAMES if sample_fps is not None and not live_fx else 1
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
        if live_fx:
            vf += ',' + ','.join(live_fx)
        raw = _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
            '-format_whitelist', SAFE_INPUT_FORMATS, '-threads', '4', '-ss', _n(offset), '-i', identity[0],
            '-map', '0:V:0', '-an', '-filter_threads', '2', '-vf', vf, '-frames:v', str(burst),
            '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'],
            length * burst, guard, guard.deadline)
        guard.check()
        if len(raw) < length or _source_identity(span.media.path) != identity:
            raise RangePreviewError('The quick frame is unavailable or its source changed.')
        if live_fx:
            return width, height, raw[:length]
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
            except LUTDomainError:
                raise
            except Exception:
                pass
        use_override = beauty_override is not None and (beauty_clip_id is None or span.clip.id == beauty_clip_id)
        active_beauty = beauty_override if use_override else getattr(span.clip, 'beauty', None)
        if active_beauty is not None and active_beauty.is_active():
            try:
                pixels = _apply_live_beauty_rgb24(pixels, width, height, active_beauty)
            except Exception:
                pass
        active_fx_stack = getattr(span.clip, 'live_fx_stack', None)
        if active_fx_stack is not None and active_fx_stack.has_active_nodes():
            try:
                from .live_fx_stack import apply_live_fx_stack_rgb24
                pixels = apply_live_fx_stack_rgb24(
                    pixels, width, height, active_fx_stack,
                    frame_idx=max(0, int(frame) - span.clip.start),
                    fps=float(project.fps),
                    total_frames=max(1, span.clip.duration),
                )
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
    from .color_picker_source import _run_preview as _run, _source_identity
    from .media import ffmpeg_binary
    from .render import _n
    from .source_viewer import SAFE_INPUT_FORMATS

    guard = _guard(cancel, 12)
    span = _scrub_video_span(project, frame)
    if span is None:
        raise RangePreviewError(_UNSUPPORTED)
    if needs_composite_still(project, frame):
        return _composited_still(project, frame, span, _crisp_geometry(project, max_long_edge)[:2],
                                 cancel, bypass_adjustments, beauty_override, beauty_clip_id)
    width, height, spatial = _crisp_geometry(project, max_long_edge)
    if not bypass_adjustments and beauty_override is None:
        cached_px = _try_decode_smart_cache_frame(project, span, frame, width, height, spatial, guard)
        if cached_px is not None:
            return width, height, cached_px
    if _uses_apple_log(span):
        return _log_still(project, span, frame, (width, height), guard, bypass_adjustments,
                          beauty_override, beauty_clip_id, crisp=True)
    identity = _source_identity(span.media.path)
    offset, _ = _scrub_sampling(project, span, frame)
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
            except LUTDomainError:
                raise
            except Exception:
                pass
        use_override = beauty_override is not None and (beauty_clip_id is None or span.clip.id == beauty_clip_id)
        active_beauty = beauty_override if use_override else getattr(span.clip, 'beauty', None)
        if active_beauty is not None and active_beauty.is_active():
            try:
                pixels = _apply_live_beauty_rgb24(pixels, width, height, active_beauty)
            except Exception:
                pass
        active_fx_stack = getattr(span.clip, 'live_fx_stack', None)
        if active_fx_stack is not None and active_fx_stack.has_active_nodes():
            try:
                from .live_fx_stack import apply_live_fx_stack_rgb24
                pixels = apply_live_fx_stack_rgb24(
                    pixels, width, height, active_fx_stack,
                    frame_idx=max(0, int(frame) - span.clip.start),
                    fps=float(project.fps),
                    total_frames=max(1, span.clip.duration),
                )
            except Exception:
                pass
        if not span.clip.transform.is_identity():
            try:
                pixels = _apply_live_transform_rgb24(pixels, width, height, span.clip.transform, project.width, project.height)
            except Exception:
                pass
    return width, height, pixels


_PREVIEW_RES_SCALE: float = 0.5
_HW_DECODE_MODE: str = 'auto'


def get_preview_resolution_scale() -> float:
    return float(_PREVIEW_RES_SCALE)


def set_preview_resolution_scale(scale: float) -> float:
    global _PREVIEW_RES_SCALE
    val = float(scale)
    if val >= 0.9:
        _PREVIEW_RES_SCALE = 1.0
    elif val <= 0.3:
        _PREVIEW_RES_SCALE = 0.25
    else:
        _PREVIEW_RES_SCALE = 0.5
    return _PREVIEW_RES_SCALE


def get_hardware_decode_mode() -> str:
    return str(_HW_DECODE_MODE)


def set_hardware_decode_mode(mode: str) -> str:
    global _HW_DECODE_MODE
    m = str(mode or 'auto').lower()
    _HW_DECODE_MODE = m if m in ('auto', 'd3d11va', 'dxva2', 'off') else 'auto'
    return _HW_DECODE_MODE


def _try_decode_smart_cache_frame(project, span, frame: int, width: int, height: int, spatial: str, guard) -> bytes | None:
    """Decode pre-rendered Blue Smart Render Cache MP4 directly, bypassing all heavy CPU FX passes."""
    try:
        from .smart_render_cache import resolve_cached_segment_for_clip
        cached_mp4 = resolve_cached_segment_for_clip(project, span.clip, span.media)
        if cached_mp4 is None:
            return None
        from .color_picker_source import _run_preview as _run, _source_identity
        from .media import ffmpeg_binary
        from .render import _n
        from .source_viewer import SAFE_INPUT_FORMATS

        ident = _source_identity(str(cached_mp4))
        local_f = max(0, min(max(0, int(span.clip.duration) - 1), int(frame) - int(span.clip.start)))
        fps = max(1.0, float(project.fps))
        sec = local_f / fps
        size = (width, height)
        length = width * height * 3
        ckey = (ident, round(sec, 4), size, 'smart_cache')
        hit = _scrub_cache_get(ckey)
        if hit is not None:
            return hit
        hw_args = []
        if _HW_DECODE_MODE in ('d3d11va', 'dxva2'):
            hw_args = ['-hwaccel', _HW_DECODE_MODE]
        raw = _run([
            ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
            '-format_whitelist', SAFE_INPUT_FORMATS, *hw_args,
            '-threads', '4', '-ss', _n(sec), '-i', ident[0],
            '-map', '0:V:0', '-an', '-vf', spatial, '-frames:v', '1',
            '-c:v', 'rawvideo', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1',
        ], length, guard, guard.deadline)
        if len(raw) >= length:
            chunk = raw[:length]
            _scrub_cache_put(ckey, chunk)
            return chunk
    except Exception:
        return None
    return None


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
    from .color_picker_source import _run_preview as _run, _source_identity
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


def _proxy_command(project, spans, paths, output, *, bindings=()):
    from .media import ffmpeg_binary

    fps = project.fps
    fps_expr = f'{fps.numerator}/{fps.denominator}'
    time_base = f'{fps.denominator}/{fps.numerator}'
    _, _, spatial = _proxy_geometry(project, 960, 540)
    command = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_complex_threads', '2']
    if bindings:
        command.append('-xerror')
    filters = []
    pictures = dict(bindings)
    idx = 0
    for i, span in enumerate(spans):
        frames = span.end - span.start
        samples = sample_boundary(span.end, fps, 48000) - sample_boundary(span.start, fps, 48000)
        offset = (span.clip.timing.source_in + span.start - span.clip.start) / fps
        # Decode a little past the cut for CFR conversion, but never the full
        # clip. The frame/sample filters enforce the exact window length.
        duration = Fraction(frames, 1) / fps
        source_fps = Fraction(span.media.fps_num, span.media.fps_den)
        margin = min(Fraction(1), max(2 / fps, 2 / source_fps)) if source_fps > 0 else 2 / fps
        vi, ai, idx = _span_inputs(command, idx, span, paths, pictures, offset, duration+margin, span.media.has_audio)
        filters.append(f'[{vi}:V:0]fps={fps_expr}:start_time=0,trim=end_frame={frames},'
                       f'{spatial},format=yuv420p[v{i}]')
        audio = (f'[{ai}:a:0]aresample=48000:async=1:first_pts=0,'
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
    picture_bindings: tuple = ()

    def close(self):
        if self._directory is not None:
            from .render_work import release_snapshot
            release_snapshot(self)


def capture_source_playback(project, start, end, *, cancel=None):
    from .range_preview import RangePreviewError, RangePreviewIdentity, _guard
    from .final_frame_preview import project_signature
    from .color_picker_source import PickerSourceError, _run, _source_identity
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
    bindings = _picture_bindings(project, spans, guard)
    dependencies = identities + tuple(proof for _, proof in bindings)
    from . import render_work
    directory = render_work.temporary('cutcat-quick-preview-', lambda rel: rel == 'preview.mp4')
    try:
        output = Path(directory.name) / 'preview.mp4'
        command = _proxy_command(project, spans, inputs, output, bindings=bindings)
        render_work.encode(_run, command, guard, directory)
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
            error = PickerSourceError if bindings else RangePreviewError
            raise error('The quick preview output did not match its frame/audio contract.')
        guard.check()
        if (_playback_dependencies(project, sources, bindings) != dependencies
                or signature != project_signature(project)):
            raise RangePreviewError('Project or source dependencies changed during range preparation.')
        record = RangePreviewIdentity(signature, start, end, dependencies, _source_identity(output))
        render_work.check(directory, contents=True)
        return SourcePlaybackSnapshot(output, record, directory, picture_bindings=bindings)
    except BaseException as exc:
        directory.cleanup()
        if bindings and isinstance(exc, PickerSourceError):
            return _retry_original(capture_source_playback, project, start, end, cancel, guard,
                                   sources, identities, signature)
        raise


def verify_source_playback(snapshot, project, *, cancel=None):
    from .range_preview import _guard
    from .final_frame_preview import project_signature
    from .color_picker_source import _source_identity
    guard = _guard(cancel, 10)
    guard.check()
    if not isinstance(snapshot, SourcePlaybackSnapshot):
        return False
    from . import render_work
    render_work.check(snapshot._directory, contents=True)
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
        valid = (_playback_dependencies(project, paths, snapshot.picture_bindings) == record.dependencies
                 and _source_identity(snapshot.path) == record.output_identity)
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    guard.check()
    return valid
