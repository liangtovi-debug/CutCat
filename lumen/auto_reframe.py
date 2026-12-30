"""Local subject tracking and pixel-centred Auto-Reframe geometry."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import time
from typing import Callable

import numpy as np

from .clip_motion import ClipMotionKeyframe, MAX_MOTION_KEYFRAMES, MOTION_FIELD_BOUNDS
from .clip_transform import ClipTransform, validate_transform
from .timing import parse_speed, validate_source_position
from .tracking_motion import compress


AUTO_REFRAME_TARGETS: tuple[tuple[str, str, int, int], ...] = (
    ('9:16', '9:16 Vertical (1080 × 1920)', 1080, 1920),
    ('1:1', '1:1 Square (1080 × 1080)', 1080, 1080),
    ('4:5', '4:5 Portrait Feed (1080 × 1350)', 1080, 1350),
    ('4:3', '4:3 Classic (1440 × 1080)', 1440, 1080),
    ('16:9', '16:9 Widescreen (1920 × 1080)', 1920, 1080),
    ('2.39:1', '2.39:1 Cinema (1912 × 800)', 1912, 800),
)

_LIMIT = 'Filling this canvas requires more than 4× zoom. Choose a different aspect ratio or rotation.'
_DECODE = 'Auto-Reframe could not decode the requested frames. Check the source or shorten the clip.'
_STALE = 'Source changed during Auto-Reframe. Analyze the clip again.'
_GEOMETRY = 'Auto-reframe requires positive source and target dimensions.'


def _fit(sw, sh, width, height):
    """Square-pixel estimate for callers without media. Analysis measures FFmpeg's fit."""
    if any(type(v) is not int or v <= 0 for v in (sw, sh, width, height)):
        raise ValueError(_GEOMETRY)
    return min(width, math.floor(height * sw / sh + .5)), min(height, math.floor(width * sh / sw + .5))


def _geometry(width, height, active, transform):
    """Inverse-project the four output pixel centres into the unrotated picture."""
    aw, ah = active
    if not (1 < aw <= width and 1 < ah <= height):
        raise ValueError(_GEOMETRY)
    validate_transform(transform)
    angle = math.radians(transform.rotation)
    co, si = math.cos(angle), math.sin(angle)
    co = 0. if abs(co) < 1e-12 else co
    si = 0. if abs(si) < 1e-12 else si
    span_x = abs(co) * (width-1) + abs(si) * (height-1)
    span_y = abs(si) * (width-1) + abs(co) * (height-1)
    scale = max(1., span_x / (aw-1), span_y / (ah-1))
    if scale > MOTION_FIELD_BOUNDS['scale'][1]:
        raise ValueError(_LIMIT)
    # Avoid a round-off excursion into the padded row at the bilinear boundary.
    if scale > 1:
        scale = min(MOTION_FIELD_BOUNDS['scale'][1], scale + 1e-7)
    margin_x = max(0., (scale * (aw-1) - span_x) / 2 - 1e-6)
    margin_y = max(0., (scale * (ah-1) - span_y) / 2 - 1e-6)
    return scale, margin_x, margin_y, co, si


def compute_fill_scale(src_w: int, src_h: int, target_w: int, target_h: int) -> tuple[float, float, float]:
    """Minimum zoom and pan radii about the fitted picture centre."""
    active = _fit(src_w, src_h, target_w, target_h)
    return _geometry(target_w, target_h, active, ClipTransform())[:3]


def _face_center(face, width, height, *, safe_headroom: bool = False):
    cx = max(0.0, min(1.0, face.cx / max(1.0, float(width))))
    if safe_headroom:
        # Preserve head/eye safe zone: bias slightly above geometric nose center so top of head never crops
        eye_y = 0.5 * (face.left_eye[1] + face.right_eye[1]) if hasattr(face, 'left_eye') else (face.y + face.h * 0.36)
        head_top = max(0.0, face.y - face.h * 0.28)
        cy = (0.62 * eye_y + 0.38 * (head_top + face.h * 0.62)) / max(1.0, float(height))
    else:
        cy = (face.y + face.h * .45) / max(1.0, float(height))
    return cx, max(0.0, min(1.0, cy))


def detect_scene_cut_indices(images: np.ndarray, *, threshold: float = 0.34) -> set[int]:
    """Detect hard editorial cuts between sampled RGB frames so reframe smoothing never bleeds across cuts."""
    cuts: set[int] = set()
    if len(images) < 2:
        return cuts
    prev_hist = None
    for idx in range(len(images)):
        f = images[idx]
        # Compact 16-bin per-channel normalized histogram (fast, illumination-aware)
        hist = np.concatenate([
            np.histogram(f[..., ch], bins=16, range=(0, 256))[0].astype(np.float32)
            for ch in range(3)
        ])
        s = float(hist.sum())
        if s > 0:
            hist /= s
        if prev_hist is not None:
            l1 = 0.5 * float(np.abs(hist - prev_hist).sum())
            if l1 >= threshold:
                cuts.add(idx)
        prev_hist = hist
    return cuts


def select_hero_track(
    tracks,
    width: int,
    height: int,
    *,
    hero_index: int = 0,
    hero_anchor: tuple[float, float] | None = None,
):
    """Select the primary hero track from multi-person detections without jumping to bystanders.

    - When ``hero_anchor`` (normalized x, y) is provided (from user crop box drag or cross-clip continuity),
      picks the persistent track closest to that anchor weighted by track length & face size.
    - Otherwise sorts persistent tracks by (persistence, weighted area) and selects ``hero_index``.
    """
    if not tracks:
        return None
    if hero_anchor is not None:
        ax, ay = float(hero_anchor[0]), float(hero_anchor[1])
        def _anchor_score(t):
            xs = [_face_center(p.face, width, height)[0] for p in t.points]
            ys = [_face_center(p.face, width, height)[1] for p in t.points]
            dist = math.hypot(float(np.mean(xs)) - ax, float(np.mean(ys)) - ay)
            area = sum(p.face.w * p.face.h * p.confidence for p in t.points) / max(1, len(t.points))
            # Strong proximity preference + persistence guard so a brief bystander near anchor doesn't steal hero
            return (1.0 / (0.12 + dist)) * (0.45 + 0.55 * min(1.0, len(t.points) / 4.0)) * (0.6 + 0.4 * math.sqrt(max(1.0, area)) / max(1.0, width))
        return max(tracks, key=_anchor_score)

    ranked = sorted(
        tracks,
        key=lambda t: (len(t.points), sum(p.face.w * p.face.h * p.confidence for p in t.points)),
        reverse=True,
    )
    idx = max(0, min(len(ranked) - 1, int(hero_index)))
    return ranked[idx]


def nudge_reframe_keyframes(
    keyframes: list[ClipMotionKeyframe],
    *,
    dx_px: float = 0.0,
    dy_px: float = 0.0,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    transform: ClipTransform | None = None,
) -> list[ClipMotionKeyframe]:
    """Manually nudge tracked Auto-Reframe keyframes while keeping every keyframe inside the canvas safe bounds."""
    transform = transform or ClipTransform()
    active = _fit(src_w, src_h, target_w, target_h)
    _scale, mx, my, _co, _si = _geometry(target_w, target_h, active, transform)
    out: list[ClipMotionKeyframe] = []
    for kf in keyframes:
        nx = max(-mx, min(mx, float(kf.x) + float(dx_px)))
        ny = max(-my, min(my, float(kf.y) + float(dy_px)))
        out.append(ClipMotionKeyframe(kf.frame, nx, ny, kf.scale, kf.opacity, kf.interpolation))
    return out


def estimate_subject_center_norm(rgb: np.ndarray, prev_gray: np.ndarray | None = None, *, faces=None):
    """Return a face or salient-edge centre. A flat sample carries no location."""
    import cv2
    from .face_detect import detect_faces_rgb_u8
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if faces is None:
        faces = detect_faces_rgb_u8(rgb)
    if faces:
        best = max(faces, key=lambda f: f.w * f.h * (.5 + f.score))
        return *_face_center(best, w, h), gray

    # Only boost motion at current edges. Disappearing objects must not leave
    # a second target at their previous position or drag a blank frame home.
    factor = min(1., 192 / max(h, w))
    size = max(1, round(w * factor)), max(1, round(h * factor))

    def small(image):
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    g = small(gray)
    energy = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    weights = np.maximum(energy - max(10., .08 * float(energy.max())), 0.)
    if prev_gray is not None and prev_gray.shape == gray.shape:
        weights *= 1. + np.minimum(1., np.abs(g - small(prev_gray)) / 64.)
    total = float(weights.sum())
    if total < 1e-6:
        return None, None, gray
    cx = (weights.sum(axis=0) @ (np.arange(size[0]) + .5)) / (size[0] * total)
    cy = (weights.sum(axis=1) @ (np.arange(size[1]) + .5)) / (size[1] * total)
    return float(cx), float(cy), gray


def smooth_trajectory(samples, *, smoothing=.35, max_step_per_sample=.18, cut_indices: set[int] | None = None):
    """Smooth symmetrically within each shot segment so pans stay silky yet reset cleanly at scene cuts."""
    if len(samples) <= 1:
        return list(samples)
    cuts = sorted(i for i in (cut_indices or ()) if 0 < i < len(samples))
    bounds = [0, *cuts, len(samples)]
    alpha = float(np.clip(1. - smoothing, .08, .92))

    def follow(path):
        result = path.copy()
        for i in range(1, len(result)):
            delta = alpha * (path[i] - result[i-1])
            result[i] = result[i-1] + np.clip(delta, -max_step_per_sample, max_step_per_sample)
        return result

    out = []
    for lo, hi in zip(bounds, bounds[1:]):
        seg = samples[lo:hi]
        if len(seg) <= 1:
            out.extend(seg)
            continue
        points = np.asarray([s[1:] for s in seg], dtype=float)
        smoothed = (follow(points) + follow(points[::-1])[::-1]) / 2
        out.extend((f, float(x), float(y)) for (f, _, _), (x, y) in zip(seg, smoothed))
    return out


def build_reframe_keyframes(samples, src_w, src_h, target_w, target_h, *,
                            smoothing=.35, transform=None, opacity=1., active_size=None,
                            cut_indices: set[int] | None = None):
    """Project normalized tracking points to the same affine map as clip_composite."""
    transform = transform or ClipTransform()
    aw, ah = active_size or _fit(src_w, src_h, target_w, target_h)
    scale, mx, my, co, si = _geometry(target_w, target_h, (aw, ah), transform)
    # Integer centre padding puts an odd spare pixel on the right/bottom.
    dx = -((target_w - aw) % 2) * .5
    dy = -((target_h - ah) % 2) * .5
    points = smooth_trajectory(samples, smoothing=smoothing, cut_indices=cut_indices)
    if not points:
        raise ValueError(_DECODE)
    keys = []
    for frame, cx, cy in compress(points, limit=min(48, MAX_MOTION_KEYFRAMES)):
        x = dx * scale + min(mx, max(-mx, (cx-.5) * aw * scale))
        y = dy * scale + min(my, max(-my, (cy-.5) * ah * scale))
        if transform.mirror_x:
            x = -x
        if transform.mirror_y:
            y = -y
        # Translation follows mirror and rotation. Interpolating between any
        # two such translations remains inside the same convex safe region.
        keys.append(ClipMotionKeyframe(frame, -co*x + si*y, -si*x - co*y,
                                       scale, opacity, 'linear'))
    return keys


def _sample_plan(origin, speed, frames, duration, fps, source_out):
    """Use render's project frame clock, including the phase of a retimed trim."""
    rate = f'fps=fps={fps.numerator}/{fps.denominator}:start_time=0'
    temporal = ['setpts=PTS-STARTPTS']
    seek = []
    if speed == 1 and origin.denominator == 1 and source_out - origin == duration:
        start = float(origin / fps)
        if start >= 5:
            seek = ['-ss', f'{start:.12g}']
            start = 0
        temporal += [f'trim=start={start:.12g}:duration={float(duration/fps):.12g}',
                     'setpts=PTS-STARTPTS', rate]
        indices = frames
    else:
        indices = [math.floor(origin + frame * speed) for frame in frames]
        temporal.append(rate)
    unique = sorted(set(indices))
    # A sum of hundreds of equality tests exceeds FFmpeg's expression depth.
    # Binary search bounds the parser and each lookup to logarithmic depth.
    def select(lo, hi):
        if lo == hi:
            return f'eq(n,{unique[lo] - unique[0]})'
        mid = (lo + hi + 1) // 2
        return f'if(lt(n,{unique[mid] - unique[0]}),{select(lo, mid-1)},{select(mid, hi)})'

    temporal += [f'trim=start_frame={unique[0]}:end_frame={unique[-1]+1}',
                 "select='" + select(0, len(unique)-1) + "'"]
    positions = {n: i for i, n in enumerate(unique)}
    return seek, temporal, [positions[n] for n in indices]


def analyze_clip_reframe(
    media_path: str | Path, *, src_w: int, src_h: int, target_w: int, target_h: int,
    source_in_frame: int | Fraction | float, duration_frames: int, project_fps: Fraction,
    speed: Fraction | float = 1., source_out_frame: Fraction | None = None,
    sample_step: int = 8, smoothing: float = .35, transform: ClipTransform | None = None,
    opacity: float = 1., expected_identity=None, cancel=None,
    progress: Callable[[float], None] | None = None,
    hero_index: int = 0,
    hero_anchor: tuple[float, float] | None = None,
    safe_headroom: bool = True,
) -> list[ClipMotionKeyframe]:
    """Bound local decoding to 384 samples, 320px long edge and one deadline."""
    from .color_media import active_picture_size, fitted_picture_filters
    from .color_picker_source import _run, _source_identity, PickerSourceError
    from .media import ffmpeg_binary
    from .source_viewer import MAX_SOURCE_PIXELS, SAFE_INPUT_FORMATS
    from .ui_media_bins import local_import_path

    deadline = time.monotonic() + 120

    def check():
        if cancel is not None and cancel.is_set():
            raise RuntimeError('Tracking cancelled.')
        if time.monotonic() >= deadline:
            raise ValueError(_DECODE)

    check()
    if type(duration_frames) is not int or not 1 <= duration_frames <= 18000:
        raise ValueError('Track up to 18000 frames at once.')
    if (any(type(n) is not int or not 2 <= n <= 7680 or n % 2 for n in (target_w, target_h))
            or any(type(n) is not int or not 1 <= n <= 16384 for n in (src_w, src_h))
            or src_w * src_h > MAX_SOURCE_PIXELS or project_fps <= 0):
        raise ValueError(_GEOMETRY)
    speed = parse_speed(Fraction(str(speed)))
    origin = validate_source_position(Fraction(str(source_in_frame)))
    end = origin + duration_frames * speed if source_out_frame is None else source_out_frame
    fps = Fraction(project_fps)
    path = local_import_path(media_path)
    before = _source_identity(path)
    if expected_identity is not None and before != expected_identity:
        raise ValueError(_STALE)
    source = before[0]
    try:
        active = active_picture_size(
            source, ['format=rgb48le', *fitted_picture_filters(target_w, target_h)],
            target_w, target_h, 15, cancel, ValueError, InterruptedError,
            bounded_input=True)
    except (OSError, ValueError) as exc:
        check()
        raise ValueError(_DECODE) from exc
    _geometry(target_w, target_h, active, transform or ClipTransform())
    step = max(1, int(sample_step), math.ceil((duration_frames-1) / 383))
    frames = list(range(0, duration_frames, step))
    if frames[-1] != duration_frames - 1:
        frames.append(duration_frames - 1)
    seek, filters, indices = _sample_plan(origin, speed, frames, duration_frames, fps, end)
    w, h = (max(1, round(320 * v / max(active))) for v in active)
    filters += [f'scale={w}:{h}:flags=area', 'setsar=1']
    count = indices[-1] + 1
    command = [ffmpeg_binary(), '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
               '-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS,
               '-max_pixels', str(MAX_SOURCE_PIXELS), '-filter_threads', '1',
               *seek, '-i', source, '-map', '0:V:0', '-an', '-sn', '-dn',
               '-vf', ','.join(filters), '-fps_mode', 'passthrough', '-frames:v', str(count),
               '-threads:v', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    budget = count * w * h * 3
    try:
        raw = _run(command, budget, cancel, deadline, require_clean=True)
    except (OSError, PickerSourceError) as exc:
        check()
        raise ValueError(_DECODE) from exc
    if len(raw) != budget:
        raise ValueError(_DECODE)
    images = np.frombuffer(raw, np.uint8).reshape(count, h, w, 3)
    from .face_detect import detect_faces_rgb_u8
    from .face_tracking import track_faces

    def scanned():
        for i, index in enumerate(indices):
            check()
            yield images[index]
            if progress:
                progress(.9 * (i + 1) / len(frames))

    sampled_imgs = images[indices]
    cut_indices = detect_scene_cut_indices(sampled_imgs)
    tracks = track_faces(scanned(), detector=detect_faces_rgb_u8, max_gap=2, cancel=cancel)
    # A single unconfirmed detection must not anchor a long clip.
    stable = [t for t in tracks if len(t.points) >= min(2, len(frames))]
    detected = []
    if stable:
        # Lock onto the requested hero subject (or anchor point) so bystanders/turnarounds never steal focus.
        primary = select_hero_track(stable, w, h, hero_index=hero_index, hero_anchor=hero_anchor)
        if primary is not None:
            for point in primary.points:
                detected.append((frames[point.frame], *_face_center(point.face, w, h, safe_headroom=safe_headroom)))
    else:
        previous = None
        for frame, index in zip(frames, indices):
            check()
            x, y, previous = estimate_subject_center_norm(images[index], previous, faces=())
            if x is not None:
                detected.append((frame, x, y))
    if progress:
        progress(1.)
    check()
    if _source_identity(path) != before:
        raise ValueError(_STALE)
    # Bridge brief featureless gaps between detections. Hold at the ends.
    # No detections anywhere means an explicit hero anchor or centre crop.
    if detected:
        times, xs, ys = zip(*detected)
        samples = list(zip(frames, np.interp(frames, times, xs), np.interp(frames, times, ys)))
    elif hero_anchor is not None:
        samples = [(f, float(hero_anchor[0]), float(hero_anchor[1])) for f in frames]
    else:
        samples = [(f, .5, .5) for f in frames]
    keys = build_reframe_keyframes(samples, src_w, src_h, target_w, target_h, smoothing=smoothing,
                                   transform=transform, opacity=opacity, active_size=active,
                                   cut_indices=cut_indices)
    check()
    return keys
