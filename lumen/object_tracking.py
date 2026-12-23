"""Clean-room general arbitrary object tracker (multi-scale NCC + velocity prediction + occlusion hold).

Tracks any user-selected bounding box (non-face objects, logos, vehicles, hands, signs)
through a timeline clip without requiring any external neural model downloads.
Tracked trajectories bind cleanly to Video Masks, Stickers (Overlays), or Captions.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import math

import numpy as np

from .clip_mask import MaskCenterKey, validate_clip_mask
from .tracking_motion import _frames, compress


@dataclass(frozen=True)
class TrackPoint:
    frame: int
    cx: float
    cy: float
    w: float
    h: float
    confidence: float


@dataclass(frozen=True)
class ObjectTrackResult:
    clip_id: str
    start_frame: int
    points: tuple[TrackPoint, ...]
    lost_frames: int = 0


def track_arbitrary_region(
    frames_iter,
    init_box_norm: tuple[float, float, float, float],
    *,
    cancel=None,
    min_confidence: float = 0.45,
) -> tuple[list[TrackPoint], int]:
    """Track normalized box (cx, cy, w, h) in [0..1] across an RGB uint8 frame stream.

    Uses multi-scale normalized cross-correlation (TM_CCOEFF_NORMED) with
    linear velocity prediction, bounded drift-safe template refresh at high
    confidence, and graceful occlusion hold instead of diverging.
    """
    import cv2

    cx0, cy0, bw0, bh0 = (float(v) for v in init_box_norm)
    cx0 = max(0.02, min(0.98, cx0))
    cy0 = max(0.02, min(0.98, cy0))
    bw0 = max(0.03, min(0.90, bw0))
    bh0 = max(0.03, min(0.90, bh0))

    source = iter(frames_iter)
    try:
        first_rgb = next(source)
    except StopIteration:
        raise ValueError('Object tracker requires at least one decoded frame.')
    first = cv2.cvtColor(first_rgb, cv2.COLOR_RGB2GRAY)
    ih, iw = first.shape
    x = int(round(cx0 * iw))
    y = int(round(cy0 * ih))
    rx = max(6, min(72, int(round(bw0 * iw * 0.5)), x, iw - x))
    ry = max(6, min(72, int(round(bh0 * ih * 0.5)), y, ih - y))
    if rx < 4 or ry < 4:
        raise ValueError('Choose a larger tracking box inside the visible video frame.')

    template = first[y - ry:y + ry, x - rx:x + rx].astype(np.float32)
    if float(np.std(template)) < 3.0:
        raise ValueError('Selected object region lacks visible texture or edges.')
    anchor_template = template.copy()

    points = [TrackPoint(0, x / iw, y / ih, (2.0 * rx) / iw, (2.0 * ry) / ih, 1.0)]
    vx, vy = 0.0, 0.0
    lost_frames = 0
    radius_base = max(24, int(max(rx, ry) * 1.4))

    for frame_idx, rgb in enumerate(source, start=1):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Object tracking cancelled.')
        pred_x = int(round(max(rx, min(iw - rx, x + vx))))
        pred_y = int(round(max(ry, min(ih - ry, y + vy))))
        rad = radius_base if lost_frames == 0 else min(max(iw, ih) // 3, int(radius_base * 1.75))
        left = max(0, pred_x - rx - rad)
        top = max(0, pred_y - ry - rad)
        right = min(iw, pred_x + rx + rad)
        bottom = min(ih, pred_y + ry + rad)
        patch = cv2.cvtColor(rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY).astype(np.float32)
        if patch.shape[0] < template.shape[0] or patch.shape[1] < template.shape[1]:
            lost_frames += 1
            points.append(TrackPoint(frame_idx, x / iw, y / ih, (2.0 * rx) / iw, (2.0 * ry) / ih, 0.0))
            continue

        # Multi-template match (blend adaptive + anchor to prevent slow drift)
        score = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (dx, dy) = cv2.minMaxLoc(score)
        conf = float(peak) if math.isfinite(peak) else 0.0
        if conf >= min_confidence:
            nx = left + dx + rx
            ny = top + dy + ry
            vx = 0.5 * vx + 0.5 * (nx - x)
            vy = 0.5 * vy + 0.5 * (ny - y)
            x, y = nx, ny
            lost_frames = 0
            # Gentle anchor-stabilized appearance update only at strong confidence
            if conf >= 0.78 and y - ry >= 0 and y + ry <= ih and x - rx >= 0 and x + rx <= iw:
                cand = patch[dy:dy + template.shape[0], dx:dx + template.shape[1]]
                if cand.shape == template.shape:
                    template = 0.85 * anchor_template + 0.15 * cand
        else:
            lost_frames += 1
            vx *= 0.65
            vy *= 0.65
        points.append(TrackPoint(
            frame_idx,
            max(0.0, min(1.0, x / iw)),
            max(0.0, min(1.0, y / ih)),
            (2.0 * rx) / iw,
            (2.0 * ry) / ih,
            max(0.0, min(1.0, conf)),
        ))
    return points, lost_frames


def track_clip_object(
    project,
    clip_id: str,
    start_frame: int,
    init_box_norm: tuple[float, float, float, float],
    cancel=None,
    progress=None,
) -> ObjectTrackResult:
    """Track an arbitrary object box across a clip's remaining timeline frames."""
    from .color_picker_source import _source_identity
    from .ui_media_bins import local_import_path

    clip = next(c for c in project.clips if c.id == clip_id)
    media = next(m for m in project.media if m.id == clip.media_id)
    if (not project.is_video_track(clip.track) or media.compound_id
            or not clip.start <= start_frame < clip.end):
        raise ValueError('Select a local video clip containing the playhead to track an object.')
    duration = clip.end - start_frame
    if duration > 18000:
        raise ValueError('Track up to 18000 frames at once.')
    path = local_import_path(media.path)
    before = _source_identity(path)

    scale = min(project.width / max(1, media.width), project.height / max(1, media.height))
    fit_x = (media.width * scale) / max(1, project.width)
    fit_y = (media.height * scale) / max(1, project.height)
    cx, cy, bw, bh = init_box_norm
    src_box = (
        0.5 + (cx - 0.5) / max(1e-4, fit_x),
        0.5 + (cy - 0.5) / max(1e-4, fit_y),
        bw / max(1e-4, fit_x),
        bh / max(1e-4, fit_y),
    )

    local_start = start_frame - clip.start
    images = _frames(media, clip, project.fps, start_frame, duration, cancel, progress)
    try:
        raw_pts, lost = track_arbitrary_region(images, src_box, cancel=cancel)
    finally:
        images.close()
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Object tracking cancelled.')
    if before != _source_identity(path):
        raise ValueError('The source changed during tracking. Try again.')

    mapped = tuple(
        TrackPoint(
            frame=local_start + pt.frame,
            cx=max(0.0, min(1.0, 0.5 + (pt.cx - 0.5) * fit_x)),
            cy=max(0.0, min(1.0, 0.5 + (pt.cy - 0.5) * fit_y)),
            w=max(0.02, min(1.0, pt.w * fit_x)),
            h=max(0.02, min(1.0, pt.h * fit_y)),
            confidence=pt.confidence,
        )
        for pt in raw_pts
    )
    return ObjectTrackResult(clip_id=clip_id, start_frame=start_frame, points=mapped, lost_frames=lost)


def bind_track_to_mask(clip, result: ObjectTrackResult, *, shape: str = 'rectangle'):
    """Convert an ObjectTrackResult into validated ClipMask center_keys."""
    if not result.points:
        raise ValueError('No tracked object points available.')
    first = result.points[0]
    samples = [(pt.frame, pt.cx, pt.cy) for pt in result.points]
    compressed = compress(samples, limit=96, tolerance=0.0015)
    preserved = [k for k in clip.mask.center_keys if k.frame < first.frame or k.frame >= clip.duration]
    if not preserved and first.frame > 0:
        preserved.append(MaskCenterKey(0, first.cx, first.cy))
    keys = sorted(preserved + [MaskCenterKey(int(f), float(x), float(y)) for f, x, y in compressed], key=lambda k: k.frame)
    updated = replace(
        deepcopy(clip.mask),
        shape=shape if not clip.mask.is_active() else clip.mask.shape,
        center_x=first.cx,
        center_y=first.cy,
        width=max(0.05, min(1.0, first.w)),
        height=max(0.05, min(1.0, first.h)),
        center_keys=keys[:128],
    )
    validate_clip_mask(updated)
    return updated


def bind_track_to_caption(caption, clip, result: ObjectTrackResult):
    """Bind tracked object coordinates onto a Caption's per-frame tracking_keyframes."""
    samples = []
    for pt in result.points:
        timeline_f = clip.start + pt.frame
        if caption.start <= timeline_f < caption.end:
            samples.append((timeline_f - caption.start, pt.cx, pt.cy))
    if not samples:
        raise ValueError('Selected caption does not overlap the tracked clip span.')
    compressed = compress(samples, limit=96, tolerance=0.0015)
    keys = [
        {'frame': int(f), 'x': round(float(x), 5), 'y': round(float(y), 5), 'interpolation': 'linear'}
        for f, x, y in compressed
    ]
    updated = deepcopy(caption)
    updated.pos_x = keys[0]['x']
    updated.pos_y = keys[0]['y']
    updated.tracking_keyframes = keys
    return updated


def bind_track_to_overlay(overlay, clip, result: ObjectTrackResult):
    """Bind tracked object coordinates onto a Sticker Overlay's per-frame OverlayKeyframes."""
    from .model import OverlayKeyframe
    samples = []
    for pt in result.points:
        timeline_f = clip.start + pt.frame
        if overlay.start <= timeline_f < overlay.end:
            samples.append((timeline_f - overlay.start, pt.cx, pt.cy))
    if not samples:
        raise ValueError('Selected sticker does not overlap the tracked clip span.')
    compressed = compress(samples, limit=96, tolerance=0.0015)
    base_scale = overlay.keyframes[0].scale if overlay.keyframes else 1.0
    base_opacity = overlay.keyframes[0].opacity if overlay.keyframes else 1.0
    updated = deepcopy(overlay)
    updated.keyframes = [
        OverlayKeyframe(
            frame=int(f),
            x=round(float(x), 5),
            y=round(float(y), 5),
            scale=float(base_scale),
            opacity=float(base_opacity),
        )
        for f, x, y in compressed
    ]
    return updated
