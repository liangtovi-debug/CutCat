"""Bind reliable canvas samples to existing project types without changing the input.

Caption and mask centres are normalized. Sticker positions are the upper-left
corner of the rendered asset in project pixels. Each target has a local clock.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import TYPE_CHECKING

import numpy as np

from .clip_mask import ClipMask, MaskCenterKey
from .model import OverlayKeyframe, validate_captions, validate_overlay
from .overlay_render import MAX_CANVAS_PIXELS
from .sticker_assets import verify_sticker

if TYPE_CHECKING:
    from .model import Caption, Clip, Overlay
    from .object_tracking import ObjectTrackResult


def _samples(clip, result, target):
    points = result.points
    if (result.clip_id != clip.id or type(result.start_frame) is not int
            or not points or len(points) > 18000
            or result.start_frame < clip.start or result.start_frame + len(points) > clip.end):
        raise ValueError('The tracking path does not match the clip.')
    if type(result.lost_frames) is not int or result.lost_frames != 0:
        raise ValueError('Tracking lost the target. Review the clip and track again.')
    for i, p in enumerate(points):
        if (type(p.frame) is not int or p.frame != result.start_frame - clip.start + i
                or any(type(v) not in (int, float) or not 0 < v <= 1
                       for v in (p.cx, p.cy, p.w, p.h))
                or p.w/2 > min(p.cx, 1-p.cx) + 1e-9 or p.h/2 > min(p.cy, 1-p.cy) + 1e-9):
            raise ValueError('The tracking path does not match the clip.')
        if (p.reliable is not True or type(p.confidence) not in (float, int)
                or not .45 <= p.confidence <= 1.):
            raise ValueError('Tracking lost the target. Review the clip and track again.')
    start = target.start - result.start_frame
    end = target.end - result.start_frame
    if start < 0 or end > len(points) or end <= start:
        raise ValueError('The tracking path must cover the entire target. Adjust its duration or track again.')
    return points[start:end]


def _indices(values, tolerance):
    """Retain endpoints and every nonlinear turn exceeding the error budget.

    Every returned segment has been checked against *all* intervening samples.
    Refuse complex paths instead of silently dropping the last keys at the cap.
    """
    values = np.asarray(values, dtype=np.float64)
    last = len(values)-1
    keep = {0, last}
    stack = [(0, last)]
    while stack:
        a, b = stack.pop()
        if b-a <= 1:
            continue
        t = (np.arange(1, b-a) / (b-a))[:, None]
        errors = np.abs(values[a+1:b] - (values[a] + (values[b]-values[a])*t))
        worst = errors.max(axis=1).argmax()
        if errors[worst].max() > tolerance:
            pivot = a+1+int(worst)
            keep.add(pivot)
            if len(keep) > 128:
                raise ValueError('Accurate tracking would exceed 128 keyframes. Try a shorter clip.')
            stack.extend(((a, pivot), (pivot, b)))
    return sorted(keep)


def _centres(points):
    # At most one quarter of a pixel on a 4096-wide canvas.
    return _indices([(p.cx, p.cy) for p in points], .25/4096)


def bind_track_to_mask(clip: Clip, result: ObjectTrackResult, *, shape='rectangle') -> ClipMask:
    """The mask model animates centre only. Use the largest tracked bounds."""
    if (not clip.transform.is_identity() or clip.motion_keyframes
            or clip.composite.split_side is not None):
        raise ValueError('Tracking masks require a clip without transforms, motion keys or split screen.')
    if not clip.mask.is_default():
        raise ValueError('This clip already has a mask. Existing settings will not be replaced.')
    if shape not in ('rectangle', 'ellipse'):
        raise ValueError('Choose a rectangle or ellipse for the tracking mask.')
    points = _samples(clip, result, clip)
    keys = [MaskCenterKey(i, points[i].cx, points[i].cy) for i in _centres(points)]
    return ClipMask(shape=shape, center_x=keys[0].x, center_y=keys[0].y,
                    width=max(.02, max(p.w for p in points)),
                    height=max(.02, max(p.h for p in points)),
                    feather=0., center_keys=keys)


def bind_track_to_caption(caption: Caption, clip: Clip, result: ObjectTrackResult) -> Caption:
    """Place the caption at each measured centre, preserving style and timing."""
    validate_captions([caption])
    if caption.tracking_keyframes:
        raise ValueError('This caption already has tracking keys. Choose a different caption.')
    points = _samples(clip, result, caption)
    keys = [dict(frame=i, x=points[i].cx, y=points[i].cy, interpolation='linear')
            for i in _centres(points)]
    updated = deepcopy(caption)
    updated.pos_x, updated.pos_y = keys[0]['x'], keys[0]['y']
    updated.tracking_keyframes = keys
    validate_captions([updated])
    return updated


def bind_track_to_overlay(overlay: Overlay, clip: Clip, result: ObjectTrackResult, *,
                          canvas_size: tuple[int, int] | None = None, cancel=None) -> Overlay:
    """Preserve opacity and initial scale. Follow relative linear size isotropically."""
    validate_overlay(overlay)
    base = overlay.keyframes[0]
    if len(overlay.keyframes) != 1 or base.frame != 0:
        raise ValueError('This sticker already has motion keys. Choose a static sticker.')
    if not overlay.enabled or base.opacity == 0:
        raise ValueError('Choose a visible sticker for tracking.')
    points = _samples(clip, result, overlay)
    if (not isinstance(canvas_size, tuple) or len(canvas_size) != 2
            or any(type(v) is not int or not 1 <= v <= 16384 for v in canvas_size)
            or math.prod(canvas_size) > MAX_CANVAS_PIXELS):
        raise ValueError('Sticker tracking requires a supported project canvas size.')
    width, height = canvas_size
    asset = verify_sticker(overlay.asset_path, overlay.asset_sha256, cancel)
    first = points[0]
    keys, samples = [], []
    for i, p in enumerate(points):
        # Uniform scale in the model. The geometric mean absorbs rounding of
        # the two measured box dimensions without stretching the artwork.
        scale = base.scale * math.sqrt((p.w / first.w) * (p.h / first.h))
        cx, cy = p.cx*width, p.cy*height
        x, y = cx - asset.width*scale/2, cy - asset.height*scale/2
        if not (.01 <= scale <= 16 and -16384 <= x <= 16384 and -16384 <= y <= 16384):
            raise ValueError('The tracked sticker exceeds position or scale limits. Resize it and retry.')
        keys.append(OverlayKeyframe(i, x, y, scale, base.opacity))
        samples.append((cx, cy, scale*max(asset.width, asset.height)))
    updated = deepcopy(overlay)
    updated.keyframes = [keys[i] for i in _indices(samples, .25)]
    validate_overlay(updated)
    return updated
