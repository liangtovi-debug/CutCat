"""Translation tracking from a manually positioned video mask. No model downloads."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from .clip_mask import ClipMask, MaskCenterKey, validate_clip_mask


def set_center(mask, frame, x, y):
    """Insert or replace one position, preserving keys outside the trimmed view."""
    lookup = {k.frame: k for k in mask.center_keys}
    lookup[frame] = MaskCenterKey(frame, x, y)
    return replace(mask, center_keys=[lookup[f] for f in sorted(lookup)])


def _follow(images, center, size, cancel):
    """Translation-only callers use the same ambiguity and texture checks."""
    from .object_match import track_arbitrary_region
    try:
        points, lost = track_arbitrary_region(images, (*center, *size), cancel=cancel, min_confidence=.6)
    except ValueError as exc:
        if 'lacks visible texture' in str(exc):
            raise ValueError('Choose a textured target with a distinct edge.') from exc
        raise
    if lost:
        raise ValueError('Target lost or ambiguous. Shorten the clip or select a more distinctive area.')
    for point in points:
        yield point.cx, point.cy


def track_mask(project, clip_id, start, cancel, progress):
    """Add position keys to a manually placed static mask, preserving its geometry."""
    from .object_binding import _centres
    from .object_tracking import track_clip_object

    view = deepcopy(project)
    clip = next((c for c in view.clips if c.id == clip_id), None)
    if (not clip or not view.is_video_track(clip.track) or not clip.mask.is_active()
            or clip.stabilization.enabled or not clip.start <= start < clip.end-1):
        raise ValueError('Select an active mask on a local unstabilized clip with at least two frames remaining.')
    mask = clip.mask
    if mask.center_keys:
        raise ValueError('This mask has position keys. Clear the path explicitly before tracking.')
    if mask.shape not in ('rectangle', 'ellipse'):
        raise ValueError('Choose a rectangle or ellipse for the tracking mask.')
    if mask.rotation or not clip.transform.is_identity() or clip.motion_keyframes or clip.composite.split_side:
        raise ValueError('Track an unrotated mask on a clip without transforms, motion keys or split screen.')
    # Analyze the fitted picture before applying the existing alpha mask.
    # Its feather, inversion, shape and size remain a deliberate user choice.
    clip.mask = ClipMask()
    box = (mask.center_x, mask.center_y, mask.width, mask.height)
    result = track_clip_object(view, clip_id, start, box, cancel=cancel, progress=progress)
    if result.lost_frames or any(p.confidence < .60 for p in result.points):
        raise ValueError('Target lost or ambiguous. Shorten the clip or select a more distinctive area.')
    selected = (result.points[i] for i in _centres(result.points))
    keys = [MaskCenterKey(p.frame, p.cx, p.cy) for p in selected]
    if start > clip.start:
        # Do not animate the mask before the requested start, even when the
        # analysis raster rounded the user's normalized rectangle by a pixel.
        keys.insert(0, MaskCenterKey(start - clip.start - 1, mask.center_x, mask.center_y))
    if len(keys) > 128:
        raise ValueError('Accurate tracking would exceed 128 keyframes. Try a shorter clip.')
    updated = replace(mask, center_keys=keys)
    validate_clip_mask(updated)
    return updated
