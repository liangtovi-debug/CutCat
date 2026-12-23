"""Translation tracking from a manually positioned video mask. No model downloads."""
from __future__ import annotations

from dataclasses import replace
import math

from .clip_mask import MaskCenterKey, validate_clip_mask
from .tracking_motion import _frames, compress


def set_center(mask, frame, x, y):
    """Insert or replace one position, preserving keys outside the trimmed view."""
    lookup = {k.frame: k for k in mask.center_keys}
    lookup[frame] = MaskCenterKey(frame, x, y)
    return replace(mask, center_keys=[lookup[f] for f in sorted(lookup)])


def _follow(images, center, size, cancel):
    import cv2
    import numpy as np
    source = iter(images)
    first = cv2.cvtColor(next(source), cv2.COLOR_RGB2GRAY)
    h, w = first.shape
    x, y = round(w*center[0]), round(h*center[1])
    # Match inside the selection only. Cap the template and local search
    # independently of source resolution so long clips stay bounded.
    rx, ry = min(64, round(w*size[0]/2), x, w-x), min(64, round(h*size[1]/2), y, h-y)
    if min(rx, ry) < 4:
        raise ValueError('Place a larger mask inside the visible source picture.')
    template = first[y-ry:y+ry, x-rx:x+rx].copy()
    if float(np.std(template)) < 5:
        raise ValueError('Choose a textured target with a distinct edge.')
    yield center
    radius = max(20, rx, ry)
    for image in source:
        if cancel.is_set():
            raise InterruptedError('Tracking cancelled.')
        left, top = max(0, x-rx-radius), max(0, y-ry-radius)
        patch = image[top:y+ry+radius, left:x+rx+radius]
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        score = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (dx, dy) = cv2.minMaxLoc(score)
        # A second spatially distinct near-tie is ambiguous. Refuse to
        # publish a confident-looking path after occlusion or a scene cut.
        gap = max(3, min(rx, ry)//2)
        score[max(0,dy-gap):dy+gap+1, max(0,dx-gap):dx+gap+1] = -1
        if not math.isfinite(peak) or peak < .60 or cv2.minMaxLoc(score)[1] > peak - .02:
            raise ValueError('Target lost or ambiguous. Shorten the clip or select a more distinctive area.')
        x, y = left + dx + rx, top + dy + ry
        yield x / w, y / h


def track_mask(project, clip_id, start, cancel, progress):
    """Track through the selected clip's remaining timeline frames, before transform."""
    from .color_picker_source import _source_identity
    from .ui_media_bins import local_import_path
    clip = next(c for c in project.clips if c.id == clip_id)
    media = next(m for m in project.media if m.id == clip.media_id)
    if (not project.is_video_track(clip.track) or media.compound_id or not clip.mask.is_active()
            or clip.stabilization.enabled or not clip.start <= start < clip.end-1):
        raise ValueError('Select an active mask on a local unstabilized clip with at least two frames remaining.')
    duration = clip.end - start
    if duration > 18000:
        raise ValueError('Track up to 18000 frames at once.')
    path = local_import_path(media.path)
    before = _source_identity(path)
    # Masks operate on the fitted, padded canvas before clip geometry.
    scale = min(project.width / media.width, project.height / media.height)
    fit_x = media.width * scale / project.width
    fit_y = media.height * scale / project.height
    local = start - clip.start
    x, y = clip.mask.center_at(local)
    center = (.5+(x-.5)/fit_x, .5+(y-.5)/fit_y)
    size = (clip.mask.width/fit_x, clip.mask.height/fit_y)
    images = _frames(media, clip, project.fps, start, duration, cancel, progress)
    try:
        samples = [(local+i, .5+(cx-.5)*fit_x, .5+(cy-.5)*fit_y)
                   for i, (cx, cy) in enumerate(_follow(images, center, size, cancel))]
    finally:
        images.close()
    if cancel.is_set():
        raise InterruptedError('Tracking cancelled.')
    if before != _source_identity(path) or len(samples) != duration:
        raise ValueError('The source changed during tracking. Try again.')
    preserved = [key for key in clip.mask.center_keys if key.frame < local or key.frame >= clip.duration]
    # A later start should hold a previously static mask until the first key.
    if not preserved and local > 0:
        preserved.append(MaskCenterKey(0, *clip.mask.center_at(0)))
    if len(preserved) > 126:
        raise ValueError('Clear some mask keys before tracking.')
    points = compress(samples, limit=min(96,128-len(preserved)), tolerance=.001)
    keys = preserved + [MaskCenterKey(*point) for point in points]
    result = replace(clip.mask, center_keys=sorted(keys, key=lambda k:k.frame))
    validate_clip_mask(result)
    return result
