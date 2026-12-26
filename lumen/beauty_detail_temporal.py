"""Stabilize existing face edits without sampling any prior output colors.

The tracker owns a short-lived set of per-face measurements. No global cache,
source RGB or restored pixels are retained. An old magnitude can only modulate
an already active correction that still agrees in direction and appearance.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


_KEY = '_cutcat_detail_temporal'
_RELIGHT_KEY = '_cutcat_relight_limiter'
_MAX_GRID = 256
_KERNEL3 = np.ones((3, 3), np.uint8)


@dataclass
class _Evidence:
    pose: object
    origin: tuple[int, int]
    step: int
    color: tuple[float, float, float]
    field: np.ndarray


@dataclass
class _Frame:
    signature: tuple
    samples: dict[int, _Evidence]
    pending: bool = False


def reset_detail(tracker):
    if tracker is not None:
        d = getattr(tracker, '__dict__', {})
        d.pop(_KEY, None)
        d.pop(_RELIGHT_KEY, None)


def begin_detail_frame(tracker):
    """Call before any beauty early-return, including a missed detection."""
    if tracker is None:
        return
    state = getattr(tracker, _KEY, None)
    if state is not None:
        if state.pending:
            reset_detail(tracker)
        else:
            state.pending = True


def _compatible(current, previous):
    old, new = previous.pose, current.pose
    if (old.ux*new.ux + old.uy*new.uy < .95 or old.vx*new.vx + old.vy*new.vy < .95
            or not .84 <= old.span/new.span <= 1.19 or not .84 <= old.depth/new.depth <= 1.19
            or math.hypot(old.ox-new.ox, old.oy-new.oy) > .36 * new.span
            or math.hypot(old.nose_x-new.nose_x, old.nose_y-new.nose_y) > .11):
        return False
    if any(math.dist(a,b) > .13 for a,b in zip(old.mouths,new.mouths)):
        return False
    return max(abs(a-b) for a,b in zip(previous.color,current.color)) <= .055


def _register(current, previous):
    """Inverse affine mapping from current face pixels to old sample sites."""
    old, new = previous.pose, current.pose
    # Eyes set roll and horizontal scale. The perpendicular distance to
    # the mouth sets vertical scale, with nose and jaw as consistency gates.
    project = np.array(((new.ux/new.span, new.uy/new.span),
                        (new.vx/new.depth, new.vy/new.depth)))
    restore = np.array(((old.span*old.ux, old.depth*old.vx),
                        (old.span*old.uy, old.depth*old.vy)))
    matrix = restore @ project
    bias = ((np.array((old.ox,old.oy)) - previous.origin)
            + matrix @ (np.array(current.origin) - (new.ox,new.oy)))
    return np.column_stack((matrix,bias)) / previous.step


def _same_shot(previous, affine, luma):
    """Detect cuts even when the two subjects have the same average color."""
    import cv2
    step = max(1, max(luma.shape) // 40)
    current = luma[::step, ::step]
    mapping = affine.copy()
    mapping[:, :2] *= step
    reference = cv2.warpAffine(previous.field[...,0], mapping, current.shape[::-1],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=-1.)
    matches = reference >= 0.
    if np.count_nonzero(matches) < .65 * current.size:
        return False
    difference = np.abs(reference-current)[matches]
    return difference.mean() <= .04 and np.count_nonzero(difference > .10) < .13 * difference.size


def _measure(change, gate, guide, edge, result):
    """Each site stores one luma, a scalar magnitude and a direction code."""
    import cv2
    red, green, blue = change[..., 0], change[..., 1], change[..., 2]
    mag = np.maximum(np.abs(red), np.maximum(np.abs(green), np.abs(blue)))
    # Encode each channel's sign separately. A colored spot repair must
    # not be confused with a neutral highlight of the same brightness.
    code = np.sign(red) + np.float32(3.)*np.sign(green) + np.float32(9.)*np.sign(blue) + np.float32(14.)
    reliable = (gate >= np.float32(.18)) & (guide > np.float32(.09)) & (guide < np.float32(.92)) & (edge < np.float32(.105))
    # Leave room for the largest permitted feedback (.024 * .46). This
    # also avoids changing hue at a single-channel clipping boundary.
    reliable &= cv2.inRange(result, (.012,)*3, (.988,)*3) != 0
    code[~reliable | (mag < np.float32(.001))] = np.float32(0.)
    sample = np.empty((*guide.shape, 3), np.float32)
    sample[..., 0] = guide
    sample[..., 1] = mag
    sample[..., 2] = code
    return sample


def _attenuate(change, sample, old):
    """Limit feedback to nearby strengths with the same signed channel mix."""
    y, mag, code = sample[..., 0], sample[..., 1], sample[..., 2]
    old_y, old_mag, old_code = old[..., 0], old[..., 1], old[..., 2]
    residual = np.abs(y-old_y)
    distance = np.abs(old_mag-mag)
    match = ((code > np.float32(0.)) & (code == old_code) & (residual < np.float32(.045))
             & (distance < np.float32(.024)) & (distance <= np.float32(.44) * mag))
    if not match.any():
        return False
    residual *= np.float32(-1.)
    residual += np.float32(.045)
    residual *= np.float32(1./.03)
    np.clip(residual, np.float32(0.), np.float32(1.), out=residual)
    distance *= np.float32(-1.)
    distance += np.float32(.024)
    distance *= np.float32(1./.015)
    np.clip(distance, np.float32(0.), np.float32(1.), out=distance)
    residual *= distance
    residual *= np.float32(.46)
    scale = np.where(match, (old_mag-mag) * residual / np.maximum(mag, np.float32(.001)), np.float32(0.))
    # Keep only the latest magnitude for feedback. Old RGB never enters
    # the addition, so a vanished defect cannot be redrawn over current skin.
    sample[...,1] *= np.float32(1.) + scale
    change *= scale[...,None]
    return True


class Stabilizer:
    """One call per application. Per-tracker state expires on skipped frames."""

    def __init__(self, tracker, settings, shape, faces):
        self.cache = getattr(tracker,'__dict__',None)
        self.previous = {}
        self.current = None
        if self.cache is None:
            return
        old = self.cache.pop(_KEY, None)
        indices = tuple(face.index for face in faces)
        if len(indices) > 8 or len(set(indices)) != len(indices):
            return
        signature = (shape, indices, repr(settings))
        self.current = _Frame(signature, {})
        if old is not None and old.signature == signature:
            self.previous = old.samples

    def filter(self, index, pose, origin, source, result, gate, *, luma=None):
        if self.current is None:
            return
        import cv2
        h,w = gate.shape
        if min(h,w) < 12:
            return
        step = max(1, math.ceil(max(h,w) / _MAX_GRID))
        color = cv2.mean(source[::max(1,h//32), ::max(1,w//32)])[:3]
        grid = np.empty(((h+step-1)//step, (w+step-1)//step, 3),np.float32)
        current = _Evidence(pose,origin,step,color,grid)
        previous = self.previous.get(index)
        if previous is not None and _compatible(current,previous):
            affine = _register(current,previous)
        else:
            affine = None
        if luma is None:
            luma = cv2.cvtColor(source,cv2.COLOR_RGB2GRAY)
        if affine is not None and not _same_shot(previous,affine,luma):
            affine = None
        edge = cv2.morphologyEx(luma,cv2.MORPH_GRADIENT,_KERNEL3)
        # Limit dense work to a stripe. Large display canvases must not
        # multiply memory usage by the number of people being edited.
        rows = step * max(1, 131072 // (step*w))
        for start in range(0,h,rows):
            end = min(start+rows,h)
            sl = slice(start,end)
            change = result[sl]-source[sl]
            sample = _measure(change,gate[sl],luma[sl],edge[sl],result[sl])
            if affine is not None:
                shifted = affine.copy()
                shifted[:,2] += affine[:,1] * start
                old = cv2.warpAffine(previous.field, shifted, (w,end-start),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                feedback = _attenuate(change,sample,old)
                if feedback:
                    result[sl] += change
                    np.clip(result[sl],0.,1.,out=result[sl])
            grid[start//step:(end+step-1)//step] = sample[::step,::step]
        self.current.samples[index] = current

    def finish(self):
        if self.current is not None and self.current.samples:
            self.cache[_KEY] = self.current
