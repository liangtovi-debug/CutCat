"""Local position and uniform-scale tracking for an explicitly selected RGB region.

The first selection is the only appearance anchor. Do not learn from held
positions, a guessed continuation, a second copy or a partially hidden target.
Coordinates use image edges, so a width of 17 can give a half-pixel centre.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class TrackPoint:
    frame: int
    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    reliable: bool = True


@dataclass(frozen=True)
class _Peak:
    score: float
    x: float
    y: float
    w: int
    h: int


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Object tracking cancelled.')


def _gray(rgb, shape=None):
    import cv2

    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or not min(rgb.shape)
            or (shape is not None and rgb.shape[:2] != shape)):
        raise ValueError('Object tracking requires consistent RGB frames.')
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _selection(gray, box):
    error = 'Choose a larger tracking box inside the visible video frame.'
    try:
        cx, cy, w, h = map(float, box)
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError(error) from exc
    rows, cols = gray.shape
    edges = cx - w/2, cy - h/2, cx + w/2, cy + h/2
    if not all(-1e-9 <= v <= 1 + 1e-9 for v in edges):
        raise ValueError(error)
    left, top, right, bottom = [round(v*n) for v, n in zip(edges, (cols, rows, cols, rows))]
    if min(right - left, bottom - top) < 8:
        raise ValueError(error)
    anchor = gray[top:bottom, left:right].copy()
    if float(np.std(anchor)) < 3:
        raise ValueError('Selected object region lacks visible texture or edges.')
    return anchor, (left + right) / 2, (top + bottom) / 2


def _dimensions(anchor, width, height, size, missing, step):
    """Enumerate aspect-preserving boxes, including gradual zoom and reversal."""
    h, w = anchor.shape
    original = max(w, h)
    change = min(.65, .23 + .16 * missing)
    lo = max(8, math.ceil(size * (1 - change)), math.ceil(original * .30))
    hi = min(max(width, height), math.floor(size * (1 + change)), original * 4)
    lengths = {size, hi, *range(lo, hi + 1, step)}
    for length in sorted(lengths):
        a, b = round(w * length / original), round(h * length / original)
        if 8 <= a <= width and 8 <= b <= height:
            yield a, b


def _peaks(patch, template, left, top, width, height, sx=1., sy=1.):
    """Find the two best spatially separated peaks for this scale."""
    import cv2

    scores = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    th, tw = template.shape
    for i in range(2):
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if not math.isfinite(peak) or peak <= 0:
            break
        yield _Peak(min(1., float(peak)), left + (x + tw/2)*sx, top + (y + th/2)*sy, width, height)
        if i == 0:
            # Adjacent samples represent the same correlation peak. A second
            # equally good location outside that peak is not a safe lock.
            scores[max(0, y-2):y+3, max(0, x-2):x+3] = -1


def _distinct(peaks):
    best = max(peaks, key=lambda p: p.score)
    for p in peaks:
        if p.score < best.score - .045:
            continue
        if (max(abs(p.x - best.x), abs(p.y - best.y)) > 2.5
                or abs(p.w - best.w) > max(3, .20*best.w)
                or abs(p.h - best.h) > max(3, .20*best.h)):
            return None
    return best


def _supported(gray, anchor, match):
    """Reject a strong partial match hiding a textured quadrant or the centre."""
    import cv2

    w, h = match.w, match.h
    x, y = int(match.x - w/2), int(match.y - h/2)
    seen = gray[y:y+h, x:x+w]
    expected = cv2.resize(anchor, (w, h))
    if cv2.meanStdDev(seen)[1].item() < 3:
        return False
    for j, i in ((0, 0), (0, w//2), (h//2, 0), (h//2, w//2), (h//4, w//4)):
        a = expected[j:j+h//2, i:i+w//2]
        if cv2.meanStdDev(a)[1].item() < 6:
            continue
        b = seen[j:j+h//2, i:i+w//2]
        local_score = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED).item()
        if not math.isfinite(local_score) or local_score < .2:
            return False
    return True


def _sweep(gray, anchor, x, y, radius, shapes, step, cancel):
    """Search a local patch at one resolution. Keep native box units."""
    import cv2

    height, width = gray.shape
    max_w, max_h = shapes[-1]
    left = max(0, math.floor(x - radius - max_w/2))
    top = max(0, math.floor(y - radius - max_h/2))
    right = min(width, math.ceil(x + radius + max_w/2))
    bottom = min(height, math.ceil(y + radius + max_h/2))
    if right - left < shapes[0][0] or bottom - top < shapes[0][1]:
        return []
    patch = gray[top:bottom, left:right]
    reduced = patch
    if step > 1:
        # Thin signs and wide text should still have useful vertical texture.
        dx = max(1, min(step, max_w // 14))
        dy = max(1, min(step, max_h // 14))
        reduced = cv2.resize(patch, (round(patch.shape[1]/dx), round(patch.shape[0]/dy)),
                             interpolation=cv2.INTER_AREA)
    sx, sy = patch.shape[1] / reduced.shape[1], patch.shape[0] / reduced.shape[0]
    # Build one anti-aliased guide per sweep instead of area-filtering the
    # full anchor separately for every coarse scale.
    guide = anchor
    if step > 1:
        guide = cv2.resize(anchor, (round(max_w/sx), round(max_h/sy)), interpolation=cv2.INTER_AREA)
    peaks = []
    tested = set()
    for w, h in shapes:
        _check(cancel)
        a, b = round(w/sx), round(h/sy)
        if (a, b) in tested or a > reduced.shape[1] or b > reduced.shape[0]:
            continue
        tested.add((a, b))
        template = cv2.resize(guide, (a, b), interpolation=cv2.INTER_AREA if step > 1 else cv2.INTER_LINEAR)
        peaks.extend(_peaks(reduced, template, left, top, w, h, sx, sy))
    return peaks


def _proposals(peaks, step):
    """Keep alternative locations even if they have different scales."""
    proposals = []
    for peak in sorted(peaks, key=lambda p: -p.score):
        if proposals and peak.score < .16:
            break
        if all(max(abs(peak.x-p.x), abs(peak.y-p.y)) > 3*step for p in proposals):
            proposals.append(peak)
            if len(proposals) == 3:
                break
    return proposals


def _match(gray, anchor, previous, velocity, missing, cancel):
    """Search predicted local support, refining large boxes at native resolution."""
    height, width = gray.shape
    size = max(previous.w, previous.h)
    dt = min(3, missing + 1)
    x, y = previous.x + dt*velocity[0], previous.y + dt*velocity[1]
    radius = min(160, max(26, min(76, size*.8)) * (1 + .55*missing))
    # Keep approximately 40 samples across large templates during the initial
    # scale sweep. Never truncate the user's selection to a central crop.
    step = max(1, min(size // 40, min(previous.w, previous.h) // 2))
    shapes = list(_dimensions(anchor, width, height, size, missing, step))
    peaks = _sweep(gray, anchor, x, y, radius, shapes, step, cancel)
    if not peaks:
        return None
    if step == 1:
        return _distinct(peaks)

    # Downsampling can favour a different copy. Refine several spatially
    # distinct hypotheses and compare them at full resolution. Coarse scores
    # are never used for the final decision or the reported confidence.
    fine = []
    for peak in _proposals(peaks, step):
        scale = step
        while scale > 1:
            # Reduce the scale step by a factor of roughly three. Subsampled
            # peaks can be off by several samples after rounding both edges.
            finer = max(1, round(scale / 2.6))
            length = max(peak.w, peak.h)
            shapes = [(w, h) for w, h in _dimensions(anchor, width, height, size, missing, finer)
                      if abs(max(w, h) - length) <= (2 if scale <= 5 else 3)*scale]
            if not shapes:
                break
            refined = _sweep(gray, anchor, peak.x, peak.y, 2*scale+1, shapes, finer, cancel)
            if not refined or (finer > 1 and max(p.score for p in refined) < .08):
                break
            if finer == 1:
                fine.extend(refined)
                break
            peak = max(refined, key=lambda p: p.score)
            scale = finer
    if not fine:
        return None
    best = max(fine, key=lambda p: p.score)
    fine.extend(_sweep(gray, anchor, x, y, radius, [(best.w, best.h)], 1, cancel))
    return _distinct(fine)


def track_arbitrary_region(frames_iter, init_box_norm: tuple[float, float, float, float], *,
                           cancel=None, min_confidence: float = .45) -> tuple[list[TrackPoint], int]:
    """Track an RGB8 stream, returning normalized clip-local samples and total losses.

    Confidence is local normalized correlation, not a probability of identity.
    Unreliable points hold the last verified box. Neither ambiguous peaks nor
    held boxes train the tracker or advance its velocity estimate. User
    thresholds can tighten the .45 default, .60 for reacquisition or
    .70 on tiny boxes. Rejected ambiguous or unsupported points score zero.
    """
    if (not isinstance(min_confidence, (float, int)) or isinstance(min_confidence, bool)
            or not 0 < min_confidence <= 1):
        raise ValueError('Tracking confidence must be between zero and one.')
    _check(cancel)
    source = iter(frames_iter)
    try:
        first = _gray(next(source))
    except StopIteration as exc:
        raise ValueError('Object tracker requires at least one decoded frame.') from exc
    _check(cancel)
    height, width = first.shape
    anchor, x, y = _selection(first, init_box_norm)
    last = _Peak(1., x, y, anchor.shape[1], anchor.shape[0])
    points = [TrackPoint(0, x/width, y/height, last.w/width, last.h/height, 1.)]
    velocity = (0., 0.)
    missing = total = 0
    for i, rgb in enumerate(source, 1):
        _check(cancel)
        gray = _gray(rgb, (height, width))
        peak = _match(gray, anchor, last, velocity, missing, cancel)
        # Very small patches produce high accidental correlations when the
        # subject disappears or shrinks below the eight-pixel size limit.
        threshold = max(min_confidence, .60 if missing else .45)
        if peak and peak.w * peak.h < 196:
            threshold = max(threshold, .70)
        reliable = bool(peak and peak.score >= threshold and _supported(gray, anchor, peak))
        if reliable:
            decay = .5 if not missing else .25
            velocity = (decay*velocity[0] + (1-decay)*(peak.x-last.x)/(missing+1),
                        decay*velocity[1] + (1-decay)*(peak.y-last.y)/(missing+1))
            score = peak.score
            last = peak
            missing = 0
        else:
            missing += 1
            total += 1
            score = peak.score if peak and peak.score < min_confidence else 0.
        points.append(TrackPoint(i, last.x/width, last.y/height, last.w/width, last.h/height,
                                 score, reliable))
        _check(cancel)
    _check(cancel)
    return points, total
