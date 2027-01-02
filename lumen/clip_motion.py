"""Pure clip-local picture geometry and opacity keyframes.

The four animated values are absolute replacements for static x/y/scale and
opacity, not offsets or multipliers. Rotation, mirrors and transparent exterior
remain static. Times are signed project frames, independent of source speed;
hidden keys remain interpolation handles after trimming, splitting or rolling.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from fractions import Fraction
import math
import re
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .model import Clip


MAX_MOTION_KEYFRAMES = 128
MAX_MOTION_FRAME = 2**53 - 1
MOTION_FIELDS = ('x', 'y', 'scale', 'opacity')
MOTION_FIELD_BOUNDS = {
    'x': (-16384.0, 16384.0),
    'y': (-16384.0, 16384.0),
    'scale': (0.1, 4.0),
    'opacity': (0.0, 1.0),
}
MOTION_INTERPOLATIONS = ('hold', 'linear', 'ease_in', 'ease_out', 'ease_in_out')
DEFAULT_BEZIER = (0.25, 0.1, 0.25, 1.0)
BEZIER_PRESETS: dict[str, tuple[float, float, float, float]] = {
    'linear': (0.25, 0.25, 0.75, 0.75),
    'ease_in': (0.55, 0.0, 1.0, 0.45),
    'ease_out': (0.16, 1.0, 0.30, 1.0),
    'ease_in_out': (0.42, 0.0, 0.58, 1.0),
    'expo_whip': (0.85, 0.0, 0.15, 1.0),
    'elastic_overshoot': (0.34, 1.35, 0.64, 1.0),
}
_BEZIER_RE = re.compile(
    r'^bezier\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,'
    r'\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)$'
)


def format_bezier_interpolation(x1: float, y1: float, x2: float, y2: float) -> str:
    """Serialize 4 validated cubic-bezier handles into an interpolation mode string."""
    cx1, cy1, cx2, cy2 = _validate_bezier((x1, y1, x2, y2))
    return f'bezier({cx1:.4g},{cy1:.4g},{cx2:.4g},{cy2:.4g})'


def parse_bezier_interpolation(mode: str) -> tuple[float, float, float, float] | None:
    """Parse 'bezier(x1,y1,x2,y2)' into 4 floats, or return None if not a bezier mode."""
    if not isinstance(mode, str) or not mode.startswith('bezier('):
        return None
    m = _BEZIER_RE.match(mode)
    if m is None:
        raise ValueError('Motion bezier curve requires 4 finite control coordinates (x1, y1, x2, y2)')
    return _validate_bezier(tuple(float(g) for g in m.groups()))


def cubic_bezier_ease(x1: float, y1: float, x2: float, y2: float, t: float) -> float:
    """Evaluate exact CSS/AE cubic-bezier(x1, y1, x2, y2) at normalized time t in [0, 1] (Rust-accelerated)."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    from .rust_core import is_rust_core_available, rust_eval_bezier
    if is_rust_core_available():
        return rust_eval_bezier(t, x1, y1, x2, y2)
    cx = 3.0 * x1
    bx = 3.0 * (x2 - x1) - cx
    ax = 1.0 - cx - bx
    u = t
    lo, hi = 0.0, 1.0
    for _ in range(8):
        x_u = ((ax * u + bx) * u + cx) * u - t
        if abs(x_u) < 1e-7:
            break
        if x_u < 0.0:
            lo = u
        else:
            hi = u
        dx = (3.0 * ax * u + 2.0 * bx) * u + cx
        if abs(dx) > 1e-6:
            cand = u - x_u / dx
            u = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            u = 0.5 * (lo + hi)
    else:
        for _ in range(20):
            x_u = ((ax * u + bx) * u + cx) * u - t
            if abs(x_u) < 1e-7:
                break
            if x_u < 0.0:
                lo = u
            else:
                hi = u
            u = 0.5 * (lo + hi)
    cy = 3.0 * y1
    by = 3.0 * (y2 - y1) - cy
    ay = 1.0 - cy - by
    return ((ay * u + by) * u + cy) * u


def _validate_bezier(value: Any) -> tuple[float, float, float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError('Motion bezier curve requires 4 finite control coordinates (x1, y1, x2, y2)')
    coords: list[float] = []
    for idx, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError('Motion bezier curve requires 4 finite control coordinates (x1, y1, x2, y2)')
        f = float(item)
        if idx in (0, 2) and not 0.0 <= f <= 1.0:
            raise ValueError('Motion bezier x1/x2 must be in 0..1')
        if idx in (1, 3) and not -0.5 <= f <= 1.5:
            raise ValueError('Motion bezier y1/y2 must be in -0.5..1.5')
        coords.append(f)
    return (coords[0], coords[1], coords[2], coords[3])


def _easing_weight(mode: str, t: float) -> float:
    if mode == 'ease_in':
        return t * t * t
    if mode == 'ease_out':
        inv = 1.0 - t
        return 1.0 - inv * inv * inv
    if mode == 'ease_in_out':
        return t * t * (3.0 - 2.0 * t)
    bez = parse_bezier_interpolation(mode)
    if bez is not None:
        return cubic_bezier_ease(*bez, t)
    return t


def _validate_motion_keyframe(key: ClipMotionKeyframe) -> None:
    if not isinstance(key, ClipMotionKeyframe):
        raise ValueError('Motion keyframes require typed keyframe records')
    if type(key.frame) is not int or not -MAX_MOTION_FRAME <= key.frame <= MAX_MOTION_FRAME:
        raise ValueError('Motion keyframe frame must be a bounded signed integer')
    # Keep exactly the existing ClipTransform and ClipComposite numeric bounds.
    for name, (low, high) in MOTION_FIELD_BOUNDS.items():
        value = getattr(key, name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not low <= value <= high or not math.isfinite(value)):
            raise ValueError(f'Motion keyframe {name} must be finite and in {low:g}..{high:g}')
    if type(key.interpolation) is not str:
        raise ValueError('Motion interpolation must be hold, linear, ease_in, ease_out, ease_in_out or bezier')
    if key.interpolation not in MOTION_INTERPOLATIONS:
        if parse_bezier_interpolation(key.interpolation) is None:
            raise ValueError('Motion interpolation must be hold, linear, ease_in, ease_out, ease_in_out or bezier')


@dataclass(frozen=True)
class ClipMotionKeyframe:
    """Absolute values at a local project frame; interpolation is outgoing."""

    frame: int = 0
    x: float = 0.0
    y: float = 0.0
    scale: float = 1.0
    opacity: float = 1.0
    interpolation: str = 'linear'

    def __post_init__(self) -> None:
        _validate_motion_keyframe(self)

    def to_dict(self) -> dict[str, Any]:
        _validate_motion_keyframe(self)
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipMotionKeyframe:
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError('Motion keyframe requires exactly its documented fields')
        return cls(**data)


def validate_motion_keyframes(entries: list[ClipMotionKeyframe]) -> None:
    if not isinstance(entries, list) or len(entries) > MAX_MOTION_KEYFRAMES:
        raise ValueError('Motion keyframes must be a list of at most 128 entries')
    previous = None
    for key in entries:
        _validate_motion_keyframe(key)
        if previous is not None and key.frame <= previous:
            raise ValueError('Motion keyframe frames must be strictly increasing and unique')
        previous = key.frame


def evaluate_clip_motion(keys: list[ClipMotionKeyframe],
                         frame: int | Fraction) -> tuple[float, float, float, float]:
    """Return (x, y, scale, opacity), without mutation or source-time scaling.

    First and last values hold outside the keyed interval. At every exact key
    its values win, including the end of an outgoing Hold segment. Empty keys
    require callers to use their unchanged static path, not an invented default.
    """
    if type(frame) is not int and not isinstance(frame, Fraction):
        raise ValueError('Motion evaluation frame must be an integer or Fraction')
    validate_motion_keyframes(keys)
    if not keys:
        raise ValueError('Motion evaluation requires at least one keyframe; use the static path')
    index = bisect_right([key.frame for key in keys], frame) - 1
    left = keys[max(0, index)]
    values = tuple(getattr(left, name) for name in MOTION_FIELDS)
    if 0 <= index < len(keys) - 1 and frame != left.frame and left.interpolation != 'hold':
        right = keys[index + 1]
        raw_t = float(Fraction(frame - left.frame) / (right.frame - left.frame))
        weight = _easing_weight(left.interpolation, raw_t)
        is_bezier = parse_bezier_interpolation(left.interpolation) is not None
        out = []
        for name, a, b in zip(MOTION_FIELDS, values, (getattr(right, name) for name in MOTION_FIELDS)):
            blended = a + (b - a) * weight
            if is_bezier:
                lo, hi = MOTION_FIELD_BOUNDS[name]
                out.append(min(hi, max(lo, blended)))
            else:
                out.append(min(max(a, b), max(min(a, b), blended)))
        values = tuple(out)
    return values


def shift_clip_motion(clip: Clip, delta: int) -> Clip:
    """Copy a clip and shift ALL keys by -delta, rejecting overflow atomically."""
    from .model import Clip
    if not isinstance(clip, Clip):
        raise ValueError('Motion rebasing requires a clip')
    if type(delta) is not int:
        raise ValueError('Motion animation delta must be an integer')
    validate_motion_keyframes(clip.motion_keyframes)
    shifted = [replace(key, frame=key.frame - delta) for key in clip.motion_keyframes]
    validate_motion_keyframes(shifted)
    result = deepcopy(clip)
    result.motion_keyframes = shifted
    if result.mask.center_keys:
        from .clip_mask import validate_clip_mask
        result.mask.center_keys = [replace(k, frame=k.frame-delta) for k in result.mask.center_keys]
        validate_clip_mask(result.mask)
    return result
