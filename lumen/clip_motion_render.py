"""Trusted bounded local-project-frame expressions for main-picture animation.

Balanced interval trees bound parser nesting at 128 keys. No user expression,
source timestamp, wall clock, or speed is admitted. The renderer runs these
expressions after the exact retime cache and before adding clip.start to PTS.
"""
from __future__ import annotations

from .clip_motion import (
    MOTION_FIELD_BOUNDS, cubic_bezier_ease, parse_bezier_interpolation,
    validate_motion_keyframes,
)

MOTION_ALGORITHM = 'local-project-N-straight-geometric-motion-frame-cache-v2'
_BEZIER_STEPS = 16


def _bezier_weight_expr(t_expr: str, bezier: tuple[float, float, float, float]) -> str:
    """Compile cubic-bezier(x1,y1,x2,y2) into a 16-segment balanced piecewise-linear FFmpeg expr."""
    x1, y1, x2, y2 = bezier
    knots = [cubic_bezier_ease(x1, y1, x2, y2, i / _BEZIER_STEPS) for i in range(_BEZIER_STEPS + 1)]

    def fmt(val: float) -> str:
        return format(val, '.9g')

    def piece(idx: int) -> str:
        t0 = idx / _BEZIER_STEPS
        y0, y1_k = knots[idx], knots[idx + 1]
        if y0 == y1_k:
            return fmt(y0)
        slope = (y1_k - y0) * _BEZIER_STEPS
        return f'({fmt(y0)}+({t_expr}-{fmt(t0)})*{fmt(slope)})'

    def tree(lo: int, hi: int) -> str:
        if lo == hi:
            return piece(lo)
        mid = (lo + hi + 1) // 2
        return f'if(lt({t_expr},{fmt(mid / _BEZIER_STEPS)}),{tree(lo, mid - 1)},{tree(mid, hi)})'

    return tree(0, _BEZIER_STEPS - 1)


def motion_expression(keys, field):
    validate_motion_keyframes(keys)
    if not keys or field not in ('x', 'y', 'scale', 'opacity'):
        raise ValueError('Motion expression requires keys and a supported field')
    field_lo, field_hi = MOTION_FIELD_BOUNDS[field]

    def number(value):
        return format(value, '.17g')

    def segment(index):
        left = keys[index]
        value = getattr(left, field)
        if index == len(keys) - 1 or left.interpolation == 'hold':
            return number(value)
        right = keys[index + 1]
        end = getattr(right, field)
        if value == end:
            return number(value)
        # Subtract time before float division, not slope*N + intercept.
        # Exact right endpoints enter the next interval, never this blend.
        t_expr = f'((N-({left.frame}))/({right.frame}-{left.frame}))'
        bez = parse_bezier_interpolation(left.interpolation)
        if left.interpolation == 'ease_in':
            w_expr = f'pow({t_expr},3)'
        elif left.interpolation == 'ease_out':
            w_expr = f'(1-pow(1-{t_expr},3))'
        elif left.interpolation == 'ease_in_out':
            w_expr = f'(pow({t_expr},2)*(3-2*{t_expr}))'
        elif bez is not None:
            w_expr = _bezier_weight_expr(t_expr, bez)
            return (f'clip({number(value)}+({number(end)}-{number(value)})*{w_expr},'
                    f'{number(field_lo)},{number(field_hi)})')
        else:
            w_expr = t_expr
        return (f'clip({number(value)}+({number(end)}-{number(value)})*{w_expr},'
                f'{number(min(value, end))},{number(max(value, end))})')

    def tree(low, high):
        if low == high:
            return segment(low)
        middle = (low + high + 1) // 2
        return f'if(lt(N,{keys[middle].frame}),{tree(low, middle - 1)},{tree(middle, high)})'

    return f'if(lt(N,{keys[0].frame}),{number(getattr(keys[0], field))},{tree(0, len(keys) - 1)})'
