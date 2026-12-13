"""Pure Picture-in-Picture (PiP) & Split-Screen geometry and Bezier entrance builder.

Computes project-pixel transforms, compositing and optional Bezier entrance motion.
"""
from __future__ import annotations

from dataclasses import dataclass

from .clip_composite import ClipComposite
from .clip_motion import ClipMotionKeyframe, format_bezier_interpolation, validate_motion_keyframes
from .clip_transform import ClipTransform

PIP_LAYOUT_IDS = (
    'pip_tl', 'pip_tr', 'pip_bl', 'pip_br',
    'split_left', 'split_right', 'split_top', 'split_bottom',
    'full',
)

PIP_ENTRANCE_MODES = ('none', 'slide_in', 'pop_in')


@dataclass(frozen=True)
class PipLayoutPlan:
    transform: ClipTransform
    composite: ClipComposite
    motion_keyframes: list[ClipMotionKeyframe]


def compute_pip_layout(
    layout_id: str,
    width: int,
    height: int,
    duration: int,
    *,
    pip_scale: float = 0.36,
    margin_ratio: float = 0.04,
    entrance: str = 'none',
    base_opacity: float = 1.0,
) -> PipLayoutPlan:
    """Compute exact transform, composite, and optional Bezier entrance keyframes."""
    if layout_id not in PIP_LAYOUT_IDS:
        raise ValueError(f'Unsupported PiP layout: {layout_id}')
    if entrance not in PIP_ENTRANCE_MODES:
        raise ValueError(f'Unsupported PiP entrance mode: {entrance}')

    w, h = float(width), float(height)
    s = max(0.18, min(0.70, float(pip_scale)))
    mx = w * max(0.0, min(0.12, float(margin_ratio)))
    my = h * max(0.0, min(0.12, float(margin_ratio)))
    op = max(0.0, min(1.0, float(base_opacity)))

    if layout_id == 'full':
        return PipLayoutPlan(
            transform=ClipTransform(x=0.0, y=0.0, scale=1.0),
            composite=ClipComposite(transparent_outside_transform=False, opacity=op),
            motion_keyframes=[],
        )

    if layout_id in ('pip_tl', 'pip_tr', 'pip_bl', 'pip_br'):
        dx = max(0.0, w * (1.0 - s) * 0.5 - mx)
        dy = max(0.0, h * (1.0 - s) * 0.5 - my)
        tx = -dx if layout_id in ('pip_tl', 'pip_bl') else dx
        ty = -dy if layout_id in ('pip_tl', 'pip_tr') else dy
        scale = round(s, 4)
    elif layout_id == 'split_left':
        tx, ty, scale = -w * 0.25, 0.0, 1.0
    elif layout_id == 'split_right':
        tx, ty, scale = w * 0.25, 0.0, 1.0
    elif layout_id == 'split_top':
        tx, ty, scale = 0.0, -h * 0.25, 1.0
    else:  # split_bottom
        tx, ty, scale = 0.0, h * 0.25, 1.0

    tx = round(tx, 2)
    ty = round(ty, 2)
    transform = ClipTransform(x=tx, y=ty, scale=scale)
    split_side = {
        'split_left': 'left',
        'split_right': 'right',
        'split_top': 'top',
        'split_bottom': 'bottom',
    }.get(layout_id)
    composite = ClipComposite(transparent_outside_transform=True, opacity=op, split_side=split_side)

    keys: list[ClipMotionKeyframe] = []
    dur = int(duration)
    if entrance != 'none' and dur >= 4:
        in_frames = min(dur - 1, max(4, min(16, dur // 3)))
        if entrance == 'slide_in':
            # Slide from nearest horizontal/vertical screen edge using Expo Whip
            start_x, start_y = tx, ty
            if layout_id in ('pip_tl', 'pip_bl', 'split_left'):
                start_x = round(-w * 0.75, 2)
            elif layout_id in ('pip_tr', 'pip_br', 'split_right'):
                start_x = round(w * 0.75, 2)
            elif layout_id == 'split_top':
                start_y = round(-h * 0.75, 2)
            else:
                start_y = round(h * 0.75, 2)
            whip = format_bezier_interpolation(0.16, 1.0, 0.30, 1.0)
            keys = [
                ClipMotionKeyframe(frame=0, x=start_x, y=start_y, scale=scale, opacity=0.0, interpolation=whip),
                ClipMotionKeyframe(frame=in_frames, x=tx, y=ty, scale=scale, opacity=op, interpolation='linear'),
            ]
            if in_frames < dur - 1:
                keys.append(ClipMotionKeyframe(frame=dur - 1, x=tx, y=ty, scale=scale, opacity=op, interpolation='linear'))
        elif entrance == 'pop_in':
            elastic = format_bezier_interpolation(0.34, 1.45, 0.64, 1.0)
            keys = [
                ClipMotionKeyframe(frame=0, x=tx, y=ty, scale=0.12, opacity=0.0, interpolation=elastic),
                ClipMotionKeyframe(frame=in_frames, x=tx, y=ty, scale=scale, opacity=op, interpolation='linear'),
            ]
            if in_frames < dur - 1:
                keys.append(ClipMotionKeyframe(frame=dur - 1, x=tx, y=ty, scale=scale, opacity=op, interpolation='linear'))
        validate_motion_keyframes(keys)

    return PipLayoutPlan(transform=transform, composite=composite, motion_keyframes=keys)
