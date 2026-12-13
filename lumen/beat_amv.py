"""Beat-synced AMV auto-cut & Cubic-Bezier rhythm motion generator.

Pure, deterministic helpers built directly on ClipMotionKeyframe and the
Round 60 Cubic-Bezier interpolation vocabulary ('bezier(x1,y1,x2,y2)').
Zero project schema changes; every generated clip can be inspected or refined
in the interactive Bezier Curve Editor and exported cleanly via RenderEngine.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

from uuid import uuid4

from .timeline_markers import is_auto_beat_marker
from .clip_motion import (
    ClipMotionKeyframe,
    format_bezier_interpolation,
    validate_motion_keyframes,
)

AMV_MOTION_STYLES = (
    'none',
    'zoom_punch',
    'whip_pan',
    'elastic_bounce',
    'cinematic_breath',
)

AMV_FX_STYLES = (
    'none',
    'rgb_pulse',
    'cinema_grain',
    'amv_pro',
    'portrait_glow',
)

# Representative Bezier control points shown in the dialog curve preview
AMV_STYLE_CURVES: dict[str, tuple[float, float, float, float]] = {
    'zoom_punch': (0.16, 1.0, 0.30, 1.0),       # Expo Whip
    'whip_pan': (0.20, 1.0, 0.22, 1.0),         # Snap Punch
    'elastic_bounce': (0.34, 1.45, 0.64, 1.0),  # Elastic Overshoot
    'cinematic_breath': (0.42, 0.0, 0.58, 1.0), # Smooth Ease-In-Out
}

_BPM_RE = re.compile(r'~?\s*(\d+(?:\.\d+)?)\s*BPM', re.IGNORECASE)


def extract_beat_marker_frames(
    project, *, soundtrack_clip_id: str | None = None, legacy_only: bool = False,
) -> tuple[list[int], float | None]:
    """Collect generated points, optionally for exactly one soundtrack or legacy set."""
    frames: set[int] = set()
    bpm: float | None = None
    for marker in getattr(project, 'timeline_markers', ()):
        if not is_auto_beat_marker(marker):
            continue
        owner = marker.soundtrack_clip_id
        if (legacy_only and owner is not None
                or soundtrack_clip_id is not None and owner != soundtrack_clip_id):
            continue
        frames.add(int(marker.start_frame))
        if bpm is None:
            for field in (getattr(marker, 'comment', ''), getattr(marker, 'name', '')):
                match = _BPM_RE.search(str(field))
                if match:
                    try:
                        val = float(match.group(1))
                        if math.isfinite(val) and val > 0:
                            bpm = val
                            break
                    except ValueError:
                        pass
    return sorted(frames), bpm


def select_beat_cut_frames(
    beat_frames: Iterable[int],
    clip_start: int,
    clip_end: int,
    *,
    cadence: int = 1,
    min_segment_frames: int = 6,
) -> list[int]:
    """Choose musically spaced cut frames strictly inside (clip_start, clip_end).

    ``cadence`` picks every Nth beat (1 = every beat, 2 = every 2 beats, 4 = every 4).
    ``min_segment_frames`` prevents micro-sliver clips that cannot hold motion.
    """
    if cadence <= 0:
        return []
    min_gap = max(2, int(min_segment_frames))
    inside = sorted({int(f) for f in beat_frames if clip_start < int(f) < clip_end})
    if not inside:
        return []
    stepped = inside[::int(cadence)]
    selected: list[int] = []
    last = int(clip_start)
    for frame in stepped:
        if frame - last >= min_gap and int(clip_end) - frame >= min_gap:
            selected.append(frame)
            last = frame
    return selected


def build_amv_motion_keyframes(
    duration: int,
    *,
    style: str,
    intensity: float = 1.0,
    clip_index: int = 0,
    canvas_width: int = 1280,
) -> list[ClipMotionKeyframe]:
    """Generate validated Cubic-Bezier ClipMotionKeyframes for one beat-cut segment."""
    if style not in AMV_MOTION_STYLES:
        raise ValueError(f'Unsupported AMV motion style: {style}')
    if style == 'none' or int(duration) < 2:
        return []
    dur = int(duration)
    power = max(0.25, min(1.5, float(intensity)))
    last_frame = dur - 1

    if style == 'zoom_punch':
        # Explosive beat-hit zoom punch that whips back cleanly with expo_whip,
        # followed by a subtle forward drift to keep the shot alive.
        punch_scale = round(min(1.35, 1.0 + 0.14 * power), 4)
        drift_scale = round(min(1.12, 1.0 + 0.03 * power), 4)
        whip = format_bezier_interpolation(*AMV_STYLE_CURVES['zoom_punch'])
        smooth = format_bezier_interpolation(0.25, 0.1, 0.25, 1.0)
        settle = min(last_frame, max(2, int(round(dur * 0.38))))
        if settle >= last_frame:
            keys = [
                ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=punch_scale, opacity=1.0, interpolation=whip),
                ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
            ]
        else:
            keys = [
                ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=punch_scale, opacity=1.0, interpolation=whip),
                ClipMotionKeyframe(frame=settle, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation=smooth),
                ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=drift_scale, opacity=1.0, interpolation='linear'),
            ]
    elif style == 'whip_pan':
        # Alternating horizontal whip-in with overscan scale so edges never expose black bars.
        direction = 1.0 if (clip_index % 2 == 0) else -1.0
        overscan = round(min(1.32, 1.0 + 0.14 * power), 4)
        max_safe_shift = max(12.0, float(canvas_width) * (overscan - 1.0) * 0.45)
        shift_x = round(direction * min(float(canvas_width) * 0.065 * power, max_safe_shift), 2)
        snap = format_bezier_interpolation(*AMV_STYLE_CURVES['whip_pan'])
        settle = min(last_frame, max(2, int(round(dur * 0.34))))
        if settle >= last_frame:
            keys = [
                ClipMotionKeyframe(frame=0, x=shift_x, y=0.0, scale=overscan, opacity=1.0, interpolation=snap),
                ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=overscan, opacity=1.0, interpolation='linear'),
            ]
        else:
            keys = [
                ClipMotionKeyframe(frame=0, x=shift_x, y=0.0, scale=overscan, opacity=1.0, interpolation=snap),
                ClipMotionKeyframe(frame=settle, x=0.0, y=0.0, scale=round(1.0 + 0.03 * power, 4), opacity=1.0, interpolation='linear'),
                ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
            ]
    elif style == 'elastic_bounce':
        # Playful AMV beat bounce using cubic-bezier elastic overshoot.
        bounce_scale = round(min(1.35, 1.0 + 0.15 * power), 4)
        elastic = format_bezier_interpolation(*AMV_STYLE_CURVES['elastic_bounce'])
        settle = min(last_frame, max(3, int(round(dur * 0.48))))
        if settle >= last_frame:
            keys = [
                ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=bounce_scale, opacity=1.0, interpolation=elastic),
                ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
            ]
        else:
            keys = [
                ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=bounce_scale, opacity=1.0, interpolation=elastic),
                ClipMotionKeyframe(frame=settle, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
                ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
            ]
    else:  # cinematic_breath
        # Alternating smooth push-in / pull-out across each beat phrase.
        high = round(min(1.18, 1.0 + 0.08 * power), 4)
        ease = format_bezier_interpolation(*AMV_STYLE_CURVES['cinematic_breath'])
        start_s, end_s = (1.0, high) if (clip_index % 2 == 0) else (high, 1.0)
        keys = [
            ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=start_s, opacity=1.0, interpolation=ease),
            ClipMotionKeyframe(frame=last_frame, x=0.0, y=0.0, scale=end_s, opacity=1.0, interpolation='linear'),
        ]

    validate_motion_keyframes(keys)
    return keys


def build_amv_clip_effects(
    *,
    fx_style: str,
    intensity: float = 1.0,
    clip_index: int = 0,
) -> list:
    """Return ordered ClipEffect entries for one beat-cut AMV segment."""
    from .model import ClipEffect

    if fx_style not in AMV_FX_STYLES:
        raise ValueError(f'Unsupported AMV FX style: {fx_style}')
    if fx_style == 'none':
        return []
    power = max(0.25, min(1.5, float(intensity)))
    effects: list[ClipEffect] = []
    if fx_style == 'rgb_pulse':
        if clip_index % 2 == 1:
            effects.append(ClipEffect(
                id=uuid4().hex, kind='rgb_split',
                amount=round(min(0.65, 0.24 * power), 3),
                enabled=True, radius=1.10, feather=1.0,
            ))
    elif fx_style == 'cinema_grain':
        effects.append(ClipEffect(
            id=uuid4().hex, kind='film_grain',
            amount=round(min(0.55, 0.24 * power), 3),
            enabled=True, radius=0.85, feather=1.10,
        ))
    elif fx_style == 'amv_pro':
        effects.append(ClipEffect(
            id=uuid4().hex, kind='film_grain',
            amount=round(min(0.45, 0.20 * power), 3),
            enabled=True, radius=0.85, feather=1.10,
        ))
        if clip_index % 2 == 1:
            effects.append(ClipEffect(
                id=uuid4().hex, kind='rgb_split',
                amount=round(min(0.60, 0.22 * power), 3),
                enabled=True, radius=1.10, feather=1.0,
            ))
    elif fx_style == 'portrait_glow':
        effects.append(ClipEffect(
            id=uuid4().hex, kind='portrait_soften',
            amount=round(min(0.75, 0.40 * power), 3),
            enabled=True, radius=1.05, feather=1.15,
        ))
    return effects
