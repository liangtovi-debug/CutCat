"""Piecewise curve speed ramping built on CutCat's exact rational ClipTimeMap.

Curves are defined over normalized source progress u in [0, 1] with control
speeds in [0.25, 4.0]. Smooth cosine interpolation samples the curve into N
contiguous exact-rational segments so audio pitch-preserving atempo and video
frame boundaries remain bit-exact with zero project schema changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Sequence

from .timing import (
    ClipTimeMap,
    MAX_SPEED,
    MIN_SPEED,
    duration_frames,
    validate_source_position,
)


MIN_RAMP_SEGMENTS = 3
MAX_RAMP_SEGMENTS = 12
DEFAULT_RAMP_SEGMENTS = 7
MIN_RAMP_SOURCE_FRAMES = 6


@dataclass(frozen=True)
class SpeedRampPreset:
    key: str
    title: str
    description: str
    points: tuple[tuple[float, float], ...]
    default_segments: int = DEFAULT_RAMP_SEGMENTS


SPEED_RAMP_PRESETS: tuple[SpeedRampPreset, ...] = (
    SpeedRampPreset(
        key='hero_moment',
        title='Hero Moment',
        description='Fast rush-in, dramatic slow-motion peak in the middle, fast rush-out.',
        points=((0.0, 2.5), (0.25, 1.5), (0.5, 0.375), (0.75, 1.5), (1.0, 2.5)),
        default_segments=7,
    ),
    SpeedRampPreset(
        key='bullet_time',
        title='Bullet Time',
        description='Smoothly dives into ultra-slow 0.25× and returns to normal speed.',
        points=((0.0, 1.0), (0.25, 0.5), (0.5, 0.25), (0.75, 0.5), (1.0, 1.0)),
        default_segments=7,
    ),
    SpeedRampPreset(
        key='montage_jump',
        title='Montage Beat',
        description='Rhythmic fast-slow-fast-slow wave designed for AMV beat cuts.',
        points=((0.0, 3.0), (0.25, 0.5), (0.5, 2.5), (0.75, 0.5), (1.0, 3.0)),
        default_segments=9,
    ),
    SpeedRampPreset(
        key='flash_in',
        title='Flash In',
        description='High-speed entry decelerating smoothly into cinematic slow motion.',
        points=((0.0, 3.5), (0.25, 2.0), (0.5, 1.0), (0.75, 0.625), (1.0, 0.5)),
        default_segments=7,
    ),
    SpeedRampPreset(
        key='ramp_up',
        title='Ramp Up',
        description='Gradual acceleration from slow anticipation to explosive speed.',
        points=((0.0, 0.5), (0.25, 0.75), (0.5, 1.25), (0.75, 2.0), (1.0, 3.5)),
        default_segments=7,
    ),
    SpeedRampPreset(
        key='ramp_down',
        title='Ramp Down',
        description='Smooth cinematic brake from fast motion into slow motion.',
        points=((0.0, 3.0), (0.25, 2.0), (0.5, 1.0), (0.75, 0.5), (1.0, 0.375)),
        default_segments=7,
    ),
)


PRESETS_BY_KEY: dict[str, SpeedRampPreset] = {p.key: p for p in SPEED_RAMP_PRESETS}


@dataclass(frozen=True)
class SpeedRampSegment:
    index: int
    start: int
    duration: int
    time_map: ClipTimeMap


@dataclass(frozen=True)
class SpeedRampPlan:
    clip_id: str
    segments: tuple[SpeedRampSegment, ...]
    original_duration: int
    new_duration: int
    delta_frames: int


def normalize_curve_points(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Validate and sort (u, speed) curve control points into canonical bounds."""
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError('Speed ramp curve requires at least two control points')
    cleaned: list[tuple[float, float]] = []
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('Invalid speed ramp control point')
        u, speed = float(item[0]), float(item[1])
        if not (math.isfinite(u) and math.isfinite(speed)):
            raise ValueError('Speed ramp control point must be finite')
        u = max(0.0, min(1.0, u))
        speed = max(float(MIN_SPEED), min(float(MAX_SPEED), speed))
        cleaned.append((u, speed))
    cleaned.sort(key=lambda pair: pair[0])
    # Anchor endpoints to [0.0, 1.0] so the full source span is always covered.
    if cleaned[0][0] > 0.0:
        cleaned[0] = (0.0, cleaned[0][1])
    if cleaned[-1][0] < 1.0:
        cleaned[-1] = (1.0, cleaned[-1][1])
    return tuple(cleaned)


def evaluate_speed_curve(points: Sequence[tuple[float, float]], u: float) -> float:
    """Monotone cosine-eased interpolation between sorted (u, speed) control points."""
    pts = normalize_curve_points(points)
    u = max(0.0, min(1.0, float(u)))
    if u <= pts[0][0]:
        return pts[0][1]
    if u >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        u0, s0 = pts[i]
        u1, s1 = pts[i + 1]
        if u0 <= u <= u1:
            span = u1 - u0
            if span <= 1e-9:
                return s1
            t = (u - u0) / span
            # Smooth cosine ease: zero derivative at every control node, no overshoot.
            eased = 0.5 * (1.0 - math.cos(math.pi * t))
            return s0 + (s1 - s0) * eased
    return pts[-1][1]


def quantize_ramp_speed(speed: float) -> Fraction:
    """Quantize a float speed to an exact 1/8-step Fraction within [1/4, 4]."""
    clamped = max(float(MIN_SPEED), min(float(MAX_SPEED), float(speed)))
    steps = max(2, min(32, int(round(clamped * 8))))
    return Fraction(steps, 8)


def _snap_source_boundary(value: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    """Keep rational denominators compact and strictly inside (lo, hi)."""
    if value.denominator <= 1000:
        return validate_source_position(value)
    snapped = Fraction(round(value * 1000), 1000)
    if snapped <= lo:
        snapped = lo + Fraction(1, 1000)
    if snapped >= hi:
        snapped = hi - Fraction(1, 1000)
    if not (lo < snapped < hi):
        snapped = (lo + hi) / 2
    return validate_source_position(snapped)


def plan_speed_ramp(
    clip,
    points: Sequence[tuple[float, float]] | str,
    *,
    segments: int = DEFAULT_RAMP_SEGMENTS,
) -> SpeedRampPlan:
    """Compute a contiguous, exact-rational multi-segment speed ramp for a clip."""
    if isinstance(points, str):
        if points not in PRESETS_BY_KEY:
            raise ValueError('Unknown speed ramp preset')
        preset = PRESETS_BY_KEY[points]
        pts = preset.points
        if segments is None:
            segments = preset.default_segments
    else:
        pts = normalize_curve_points(points)
    if type(segments) is not int or not MIN_RAMP_SEGMENTS <= segments <= MAX_RAMP_SEGMENTS:
        raise ValueError('Speed ramp segment count must be between 3 and 12')

    mapping = clip.timing
    span = mapping.source_out - mapping.source_in
    if span < MIN_RAMP_SOURCE_FRAMES:
        raise ValueError('Clip is too short for a speed ramp (minimum 6 source frames)')

    # Automatically cap effective segment count if the source span is short so
    # each segment retains at least 2 source frames.
    max_feasible = max(MIN_RAMP_SEGMENTS, int(span // 2))
    count = min(segments, max_feasible)

    boundaries: list[Fraction] = [mapping.source_in]
    for k in range(1, count):
        raw = mapping.source_in + span * Fraction(k, count)
        boundaries.append(_snap_source_boundary(raw, boundaries[-1], mapping.source_out))
    boundaries.append(mapping.source_out)

    built: list[SpeedRampSegment] = []
    cursor = clip.start
    for k in range(count):
        u_mid = (k + 0.5) / count
        rate = quantize_ramp_speed(evaluate_speed_curve(pts, u_mid))
        seg_map = ClipTimeMap(boundaries[k], boundaries[k + 1], rate)
        seg_dur = duration_frames(seg_map)
        built.append(SpeedRampSegment(k, cursor, seg_dur, seg_map))
        cursor += seg_dur

    new_total = cursor - clip.start
    return SpeedRampPlan(
        clip_id=clip.id,
        segments=tuple(built),
        original_duration=clip.duration,
        new_duration=new_total,
        delta_frames=new_total - clip.duration,
    )


def sample_curve_polyline(points: Sequence[tuple[float, float]], samples: int = 80) -> list[tuple[float, float]]:
    """Sample smooth (u, speed) points for UI curve preview rendering."""
    pts = normalize_curve_points(points)
    steps = max(8, int(samples))
    return [(i / steps, evaluate_speed_curve(pts, i / steps)) for i in range(steps + 1)]
