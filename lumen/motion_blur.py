"""Shutter-Angle Motion Blur (0°–360°) filter compiler for natural cinematic motion trails."""
from __future__ import annotations

import math


SHUTTER_ANGLE_PRESETS = (0.0, 90.0, 180.0, 270.0, 360.0)


def validate_motion_blur_shutter(angle_deg: float) -> float:
    if isinstance(angle_deg, bool) or not isinstance(angle_deg, (int, float)) or not math.isfinite(angle_deg):
        raise ValueError('Motion blur shutter angle must be finite in 0..360 degrees.')
    val = float(angle_deg)
    if not 0.0 <= val <= 360.0:
        raise ValueError('Motion blur shutter angle must be in 0..360 degrees.')
    return val


def motion_blur_filters(shutter_angle_deg: float) -> list[str]:
    """Compile shutter-angle motion blur into deterministic FFmpeg temporal blending filters."""
    angle = validate_motion_blur_shutter(shutter_angle_deg)
    if angle < 5.0:
        return []
    # Map shutter angle [5°..360°] into temporal mix window (3..7 frames) with Gaussian decay weights
    frames = 3 if angle <= 120.0 else (5 if angle <= 240.0 else 7)
    strength = min(1.0, angle / 360.0)
    center = frames // 2
    weights = []
    for i in range(frames):
        d = abs(i - center)
        w = 1.0 if d == 0 else max(0.08, strength * math.exp(-0.75 * d))
        weights.append(f'{w:.3f}')
    return [f"tmix=frames={frames}:weights='{' '.join(weights)}'"]
