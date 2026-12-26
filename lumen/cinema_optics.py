"""Cinema Optics & Physical Film Finishing Engine (Halation, Lens Defish, Chromatic Aberration, Flare, Deflicker).

Runs directly on float32 RGB frames inside the non-destructive grading pipeline
(both live preview and 8-bit / 10-bit ProRes / HEVC delivery), plus FFmpeg
temporal deflicker compilation. Default settings are strict no-ops and omitted
from saved `.lumen` JSON.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from typing import Any

import cv2
import numpy as np


@dataclass
class CinemaOpticsSettings:
    enabled: bool = False
    halation_amount: float = 0.0        # 0.0 .. 1.0 (red-orange film highlight bloom)
    halation_threshold: float = 0.78    # 0.4 .. 0.98
    halation_radius: float = 14.0       # 2.0 .. 48.0 px
    lens_k1: float = 0.0                # -0.5 .. +0.5 (barrel/pincushion distortion correction)
    lens_k2: float = 0.0                # -0.3 .. +0.3
    chromatic_aberration: float = 0.0   # 0.0 .. 1.0 (radial R/B edge fringe)
    anamorphic_flare: float = 0.0       # 0.0 .. 1.0 (horizontal cyan/amber cinema streak)
    deflicker_strength: float = 0.0     # 0.0 .. 1.0 (FFmpeg temporal luminance deflicker)

    def __post_init__(self):
        validate_cinema_optics(self)

    def is_default(self) -> bool:
        return (
            not self.enabled
            and self.halation_amount == 0.0
            and self.halation_threshold == 0.78
            and self.halation_radius == 14.0
            and self.lens_k1 == 0.0
            and self.lens_k2 == 0.0
            and self.chromatic_aberration == 0.0
            and self.anamorphic_flare == 0.0
            and self.deflicker_strength == 0.0
        )

    def has_spatial_effect(self) -> bool:
        return self.enabled and (
            self.halation_amount > 1e-4
            or abs(self.lens_k1) > 1e-4
            or abs(self.lens_k2) > 1e-4
            or self.chromatic_aberration > 1e-4
            or self.anamorphic_flare > 1e-4
        )

    def to_dict(self) -> dict[str, Any]:
        validate_cinema_optics(self)
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CinemaOpticsSettings:
        if not isinstance(data, dict):
            raise ValueError('Cinema optics settings must be a mapping')
        valid = {f.name for f in fields(cls)}
        if not set(data) <= valid:
            raise ValueError('Unknown cinema optics field')
        return cls(**data)


def validate_cinema_optics(opt: CinemaOpticsSettings) -> None:
    if not isinstance(opt, CinemaOpticsSettings):
        raise ValueError('Invalid cinema optics settings')
    if type(opt.enabled) is not bool:
        raise ValueError('Cinema optics enabled must be a boolean')
    bounds = (
        ('halation_amount', 0.0, 1.0),
        ('halation_threshold', 0.4, 0.98),
        ('halation_radius', 2.0, 48.0),
        ('lens_k1', -0.5, 0.5),
        ('lens_k2', -0.3, 0.3),
        ('chromatic_aberration', 0.0, 1.0),
        ('anamorphic_flare', 0.0, 1.0),
        ('deflicker_strength', 0.0, 1.0),
    )
    for name, lo, hi in bounds:
        val = getattr(opt, name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= float(val) <= hi:
            raise ValueError(f'Cinema optics "{name}" must be finite and in {lo}..{hi}')


def has_active_optics(clip) -> bool:
    opt = getattr(clip, 'optics', None)
    return isinstance(opt, CinemaOpticsSettings) and opt.enabled and (
        opt.has_spatial_effect() or opt.deflicker_strength > 1e-4
    )


def apply_cinema_optics_rgb(rgb_f32: np.ndarray, opt: CinemaOpticsSettings | None) -> np.ndarray:
    """Apply physical film halation, lens undistort, chromatic aberration & anamorphic flare on float32 RGB [0,1]."""
    if opt is None or not opt.has_spatial_effect():
        return rgb_f32
    x = np.asarray(rgb_f32, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != 3:
        return x
    h, w = x.shape[:2]
    out = x.copy()

    # 1. Optical Lens Distortion Correction (radial barrel / pincushion undistort)
    if abs(opt.lens_k1) > 1e-4 or abs(opt.lens_k2) > 1e-4:
        f_len = float(max(w, h))
        cam = np.array([[f_len, 0.0, w * 0.5], [0.0, f_len, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([float(opt.lens_k1), float(opt.lens_k2), 0.0, 0.0, 0.0], dtype=np.float64)
        out = cv2.undistort(out, cam, dist).astype(np.float32)

    # 2. Radial Optical Chromatic Aberration (subtle red outward / blue inward dispersion)
    if opt.chromatic_aberration > 1e-4:
        ca = float(opt.chromatic_aberration) * 0.014
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.5
        dx, dy = xx - cx, yy - cy
        r2 = ((dx / max(1.0, cx)) ** 2 + (dy / max(1.0, cy)) ** 2)
        r_map_x = (cx + dx * (1.0 - ca * r2)).astype(np.float32)
        r_map_y = (cy + dy * (1.0 - ca * r2)).astype(np.float32)
        b_map_x = (cx + dx * (1.0 + ca * r2)).astype(np.float32)
        b_map_y = (cy + dy * (1.0 + ca * r2)).astype(np.float32)
        out[:, :, 0] = cv2.remap(out[:, :, 0], r_map_x, r_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[:, :, 2] = cv2.remap(out[:, :, 2], b_map_x, b_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 3. Physical 35mm Red-Orange Film Halation Bloom
    if opt.halation_amount > 1e-4:
        luma = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
        thresh = float(opt.halation_threshold)
        bright = np.clip((luma - thresh) / max(0.02, 1.0 - thresh), 0.0, 1.0)
        scale_r = max(1.0, float(opt.halation_radius) * (w / 1280.0))
        sigma_core = max(0.8, scale_r * 0.45)
        sigma_wide = max(2.0, scale_r * 1.35)
        glow_core = cv2.GaussianBlur(bright, (0, 0), sigmaX=sigma_core, sigmaY=sigma_core)
        glow_wide = cv2.GaussianBlur(bright, (0, 0), sigmaX=sigma_wide, sigmaY=sigma_wide)
        glow = (glow_core * 0.55 + glow_wide * 0.45) * float(opt.halation_amount)
        # Authentic film emulsion backscatter scatters red strongly, green softly, blue minimally
        halo = np.stack([glow * 1.15, glow * 0.34, glow * 0.08], axis=-1).astype(np.float32)
        # Screen blend keeps blacks clean and prevents harsh clipping
        out = 1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * (1.0 - np.clip(halo, 0.0, 1.0))

    # 4. Anamorphic Horizontal Streak Lens Flare
    if opt.anamorphic_flare > 1e-4:
        luma = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
        hot = np.clip((luma - 0.82) / 0.18, 0.0, 1.0)
        sx = max(8.0, w * 0.08 * (0.4 + float(opt.anamorphic_flare)))
        streak = cv2.GaussianBlur(hot, (0, 0), sigmaX=sx, sigmaY=1.4)
        streak *= float(opt.anamorphic_flare) * 0.85
        # Subtle cyan-blue cinema streak tint
        flare_rgb = np.stack([streak * 0.32, streak * 0.78, streak * 1.15], axis=-1).astype(np.float32)
        out = np.clip(out + flare_rgb * (1.0 - np.clip(out, 0.0, 1.0)), 0.0, 1.0)

    return out.astype(np.float32, copy=False)


def deflicker_filters(opt: CinemaOpticsSettings | None) -> list[str]:
    """Compile FFmpeg temporal luminance deflicker filter when enabled."""
    if opt is None or not opt.enabled or float(opt.deflicker_strength) < 0.05:
        return []
    # Map strength 0.05..1.0 -> window size 3..15 frames
    win = max(3, min(15, int(round(3 + float(opt.deflicker_strength) * 12))))
    return [f'deflicker=mode=pm:size={win}']
