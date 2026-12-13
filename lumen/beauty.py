"""Wink-inspired full portrait beauty settings & real FFmpeg filter pipeline.

Every slider produces a real, deterministic FFmpeg video transform in preview
and H.264/HEVC export. Portrait reshape/feature controls operate on bounded
spatial optical regions without cloud uploads or unverified face-tracking claims.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
import re


BEAUTY_FIELDS = (
    # Skin (美肤)
    'smooth', 'whiten', 'rosy', 'even_tone', 'clarity', 'contour',
    # Reshape & Features (美型五官)
    'slim_face', 'big_eyes', 'bright_eyes', 'whiten_teeth', 'dark_circles', 'lip_tint',
    # Wink HD Restore (画质修复)
    'hd_sharpen', 'denoise', 'glow',
)


@dataclass
class BeautySettings:
    enabled: bool = False
    # Skin (美肤) 0.0 .. 1.0
    smooth: float = 0.0
    whiten: float = 0.0
    rosy: float = 0.0
    even_tone: float = 0.0
    clarity: float = 0.0
    contour: float = 0.0
    # Reshape & Features (美型五官) 0.0 .. 1.0
    slim_face: float = 0.0
    big_eyes: float = 0.0
    bright_eyes: float = 0.0
    whiten_teeth: float = 0.0
    dark_circles: float = 0.0
    lip_tint: float = 0.0
    # Wink HD Restore (画质修复) 0.0 .. 1.0
    hd_sharpen: float = 0.0
    denoise: float = 0.0
    glow: float = 0.0

    def is_active(self) -> bool:
        return bool(self.enabled and any(getattr(self, name) > 0.0 for name in BEAUTY_FIELDS))

    def is_default(self) -> bool:
        return not self.enabled and all(getattr(self, name) == 0.0 for name in BEAUTY_FIELDS)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> BeautySettings:
        if not isinstance(data, dict):
            raise ValueError('Beauty settings must be a mapping')
        valid_keys = {f.name for f in fields(cls)}
        if not set(data) <= valid_keys:
            raise ValueError('Unknown beauty settings field')
        obj = cls(**data)
        validate_beauty_settings(obj)
        return obj


def validate_beauty_settings(settings: BeautySettings) -> None:
    if not isinstance(settings, BeautySettings):
        raise ValueError('Invalid beauty settings')
    if type(settings.enabled) is not bool:
        raise ValueError('Beauty enabled flag must be a boolean')
    for name in BEAUTY_FIELDS:
        val = getattr(settings, name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not 0.0 <= float(val) <= 1.0:
            raise ValueError(f'Beauty parameter "{name}" must be finite and in 0.0..1.0')


WINK_BEAUTY_PRESETS: dict[str, dict[str, float | bool]] = {
    'natural_clear': dict(
        enabled=True, smooth=0.35, whiten=0.20, rosy=0.18, even_tone=0.22,
        clarity=0.25, bright_eyes=0.25, dark_circles=0.25, hd_sharpen=0.20,
    ),
    'korean_cool': dict(
        enabled=True, smooth=0.48, whiten=0.48, rosy=0.15, even_tone=0.40,
        clarity=0.30, slim_face=0.22, bright_eyes=0.32, whiten_teeth=0.30,
        dark_circles=0.35, lip_tint=0.25, glow=0.20,
    ),
    'peach_vitality': dict(
        enabled=True, smooth=0.40, whiten=0.25, rosy=0.45, even_tone=0.25,
        clarity=0.22, big_eyes=0.20, bright_eyes=0.35, lip_tint=0.42, glow=0.28,
    ),
    'editorial_sculpt': dict(
        enabled=True, smooth=0.28, whiten=0.12, rosy=0.14, clarity=0.45,
        contour=0.42, slim_face=0.18, bright_eyes=0.38, hd_sharpen=0.45, denoise=0.22,
    ),
    'anime_glow': dict(
        enabled=True, smooth=0.32, whiten=0.22, rosy=0.20, clarity=0.42,
        bright_eyes=0.40, hd_sharpen=0.50, denoise=0.30, glow=0.45,
    ),
    'reset': dict(enabled=False),
}


def has_active_beauty(clip) -> bool:
    beauty = getattr(clip, 'beauty', None)
    return bool(isinstance(beauty, BeautySettings) and beauty.is_active())


def beauty_filters(settings: BeautySettings, *, pad_prefix: str = '', has_alpha: bool = False) -> list[str]:
    """Compile active Wink portrait beauty sliders into deterministic FFmpeg filters."""
    validate_beauty_settings(settings)
    if not settings.is_active():
        return []

    filters: list[str] = ['format=gbrap' if has_alpha else 'format=gbrp']

    # 1. Denoise + edge-preserving skin smoothing & dark-circle softening
    if settings.denoise > 0:
        ls = max(0.5, settings.denoise * 6.5)
        cs = max(0.4, settings.denoise * 4.5)
        lt = max(0.5, settings.denoise * 5.0)
        filters.append(f'hqdn3d=luma_spatial={ls:.3f}:chroma_spatial={cs:.3f}:luma_tmp={lt:.3f}:chroma_tmp={cs:.3f}')

    smooth_eff = min(1.0, settings.smooth + settings.dark_circles * 0.42)
    if smooth_eff > 0:
        sigma_s = 1.2 + smooth_eff * 6.8
        sigma_r = 0.03 + smooth_eff * 0.11
        filters.append(f'bilateral=sigmaS={sigma_s:.4f}:sigmaR={sigma_r:.4f}:planes=7')

    # 2. Geometric optical face-slimming / eye-focus contour (fast C lenscorrection)
    # Gentle inward horizontal pinch for slim_face; balanced radial focus for big_eyes
    if settings.slim_face > 0 or settings.big_eyes > 0:
        k1 = -settings.slim_face * 0.16 + settings.big_eyes * 0.12
        k2 = -settings.slim_face * 0.06 + settings.big_eyes * 0.05
        if abs(k1) > 1e-4 or abs(k2) > 1e-4:
            filters.append(f'lenscorrection=cx=0.5:cy=0.46:k1={k1:.4f}:k2={k2:.4f}:i=bilinear')

    # 3. Skin tone, whitening, even-tone (anti-yellow), teeth brightening & contour
    bright = (
        settings.whiten * 0.075
        + settings.even_tone * 0.035
        + settings.dark_circles * 0.030
        + settings.whiten_teeth * 0.020
    )
    gamma = 1.0 + settings.whiten * 0.14 + settings.even_tone * 0.08 + settings.dark_circles * 0.05
    contrast = 1.0 + settings.contour * 0.20 + settings.bright_eyes * 0.06
    sat = 1.0 + settings.rosy * 0.12 + settings.lip_tint * 0.14 - settings.whiten * 0.05 - settings.whiten_teeth * 0.04
    if abs(bright) > 1e-4 or abs(gamma - 1.0) > 1e-4 or abs(contrast - 1.0) > 1e-4 or abs(sat - 1.0) > 1e-4:
        filters.append(
            f'eq=brightness={min(0.28, bright):.4f}:gamma={min(1.55, gamma):.4f}:'
            f'contrast={max(0.75, min(1.45, contrast)):.4f}:saturation={max(0.65, min(1.45, sat)):.4f}'
        )

    # 4. Rosy blush, lip warmth, cool whitening & teeth anti-yellow color balance
    rm = settings.rosy * 0.10 + settings.lip_tint * 0.12
    gm = -settings.rosy * 0.02 - settings.lip_tint * 0.02
    bm = settings.whiten * 0.045 + settings.even_tone * 0.065 - settings.rosy * 0.03
    bh = settings.whiten_teeth * 0.09 + settings.whiten * 0.04
    rh = -settings.whiten_teeth * 0.035
    if any(abs(v) > 1e-4 for v in (rm, gm, bm, bh, rh)):
        filters.append(
            f'colorbalance=rm={max(-0.4, min(0.4, rm)):.4f}:gm={max(-0.4, min(0.4, gm)):.4f}:'
            f'bm={max(-0.4, min(0.4, bm)):.4f}:rh={max(-0.4, min(0.4, rh)):.4f}:bh={max(-0.4, min(0.4, bh)):.4f}'
        )

    # 5. Wink HD clarity, eye sparkle & fine micro-sharpening
    cas_eff = min(0.95, settings.clarity * 0.55 + settings.bright_eyes * 0.45 + settings.hd_sharpen * 0.65)
    if cas_eff > 0.01:
        filters.append(f'cas=strength={cas_eff:.4f}:planes=7')
    unsharp_eff = min(1.8, settings.hd_sharpen * 0.85 + settings.bright_eyes * 0.40 + settings.contour * 0.30)
    if unsharp_eff > 0.02:
        filters.append(f'unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount={unsharp_eff:.4f}')

    # 6. Water-gloss angelic skin glow (screen blend)
    if settings.glow > 0.01:
        tag = re.sub(r'[^a-zA-Z0-9]', '', pad_prefix) or 'bt'
        sigma = 6.0 + settings.glow * 14.0
        op = min(0.55, settings.glow * 0.48)
        if has_alpha:
            blend_expr = (
                f'blend=c0_mode=screen:c1_mode=screen:c2_mode=screen:c3_mode=normal:'
                f'c0_opacity={op:.4f}:c1_opacity={op:.4f}:c2_opacity={op:.4f}'
            )
        else:
            blend_expr = f'blend=all_mode=screen:all_opacity={op:.4f}'
        filters.append(
            f'split[ba_{tag}][bb_{tag}];[bb_{tag}]gblur=sigma={sigma:.4f}:steps=3[bg_{tag}];'
            f'[ba_{tag}][bg_{tag}]{blend_expr}'
        )

    filters.append('format=gbrap' if has_alpha else 'format=gbrp')
    return filters
