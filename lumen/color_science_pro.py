"""Next-Gen Pro Color Science, 8-Band Selective HSL, 6-Channel Curves, Dark-Channel Dehaze & Clarity.

100% clean-room original implementations based on published computer-vision & color-science literature:
- Highlight-safe perceptual tone & shoulder roll-off (prevents harsh specular clipping)
- Dark-Channel Prior Dehaze & Backlight Shadow Rescue with Fast Guided Box Filter (He et al. 2009)
- Multi-Scale Laplacian Micro-Contrast Clarity (Burt-Adelson pyramid with edge-halo guard)
- 8-Band Selective HSL Mixer (Red/Orange/Yellow/Green/Cyan/Blue/Purple/Magenta, raised-cosine windows)
- 6-Channel Color Curves (Hue->Hue, Hue->Sat, Hue->Lum, Lum->Sat, Sat->Sat, Sat->Lum)
- Dual-Tone Luminance-Weighted Organic Film Grain (separate shadow vs highlight grain)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


# 8 standard chromatic anchor centers (degrees on 0..360 HSV wheel) and half-widths
HSL_BANDS_8: tuple[tuple[str, str, float, float], ...] = (
    ('red', 'Red', 0.0, 28.0),
    ('orange', 'Orange', 30.0, 24.0),
    ('yellow', 'Yellow', 60.0, 26.0),
    ('green', 'Green', 120.0, 42.0),
    ('cyan', 'Cyan', 180.0, 32.0),
    ('blue', 'Blue', 225.0, 36.0),
    ('purple', 'Purple', 278.0, 32.0),
    ('magenta', 'Magenta', 322.0, 28.0),
)


@dataclass(frozen=True)
class ProColorScienceConfig:
    # Perceptual tone & highlight protection
    perceptual_brightness: float = 0.0   # -1.0 .. +1.0 (highlight-safe power shoulder)
    fade_lift: float = 0.0               # 0.0 .. 1.0 matte film toe lift
    highlight_rolloff: float = 0.0       # 0.0 .. 1.0 smooth specular roll-off / anti-clip
    # Atmospheric & detail restoration
    dehaze: float = 0.0                  # 0.0 .. 1.0 Dark-Channel Prior dehaze
    backlight_rescue: float = 0.0        # 0.0 .. 1.0 shadow lift preserving bright sky
    clarity: float = 0.0                 # -1.0 .. +1.0 multi-scale Laplacian micro-contrast
    # 8-Band Selective HSL adjustments: band_key -> (hue_deg [-30..30], sat [-1..1], lum [-1..1])
    hsl_bands: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # 6-Channel Color Curve scalar biases / curve knots
    lum_to_sat_shadows: float = 0.0      # -1.0 .. +1.0 desaturate/boost shadow chroma
    lum_to_sat_highlights: float = 0.0   # -1.0 .. +1.0 desaturate/boost highlight chroma
    sat_to_sat_vibrance: float = 0.0     # -1.0 .. +1.0 non-linear vibrance (protects saturated skin)
    sat_to_lum_density: float = 0.0      # -1.0 .. +1.0 cinema color density (deepen rich hues)
    # Dual-tone YUV organic film grain
    grain_shadows: float = 0.0           # 0.0 .. 1.0
    grain_highlights: float = 0.0        # 0.0 .. 1.0
    grain_seed: int = 17

    def is_default(self) -> bool:
        return (
            abs(self.perceptual_brightness) < 1e-3
            and self.fade_lift < 1e-3
            and self.highlight_rolloff < 1e-3
            and self.dehaze < 1e-3
            and self.backlight_rescue < 1e-3
            and abs(self.clarity) < 1e-3
            and not any(any(abs(v) > 1e-3 for v in vals) for vals in self.hsl_bands.values())
            and abs(self.lum_to_sat_shadows) < 1e-3
            and abs(self.lum_to_sat_highlights) < 1e-3
            and abs(self.sat_to_sat_vibrance) < 1e-3
            and abs(self.sat_to_lum_density) < 1e-3
            and self.grain_shadows < 1e-3
            and self.grain_highlights < 1e-3
        )

    @classmethod
    def from_params(cls, p: dict[str, Any]) -> 'ProColorScienceConfig':
        raw_hsl = p.get('hsl_bands') or {}
        norm_hsl: dict[str, tuple[float, float, float]] = {}
        if isinstance(raw_hsl, dict):
            for bk, _, _, _ in HSL_BANDS_8:
                val = raw_hsl.get(bk)
                if isinstance(val, (list, tuple)) and len(val) == 3:
                    norm_hsl[bk] = (
                        float(np.clip(float(val[0]), -30.0, 30.0)),
                        float(np.clip(float(val[1]), -1.0, 1.0)),
                        float(np.clip(float(val[2]), -1.0, 1.0)),
                    )
        return cls(
            perceptual_brightness=float(np.clip(float(p.get('perceptual_brightness', 0.0)), -1.0, 1.0)),
            fade_lift=float(np.clip(float(p.get('fade_lift', 0.0)), 0.0, 1.0)),
            highlight_rolloff=float(np.clip(float(p.get('highlight_rolloff', 0.0)), 0.0, 1.0)),
            dehaze=float(np.clip(float(p.get('dehaze', 0.0)), 0.0, 1.0)),
            backlight_rescue=float(np.clip(float(p.get('backlight_rescue', 0.0)), 0.0, 1.0)),
            clarity=float(np.clip(float(p.get('clarity', 0.0)), -1.0, 1.0)),
            hsl_bands=norm_hsl,
            lum_to_sat_shadows=float(np.clip(float(p.get('lum_to_sat_shadows', 0.0)), -1.0, 1.0)),
            lum_to_sat_highlights=float(np.clip(float(p.get('lum_to_sat_highlights', 0.0)), -1.0, 1.0)),
            sat_to_sat_vibrance=float(np.clip(float(p.get('sat_to_sat_vibrance', 0.0)), -1.0, 1.0)),
            sat_to_lum_density=float(np.clip(float(p.get('sat_to_lum_density', 0.0)), -1.0, 1.0)),
            grain_shadows=float(np.clip(float(p.get('grain_shadows', 0.0)), 0.0, 1.0)),
            grain_highlights=float(np.clip(float(p.get('grain_highlights', 0.0)), 0.0, 1.0)),
            grain_seed=int(p.get('grain_seed', 17)),
        )


def _fast_guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 16, eps: float = 1e-3) -> np.ndarray:
    """Fast O(N) Guided Box Filter (He et al.) for edge-aware transmission & local luminance."""
    k = max(3, int(radius) * 2 + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, (k, k))
    mean_p = cv2.boxFilter(src, cv2.CV_32F, (k, k))
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, (k, k))
    cov_ip = corr_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, (k, k))
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + np.float32(eps))
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (k, k))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (k, k))
    return mean_a * guide + mean_b


def _apply_dark_channel_dehaze(f: np.ndarray, strength: float) -> np.ndarray:
    """Dark-Channel Prior atmospheric dehaze downsampled for real-time 4K speed."""
    h, w = f.shape[:2]
    ds = 4 if max(h, w) >= 1200 else (2 if max(h, w) >= 600 else 1)
    small = cv2.resize(f, (max(16, w // ds), max(16, h // ds)), interpolation=cv2.INTER_AREA) if ds > 1 else f
    min_c = np.min(small, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dark = cv2.erode(min_c, kernel)

    # Estimate atmospheric light from top 0.5% brightest dark-channel pixels
    flat_d = dark.ravel()
    top_k = max(1, int(flat_d.size * 0.005))
    top_idx = np.argpartition(flat_d, -top_k)[-top_k:]
    airlight = np.mean(small.reshape(-1, 3)[top_idx], axis=0)
    airlight = np.clip(airlight, 0.55, 0.98).astype(np.float32)

    norm_min = np.min(small / np.maximum(airlight[None, None, :], 0.1), axis=2)
    dark_norm = cv2.erode(norm_min, kernel)
    raw_t = 1.0 - np.float32(0.82 * strength) * dark_norm
    guide = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    refined_t = np.clip(_fast_guided_filter(guide, raw_t, radius=10, eps=2e-3), 0.18, 1.0)
    if ds > 1:
        refined_t = cv2.resize(refined_t, (w, h), interpolation=cv2.INTER_LINEAR)

    recovered = (f - airlight[None, None, :]) / refined_t[..., None] + airlight[None, None, :]
    return np.clip(recovered, 0.0, 1.0).astype(np.float32)


def _apply_backlight_rescue(f: np.ndarray, strength: float) -> np.ndarray:
    """Edge-aware guided shadow rescue lifting backlit faces/subjects while protecting bright skies."""
    h, w = f.shape[:2]
    luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    ds = 4 if max(h, w) >= 1200 else 2
    sm_l = cv2.resize(luma, (max(16, w // ds), max(16, h // ds)), interpolation=cv2.INTER_AREA)
    base_l = _fast_guided_filter(sm_l, sm_l, radius=14, eps=0.015)
    base_l = cv2.resize(base_l, (w, h), interpolation=cv2.INTER_LINEAR)
    # Shadow lift factor peaks in dark regions and smoothly vanishes above 0.65 luma
    shadow_weight = np.clip((0.68 - base_l) / 0.68, 0.0, 1.0) ** 1.6
    gain = 1.0 + np.float32(1.45 * strength) * shadow_weight
    return np.clip(f * gain[..., None], 0.0, 1.0).astype(np.float32)


def _apply_laplacian_clarity(f: np.ndarray, amount: float) -> np.ndarray:
    """Edge-preserving multi-scale Laplacian clarity in luminance without chroma shift or harsh halos."""
    luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    fine = cv2.GaussianBlur(luma, (0, 0), sigmaX=1.8)
    coarse = cv2.GaussianBlur(luma, (0, 0), sigmaX=6.5)
    detail = (luma - fine) * 0.45 + (fine - coarse) * 0.55
    # Edge-preserving soft taper attenuates huge contrast edges to stop halos
    taper = np.exp(-(detail * detail) / np.float32(2.0 * 0.16 * 0.16))
    delta = detail * taper * np.float32(amount * 0.85)
    new_luma = np.clip(luma + delta, 0.0, 1.0)
    scale = new_luma / np.maximum(luma, np.float32(1e-4))
    scale = np.clip(scale, 0.4, 2.2)
    return np.clip(f * scale[..., None], 0.0, 1.0).astype(np.float32)


def _apply_hsl_and_6ch_curves(f: np.ndarray, cfg: ProColorScienceConfig) -> np.ndarray:
    """Apply 8-Band Selective HSL Mixer + 6-Channel Color Curve coupling in HSV space."""
    has_hsl = any(any(abs(v) > 1e-3 for v in vals) for vals in cfg.hsl_bands.values())
    has_6ch = (
        abs(cfg.lum_to_sat_shadows) > 1e-3
        or abs(cfg.lum_to_sat_highlights) > 1e-3
        or abs(cfg.sat_to_sat_vibrance) > 1e-3
        or abs(cfg.sat_to_lum_density) > 1e-3
    )
    if not has_hsl and not has_6ch:
        return f

    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)  # H in [0..360], S in [0..1], V in [0..1]
    H = hsv[..., 0]
    S = hsv[..., 1]
    V = hsv[..., 2]

    if has_hsl:
        dh = np.zeros_like(H)
        ds = np.zeros_like(S)
        dv = np.zeros_like(V)
        for bk, _lbl, center_deg, half_w in HSL_BANDS_8:
            vals = cfg.hsl_bands.get(bk)
            if not vals or all(abs(x) <= 1e-3 for x in vals):
                continue
            h_shift, s_shift, l_shift = vals
            # Circular angular distance on 360-degree wheel
            ang_dist = np.abs(((H - center_deg + 180.0) % 360.0) - 180.0)
            w = np.where(ang_dist < half_w, 0.5 * (1.0 + np.cos(np.pi * ang_dist / half_w)), 0.0).astype(np.float32)
            # Protect near-neutral grays from abrupt hue flips
            chroma_gate = np.clip(S * 4.0, 0.0, 1.0)
            w *= chroma_gate
            dh += w * np.float32(h_shift)
            ds += w * np.float32(s_shift)
            dv += w * np.float32(l_shift)
        H = (H + dh) % 360.0
        S = np.clip(S * (1.0 + ds), 0.0, 1.0)
        # Shadow-protective luminance adjustment scales down gently near black
        lum_guard = np.where(V < 0.5, 2.0 * V, 1.0)
        V = np.clip(V + dv * np.float32(0.32) * lum_guard, 0.0, 1.0)

    if has_6ch:
        # Lum -> Sat (shadow & highlight chroma control)
        if abs(cfg.lum_to_sat_shadows) > 1e-3:
            sh_w = np.clip((0.40 - V) / 0.40, 0.0, 1.0)
            S = np.clip(S * (1.0 + np.float32(cfg.lum_to_sat_shadows) * sh_w), 0.0, 1.0)
        if abs(cfg.lum_to_sat_highlights) > 1e-3:
            hi_w = np.clip((V - 0.65) / 0.35, 0.0, 1.0)
            S = np.clip(S * (1.0 + np.float32(cfg.lum_to_sat_highlights) * hi_w), 0.0, 1.0)
        # Sat -> Sat non-linear vibrance (boosts muted tones while protecting already-saturated tones)
        if abs(cfg.sat_to_sat_vibrance) > 1e-3:
            vib_w = (1.0 - S) * S * np.float32(2.2)
            S = np.clip(S + np.float32(cfg.sat_to_sat_vibrance * 0.55) * vib_w, 0.0, 1.0)
        # Sat -> Lum cinema density (deepens rich saturated colors like film stocks)
        if abs(cfg.sat_to_lum_density) > 1e-3:
            V = np.clip(V * (1.0 - np.float32(cfg.sat_to_lum_density * 0.28) * S), 0.0, 1.0)

    out_hsv = np.stack([H, S, V], axis=-1).astype(np.float32)
    return np.clip(cv2.cvtColor(out_hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def apply_pro_color_science_rgb(
    rgb_u8: np.ndarray,
    cfg: ProColorScienceConfig,
    *,
    frame_idx: int = 0,
) -> np.ndarray:
    """Apply complete Pro Color Science pipeline to an RGB uint8 frame."""
    if cfg.is_default():
        return rgb_u8
    f = np.ascontiguousarray(rgb_u8, dtype=np.float32) * np.float32(1.0 / 255.0)

    # 1. Atmospheric Dehaze & Backlight Shadow Rescue
    if cfg.dehaze > 1e-3:
        f = _apply_dark_channel_dehaze(f, cfg.dehaze)
    if cfg.backlight_rescue > 1e-3:
        f = _apply_backlight_rescue(f, cfg.backlight_rescue)

    # 2. Perceptual highlight-safe brightness shoulder
    if abs(cfg.perceptual_brightness) > 1e-3:
        p = cfg.perceptual_brightness
        if p > 0.0:
            gamma = np.float32(1.0 + p * 2.2)
            f = 1.0 - np.power(np.clip(1.0 - f, 0.0, 1.0), gamma)
        else:
            gamma = np.float32(1.0 + abs(p) * 1.8)
            f = np.power(np.clip(f, 0.0, 1.0), gamma)

    # 3. Highlight Roll-Off (soft specular knee above 0.78)
    if cfg.highlight_rolloff > 1e-3:
        knee = np.float32(0.76)
        over = np.maximum(f - knee, np.float32(0.0))
        compressed = knee + (np.float32(1.0) - knee) * np.tanh(over / np.maximum(np.float32(1.0) - knee, np.float32(1e-4)))
        k = np.float32(cfg.highlight_rolloff)
        f = np.where(f > knee, f * (np.float32(1.0) - k) + compressed * k, f)

    # 4. Matte Film Fade Toe Lift
    if cfg.fade_lift > 1e-3:
        toe = np.float32(cfg.fade_lift * 0.14)
        f = toe + f * (np.float32(1.0) - toe * np.float32(1.25))

    # 5. Multi-Scale Laplacian Clarity
    if abs(cfg.clarity) > 1e-3:
        f = _apply_laplacian_clarity(f, cfg.clarity)

    # 6. 8-Band Selective HSL & 6-Channel Color Curves
    f = _apply_hsl_and_6ch_curves(f, cfg)

    # 7. Dual-Tone Luminance-Weighted Organic Film Grain
    if cfg.grain_shadows > 1e-3 or cfg.grain_highlights > 1e-3:
        h, w = f.shape[:2]
        rng = np.random.default_rng(int(cfg.grain_seed) + int(frame_idx) * 9973)
        noise = rng.standard_normal((h, w), dtype=np.float32) * np.float32(0.045)
        luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        amp = np.float32(cfg.grain_shadows) * (1.0 - luma) + np.float32(cfg.grain_highlights) * luma
        f = np.clip(f + (noise * amp)[..., None], 0.0, 1.0)

    return np.clip(np.rint(f * np.float32(255.0)), 0, 255).astype(np.uint8)
