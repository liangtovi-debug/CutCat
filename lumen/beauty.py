"""Wink-inspired full portrait beauty settings & unified skin-aware image engine.

Every slider produces a real, deterministic, visibly effective portrait transform
shared across live scrub preview, final still preview, range playback, full preview,
and H.264/HEVC/AV1 export (100% WYSIWYG, 100% local, zero cloud uploads).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
import re

import numpy as np
from PIL import Image, ImageFilter


BEAUTY_ALGORITHM = 'cutcat-wink-beauty-v2'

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
        enabled=True, smooth=0.45, whiten=0.28, rosy=0.24, even_tone=0.28,
        clarity=0.28, bright_eyes=0.30, dark_circles=0.30, hd_sharpen=0.24,
    ),
    'korean_cool': dict(
        enabled=True, smooth=0.60, whiten=0.58, rosy=0.22, even_tone=0.48,
        clarity=0.30, slim_face=0.28, bright_eyes=0.38, whiten_teeth=0.35,
        dark_circles=0.42, lip_tint=0.32, glow=0.26,
    ),
    'peach_vitality': dict(
        enabled=True, smooth=0.52, whiten=0.34, rosy=0.45, even_tone=0.30,
        clarity=0.25, big_eyes=0.26, bright_eyes=0.38, lip_tint=0.45, glow=0.28,
    ),
    'editorial_sculpt': dict(
        enabled=True, smooth=0.38, whiten=0.18, rosy=0.20, clarity=0.50,
        contour=0.50, slim_face=0.24, bright_eyes=0.44, hd_sharpen=0.50, denoise=0.28,
    ),
    'anime_glow': dict(
        enabled=True, smooth=0.46, whiten=0.32, rosy=0.26, clarity=0.45,
        bright_eyes=0.45, hd_sharpen=0.52, denoise=0.35, glow=0.52,
    ),
    'reset': dict(enabled=False),
}


def has_active_beauty(clip) -> bool:
    beauty = getattr(clip, 'beauty', None)
    return bool(isinstance(beauty, BeautySettings) and beauty.is_active())


# ---------------------------------------------------------------------------
# Fast multi-scale Pillow/NumPy primitives
# ---------------------------------------------------------------------------

def _fast_blur_rgb(arr_f32: np.ndarray, radius: float, downscale: int = 1) -> np.ndarray:
    h, w = arr_f32.shape[:2]
    if radius < 0.5 or h < 4 or w < 4:
        return arr_f32
    u8 = np.clip(arr_f32 * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(u8, mode='RGB')
    if downscale > 1 and w >= downscale * 8 and h >= downscale * 8:
        im = im.resize((max(4, w // downscale), max(4, h // downscale)), Image.Resampling.BILINEAR)
        im = im.filter(ImageFilter.BoxBlur(max(0.8, radius / downscale)))
        im = im.resize((w, h), Image.Resampling.BILINEAR)
    else:
        im = im.filter(ImageFilter.BoxBlur(radius))
    return np.asarray(im, dtype=np.float32) * np.float32(1.0 / 255.0)


def _fast_blur_gray(arr_f32: np.ndarray, radius: float, downscale: int = 2) -> np.ndarray:
    h, w = arr_f32.shape[:2]
    if radius < 0.5 or h < 4 or w < 4:
        return arr_f32
    u8 = np.clip(arr_f32 * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(u8, mode='L')
    if downscale > 1 and w >= downscale * 8 and h >= downscale * 8:
        im = im.resize((max(4, w // downscale), max(4, h // downscale)), Image.Resampling.BILINEAR)
        im = im.filter(ImageFilter.BoxBlur(max(0.8, radius / downscale)))
        im = im.resize((w, h), Image.Resampling.BILINEAR)
    else:
        im = im.filter(ImageFilter.BoxBlur(radius))
    return np.asarray(im, dtype=np.float32) * np.float32(1.0 / 255.0)


def _estimate_skin_and_face(rgb: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float, float, float]]:
    """Compute a soft human skin probability matte and smooth portrait face geometry.

    Operates on a coarse downsample and bilinearly upsamples via Pillow C filters
    so high-res 1080p/4K frames stay fast with zero harsh mask edges.
    """
    h, w = rgb.shape[:2]
    min_dim = float(min(h, w))
    step = max(1, int(min_dim // 160))
    q = rgb[::step, ::step]
    qh, qw = q.shape[:2]
    r = q[..., 0]
    g = q[..., 1]
    b = q[..., 2]

    y = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
    cb = np.float32(-0.168736) * r - np.float32(0.331264) * g + np.float32(0.5) * b + np.float32(0.5)
    cr = np.float32(0.5) * r - np.float32(0.418688) * g - np.float32(0.081312) * b + np.float32(0.5)

    # Smooth multi-lighting human skin probability in YCbCr + warmth/luma guards
    d_cb = (cb - np.float32(0.435)) * np.float32(1.0 / 0.088)
    d_cr = (cr - np.float32(0.585)) * np.float32(1.0 / 0.088)
    d2 = d_cb * d_cb + d_cr * d_cr
    chroma_p = np.float32(1.0) / (np.float32(1.0) + d2 * np.sqrt(d2 + np.float32(1e-6)))
    warm_p = (
        np.clip((r - b + np.float32(0.015)) * np.float32(12.0), 0.0, 1.0)
        * np.clip((r - g + np.float32(0.035)) * np.float32(12.0), 0.0, 1.0)
    )
    luma_p = (
        np.clip((y - np.float32(0.07)) * np.float32(9.0), 0.0, 1.0)
        * np.clip((np.float32(0.995) - y) * np.float32(16.0), 0.0, 1.0)
    )
    skin_q = np.clip((chroma_p * warm_p * luma_p) * np.float32(1.55), 0.0, 1.0).astype(np.float32)
    skin_coverage = float(skin_q.mean())

    # Estimate primary portrait face center (cx, cy) and radii (rx, ry) in full-res pixels
    gx = (np.arange(qw, dtype=np.float32) + 0.5) * (w / float(qw))
    gy = (np.arange(qh, dtype=np.float32) + 0.5) * (h / float(qh))
    # Gentle upper-center portrait prior avoids hands/arms near bottom corners dominating
    prior_x = np.exp(-(((gx / max(1.0, float(w))) - 0.5) / 0.42) ** 2)
    prior_y = np.exp(-(((gy / max(1.0, float(h))) - 0.43) / 0.38) ** 2)
    w_face = np.maximum(skin_q - np.float32(0.24), np.float32(0.0)) ** 2 * (prior_y[:, None] * prior_x[None, :])
    w_sum = float(w_face.sum())
    if w_sum > 1.5 and skin_coverage >= 0.008:
        cx = float((w_face * gx[None, :]).sum() / w_sum)
        cy = float((w_face * gy[:, None]).sum() / w_sum)
        sx = math.sqrt(max(1.0, float((w_face * ((gx[None, :] - cx) ** 2)).sum() / w_sum)))
        sy = math.sqrt(max(1.0, float((w_face * ((gy[:, None] - cy) ** 2)).sum() / w_sum)))
        cx = max(w * 0.22, min(w * 0.78, cx))
        cy = max(h * 0.20, min(h * 0.72, cy))
        rx = max(min_dim * 0.12, min(w * 0.30, sx * 1.65))
        ry = max(min_dim * 0.15, min(h * 0.36, sy * 1.75))
    else:
        cx, cy = w * 0.5, h * 0.44
        rx, ry = min_dim * 0.21, min_dim * 0.27

    # Feather & upsample skin matte to full resolution
    blur_r = max(1.2, min(qh, qw) * 0.035)
    skin_im = Image.fromarray(np.clip(skin_q * 255.0, 0.0, 255.0).astype(np.uint8), mode='L')
    skin_im = skin_im.filter(ImageFilter.BoxBlur(blur_r)).resize((w, h), Image.Resampling.BILINEAR)
    skin_full = np.asarray(skin_im, dtype=np.float32) * np.float32(1.0 / 255.0)
    return skin_full, skin_coverage, (cx, cy, rx, ry)


def _build_portrait_warp_mesh(
    w: int, h: int, cx: float, cy: float, rx: float, ry: float, slim_face: float, big_eyes: float,
    cols: int = 24, rows: int = 24,
) -> list[tuple[tuple[int, int, int, int], tuple[float, ...]]]:
    """Build localized C-accelerated PIL MESH quads for independent slim_face & big_eyes."""
    xs = np.linspace(0.0, float(w), cols + 1, dtype=np.float32)
    ys = np.linspace(0.0, float(h), rows + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    dx = np.zeros_like(gx)
    dy = np.zeros_like(gy)

    if slim_face > 0.0:
        # Two symmetric inward horizontal pulls along the left/right cheek & jaw contour
        aspect = rx / max(1.0, ry)
        rad2 = max(1.0, (0.85 * rx) ** 2)
        strength = 0.32 * rx * slim_face
        for side in (-1.0, 1.0):
            px = cx + side * 0.80 * rx
            py = cy + 0.26 * ry
            r2 = (gx - px) ** 2 + ((gy - py) * aspect) ** 2
            fall = np.maximum(0.0, 1.0 - r2 / rad2) ** 2
            # Sample slightly outward along x -> pinches face contour inward cleanly
            dx += side * strength * fall

    if big_eyes > 0.0:
        # Two symmetric radial outward magnifications centered over the left & right eyes
        rad2 = max(1.0, (0.40 * rx) ** 2)
        scale = 0.42 * big_eyes
        for side in (-1.0, 1.0):
            ex = cx + side * 0.36 * rx
            ey = cy - 0.14 * ry
            ox = gx - ex
            oy = gy - ey
            r2 = ox * ox + oy * oy
            fall = np.maximum(0.0, 1.0 - r2 / rad2) ** 2
            # Sample closer to eye center -> smoothly enlarges the eyes
            dx -= ox * scale * fall
            dy -= oy * scale * fall

    sx = np.clip(gx + dx, 0.0, float(w))
    sy = np.clip(gy + dy, 0.0, float(h))
    mesh: list[tuple[tuple[int, int, int, int], tuple[float, ...]]] = []
    for r_i in range(rows):
        y0, y1 = int(round(float(ys[r_i]))), int(round(float(ys[r_i + 1])))
        if y1 <= y0:
            continue
        for c_i in range(cols):
            x0, x1 = int(round(float(xs[c_i]))), int(round(float(xs[c_i + 1])))
            if x1 <= x0:
                continue
            quad = (
                float(sx[r_i, c_i]), float(sy[r_i, c_i]),
                float(sx[r_i + 1, c_i]), float(sy[r_i + 1, c_i]),
                float(sx[r_i + 1, c_i + 1]), float(sy[r_i + 1, c_i + 1]),
                float(sx[r_i, c_i + 1]), float(sy[r_i, c_i + 1]),
            )
            mesh.append(((x0, y0, x1, y1), quad))
    return mesh


def apply_beauty_rgb(rgb: np.ndarray, settings: BeautySettings) -> np.ndarray:
    """Apply full Wink-style skin-aware portrait beauty to float32 RGB [0, 1] `(H, W, 3)`."""
    validate_beauty_settings(settings)
    if not settings.is_active():
        return rgb
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('apply_beauty_rgb expects an (H, W, 3) RGB array')

    h, w = rgb.shape[:2]
    if h < 4 or w < 4:
        return rgb

    out = np.clip(rgb.astype(np.float32, copy=True), 0.0, 1.0)
    min_dim = float(min(h, w))
    ds_mid = 2 if min_dim >= 720 else 1
    ds_low = 4 if min_dim >= 720 else (2 if min_dim >= 300 else 1)

    # 1. Estimate human skin probability matte & smooth portrait face region
    skin_mask, skin_coverage, (cx, cy, rx, ry) = _estimate_skin_and_face(out)

    # 2. Independent local portrait geometric reshaping (slim_face & big_eyes)
    if settings.slim_face > 0.0 or settings.big_eyes > 0.0:
        mesh = _build_portrait_warp_mesh(w, h, cx, cy, rx, ry, settings.slim_face, settings.big_eyes)
        if mesh:
            u8_in = np.clip(out * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
            warped_im = Image.fromarray(u8_in, mode='RGB').transform(
                (w, h), Image.Transform.MESH, mesh, Image.Resampling.BILINEAR,
            )
            out = np.asarray(warped_im, dtype=np.float32) * np.float32(1.0 / 255.0)
            skin_u8 = np.clip(skin_mask * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
            skin_im = Image.fromarray(skin_u8, mode='L').transform(
                (w, h), Image.Transform.MESH, mesh, Image.Resampling.BILINEAR,
            )
            skin_mask = np.asarray(skin_im, dtype=np.float32) * np.float32(1.0 / 255.0)

    # Luminance & shadow guard (keeps deep blacks / dark hair / letterbox bars pure)
    y_luma = (
        np.float32(0.299) * out[..., 0]
        + np.float32(0.587) * out[..., 1]
        + np.float32(0.114) * out[..., 2]
    )
    luma_guard = np.clip((y_luma - np.float32(0.05)) * np.float32(9.0), 0.0, 1.0)
    midtone_mask = np.clip(np.float32(4.0) * y_luma * (np.float32(1.0) - y_luma), 0.0, 1.0)

    # Graceful fallback for non-photorealistic/anime/test footage without human skin tones
    fallback = np.float32(max(0.0, min(1.0, 1.0 - skin_coverage / 0.015)) * 0.70)
    eff_skin = np.maximum(skin_mask, fallback * luma_guard)

    # 3. Spatial chroma + edge-preserving luma denoise (works even on single frames!)
    if settings.denoise > 0.0:
        dn = np.float32(settings.denoise)
        dn_blur = _fast_blur_rgb(out, max(1.6, min_dim * (0.006 + 0.008 * float(dn))), downscale=ds_mid)
        # Strong chroma denoise (eliminates color speckle without softening sharp luminance edges)
        y_src = (
            np.float32(0.299) * out[..., 0]
            + np.float32(0.587) * out[..., 1]
            + np.float32(0.114) * out[..., 2]
        )[..., None]
        y_blr = (
            np.float32(0.299) * dn_blur[..., 0]
            + np.float32(0.587) * dn_blur[..., 1]
            + np.float32(0.114) * dn_blur[..., 2]
        )[..., None]
        chroma_clean = y_src + (dn_blur - y_blr)
        out = out + (chroma_clean - out) * (dn * np.float32(0.82))
        # Edge-preserving luma denoise
        diff_dn = np.mean(np.abs(out - dn_blur), axis=-1)
        sig_dn = np.float32(0.055 + 0.085 * float(dn))
        ep_dn = np.float32(1.0) / (np.float32(1.0) + (diff_dn / sig_dn) ** 2)
        out = out + (dn_blur - out) * (ep_dn * dn * np.float32(0.75))[..., None]

    # 4. Normalized skin-aware frequency-separation smoothing (zero hair/bg halo bleed!)
    smooth_eff = min(1.0, settings.smooth + settings.dark_circles * 0.25)
    smoothed_skin_mask = np.zeros((h, w), dtype=np.float32)
    if smooth_eff > 0.0:
        sm = np.float32(smooth_eff)
        # Dual-scale normalized skin blur: averages ONLY skin pixels so dark hair/eyes
        # and green/black backgrounds never bleed dark halos onto cheeks or jawline!
        r_fine = max(1.8, min_dim * (0.008 + 0.011 * smooth_eff))
        r_med = max(3.2, min_dim * (0.016 + 0.022 * smooth_eff))
        skin_w3 = eff_skin[..., None]
        weighted_in = out * skin_w3
        den_fine = np.maximum(_fast_blur_gray(eff_skin, r_fine, downscale=1 if min_dim < 720 else 2), np.float32(1e-3))[..., None]
        blur_fine = np.clip(_fast_blur_rgb(weighted_in, r_fine, downscale=1 if min_dim < 720 else 2) / den_fine, 0.0, 1.0)
        den_med = np.maximum(_fast_blur_gray(eff_skin, r_med, downscale=ds_mid), np.float32(1e-3))[..., None]
        blur_med = np.clip(_fast_blur_rgb(weighted_in, r_med, downscale=ds_mid) / den_med, 0.0, 1.0)
        blur_skin = blur_fine * np.float32(0.40) + blur_med * np.float32(0.60)

        diff_l1 = np.mean(np.abs(out - blur_skin), axis=-1)
        # Range sigma tailored so pores & blotches smooth cleanly while eyes/brows/lips remain razor sharp
        range_sigma = np.float32(0.11 + 0.16 * smooth_eff)
        ep = np.float32(1.0) / (np.float32(1.0) + (diff_l1 / range_sigma) ** 2)
        w_sm = eff_skin * ep * (np.float32(0.95) * sm)
        smoothed_skin_mask = w_sm
        out = out + (blur_skin - out) * w_sm[..., None]

    # Precompute coarse face spatial coordinates ONLY when regional portrait sliders are active
    need_face_coords = (
        settings.dark_circles > 0.0
        or settings.whiten_teeth > 0.0
        or settings.lip_tint > 0.0
        or settings.bright_eyes > 0.0
        or settings.contour > 0.0
    )
    nx = ny = None
    if need_face_coords:
        nx = (np.arange(w, dtype=np.float32)[None, :] - np.float32(cx)) / np.float32(max(1.0, rx))
        ny = (np.arange(h, dtype=np.float32)[:, None] - np.float32(cy)) / np.float32(max(1.0, ry))

    # 5. Normalized low-frequency skin neighborhood (shared by dark_circles & even_tone)
    if settings.dark_circles > 0.0 or settings.even_tone > 0.0:
        r_large = max(6.0, min_dim * 0.045)
        den_large = np.maximum(_fast_blur_gray(eff_skin, r_large, downscale=ds_low), np.float32(1e-3))[..., None]
        blur_large = np.clip(_fast_blur_rgb(out * eff_skin[..., None], r_large, downscale=ds_low) / den_large, 0.0, 1.0)

        if settings.dark_circles > 0.0:
            dc = np.float32(settings.dark_circles)
            # Upper-mid face under-eye band (falls back smoothly across eff_skin)
            eye_band = np.exp(-(nx * nx) * np.float32(0.70) - ((ny + np.float32(0.02)) ** 2) * np.float32(3.8))
            zone = np.maximum(eye_band, np.float32(0.28) if skin_coverage >= 0.008 else np.float32(0.80))
            y_cur = (
                np.float32(0.299) * out[..., 0]
                + np.float32(0.587) * out[..., 1]
                + np.float32(0.114) * out[..., 2]
            )
            y_ref = (
                np.float32(0.299) * blur_large[..., 0]
                + np.float32(0.587) * blur_large[..., 1]
                + np.float32(0.114) * blur_large[..., 2]
            )
            # Lift dark shadows beneath local skin average + warm anti-blue correction
            shadow_deficit = np.maximum(y_ref - y_cur, np.float32(0.0))
            w_dc = eff_skin * zone * dc
            lift = (shadow_deficit * np.float32(0.95) + np.float32(0.085) * midtone_mask) * w_dc
            out[..., 0] = np.clip(out[..., 0] + lift * np.float32(1.08), 0.0, 1.0)
            out[..., 1] = np.clip(out[..., 1] + lift * np.float32(1.02), 0.0, 1.0)
            out[..., 2] = np.clip(out[..., 2] + lift * np.float32(0.92), 0.0, 1.0)

        if settings.even_tone > 0.0:
            et = np.float32(settings.even_tone)
            # Equalize uneven blotchy skin patches toward smooth local tone + neutralize yellow cast
            w_et = eff_skin * et
            out = out + (blur_large - out) * (w_et * np.float32(0.32))[..., None]
            yellow = np.maximum(
                np.float32(0.5) * (out[..., 0] + out[..., 1]) - out[..., 2] - np.float32(0.04),
                np.float32(0.0),
            )
            out[..., 2] = np.clip(out[..., 2] + yellow * w_et * np.float32(0.45), 0.0, 1.0)
            out[..., 0] = np.clip(out[..., 0] + np.float32(0.055) * w_et * midtone_mask, 0.0, 1.0)
            out[..., 1] = np.clip(out[..., 1] + np.float32(0.050) * w_et * midtone_mask, 0.0, 1.0)

    # 6. Skin-targeted porcelain brightening (whiten)
    if settings.whiten > 0.0:
        wh = np.float32(settings.whiten)
        # Recompute luma guard cleanly; black backgrounds remain 0.0
        y_now = (
            np.float32(0.299) * out[..., 0]
            + np.float32(0.587) * out[..., 1]
            + np.float32(0.114) * out[..., 2]
        )
        lg = np.clip((y_now - np.float32(0.04)) * np.float32(8.5), 0.0, 1.0)
        w_wh = (np.float32(0.84) * eff_skin + np.float32(0.16) * lg) * lg
        # Filmic soft-shoulder lift (never clips highlights to chalky white)
        power = np.float32(1.0 + 0.95 * float(wh))
        lifted = np.float32(1.0) - np.power(np.clip(np.float32(1.0) - out, 0.0, 1.0), power)
        out = out + (lifted - out) * w_wh[..., None]
        # Subtle cool porcelain freshness (reduces warm dullness slightly)
        porcelain = eff_skin * midtone_mask * wh
        out[..., 2] = np.clip(out[..., 2] + np.float32(0.045) * porcelain, 0.0, 1.0)

    # 7. Healthy translucent peach-pink rosy blush (rosy)
    if settings.rosy > 0.0:
        rs = np.float32(settings.rosy)
        w_rs = eff_skin * midtone_mask * rs
        out[..., 0] = np.clip(out[..., 0] + np.float32(0.115) * w_rs, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] + np.float32(0.008) * w_rs, 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] + np.float32(0.012) * w_rs, 0.0, 1.0)
        # Gentle skin vitality saturation lift
        y_r = (
            np.float32(0.299) * out[..., 0]
            + np.float32(0.587) * out[..., 1]
            + np.float32(0.114) * out[..., 2]
        )[..., None]
        out = np.clip(y_r + (out - y_r) * (np.float32(1.0) + np.float32(0.18) * w_rs[..., None]), 0.0, 1.0)

    # 8. Natural rose-coral lip tint (lip_tint)
    if settings.lip_tint > 0.0:
        lt = np.float32(settings.lip_tint)
        r_c, g_c, b_c = out[..., 0], out[..., 1], out[..., 2]
        cr_c = np.float32(0.5) * r_c - np.float32(0.418688) * g_c - np.float32(0.081312) * b_c + np.float32(0.5)
        lip_chroma = (
            np.clip((r_c - g_c - np.float32(0.045)) * np.float32(9.0), 0.0, 1.0)
            * np.clip((r_c - b_c - np.float32(0.045)) * np.float32(8.0), 0.0, 1.0)
            * np.clip((cr_c - np.float32(0.555)) * np.float32(15.0), 0.0, 1.0)
            * luma_guard
        )
        mouth_zone = np.exp(-(nx * nx) * np.float32(0.65) - ((ny - np.float32(0.38)) ** 2) * np.float32(1.6))
        lip_mask = lip_chroma * (mouth_zone if skin_coverage >= 0.008 else np.float32(1.0))
        # Soften lip matte slightly for seamless edges
        lip_mask = _fast_blur_gray(lip_mask, max(1.0, min_dim * 0.004), downscale=ds_mid)
        if float(lip_mask.max()) < 0.05:
            # Subtle warm blush fallback when clip has no strongly red lips
            lip_mask = eff_skin * mouth_zone * midtone_mask * np.float32(0.45)
        w_lt = lip_mask * lt
        out[..., 0] = np.clip(out[..., 0] * (np.float32(1.0) - np.float32(0.06) * w_lt) + np.float32(0.20) * w_lt, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] * (np.float32(1.0) - np.float32(0.26) * w_lt), 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] * (np.float32(1.0) - np.float32(0.18) * w_lt) + np.float32(0.03) * w_lt, 0.0, 1.0)

    # 9. Clean teeth brightening & de-yellowing (whiten_teeth)
    if settings.whiten_teeth > 0.0:
        wt = np.float32(settings.whiten_teeth)
        r_c, g_c, b_c = out[..., 0], out[..., 1], out[..., 2]
        y_t = np.float32(0.299) * r_c + np.float32(0.587) * g_c + np.float32(0.114) * b_c
        sat_t = np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)
        mouth_zone = np.exp(-(nx * nx) * np.float32(0.85) - ((ny - np.float32(0.36)) ** 2) * np.float32(1.8))
        bright_p = np.clip((y_t - np.float32(0.38)) * np.float32(4.0), 0.0, 1.0)
        low_sat_p = np.clip((np.float32(0.38) - sat_t) * np.float32(4.0), 0.0, 1.0)
        teeth_w = bright_p * low_sat_p * (mouth_zone if skin_coverage >= 0.008 else np.float32(0.85)) * wt
        yellow_t = np.maximum(np.float32(0.5) * (r_c + g_c) - b_c, np.float32(0.0))
        out[..., 2] = np.clip(out[..., 2] + (yellow_t * np.float32(0.75) + np.float32(0.14)) * teeth_w, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] + np.float32(0.11) * teeth_w, 0.0, 1.0)
        out[..., 0] = np.clip(out[..., 0] + np.float32(0.08) * teeth_w, 0.0, 1.0)

    # 10. 3D studio facial sculpting & depth (contour)
    if settings.contour > 0.0:
        ct = np.float32(settings.contour)
        # Clean S-curve dimensional contrast
        s_delta = (out - np.float32(0.5)) * (np.float32(1.0) - np.abs(np.float32(2.0) * out - np.float32(1.0)))
        out = np.clip(out + s_delta * (ct * np.float32(0.30)), 0.0, 1.0)
        # Subtle T-zone / forehead-nose bridge key highlight + outer cheek shading
        t_zone = np.exp(-(nx * nx) * np.float32(3.2) - ((ny + np.float32(0.05)) ** 2) * np.float32(1.5))
        cheek_ring = np.exp(-((np.sqrt(nx * nx + ny * ny) - np.float32(0.95)) ** 2) * np.float32(4.0))
        sculpt = (t_zone * np.float32(0.095) - cheek_ring * np.float32(0.085)) * eff_skin * ct
        out = np.clip(out + sculpt[..., None], 0.0, 1.0)

    # 11. Edge-protected HD clarity, micro-texture & eye sparkle (never undoes skin smoothing!)
    if settings.clarity > 0.0 or settings.hd_sharpen > 0.0 or settings.bright_eyes > 0.0:
        blur_detail = _fast_blur_rgb(out, max(1.2, min_dim * 0.0055), downscale=1 if min_dim < 720 else 2)
        high_pass = np.clip(out - blur_detail, -0.22, 0.22)
        # Protect smoothed skin pores from re-sharpening while letting hair/eyes/clothes pop!
        skin_shield = np.clip(np.float32(1.0) - smoothed_skin_mask * np.float32(0.85), 0.15, 1.0)

        sharp_amt = np.float32(settings.clarity * 0.65 + settings.hd_sharpen * 1.15)
        if sharp_amt > 0.0:
            out = np.clip(out + high_pass * (sharp_amt * skin_shield)[..., None], 0.0, 1.0)

        if settings.bright_eyes > 0.0:
            be = np.float32(settings.bright_eyes)
            eye_zone = np.exp(-(nx * nx) * np.float32(0.85) - ((ny + np.float32(0.14)) ** 2) * np.float32(3.6))
            eye_zone = np.maximum(eye_zone, np.float32(0.18) if skin_coverage >= 0.008 else np.float32(0.75))
            edge_mag = np.clip(np.mean(np.abs(high_pass), axis=-1) * np.float32(8.0), 0.0, 1.0)
            # Crisp dark-lash/iris micro-contrast + bright specular catchlight pop
            out = np.clip(out + high_pass * (be * np.float32(1.35) * eye_zone)[..., None], 0.0, 1.0)
            catchlight = np.clip((out - np.float32(0.45)) * np.float32(2.2), 0.0, 1.0) * (edge_mag * eye_zone * be)[..., None]
            out = np.clip(out + catchlight * np.float32(0.28), 0.0, 1.0)

    # 12. Pearlescent water-gloss angelic skin glow (glow)
    if settings.glow > 0.0:
        gl = np.float32(settings.glow)
        # Extract soft skin/highlight radiance so shadows never wash out
        glow_src = np.maximum(out - np.float32(0.18), np.float32(0.0)) * (
            np.float32(0.70) * eff_skin + np.float32(0.30) * luma_guard
        )[..., None]
        bloom = _fast_blur_rgb(glow_src, max(5.0, min_dim * (0.025 + 0.030 * float(gl))), downscale=ds_low)
        opacity = np.float32(min(0.62, float(gl) * 0.56))
        out = np.float32(1.0) - (np.float32(1.0) - out) * (np.float32(1.0) - bloom * opacity)

    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def apply_beauty_rgb24(pixels: bytes, width: int, height: int, settings: BeautySettings) -> bytes:
    """Fast RGB24 bytes wrapper for live scrub monitor preview."""
    validate_beauty_settings(settings)
    if not settings.is_active():
        return pixels
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    f32 = arr.astype(np.float32) * np.float32(1.0 / 255.0)
    styled = apply_beauty_rgb(f32, settings)
    out = np.clip(np.rint(styled * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    return out.tobytes()


def beauty_filters(settings: BeautySettings, *, pad_prefix: str = '', has_alpha: bool = False) -> list[str]:
    """Legacy FFmpeg filter representation retained for backwards compatibility."""
    validate_beauty_settings(settings)
    if not settings.is_active():
        return []

    filters: list[str] = ['format=gbrap' if has_alpha else 'format=gbrp']

    if settings.denoise > 0:
        ls = max(1.0, settings.denoise * 9.0)
        cs = max(0.8, settings.denoise * 7.5)
        lt = max(1.0, settings.denoise * 6.5)
        filters.append(f'hqdn3d=luma_spatial={ls:.3f}:chroma_spatial={cs:.3f}:luma_tmp={lt:.3f}:chroma_tmp={cs:.3f}')

    smooth_eff = min(1.0, settings.smooth + settings.dark_circles * 0.35)
    if smooth_eff > 0:
        sigma_s = 2.0 + smooth_eff * 8.5
        sigma_r = 0.06 + smooth_eff * 0.16
        filters.append(f'bilateral=sigmaS={sigma_s:.4f}:sigmaR={sigma_r:.4f}:planes=7')

    if settings.slim_face > 0 or settings.big_eyes > 0:
        k1 = -settings.slim_face * 0.16 + settings.big_eyes * 0.12
        k2 = -settings.slim_face * 0.06 + settings.big_eyes * 0.05
        if abs(k1) > 1e-4 or abs(k2) > 1e-4:
            filters.append(f'lenscorrection=cx=0.5:cy=0.46:k1={k1:.4f}:k2={k2:.4f}:i=bilinear')

    bright = (
        settings.whiten * 0.08
        + settings.even_tone * 0.04
        + settings.dark_circles * 0.035
        + settings.whiten_teeth * 0.02
    )
    gamma = 1.0 + settings.whiten * 0.18 + settings.even_tone * 0.09 + settings.dark_circles * 0.06
    contrast = 1.0 + settings.contour * 0.22 + settings.bright_eyes * 0.07
    sat = 1.0 + settings.rosy * 0.16 + settings.lip_tint * 0.16 - settings.whiten * 0.04 - settings.whiten_teeth * 0.04
    if abs(bright) > 1e-4 or abs(gamma - 1.0) > 1e-4 or abs(contrast - 1.0) > 1e-4 or abs(sat - 1.0) > 1e-4:
        filters.append(
            f'eq=brightness={min(0.28, bright):.4f}:gamma={min(1.60, gamma):.4f}:'
            f'contrast={max(0.75, min(1.45, contrast)):.4f}:saturation={max(0.65, min(1.45, sat)):.4f}'
        )

    rm = settings.rosy * 0.14 + settings.lip_tint * 0.14
    gm = -settings.rosy * 0.025 - settings.lip_tint * 0.025
    bm = settings.whiten * 0.045 + settings.even_tone * 0.07 - settings.rosy * 0.025
    bh = settings.whiten_teeth * 0.10 + settings.whiten * 0.04
    rh = -settings.whiten_teeth * 0.04
    if any(abs(v) > 1e-4 for v in (rm, gm, bm, bh, rh)):
        filters.append(
            f'colorbalance=rm={max(-0.4, min(0.4, rm)):.4f}:gm={max(-0.4, min(0.4, gm)):.4f}:'
            f'bm={max(-0.4, min(0.4, bm)):.4f}:rh={max(-0.4, min(0.4, rh)):.4f}:bh={max(-0.4, min(0.4, bh)):.4f}'
        )

    cas_eff = min(0.95, settings.clarity * 0.55 + settings.bright_eyes * 0.45 + settings.hd_sharpen * 0.65)
    if cas_eff > 0.01:
        filters.append(f'cas=strength={cas_eff:.4f}:planes=7')
    unsharp_eff = min(1.8, settings.hd_sharpen * 0.85 + settings.bright_eyes * 0.40 + settings.contour * 0.30)
    if unsharp_eff > 0.02:
        filters.append(f'unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount={unsharp_eff:.4f}')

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
