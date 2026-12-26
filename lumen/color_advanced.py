"""Cinema Color Science Tools: False Color IRE, Zebra Exposure, RGB Channel Mixer, Split-Tone & 24-Patch Color Chart Calibration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


# 11-zone Cinema False Color IRE LUT (standard cinematography exposure monitoring scale)
_FALSE_COLOR_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.02, (82, 24, 158)),    # Crushed black (<2 IRE): deep purple
    (0.08, (35, 86, 214)),    # Deep shadows (2–8 IRE): royal blue
    (0.18, (42, 165, 224)),   # Shadows (8–18 IRE): cyan-blue
    (0.38, (118, 122, 132)),  # Dark midtones: neutral gray
    (0.45, (48, 186, 92)),    # 18% Middle gray (42–48 IRE): emerald green
    (0.54, (148, 152, 162)),  # Upper midtones: light gray
    (0.62, (236, 134, 178)),  # Properly exposed skin tone (54–62 IRE): studio pink
    (0.78, (192, 196, 206)),  # Bright midtones: bright gray
    (0.88, (242, 206, 56)),   # Hot highlights (82–88 IRE): caution yellow
    (0.95, (245, 130, 38)),   # Near clip (88–95 IRE): orange
    (1.01, (230, 38, 42)),    # Clipped white (>95 IRE): alert red
)

# Canonical 24-patch sRGB Color Checker reference values (4 rows × 6 cols, normalized [0, 1])
COLOR_CHART_24_REF = np.array([
    [0.451, 0.322, 0.267], [0.761, 0.588, 0.510], [0.384, 0.478, 0.616], [0.341, 0.424, 0.263], [0.522, 0.502, 0.694], [0.404, 0.741, 0.667],
    [0.839, 0.494, 0.173], [0.314, 0.357, 0.651], [0.757, 0.353, 0.388], [0.369, 0.235, 0.424], [0.616, 0.737, 0.251], [0.878, 0.639, 0.180],
    [0.220, 0.239, 0.588], [0.275, 0.580, 0.286], [0.686, 0.212, 0.235], [0.906, 0.780, 0.122], [0.733, 0.337, 0.584], [0.031, 0.522, 0.631],
    [0.953, 0.953, 0.949], [0.784, 0.784, 0.784], [0.627, 0.627, 0.627], [0.478, 0.478, 0.475], [0.333, 0.333, 0.333], [0.204, 0.204, 0.204],
], dtype=np.float32)


def compute_false_color_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    """Map an RGB uint8 preview image into an 11-zone IRE False Color exposure map."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] < 3:
        return img
    luma = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]) / 255.0
    out = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    prev = -0.01
    for hi, col in _FALSE_COLOR_STOPS:
        mask = (luma > prev) & (luma <= hi)
        out[mask] = col
        prev = hi
    return out


def compute_zebra_overlay_rgb(rgb_u8: np.ndarray, *, threshold_ire: float = 0.92, stripe_period: int = 10) -> np.ndarray:
    """Overlay crisp diagonal exposure warning zebra stripes where luminance exceeds ``threshold_ire``."""
    img = np.asarray(rgb_u8, dtype=np.uint8).copy()
    if img.ndim != 3 or img.shape[2] < 3:
        return img
    luma = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]) / 255.0
    hot = luma >= float(threshold_ire)
    if not np.any(hot):
        return img
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = ((xx + yy) % max(4, int(stripe_period))) < max(2, int(stripe_period) // 2)
    bright_s = hot & stripes
    dark_s = hot & (~stripes)
    img[bright_s, :3] = (255, 64, 64)
    img[dark_s, :3] = (20, 20, 26)
    return img


@dataclass(frozen=True)
class ChannelMixerSplitTone:
    # 3x3 RGB channel mixer rows (default = identity)
    r_row: tuple[float, float, float] = (1.0, 0.0, 0.0)
    g_row: tuple[float, float, float] = (0.0, 1.0, 0.0)
    b_row: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Shadow / Highlight Split-Tone tinting
    shadow_rgb: tuple[float, float, float] = (0.20, 0.45, 0.85)
    shadow_strength: float = 0.0
    highlight_rgb: tuple[float, float, float] = (0.98, 0.76, 0.42)
    highlight_strength: float = 0.0
    balance: float = 0.5  # 0.1 .. 0.9 pivot


def apply_channel_mixer_split_tone(rgb_f32: np.ndarray, spec: ChannelMixerSplitTone) -> np.ndarray:
    """Evaluate 3×3 RGB Channel Mixer + Shadow/Highlight Split-Tone on float32 RGB [0, 1]."""
    x = np.asarray(rgb_f32, dtype=np.float32)
    mat = np.array([spec.r_row, spec.g_row, spec.b_row], dtype=np.float32)
    out = np.einsum('...j,ij->...i', x, mat)
    out = np.clip(out, 0.0, 1.0)

    if spec.shadow_strength > 1e-4 or spec.highlight_strength > 1e-4:
        luma = np.clip(0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2], 0.0, 1.0)
        piv = max(0.1, min(0.9, float(spec.balance)))
        sh_w = np.clip((piv - luma) / piv, 0.0, 1.0)[..., None] * float(spec.shadow_strength)
        hi_w = np.clip((luma - piv) / (1.0 - piv), 0.0, 1.0)[..., None] * float(spec.highlight_strength)
        sh_col = np.array(spec.shadow_rgb, dtype=np.float32)
        hi_col = np.array(spec.highlight_rgb, dtype=np.float32)
        out = out * (1.0 - sh_w * 0.65) + (sh_col * (0.35 + 0.65 * luma[..., None])) * (sh_w * 0.65)
        out = out * (1.0 - hi_w * 0.65) + (hi_col * (0.45 + 0.55 * luma[..., None])) * (hi_w * 0.65)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def bake_color_transform_to_cube(transform_fn, output_cube: str | Path, *, title: str = 'CutCat LUT', size: int = 17) -> Path:
    """Bake any float32 RGB->RGB transform into a standard .cube 3D LUT file."""
    n = max(9, min(33, int(size)))
    grid = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # .cube order: red varies fastest, then green, then blue
    bb, gg, rr = np.meshgrid(grid, grid, grid, indexing='ij')
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    mapped = np.clip(transform_fn(pts), 0.0, 1.0)
    lines = [
        f'TITLE "{title}"',
        f'LUT_3D_SIZE {n}',
        'DOMAIN_MIN 0.0 0.0 0.0',
        'DOMAIN_MAX 1.0 1.0 1.0',
    ]
    for r, g, b in mapped:
        lines.append(f'{r:.6f} {g:.6f} {b:.6f}')
    out = Path(output_cube)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def calibrate_from_24_patch_chart(
    frame_rgb_u8: np.ndarray,
    chart_quad_norm: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    output_cube: str | Path,
) -> tuple[Path, np.ndarray, float]:
    """Sample a 4×6 24-patch color checker from ``frame_rgb_u8``, solve affine 3×4 RGB calibration matrix & bake .cube LUT.

    Returns ``(cube_path, matrix_3x4, mean_delta_before_after_improvement)``.
    """
    h, w = frame_rgb_u8.shape[:2]
    src_pts = np.array([(x * w, y * h) for x, y in chart_quad_norm], dtype=np.float32)
    dst_w, dst_h = 360, 240
    dst_pts = np.array([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]], dtype=np.float32)
    homog = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(frame_rgb_u8, homog, (dst_w, dst_h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0

    sampled = np.zeros((24, 3), dtype=np.float32)
    cw, ch = dst_w / 6.0, dst_h / 4.0
    idx = 0
    for row in range(4):
        for col in range(6):
            x0, x1 = int(col * cw + cw * 0.25), int((col + 1) * cw - cw * 0.25)
            y0, y1 = int(row * ch + ch * 0.25), int((row + 1) * ch - ch * 0.25)
            patch = warped[y0:y1, x0:x1]
            sampled[idx] = np.median(patch.reshape(-1, 3), axis=0)
            idx += 1

    # Ridge-regularized least squares solve: [R, G, B, 1] @ M^T ≈ REF
    aug = np.hstack([sampled, np.ones((24, 1), dtype=np.float32)])
    reg = np.eye(4, dtype=np.float32) * 0.02
    reg[3, 3] = 0.005
    # Regularize toward identity
    target_id = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32).T
    lhs = aug.T @ aug + reg
    rhs = aug.T @ COLOR_CHART_24_REF + reg @ target_id
    weights = np.linalg.solve(lhs, rhs).astype(np.float32)  # (4, 3)

    err_before = float(np.mean(np.abs(sampled - COLOR_CHART_24_REF)))
    pred = np.clip(aug @ weights, 0.0, 1.0)
    err_after = float(np.mean(np.abs(pred - COLOR_CHART_24_REF)))

    def _apply(pts: np.ndarray) -> np.ndarray:
        a = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
        return np.clip(a @ weights, 0.0, 1.0)

    cube = bake_color_transform_to_cube(_apply, output_cube, title='CutCat 24-Patch Calibrated LUT', size=17)
    return cube, weights.T, max(0.0, err_before - err_after)
