"""CIE 1931 Chromaticity Gamut Scope (Rec.709 / DCI-P3 / BT.2020 Triangles & Live Pixel Chromaticity Cloud)."""
from __future__ import annotations

import cv2
import numpy as np


# Standard CIE 1931 (x, y) color space gamut primaries and D65 white point
REC709_PRIMARIES_XY: tuple[tuple[float, float], ...] = ((0.6400, 0.3300), (0.3000, 0.6000), (0.1500, 0.0600))
DCI_P3_PRIMARIES_XY: tuple[tuple[float, float], ...] = ((0.6800, 0.3200), (0.2650, 0.6900), (0.1500, 0.0600))
BT2020_PRIMARIES_XY: tuple[tuple[float, float], ...] = ((0.7080, 0.2920), (0.1700, 0.7970), (0.1310, 0.0460))
D65_WHITE_XY: tuple[float, float] = (0.3127, 0.3290)

# Canonical CIE 1931 2-degree spectral locus coordinates (380nm..700nm)
SPECTRAL_LOCUS_XY: tuple[tuple[float, float], ...] = (
    (0.1741, 0.0050), (0.1733, 0.0048), (0.1714, 0.0051), (0.1669, 0.0068),
    (0.1566, 0.0177), (0.1440, 0.0297), (0.1241, 0.0578), (0.0913, 0.1327),
    (0.0454, 0.2950), (0.0082, 0.5384), (0.0139, 0.7502), (0.0743, 0.8338),
    (0.1547, 0.8059), (0.2296, 0.7543), (0.3016, 0.6923), (0.3731, 0.6245),
    (0.4441, 0.5547), (0.5125, 0.4866), (0.5752, 0.4242), (0.6270, 0.3725),
    (0.6658, 0.3340), (0.6915, 0.3083), (0.7079, 0.2920), (0.7190, 0.2809),
    (0.7260, 0.2740), (0.7347, 0.2653),
)

# Linear Rec.709 / sRGB -> CIE XYZ (D65) matrix
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)

_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ).astype(np.float32)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def rgb_u8_to_cie_xy(rgb_u8: np.ndarray, *, max_samples: int = 32768) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert sampled uint8 Rec.709 RGB pixels into CIE 1931 ``(x, y, rgb_sample_u8)`` arrays."""
    arr = np.asarray(rgb_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError('CIE scope requires an H x W x 3 uint8 RGB array.')
    flat = arr[:, :, :3].reshape(-1, 3)
    if flat.shape[0] > max_samples:
        step = max(1, flat.shape[0] // max_samples)
        flat = flat[::step]
    lin = _srgb_to_linear(flat.astype(np.float32) / 255.0)
    xyz = lin @ _RGB_TO_XYZ.T
    denom = xyz[:, 0] + xyz[:, 1] + xyz[:, 2]
    valid = denom > 1e-4
    if not np.any(valid):
        return np.array([D65_WHITE_XY[0]], dtype=np.float32), np.array([D65_WHITE_XY[1]], dtype=np.float32), np.array([[128, 128, 128]], dtype=np.uint8)
    x = xyz[valid, 0] / denom[valid]
    y = xyz[valid, 1] / denom[valid]
    return x.astype(np.float32), y.astype(np.float32), flat[valid]


def _xy_to_px(x: float, y: float, w: int, h: int, pad: int = 28) -> tuple[int, int]:
    # Plot domain: x in [0.0, 0.80], y in [0.0, 0.90]
    pw = max(1, w - 2 * pad)
    ph = max(1, h - 2 * pad)
    px = int(round(pad + (x / 0.80) * pw))
    py = int(round(h - pad - (y / 0.90) * ph))
    return px, py


def render_cie1931_scope_rgb(
    rgb_u8: np.ndarray,
    *,
    width: int = 420,
    height: int = 420,
    show_p3: bool = True,
    show_bt2020: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Render a CIE 1931 chromaticity gamut scope RGB image + gamut summary metrics."""
    w, h = max(160, int(width)), max(160, int(height))
    pad = max(20, min(w, h) // 14)
    canvas = np.full((h, w, 3), (12, 15, 22), dtype=np.uint8)

    # 1) Subtle grid lines (0.1 increments)
    for step in range(0, 9):
        gx, _ = _xy_to_px(step * 0.1, 0.0, w, h, pad)
        if pad <= gx <= w - pad:
            cv2.line(canvas, (gx, pad), (gx, h - pad), (24, 30, 44), 1, cv2.LINE_AA)
    for step in range(0, 10):
        _, gy = _xy_to_px(0.0, step * 0.1, w, h, pad)
        if pad <= gy <= h - pad:
            cv2.line(canvas, (pad, gy), (w - pad, gy), (24, 30, 44), 1, cv2.LINE_AA)

    # 2) Muted spectral horseshoe backdrop
    locus_pts = np.array([_xy_to_px(x, y, w, h, pad) for x, y in SPECTRAL_LOCUS_XY], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [locus_pts], 255)
    yy, xx = np.where(mask > 0)
    if yy.size > 0:
        cx = (xx.astype(np.float32) - pad) / max(1.0, float(w - 2 * pad)) * 0.80
        cy = (h - pad - yy.astype(np.float32)) / max(1.0, float(h - 2 * pad)) * 0.90
        cy_safe = np.maximum(cy, 1e-3)
        Y = np.full_like(cx, 0.35)
        X = cx * (Y / cy_safe)
        Z = (1.0 - cx - cy) * (Y / cy_safe)
        lin_rgb = np.stack([X, Y, Z], axis=-1) @ _XYZ_TO_RGB.T
        lin_rgb = np.clip(lin_rgb, 0.0, None)
        mx = np.maximum(np.max(lin_rgb, axis=-1, keepdims=True), 1e-4)
        lin_rgb = (lin_rgb / mx) * 0.24  # muted backdrop so live pixel cloud pops
        srgb = np.clip(lin_rgb ** (1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        canvas[yy, xx] = srgb

    # Horseshoe boundary
    cv2.polylines(canvas, [locus_pts], isClosed=True, color=(120, 134, 162), thickness=1, lineType=cv2.LINE_AA)

    # 3) Gamut reference triangles: BT.2020 (violet), DCI-P3 (amber), Rec.709 (emerald)
    def _draw_tri(primaries, col, thick=1):
        pts = np.array([_xy_to_px(x, y, w, h, pad) for x, y in primaries], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=col, thickness=thick, lineType=cv2.LINE_AA)

    if show_bt2020:
        _draw_tri(BT2020_PRIMARIES_XY, (150, 120, 240), 1)
    if show_p3:
        _draw_tri(DCI_P3_PRIMARIES_XY, (240, 178, 72), 1)
    _draw_tri(REC709_PRIMARIES_XY, (64, 212, 152), 2)

    # D65 Whitepoint marker
    wx, wy = _xy_to_px(D65_WHITE_XY[0], D65_WHITE_XY[1], w, h, pad)
    cv2.drawMarker(canvas, (wx, wy), (235, 240, 255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

    # 4) Live frame chromaticity density scatter cloud
    xs, ys, colors = rgb_u8_to_cie_xy(rgb_u8)
    pw = max(1, w - 2 * pad)
    ph = max(1, h - 2 * pad)
    pxs = np.clip(np.round(pad + (xs / 0.80) * pw).astype(np.int32), 0, w - 1)
    pys = np.clip(np.round(h - pad - (ys / 0.90) * ph).astype(np.int32), 0, h - 1)
    # Brighten plotted scatter pixels so dark/saturated hues remain clearly visible
    plot_col = np.clip(colors.astype(np.float32) * 0.75 + 64.0, 0, 255).astype(np.uint8)
    canvas[pys, pxs] = plot_col

    # Compute summary gamut spread stats
    mean_x = float(np.mean(xs))
    mean_y = float(np.mean(ys))
    dist_d65 = np.hypot(xs - D65_WHITE_XY[0], ys - D65_WHITE_XY[1])
    max_chroma = float(np.percentile(dist_d65, 98)) if dist_d65.size else 0.0
    # Approximate % of Rec.709 gamut area occupied via convex hull of sampled (x, y)
    rec_tri = np.array(REC709_PRIMARIES_XY, dtype=np.float32)
    rec_area = 0.5 * abs(
        rec_tri[0, 0] * (rec_tri[1, 1] - rec_tri[2, 1])
        + rec_tri[1, 0] * (rec_tri[2, 1] - rec_tri[0, 1])
        + rec_tri[2, 0] * (rec_tri[0, 1] - rec_tri[1, 1])
    )
    hull_pts = np.stack([xs, ys], axis=-1).astype(np.float32)
    hull_area = float(cv2.contourArea(cv2.convexHull(hull_pts))) if hull_pts.shape[0] >= 3 else 0.0
    coverage_pct = min(100.0, (hull_area / max(1e-5, rec_area)) * 100.0)

    # Crisp corner legend tags
    cv2.putText(canvas, 'Rec.709', (pad + 4, pad + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (64, 212, 152), 1, cv2.LINE_AA)
    if show_p3:
        cv2.putText(canvas, 'DCI-P3', (pad + 72, pad + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 178, 72), 1, cv2.LINE_AA)
    if show_bt2020:
        cv2.putText(canvas, 'BT.2020', (pad + 132, pad + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 136, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'D65', (wx + 6, wy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 226, 240), 1, cv2.LINE_AA)

    metrics = {
        'mean_x': round(float(mean_x), 4),
        'mean_y': round(float(mean_y), 4),
        'chroma_98pct': round(float(max_chroma), 4),
        'rec709_coverage_pct': round(float(coverage_pct), 1),
    }
    return canvas, metrics
