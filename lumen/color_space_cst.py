"""Offline Mathematical Color Space Transform (CST) Engine & 33^3 .cube 3D LUT Generator.

Supports camera Log-to-Linear EOTF curves, CIE 1931 chromaticity gamut transforms (3x3 matrices),
luminance-preserving filmic highlight roll-off, and direct 3D .cube LUT baking without downloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


INPUT_GAMMAS: tuple[tuple[str, str], ...] = (
    ('slog3', 'Sony S-Log3'),
    ('slog2', 'Sony S-Log2'),
    ('clog3', 'Canon Log 3'),
    ('vlog', 'Panasonic V-Log'),
    ('dlog', 'DJI D-Log'),
    ('flog2', 'Fujifilm F-Log2'),
    ('apple_log', 'Apple Log'),
    ('logc3', 'ARRI LogC3 (EI 800)'),
    ('rec709', 'Rec.709 (BT.1886)'),
    ('srgb', 'sRGB (IEC 61966-2-1)'),
    ('linear', 'Scene Linear'),
)

OUTPUT_GAMMAS: tuple[tuple[str, str], ...] = (
    ('rec709', 'Rec.709 (Standard Video)'),
    ('srgb', 'sRGB (Web / Display)'),
    ('linear', 'Scene Linear'),
)

# Standard CIE 1931 (x, y) primaries + D65 white point
_GAMUT_PRIMARIES: dict[str, tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]] = {
    'rec709': ((0.6400, 0.3300), (0.3000, 0.6000), (0.1500, 0.0600), (0.3127, 0.3290)),
    'sgamut3_cine': ((0.7660, 0.2750), (0.2250, 0.8000), (0.0890, -0.0870), (0.3127, 0.3290)),
    'vgamut': ((0.7300, 0.2800), (0.1650, 0.8400), (0.1000, -0.0300), (0.3127, 0.3290)),
    'fgamut': ((0.7080, 0.2920), (0.1700, 0.7970), (0.1310, 0.0460), (0.3127, 0.3290)),
    'awg3': ((0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020), (0.3127, 0.3290)),
    'dci_p3': ((0.6800, 0.3200), (0.2650, 0.6900), (0.1500, 0.0600), (0.3127, 0.3290)),
    'rec2020': ((0.7080, 0.2920), (0.1700, 0.7970), (0.1310, 0.0460), (0.3127, 0.3290)),
}

COLOR_GAMUTS: tuple[tuple[str, str], ...] = (
    ('sgamut3_cine', 'S-Gamut3.Cine'),
    ('vgamut', 'V-Gamut'),
    ('fgamut', 'F-Gamut'),
    ('awg3', 'Wide Gamut 3 (LogC3)'),
    ('dci_p3', 'Display P3 (D65)'),
    ('rec2020', 'Rec.2020'),
    ('rec709', 'Rec.709 / sRGB'),
)

OUTPUT_GAMUTS: tuple[tuple[str, str], ...] = (
    ('rec709', 'Rec.709 / sRGB'),
    ('dci_p3', 'Display P3 (D65)'),
    ('rec2020', 'Rec.2020'),
)


@dataclass(frozen=True)
class CSTConfig:
    input_gamma: str = 'slog3'
    input_gamut: str = 'sgamut3_cine'
    output_gamma: str = 'rec709'
    output_gamut: str = 'rec709'
    exposure_ev: float = 0.0          # -3.0 .. +3.0 stops in scene linear space
    saturation: float = 1.0           # 0.0 .. 1.8
    highlight_rolloff: bool = True    # smooth filmic highlight shoulder compression


def _rgb_to_xyz_matrix(gamut: str) -> np.ndarray:
    (rx, ry), (gx, gy), (bx, by), (wx, wy) = _GAMUT_PRIMARIES.get(gamut, _GAMUT_PRIMARIES['rec709'])
    M = np.array([
        [rx / ry, gx / gy, bx / by],
        [1.0, 1.0, 1.0],
        [(1.0 - rx - ry) / ry, (1.0 - gx - gy) / gy, (1.0 - bx - by) / by],
    ], dtype=np.float64)
    W = np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy], dtype=np.float64)
    S = np.linalg.solve(M, W)
    return M * S[None, :]


def gamut_transform_matrix(src_gamut: str, dst_gamut: str) -> np.ndarray:
    """Compute exact 3x3 linear RGB gamut conversion matrix via CIE XYZ (D65)."""
    if src_gamut == dst_gamut:
        return np.eye(3, dtype=np.float32)
    m_src = _rgb_to_xyz_matrix(src_gamut)
    m_dst_inv = np.linalg.inv(_rgb_to_xyz_matrix(dst_gamut))
    return (m_dst_inv @ m_src).astype(np.float32)


def decode_to_linear(x: np.ndarray, gamma: str) -> np.ndarray:
    """Decode encoded camera log or display signal [0..1] to scene-referred linear light."""
    v = np.asarray(x, dtype=np.float32)
    if gamma == 'linear':
        return v
    if gamma == 'srgb':
        return np.where(v <= 0.04045, v / 12.92, np.power(np.maximum((v + 0.055) / 1.055, 0.0), 2.4)).astype(np.float32)
    if gamma == 'rec709':
        return np.where(v < 0.081, v / 4.5, np.power(np.maximum((v + 0.099) / 1.099, 0.0), 1.0 / 0.45)).astype(np.float32)
    if gamma == 'slog3':
        cut = 171.2102946929 / 1023.0
        lin_lo = (v * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0)
        lin_hi = np.power(10.0, (v * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
        return np.where(v >= cut, lin_hi, lin_lo).astype(np.float32)
    if gamma == 'slog2':
        v_s = (v - 0.030001222851889303) / 0.9
        return np.where(
            v < 0.030001222851889303,
            (v - 0.030001222851889303) / 3.53881278538813,
            0.219 * (np.power(10.0, (v_s - 0.616596 - 0.03) / 0.432699) - 0.037584) / 0.9,
        ).astype(np.float32)
    if gamma == 'clog3':
        return np.where(
            v < 0.097465473,
            -(np.power(10.0, (0.12783901 - v) / 0.36726845) - 1.0) / 14.98325,
            np.where(
                v <= 0.15277891,
                (v - 0.12512219) / 1.9754798,
                (np.power(10.0, (v - 0.12267545) / 0.36726845) - 1.0) / 14.98325,
            ),
        ).astype(np.float32)
    if gamma == 'vlog':
        return np.where(
            v < 0.181,
            (v - 0.125) / 5.6,
            np.power(10.0, (v - 0.598206) / 0.241514) - 0.00873,
        ).astype(np.float32)
    if gamma == 'dlog':
        return np.where(
            v <= 0.14,
            (v - 0.0929) / 6.025,
            (np.power(10.0, (v - 0.584555) / 0.256663) - 0.0108) / 0.9892,
        ).astype(np.float32)
    if gamma == 'flog2':
        a, b, c, d, e, f, cut2 = 5.555556, 0.064829, 0.245281, 0.384316, 8.799461, 0.092864, 0.100686685370811
        return np.where(v >= cut2, (np.power(10.0, (v - d) / c) - b) / a, (v - f) / e).astype(np.float32)
    if gamma == 'apple_log':
        r_t = 0.01
        r0 = -0.05641088
        c_p = 47.28711236
        beta = 0.00964052
        g_p = 0.08550479
        delta = 0.69336945
        p_t = c_p * ((r_t - r0) ** 2)
        lin_lo = np.sqrt(np.maximum(v, 0.0) / c_p) + r0
        lin_hi = np.power(2.0, (v - delta) / g_p) - beta
        return np.where(v < p_t, lin_lo, lin_hi).astype(np.float32)
    if gamma == 'logc3':
        cut = 0.1496582
        return np.where(
            v > cut,
            (np.power(10.0, (v - 0.385537) / 0.2471896) - 0.052272) / 5.555556,
            (v - 0.092809) / 5.367655,
        ).astype(np.float32)
    return v


def encode_from_linear(lin: np.ndarray, gamma: str) -> np.ndarray:
    """Encode scene/display linear light [0..1] into target display gamma."""
    v = np.maximum(np.asarray(lin, dtype=np.float32), 0.0)
    if gamma == 'linear':
        return np.clip(v, 0.0, 1.0).astype(np.float32)
    if gamma == 'srgb':
        out = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    # Default Rec.709 OETF
    out = np.where(v < 0.018, 4.5 * v, 1.099 * np.power(v, 0.45) - 0.099)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_filmic_rolloff(lin_rgb: np.ndarray) -> np.ndarray:
    """Luminance-preserving smooth highlight shoulder above 0.18 middle-gray so skies roll off cleanly."""
    # Scale middle-gray nicely while compressing bright scene-linear highlights smoothly into [0, 1]
    x = np.maximum(lin_rgb, 0.0)
    y = np.float32(0.2126) * x[..., 0] + np.float32(0.7152) * x[..., 1] + np.float32(0.0722) * x[..., 2]
    # Filmic toe/shoulder rational curve mapping 0.18 -> ~0.18 and +inf -> 1.0
    y_mapped = (y * (np.float32(1.0) + y * np.float32(0.18))) / (np.float32(1.0) + y * np.float32(1.12))
    scale = np.where(y > 1e-6, y_mapped / np.maximum(y, 1e-6), 1.0)
    mapped = x * scale[..., None]
    # Gentle highlight desaturation toward neutral white when channels clip > 1.0
    max_c = np.max(mapped, axis=-1, keepdims=True)
    desat_w = np.clip((max_c - np.float32(0.85)) * np.float32(1.2), 0.0, 0.65)
    lum_m = (np.float32(0.2126) * mapped[..., 0] + np.float32(0.7152) * mapped[..., 1] + np.float32(0.0722) * mapped[..., 2])[..., None]
    blended = mapped * (np.float32(1.0) - desat_w) + lum_m * desat_w
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def apply_cst_f32(rgb_f32: np.ndarray, cfg: CSTConfig) -> np.ndarray:
    """Transform float32 RGB array (any shape (..., 3)) through full CST pipeline."""
    src = np.clip(np.asarray(rgb_f32, dtype=np.float32), 0.0, 1.0)
    lin = decode_to_linear(src, cfg.input_gamma)
    if abs(cfg.exposure_ev) > 1e-4:
        lin = lin * np.float32(2.0 ** float(np.clip(cfg.exposure_ev, -4.0, 4.0)))

    mat = gamut_transform_matrix(cfg.input_gamut, cfg.output_gamut)
    lin = np.tensordot(lin, mat.T, axes=([-1], [0])).astype(np.float32)

    if cfg.highlight_rolloff:
        lin = _apply_filmic_rolloff(lin)
    else:
        lin = np.clip(lin, 0.0, 1.0)

    out = encode_from_linear(lin, cfg.output_gamma)
    sat = float(np.clip(cfg.saturation, 0.0, 2.0))
    if abs(sat - 1.0) > 1e-4:
        luma = (np.float32(0.2126) * out[..., 0] + np.float32(0.7152) * out[..., 1] + np.float32(0.0722) * out[..., 2])[..., None]
        out = np.clip(luma + (out - luma) * np.float32(sat), 0.0, 1.0).astype(np.float32)
    return out


def apply_cst_rgb(rgb_u8: np.ndarray, cfg: CSTConfig) -> np.ndarray:
    """Apply Color Space Transform to an RGB uint8 frame."""
    f = np.asarray(rgb_u8, dtype=np.float32) * np.float32(1.0 / 255.0)
    out = apply_cst_f32(f, cfg)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def bake_cst_to_cube(cfg: CSTConfig, output_cube: str | Path, *, size: int = 33) -> Path:
    """Bake any CSTConfig into a standard 3D .cube LUT file (RGB fastest-R lattice order)."""
    n = max(9, min(65, int(size)))
    grid = np.linspace(0.0, 1.0, n, dtype=np.float32)
    b_g, g_g, r_g = np.meshgrid(grid, grid, grid, indexing='ij')
    pts = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=-1)
    mapped = apply_cst_f32(pts, cfg)

    out_path = Path(output_cube).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "CutCat CST {cfg.input_gamma} {cfg.input_gamut} to {cfg.output_gamma} {cfg.output_gamut}"',
        f'LUT_3D_SIZE {n}',
        'DOMAIN_MIN 0.0 0.0 0.0',
        'DOMAIN_MAX 1.0 1.0 1.0',
    ]
    lines.extend(f'{r:.6f} {g:.6f} {b:.6f}' for r, g, b in mapped)
    out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out_path


def render_cst_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: CSTConfig,
    *,
    max_frames: int = 900,
    cancel=None,
    progress=None,
) -> Path:
    """Apply CST directly via baked temporary 33^3 .cube LUT + FFmpeg lut3d (hardware fast & audio preserved)."""
    src = Path(source_video)
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_cst_') as td:
        cube_file = Path(td) / 'cst_transform.cube'
        bake_cst_to_cube(cfg, cube_file, size=33)
        esc = str(cube_file).replace('\\', '/').replace(':', '\\:')
        vf = f"lut3d=file='{esc}':interp=tetrahedral"
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-vf', vf,
            '-frames:v', str(max(1, int(max_frames))),
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
            str(out_path),
        ]
        if cancel is not None and cancel():
            raise InterruptedError('CST render cancelled')
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(f'CST render failed: {proc.stderr[:220]}')
    if progress:
        progress(1.0)
    return out_path
