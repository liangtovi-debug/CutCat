"""CinemaDNG & 16-Bit Linear RAW Sequence Decoder + Non-Destructive Metadata Colorist (ISO / Kelvin WB / Roll-Off)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


RAW_EXTS = {'.dng', '.tif', '.tiff', '.png'}

BAYER_PATTERNS: tuple[tuple[str, str], ...] = (
    ('auto_rgb', 'Auto (16-bit Linear RGB / Debayer RGGB)'),
    ('rggb', 'Bayer CFA RGGB'),
    ('bggr', 'Bayer CFA BGGR'),
    ('grbg', 'Bayer CFA GRBG'),
    ('gbrg', 'Bayer CFA GBRG'),
)

RAW_COLOR_SCIENCES: tuple[tuple[str, str], ...] = (
    ('filmic_709', 'Cinema Filmic Rec.709 (Smooth Highlight Shoulder)'),
    ('rec709', 'Standard Broadcast Rec.709'),
    ('log_flat', 'Flat Wide-DR Log Output (For Downstream Grading)'),
)


@dataclass(frozen=True)
class CinemaRawDevelopConfig:
    exposure_ev: float = 0.0           # -4.0 .. +4.0 stops (ISO gain in linear space)
    kelvin: float = 5600.0             # 2500K .. 10000K white balance
    tint: float = 0.0                  # -50 .. +50 green/magenta tint
    highlight_recovery: float = 0.35   # 0.0 .. 1.0 soft shoulder roll-off
    shadow_lift: float = 0.0           # -0.3 .. +0.4
    saturation: float = 1.05           # 0.0 .. 1.8
    bayer_pattern: str = 'auto_rgb'
    color_science: str = 'filmic_709'


def _natural_key(path: Path) -> list:
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', path.name.lower())]


def collect_raw_sequence(folder_or_file: str | Path) -> list[Path]:
    """Collect naturally sorted CinemaDNG / 16-bit TIFF RAW frames from a folder or single file."""
    p = Path(folder_or_file)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise ValueError(f'CinemaDNG / RAW folder not found: {p}')
    files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in RAW_EXTS]
    files.sort(key=_natural_key)
    if not files:
        raise ValueError('No .dng / .tif / .tiff / 16-bit .png RAW sequence frames found in folder.')
    return files


def decode_raw_frame_linear(path: str | Path, bayer_pattern: str = 'auto_rgb') -> np.ndarray:
    """Decode a 16-bit CinemaDNG / TIFF / Bayer CFA image into linear float32 RGB [0..1+]."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f'Unable to decode RAW frame: {Path(path).name}')
    if raw.ndim == 2:
        code_map = {
            'rggb': cv2.COLOR_BAYER_BG2RGB,
            'bggr': cv2.COLOR_BAYER_RG2RGB,
            'grbg': cv2.COLOR_BAYER_GB2RGB,
            'gbrg': cv2.COLOR_BAYER_GR2RGB,
        }
        code = code_map.get(bayer_pattern, cv2.COLOR_BAYER_BG2RGB)
        rgb = cv2.cvtColor(raw, code)
    else:
        rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)

    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) * np.float32(1.0 / 65535.0)
    if rgb.dtype == np.uint8:
        f = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
        return np.power(np.clip(f, 0.0, 1.0), np.float32(2.2))
    return np.maximum(rgb.astype(np.float32), 0.0)


def _wb_gains_from_kelvin(kelvin: float, tint: float) -> tuple[float, float, float]:
    """Compute smooth linear-light RGB white balance multipliers relative to 5600K D56 neutral."""
    k = float(np.clip(kelvin, 2500.0, 10000.0))
    # Warmth shift: higher Kelvin setting warms scene (raises R, lowers B)
    shift = (k - 5600.0) / 4400.0
    r_g = float(np.clip(1.0 + shift * 0.48, 0.55, 1.75))
    b_g = float(np.clip(1.0 - shift * 0.45, 0.55, 1.75))
    t_shift = float(np.clip(tint, -50.0, 50.0)) / 100.0
    g_g = float(np.clip(1.0 - t_shift * 0.35, 0.70, 1.35))
    return r_g, g_g, b_g


def develop_linear_raw_to_rgb8(linear_rgb: np.ndarray, cfg: CinemaRawDevelopConfig) -> np.ndarray:
    """Develop linear float32 RAW sensor data using ISO EV, Kelvin WB, highlight recovery & chosen color science."""
    lin = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    # 1. Non-destructive linear ISO exposure & Kelvin/Tint white balance
    ev_gain = np.float32(2.0 ** float(np.clip(cfg.exposure_ev, -4.0, 4.0)))
    rg, gg, bg = _wb_gains_from_kelvin(cfg.kelvin, cfg.tint)
    gains = np.array([rg, gg, bg], dtype=np.float32) * ev_gain
    lin = lin * gains[None, None, :]

    # 2. Highlight recovery (smooth knee compression above 0.75) & shadow lift
    hr = float(np.clip(cfg.highlight_recovery, 0.0, 1.0))
    if hr > 1e-3:
        knee = np.float32(0.75)
        excess = np.maximum(lin - knee, 0.0)
        lin = np.where(lin > knee, knee + excess / (np.float32(1.0) + excess * np.float32(1.8 * hr + 0.35)), lin)
    sh = float(np.clip(cfg.shadow_lift, -0.35, 0.45))
    if abs(sh) > 1e-4:
        lin = np.maximum(0.0, lin + np.float32(sh * 0.14) * np.power(np.clip(1.0 - lin, 0.0, 1.0), np.float32(2.2)))

    # 3. Color science OETF
    if cfg.color_science == 'log_flat':
        # Wide-DR smooth log curve for downstream color grading
        out = np.clip(np.log1p(lin * np.float32(14.0)) / np.float32(np.log1p(14.0)), 0.0, 1.0)
    elif cfg.color_science == 'rec709':
        c = np.clip(lin, 0.0, 1.0)
        out = np.where(c < 0.018, 4.5 * c, 1.099 * np.power(c, 0.45) - 0.099)
    else:  # filmic_709
        y = np.float32(0.2126) * lin[..., 0] + np.float32(0.7152) * lin[..., 1] + np.float32(0.0722) * lin[..., 2]
        y_m = (y * (np.float32(1.0) + y * np.float32(0.22))) / (np.float32(1.0) + y * np.float32(1.15))
        scale = np.where(y > 1e-6, y_m / np.maximum(y, 1e-6), 1.0)
        c = np.clip(lin * scale[..., None], 0.0, 1.0)
        out = np.where(c < 0.018, 4.5 * c, 1.099 * np.power(c, 0.45) - 0.099)

    sat = float(np.clip(cfg.saturation, 0.0, 2.0))
    if abs(sat - 1.0) > 1e-4:
        luma = (np.float32(0.2126) * out[..., 0] + np.float32(0.7152) * out[..., 1] + np.float32(0.0722) * out[..., 2])[..., None]
        out = np.clip(luma + (out - luma) * np.float32(sat), 0.0, 1.0)
    return np.clip(np.rint(out * np.float32(255.0)), 0, 255).astype(np.uint8)


def render_raw_sequence_to_mp4(
    folder_or_file: str | Path,
    output_mp4: str | Path,
    cfg: CinemaRawDevelopConfig,
    *,
    fps: float = 24.0,
    max_width: int = 1920,
) -> tuple[Path, int]:
    """Decode & develop a CinemaDNG / 16-bit TIFF RAW sequence into an even-aligned H.264 MP4."""
    frames = collect_raw_sequence(folder_or_file)
    first = develop_linear_raw_to_rgb8(decode_raw_frame_linear(frames[0], cfg.bayer_pattern), cfg)
    h, w = first.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        w, h = int(round(w * scale)), int(round(h * scale))
    w = max(32, w - (w % 2))
    h = max(32, h - (h % 2))

    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{max(12.0, float(fps)):.4f}',
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '16',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    for fp in frames:
        lin = decode_raw_frame_linear(fp, cfg.bayer_pattern)
        rgb = develop_linear_raw_to_rgb8(lin, cfg)
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        written += 1
    proc.stdin.close()
    _, err = proc.communicate(timeout=240)
    if proc.returncode != 0 or written == 0:
        raise RuntimeError(f'CinemaDNG RAW encode failed: {err.decode("utf-8", "replace")[:200]}')
    return out_path, written
