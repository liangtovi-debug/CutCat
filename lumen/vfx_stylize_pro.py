"""Stylize Pro VFX: Selective Color Splash (Keep 1 Hue + B&W), Anime Cel-Shade Ink, Manga Halftone & Time-Slice Slit-Scan."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


STYLIZE_MODES: tuple[tuple[str, str], ...] = (
    ('color_splash', 'Selective Color Splash (1 Hue + B&W)'),
    ('anime_cel', 'Anime Cel-Shade & Ink Outlines'),
    ('manga_halftone', 'Retro Manga Halftone Print'),
    ('slit_scan', 'Temporal Slit-Scan Wave Warp'),
)


def apply_color_splash_rgb(
    rgb_u8: np.ndarray,
    *,
    target_hue_deg: float = 0.0,
    hue_width_deg: float = 28.0,
    min_sat: float = 0.22,
    bw_contrast: float = 1.12,
) -> np.ndarray:
    """Keep one chosen hue vivid while converting all other tones smoothly into punchy monochrome."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_deg = hsv[:, :, 0] * 2.0  # OpenCV hue 0..179 -> 0..358 deg
    sat = hsv[:, :, 1] / 255.0

    tgt = float(target_hue_deg) % 360.0
    diff = np.abs(hue_deg - tgt)
    diff = np.minimum(diff, 360.0 - diff)
    hw = max(6.0, float(hue_width_deg))
    hue_mask = np.clip(1.0 - np.maximum(0.0, diff - hw * 0.55) / max(4.0, hw * 0.45), 0.0, 1.0)
    sat_mask = np.clip((sat - float(min_sat) * 0.65) / max(0.05, float(min_sat) * 0.65), 0.0, 1.0)
    keep = (hue_mask * sat_mask)[:, :, None]

    f = img.astype(np.float32) / 255.0
    gray = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    gray = np.clip((gray - 0.5) * float(bw_contrast) + 0.5, 0.0, 1.0)[:, :, None]
    out = gray * (1.0 - keep) + f * keep
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def apply_anime_cel_shade_rgb(rgb_u8: np.ndarray, *, levels: int = 6, edge_strength: float = 0.75) -> np.ndarray:
    """Bilateral posterized cel-shading with crisp adaptive anime ink contour outlines."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    smooth = cv2.bilateralFilter(img, d=7, sigmaColor=55, sigmaSpace=55)
    lv = max(3, min(12, int(levels)))
    step = 255.0 / lv
    quant = np.clip(np.round(smooth.astype(np.float32) / step) * step, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
    edges = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4,
    )
    edge_mask = (edges.astype(np.float32) / 255.0)[:, :, None]
    ink_k = max(0.0, min(1.0, float(edge_strength)))
    out = quant.astype(np.float32) * (1.0 - ink_k + ink_k * edge_mask)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_manga_halftone_rgb(rgb_u8: np.ndarray, *, dot_spacing: int = 6) -> np.ndarray:
    """Crisp black-and-white Japanese manga screentone halftone dot stylization."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = np.clip((gray - 0.5) * 1.25 + 0.5, 0.0, 1.0)
    sp = max(4, min(14, int(dot_spacing)))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 45-degree rotated halftone dot screen
    u = (xx * 0.7071 + yy * 0.7071) / float(sp)
    v = (-xx * 0.7071 + yy * 0.7071) / float(sp)
    screen = 0.5 + 0.25 * (np.cos(2.0 * np.pi * u) + np.cos(2.0 * np.pi * v))
    dots = (gray >= screen).astype(np.float32)

    # Bold manga ink edges
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0), 70, 160)
    dots[edges > 0] = 0.0
    # Warm manga paper tint
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(np.round(dots * 246 + 10), 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(np.round(dots * 242 + 10), 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(np.round(dots * 234 + 12), 0, 255).astype(np.uint8)
    return out


def render_stylize_pro_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    mode: str = 'color_splash',
    target_hue_deg: float = 0.0,
    hue_width_deg: float = 28.0,
    max_frames: int = 450,
    cancel=None,
    progress=None,
) -> Path:
    """Render Color Splash, Anime Cel-Shade, Manga Halftone or Slit-Scan Warp MP4 preserving audio."""
    src = Path(source_video).expanduser()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for stylization.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slit_buf: deque[np.ndarray] = deque(maxlen=24)

    with tempfile.TemporaryDirectory(prefix='cutcat_sty_') as td:
        raw_v = Path(td) / 'stylize.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        idx = 0
        try:
            assert proc.stdin is not None
            while idx < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Stylize render cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if mode == 'anime_cel':
                    out_rgb = apply_anime_cel_shade_rgb(rgb)
                elif mode == 'manga_halftone':
                    out_rgb = apply_manga_halftone_rgb(rgb)
                elif mode == 'slit_scan':
                    slit_buf.append(rgb)
                    n_b = len(slit_buf)
                    out_rgb = np.empty_like(rgb)
                    band_h = max(1, h // max(1, n_b))
                    for bi in range(n_b):
                        y0 = bi * band_h
                        y1 = h if bi == n_b - 1 else min(h, (bi + 1) * band_h)
                        if y0 < y1:
                            out_rgb[y0:y1] = slit_buf[n_b - 1 - bi][y0:y1]
                else:
                    out_rgb = apply_color_splash_rgb(rgb, target_hue_deg=target_hue_deg, hue_width_deg=hue_width_deg)
                proc.stdin.write(out_rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Stylize encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Stylize audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
