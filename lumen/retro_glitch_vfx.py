"""RGB Chromatic Glitch, 1990s VHS Analog Tape, CRT Scanlines & Bad-TV VFX Engine."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


RETRO_GLITCH_MODES: tuple[tuple[str, str], ...] = (
    ('rgb_glitch', 'RGB Chromatic Glitch & Slice Tear'),
    ('vhs_tape', 'VHS 1990s Analog Tape & Tracking'),
    ('crt_scanline', 'Retro CRT Scanlines & Phosphor Glow'),
    ('bad_tv', 'Bad-TV Signal Dropout & Static'),
)


@dataclass(frozen=True)
class RetroGlitchConfig:
    mode: str = 'rgb_glitch'
    intensity: float = 0.65         # 0.0 .. 1.0
    chromatic_shift: float = 10.0   # 0 .. 40 px horizontal R/B separation
    scanline_alpha: float = 0.25    # 0.0 .. 0.8 scanline darkening
    noise_amount: float = 0.16      # 0.0 .. 0.6 analog snow/grain
    show_vhs_timestamp: bool = False
    seed: int = 7


def _rgb_shift(img: np.ndarray, shift_px: int) -> np.ndarray:
    if shift_px == 0:
        return img
    out = img.copy()
    out[:, :, 0] = np.roll(img[:, :, 0], shift_px, axis=1)
    out[:, :, 2] = np.roll(img[:, :, 2], -shift_px, axis=1)
    return out


def _apply_scanlines(img: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.01:
        return img
    h = img.shape[0]
    step = 2 if h < 900 else 4
    out = img.copy()
    factor = np.float32(1.0 - float(np.clip(alpha, 0.0, 0.85)))
    rows = np.arange(0, h, step)
    out[rows] = np.clip(np.round(out[rows].astype(np.float32) * factor), 0, 255).astype(np.uint8)
    return out


def _draw_vhs_osd(img: np.ndarray, frame_idx: int, fps: float) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max(0.55, w / 960.0)
    thick = max(1, int(round(scale * 2.0)))
    sec = frame_idx / max(1.0, float(fps))
    mm, ss = int(sec // 60) % 60, int(sec) % 60
    ff = int((sec - int(sec)) * fps)
    out = img.copy()
    cv2.putText(out, 'PLAY >', (int(w * 0.06), int(h * 0.11)), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 245, 235), thick, cv2.LINE_AA)
    cv2.putText(out, f'SP  00:{mm:02d}:{ss:02d}:{ff:02d}', (int(w * 0.06), int(h * 0.90)), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.85, (235, 245, 235), thick, cv2.LINE_AA)
    return out


def apply_retro_glitch_rgb(
    rgb_u8: np.ndarray,
    frame_idx: int,
    fps: float,
    cfg: RetroGlitchConfig,
) -> np.ndarray:
    """Apply vectorized RGB Glitch, VHS Tape, CRT Scanlines, or Bad-TV Static to RGB uint8 frame."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    amp = float(np.clip(cfg.intensity, 0.0, 1.0))
    if amp <= 1e-4:
        return img
    rng = np.random.default_rng(int(cfg.seed) * 10007 + int(frame_idx) * 97 + 13)
    shift_px = int(round(cfg.chromatic_shift * (w / 1280.0) * amp))

    if cfg.mode == 'vhs_tape':
        # 1. Analog YCrCb chroma bandwidth bleed (horizontal low-pass on Cr/Cb)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        cw = max(16, w // 6)
        ycrcb[:, :, 1] = cv2.resize(cv2.resize(ycrcb[:, :, 1], (cw, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        ycrcb[:, :, 2] = cv2.resize(cv2.resize(ycrcb[:, :, 2], (cw, h), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        out = _rgb_shift(out, max(1, shift_px // 2))
        # 2. Moving head-switching tracking band
        bar_y = int(((frame_idx * 9) % max(1, h)))
        bar_h = max(6, int(h * 0.045 * amp))
        y1 = min(h, bar_y + bar_h)
        jitter = int(round(w * 0.025 * amp * math.sin(frame_idx * 1.7)))
        out[bar_y:y1] = np.roll(out[bar_y:y1], jitter, axis=1)
        band_noise = rng.integers(0, int(75 * amp) + 1, size=(y1 - bar_y, w, 1), dtype=np.uint8)
        out[bar_y:y1] = np.minimum(255, out[bar_y:y1].astype(np.uint16) + band_noise).astype(np.uint8)
        # 3. Bottom head-switch tear strip
        bot_h = max(4, int(h * 0.025))
        out[h - bot_h:] = np.roll(out[h - bot_h:], int(w * 0.03 * amp), axis=1)
        out = _apply_scanlines(out, cfg.scanline_alpha * amp)
    elif cfg.mode == 'crt_scanline':
        # Phosphor glow + RGB subpixel separation + curved vignette + scanlines
        out = _rgb_shift(img, max(1, shift_px // 2))
        glow = cv2.GaussianBlur(cv2.resize(out, (max(32, w // 4), max(32, h // 4)), interpolation=cv2.INTER_AREA), (0, 0), sigmaX=2.2)
        glow_full = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.addWeighted(out, 1.0, glow_full, 0.28 * amp, 0)
        out = _apply_scanlines(out, max(0.18, cfg.scanline_alpha) * amp)
        # Subtle radial CRT corner vignette via separable 1D coordinates
        nx = (np.linspace(-1.0, 1.0, w, dtype=np.float32))[None, :]
        ny = (np.linspace(-1.0, 1.0, h, dtype=np.float32))[:, None]
        vig = np.clip(1.0 - (nx * nx + ny * ny) * np.float32(0.28 * amp), 0.35, 1.0)
        out = np.clip(np.round(out.astype(np.float32) * vig[:, :, None]), 0, 255).astype(np.uint8)
    elif cfg.mode == 'bad_tv':
        out = _rgb_shift(img, int(round(shift_px * (0.5 + rng.random()))))
        # Horizontal line tears + bright static snow
        n_bars = max(3, int(round(12 * amp)))
        for _ in range(n_bars):
            y0 = int(rng.integers(0, max(1, h - 8)))
            bh = int(rng.integers(2, max(4, int(h * 0.06))))
            y1 = min(h, y0 + bh)
            dx = int(rng.integers(-int(w * 0.08 * amp) - 1, int(w * 0.08 * amp) + 2))
            out[y0:y1] = np.roll(out[y0:y1], dx, axis=1)
        snow_s = max(0.15, float(cfg.noise_amount)) * amp
        snow = rng.integers(0, 256, size=(max(16, h // 2), max(16, w // 2), 1), dtype=np.uint8)
        snow_full = cv2.resize(snow, (w, h), interpolation=cv2.INTER_NEAREST)[:, :, None]
        out = np.clip(np.round(out.astype(np.float32) * (1.0 - snow_s * 0.65) + snow_full.astype(np.float32) * (snow_s * 0.65)), 0, 255).astype(np.uint8)
        out = _apply_scanlines(out, cfg.scanline_alpha * amp)
    else:  # rgb_glitch
        pulse = 0.55 + 0.45 * abs(math.sin(frame_idx * 0.85))
        out = _rgb_shift(img, max(1, int(round(shift_px * pulse))))
        n_slices = max(3, int(round(10 * amp)))
        max_dx = max(4, int(round(w * 0.075 * amp * pulse)))
        for _ in range(n_slices):
            y0 = int(rng.integers(0, max(1, h - 6)))
            bh = int(rng.integers(max(3, h // 80), max(8, h // 14)))
            y1 = min(h, y0 + bh)
            dx = int(rng.integers(-max_dx, max_dx + 1))
            ch = int(rng.integers(0, 4))
            if ch == 3:
                out[y0:y1] = np.roll(out[y0:y1], dx, axis=1)
            else:
                out[y0:y1, :, ch] = np.roll(out[y0:y1, :, ch], dx, axis=1)
        out = _apply_scanlines(out, cfg.scanline_alpha * 0.5 * amp)

    if cfg.noise_amount > 0.02 and cfg.mode != 'bad_tv':
        sigma = float(cfg.noise_amount) * 32.0 * amp
        grain = rng.normal(0.0, sigma, size=(max(16, h // 2), max(16, w // 2), 1)).astype(np.float32)
        grain_full = cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        out = np.clip(np.round(out.astype(np.float32) + grain_full), 0, 255).astype(np.uint8)

    if cfg.show_vhs_timestamp:
        out = _draw_vhs_osd(out, frame_idx, fps)
    return out


def render_retro_glitch_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: RetroGlitchConfig,
    *,
    max_frames: int = 600,
    cancel=None,
    progress=None,
) -> Path:
    """Render RGB Glitch / VHS / CRT / Bad-TV VFX onto an MP4 preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for retro/glitch VFX')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_glitch_') as td:
        raw_v = Path(td) / 'glitch.mp4'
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
                    raise InterruptedError('Retro glitch render cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_retro_glitch_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx, fps, cfg)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Retro glitch encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Retro glitch audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
