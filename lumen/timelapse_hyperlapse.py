"""Motion-Blurred Video Hyperlapse (2x-60x) & Deflickered Photo-Folder Time-Lapse Compiler."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
from typing import Iterable

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def _natural_key(path: Path) -> list:
    parts = re.split(r'(\d+)', path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def collect_timelapse_images(folder_or_paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """Collect naturally sorted sequential photos from a directory or iterable of paths."""
    if isinstance(folder_or_paths, (str, Path)):
        root = Path(folder_or_paths)
        if not root.is_dir():
            raise ValueError(f'Photo time-lapse folder not found: {root}')
        paths = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        paths = [Path(p) for p in folder_or_paths if Path(p).is_file()]
    paths.sort(key=_natural_key)
    if len(paths) < 2:
        raise ValueError('At least 2 images are required to compile a time-lapse sequence.')
    return paths


def smooth_exposure_gains(luma_series: list[float], strength: float = 0.55, window: int = 7) -> list[float]:
    """Compute bounded Holy-Grail deflicker gains that remove jitter while preserving sunrise/sunset ramps."""
    n = len(luma_series)
    if n < 3 or strength <= 1e-4:
        return [1.0] * n
    arr = np.asarray(luma_series, dtype=np.float32)
    win = max(3, int(window) | 1)
    pad = win // 2
    padded = np.pad(arr, (pad, pad), mode='edge')
    kernel = np.ones(win, dtype=np.float32) / float(win)
    target = np.convolve(padded, kernel, mode='valid')
    s = float(np.clip(strength, 0.0, 1.0))
    gains = []
    for cur, tgt in zip(arr, target):
        if cur < 0.02:
            gains.append(1.0)
        else:
            raw_g = float(np.clip(tgt / cur, 0.72, 1.38))
            gains.append(1.0 + (raw_g - 1.0) * s)
    return gains


@dataclass(frozen=True)
class HyperlapseResult:
    output_mp4: Path
    source_frames_read: int
    output_frames_written: int
    effective_speed: float


def render_video_hyperlapse(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    speed_factor: float = 8.0,
    motion_blur_frames: int = 4,
    deflicker: float = 0.45,
    target_fps: float = 30.0,
    max_output_frames: int = 600,
    cancel=None,
    progress=None,
) -> HyperlapseResult:
    """Compile a long video into a smooth motion-blurred hyperlapse with temporal exposure deflicker."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open source video for hyperlapse.')
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    w = w - (w % 2)
    h = h - (h % 2)
    total_src = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    speed = max(2.0, min(60.0, float(speed_factor)))
    step = max(2, int(round(speed)))
    blend_n = max(1, min(step, int(motion_blur_frames)))
    fps_out = max(12.0, min(120.0, float(target_fps)))

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ema_luma: float | None = None
    deflicker_s = float(np.clip(deflicker, 0.0, 1.0))

    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps_out:.4f}',
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    src_read = 0
    written = 0
    try:
        assert proc.stdin is not None
        while written < int(max_output_frames):
            if cancel is not None and cancel():
                proc.kill()
                raise InterruptedError('Hyperlapse cancelled')
            acc = None
            got = 0
            for j in range(step):
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                src_read += 1
                if j < blend_n:
                    rgb = cv2.cvtColor(bgr[:h, :w], cv2.COLOR_BGR2RGB).astype(np.float32)
                    acc = rgb if acc is None else (acc + rgb)
                    got += 1
            if acc is None or got == 0:
                break
            blended = acc / float(got)
            if deflicker_s > 1e-3:
                cur_luma = float(np.mean(blended[::4, ::4])) / 255.0
                if ema_luma is None:
                    ema_luma = cur_luma
                else:
                    ema_luma = ema_luma * 0.82 + cur_luma * 0.18
                    if cur_luma > 0.02:
                        gain = 1.0 + (float(np.clip(ema_luma / cur_luma, 0.78, 1.28)) - 1.0) * deflicker_s
                        blended = blended * np.float32(gain)
            out_u8 = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
            proc.stdin.write(out_u8.tobytes())
            written += 1
            if progress and total_src > 0:
                progress(min(0.95, src_read / float(total_src)))
        proc.stdin.close()
        _, err = proc.communicate(timeout=180)
        if proc.returncode != 0 or written == 0:
            raise RuntimeError(f'Hyperlapse encode failed: {err.decode("utf-8", "replace")[:200]}')
    finally:
        cap.release()
    if progress:
        progress(1.0)
    return HyperlapseResult(
        output_mp4=out_path,
        source_frames_read=src_read,
        output_frames_written=written,
        effective_speed=round(float(src_read) / max(1.0, float(written)), 2),
    )


def _fit_cover(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    ih, iw = rgb.shape[:2]
    scale = max(tw / max(1.0, float(iw)), th / max(1.0, float(ih)))
    nw, nh = max(tw, int(round(iw * scale))), max(th, int(round(ih * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return np.ascontiguousarray(resized[y0:y0 + th, x0:x0 + tw])


def render_photo_timelapse(
    folder_or_paths: str | Path | Iterable[str | Path],
    output_mp4: str | Path,
    *,
    fps: float = 30.0,
    width: int = 1920,
    height: int = 1080,
    deflicker: float = 0.55,
    pan_zoom_amount: float = 0.06,
    cancel=None,
    progress=None,
) -> HyperlapseResult:
    """Compile sequential photos into a deflickered time-lapse MP4 with optional smooth zoom drift."""
    paths = collect_timelapse_images(folder_or_paths)
    w = max(64, int(width) - (int(width) % 2))
    h = max(64, int(height) - (int(height) % 2))
    fps_out = max(12.0, min(120.0, float(fps)))
    drift = float(np.clip(pan_zoom_amount, 0.0, 0.25))

    # Pass 1: fast thumbnail luma measurement for Holy-Grail ramp deflicker
    lumas: list[float] = []
    if deflicker > 1e-3:
        for p in paths:
            bgr = cv2.imread(str(p))
            if bgr is None:
                lumas.append(0.5)
            else:
                small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
                lumas.append(float(np.mean(small)) / 255.0)
        gains = smooth_exposure_gains(lumas, strength=deflicker, window=7)
    else:
        gains = [1.0] * len(paths)

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps_out:.4f}',
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    written = 0
    total = len(paths)
    try:
        assert proc.stdin is not None
        for idx, (p, gain) in enumerate(zip(paths, gains)):
            if cancel is not None and cancel():
                proc.kill()
                raise InterruptedError('Photo time-lapse cancelled')
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = idx / max(1.0, float(total - 1))
            zoom = 1.0 + drift * t
            frame = _fit_cover(rgb, int(round(w * zoom)), int(round(h * zoom)))
            fh, fw = frame.shape[:2]
            x0 = max(0, (fw - w) // 2)
            y0 = max(0, (fh - h) // 2)
            crop = frame[y0:y0 + h, x0:x0 + w]
            if abs(gain - 1.0) > 1e-3:
                crop = np.clip(np.round(crop.astype(np.float32) * np.float32(gain)), 0, 255).astype(np.uint8)
            proc.stdin.write(np.ascontiguousarray(crop).tobytes())
            written += 1
            if progress:
                progress(0.95 * (idx + 1) / total)
        proc.stdin.close()
        _, err = proc.communicate(timeout=180)
        if proc.returncode != 0 or written == 0:
            raise RuntimeError(f'Photo time-lapse encode failed: {err.decode("utf-8", "replace")[:200]}')
    finally:
        pass
    if progress:
        progress(1.0)
    return HyperlapseResult(
        output_mp4=out_path,
        source_frames_read=total,
        output_frames_written=written,
        effective_speed=1.0,
    )
