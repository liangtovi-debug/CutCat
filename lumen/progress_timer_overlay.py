"""Video Playback Progress Bar & Elapsed / Countdown Timer Overlay Burner."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary
from .thumbnail_maker import _hex_to_rgb


def apply_progress_timer_frame_rgb(
    rgb_u8: np.ndarray,
    progress_01: float,
    current_sec: float,
    total_sec: float,
    *,
    bar_position: str = 'bottom',  # 'bottom' | 'top' | 'none'
    bar_height_px: int = 10,
    accent_hex: str = '#7C5CFF',
    timer_mode: str = 'elapsed',   # 'none' | 'elapsed' | 'countdown'
) -> np.ndarray:
    """Burn sleek video progress bar & optional elapsed/countdown timer badge onto an RGB uint8 frame."""
    out = np.asarray(rgb_u8, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    ar, ag, ab = _hex_to_rgb(accent_hex)
    frac = max(0.0, min(1.0, float(progress_01)))
    bh = max(4, min(48, int(bar_height_px)))

    if bar_position in ('bottom', 'top'):
        y0 = (h - bh) if bar_position == 'bottom' else 0
        y1 = y0 + bh
        # Dark translucent track background
        out[y0:y1, :] = (out[y0:y1, :].astype(np.float32) * 0.35 + 14.0).astype(np.uint8)
        fill_w = max(1, int(round(w * frac)))
        out[y0:y1, :fill_w] = (ar, ag, ab)
        # Bright playhead cap
        cap_x = min(w - 1, fill_w)
        out[y0:y1, max(0, cap_x - 3):min(w, cap_x + 2)] = (250, 250, 255)

    if timer_mode in ('elapsed', 'countdown'):
        val = max(0.0, (total_sec - current_sec) if timer_mode == 'countdown' else current_sec)
        mm = int(val) // 60
        ss = int(val) % 60
        label = f'-{mm:02d}:{ss:02d}' if timer_mode == 'countdown' else f'{mm:02d}:{ss:02d}'
        scale = max(0.55, h / 960.0)
        thick = max(1, int(round(scale * 2.2)))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad_x, pad_y = 12, 8
        rx1 = w - 16
        rx0 = max(8, rx1 - tw - 2 * pad_x)
        ry0 = 16 if bar_position == 'bottom' else (bh + 14)
        ry1 = min(h - 8, ry0 + th + 2 * pad_y)
        roi = out[ry0:ry1, rx0:rx1]
        out[ry0:ry1, rx0:rx1] = (roi.astype(np.float32) * 0.25 + 12.0).astype(np.uint8)
        cv2.rectangle(out, (rx0, ry0), (rx1, ry1), (ar, ag, ab), 1, cv2.LINE_AA)
        cv2.putText(out, label, (rx0 + pad_x, ry1 - pad_y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 248, 255), thick, cv2.LINE_AA)
    return out


def render_progress_timer_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    bar_position: str = 'bottom',
    bar_height_px: int = 10,
    accent_hex: str = '#7C5CFF',
    timer_mode: str = 'elapsed',
    max_frames: int = 600,
    cancel=None,
    progress=None,
) -> Path:
    """Render video with animated reading progress bar & optional countdown/elapsed timer preserving audio."""
    src = Path(source_video).expanduser()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for progress bar & timer overlay.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))
    total_sec = total / max(1.0, fps)
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_prog_') as td:
        raw_v = Path(td) / 'prog.mp4'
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
                    raise InterruptedError('Progress timer render cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_progress_timer_frame_rgb(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                    idx / max(1, total - 1),
                    idx / max(1.0, fps),
                    total_sec,
                    bar_position=bar_position,
                    bar_height_px=bar_height_px,
                    accent_hex=accent_hex,
                    timer_mode=timer_mode,
                )
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Progress timer encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Progress timer audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
