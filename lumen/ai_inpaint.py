"""Offline Video Object Removal / Inpainting (OpenCV Telea / Navier-Stokes + Temporal Blend)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


def inpaint_frame_rgb(
    rgb: np.ndarray,
    box_norm: tuple[float, float, float, float],
    *,
    method: str = 'telea',
    radius: int = 5,
    prev_patch: np.ndarray | None = None,
    temporal_blend: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Inpaint a normalized ``(x0, y0, x1, y1)`` region cleanly on one RGB8 frame."""
    import cv2
    h, w = rgb.shape[:2]
    x0 = max(0, min(w - 2, int(round(min(box_norm[0], box_norm[2]) * w))))
    y0 = max(0, min(h - 2, int(round(min(box_norm[1], box_norm[3]) * h))))
    x1 = max(x0 + 2, min(w, int(round(max(box_norm[0], box_norm[2]) * w))))
    y1 = max(y0 + 2, min(h, int(round(max(box_norm[1], box_norm[3]) * h))))

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    flag = cv2.INPAINT_NS if method == 'ns' else cv2.INPAINT_TELEA
    repaired_bgr = cv2.inpaint(bgr, mask, max(2, int(radius)), flag)
    repaired_rgb = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)
    patch = repaired_rgb[y0:y1, x0:x1].copy()
    if prev_patch is not None and prev_patch.shape == patch.shape and temporal_blend > 0:
        tb = float(np.clip(temporal_blend, 0.0, 0.6))
        blended = np.clip(patch.astype(np.float32) * (1.0 - tb) + prev_patch.astype(np.float32) * tb, 0, 255).astype(np.uint8)
        repaired_rgb[y0:y1, x0:x1] = blended
        patch = blended
    return repaired_rgb, patch


def inpaint_video_region(
    source_video: str | Path,
    box_norm: tuple[float, float, float, float],
    output_mp4: str | Path,
    *,
    start_frame: int = 0,
    max_frames: int = 240,
    method: str = 'telea',
    radius: int = 5,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Remove an unwanted static object/watermark across a video clip cleanly offline."""
    import cv2
    src = Path(source_video).expanduser().resolve()
    out = Path(output_mp4).expanduser().absolute()
    if not src.is_file():
        raise ValueError('Source video file does not exist for object removal.')
    if out.exists():
        raise ValueError('Output file already exists. Choose a new filename.')
    if not ffmpeg_available():
        raise RuntimeError('Install FFmpeg and ffprobe and add them to PATH.')

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Unable to open video file for object removal.')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(start_frame)))
        total = max(1, int(max_frames))

        cmd = [
            ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}', '-i', 'pipe:0',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(out),
        ]
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creationflags)
        prev_patch = None
        try:
            for idx in range(total):
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    raise RuntimeError('Object removal cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cleaned, prev_patch = inpaint_frame_rgb(rgb, box_norm, method=method, radius=radius, prev_patch=prev_patch)
                proc.stdin.write(cleaned.tobytes())
                if progress:
                    progress((idx + 1) / total)
            proc.stdin.close()
            _, stderr = proc.communicate(timeout=180)
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f'Object removal encode failed: {stderr.decode(errors="replace")[-240:]}')
        except Exception:
            proc.kill()
            raise
        return out
    finally:
        cap.release()
