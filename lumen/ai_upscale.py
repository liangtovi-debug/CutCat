"""Offline Video Super-Resolution & Detail-Preserving 2x/4x Upscaler (Optional Local ONNX + Built-In Fallback)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


def upscale_frame_detail(rgb: np.ndarray, *, scale: int = 2, sharpen: float = 0.35) -> np.ndarray:
    """Built-in clean-room Lanczos + multi-scale edge-preserving detail restoration upscaler."""
    import cv2
    if scale not in (2, 4):
        raise ValueError('Upscale factor must be 2 or 4.')
    h, w = rgb.shape[:2]
    tw, th = w * scale, h * scale
    up = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    if sharpen > 0.01:
        f = up.astype(np.float32)
        blur_fine = cv2.GaussianBlur(f, (0, 0), sigmaX=1.0)
        blur_mid = cv2.GaussianBlur(f, (0, 0), sigmaX=2.4)
        detail = (f - blur_fine) * 0.7 + (blur_fine - blur_mid) * 0.3
        # Soft clamp micro-halos so edges stay crisp without ringing
        detail = np.clip(detail, -28.0, 28.0)
        up = np.clip(f + detail * float(np.clip(sharpen, 0.0, 1.0)) * 1.4, 0, 255).astype(np.uint8)
    return up


def upscale_video_clip(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    scale: int = 2,
    sharpen: float = 0.35,
    onnx_model_path: str | Path | None = None,
    max_frames: int = 300,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Upscale a video clip 2x or 4x offline (uses verified local ONNX SR model if provided, else built-in)."""
    import cv2
    if scale not in (2, 4):
        raise ValueError('Upscale factor must be 2 or 4.')
    src = Path(source_video).expanduser().resolve()
    out = Path(output_mp4).expanduser().absolute()
    if not src.is_file():
        raise ValueError('Source video file does not exist for super-resolution.')
    if out.exists():
        raise ValueError('Output file already exists. Choose a new filename.')
    if not ffmpeg_available():
        raise RuntimeError('Install FFmpeg and ffprobe and add them to PATH.')

    ort_session = None
    try:
        from .neural_onnx_bridge import detect_onnx_runtime_status, discover_neural_models, load_onnx_session
        if detect_onnx_runtime_status().available:
            mpath = Path(onnx_model_path) if (onnx_model_path and Path(onnx_model_path).is_file()) else None
            if mpath is None:
                rec = discover_neural_models().get('esrgan')
                mpath = rec.path if rec is not None else None
            if mpath is not None and mpath.is_file():
                ort_session = load_onnx_session(mpath)
    except Exception:
        ort_session = None

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Unable to open video file for super-resolution.')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tw, th = min(3840, (w * scale) & ~1), min(2160, (h * scale) & ~1)
        total = max(1, min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames)))

        cmd = [
            ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{tw}x{th}', '-r', f'{fps:.6f}', '-i', 'pipe:0',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(out),
        ]
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creationflags)
        try:
            for idx in range(total):
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    raise RuntimeError('Super-resolution cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if ort_session is not None:
                    try:
                        from .neural_onnx_bridge import run_esrgan_onnx_upscale
                        up = run_esrgan_onnx_upscale(ort_session, rgb)
                    except Exception:
                        up = upscale_frame_detail(rgb, scale=scale, sharpen=sharpen)
                else:
                    up = upscale_frame_detail(rgb, scale=scale, sharpen=sharpen)
                if up.shape[1] != tw or up.shape[0] != th:
                    up = cv2.resize(up, (tw, th), interpolation=cv2.INTER_LANCZOS4)
                proc.stdin.write(up.tobytes())
                if progress:
                    progress((idx + 1) / total)
            _, stderr = proc.communicate(timeout=240)
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f'Super-resolution encode failed: {stderr.decode(errors="replace")[-240:]}')
        except Exception:
            proc.kill()
            raise
        return out
    finally:
        cap.release()
