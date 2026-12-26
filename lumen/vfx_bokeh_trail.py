"""Cinema Depth-of-Field Bokeh / Tilt-Shift Lens Blur & Temporal Motion Trail / Echo VFX."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class BokehTiltShiftSettings:
    mode: str = 'radial'          # 'radial' (portrait bokeh) | 'tilt_shift' (miniature band)
    focus_x: float = 0.5          # 0..1
    focus_y: float = 0.5          # 0..1
    focus_radius: float = 0.28    # 0.05..0.8
    blur_radius: float = 16.0     # 2..48 px
    bokeh_boost: float = 0.35     # 0..1 highlight bokeh specular boost


def apply_bokeh_tilt_shift_rgb(rgb_u8: np.ndarray, cfg: BokehTiltShiftSettings) -> np.ndarray:
    """Apply progressive cinema lens bokeh or miniature tilt-shift focus falloff to an RGB uint8 frame."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255.0

    # Highlight-weighted lens bokeh bloom before Gaussian/disk blur
    luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    boost = 1.0 + float(cfg.bokeh_boost) * np.clip((luma - 0.72) / 0.28, 0.0, 1.0)[:, :, None] * 1.4
    sigma = max(1.5, float(cfg.blur_radius) * (w / 1280.0))
    blurred = cv2.GaussianBlur(f * boost, (0, 0), sigmaX=sigma, sigmaY=sigma)
    blurred = np.clip(blurred, 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1.0, float(w))
    ny = yy / max(1.0, float(h))
    if cfg.mode == 'tilt_shift':
        dist = np.abs(ny - float(cfg.focus_y))
    else:
        aspect = float(w) / max(1.0, float(h))
        dist = np.hypot((nx - float(cfg.focus_x)) * aspect, (ny - float(cfg.focus_y)))

    r_in = max(0.03, float(cfg.focus_radius) * 0.65)
    r_out = max(r_in + 0.05, float(cfg.focus_radius) * 1.45)
    alpha = np.clip((dist - r_in) / (r_out - r_in), 0.0, 1.0)
    # Smooth cubic falloff
    alpha = (alpha * alpha * (3.0 - 2.0 * alpha))[:, :, None]
    out = f * (1.0 - alpha) + blurred * alpha
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def render_bokeh_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: BokehTiltShiftSettings,
    *,
    max_frames: int = 600,
    cancel=None,
    progress=None,
) -> Path:
    """Render Depth-of-Field Bokeh / Tilt-Shift effect offline onto an MP4 preserving audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for bokeh lens blur')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_bokeh_') as td:
        raw_v = Path(td) / 'bokeh.mp4'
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
                    raise InterruptedError('Bokeh render cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_bokeh_tilt_shift_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Bokeh encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Bokeh audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path


def render_motion_trail_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    decay: float = 0.88,
    echo_mix: float = 0.55,
) -> Path:
    """Render temporal Motion Trail / Ghost Echo VFX via FFmpeg ``lagfun`` + blend preserving audio."""
    decay = max(0.5, min(0.98, float(decay)))
    mix = max(0.15, min(1.0, float(echo_mix)))
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"[0:v]split[orig][tr];"
        f"[tr]format=gbrp,lagfun=decay={decay:.3f}:planes=7[trail];"
        f"[orig]format=gbrp[base];"
        f"[base][trail]blend=all_expr='A*(1-{mix:.3f})+B*{mix:.3f}',format=yuv420p[vout]"
    )
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-protocol_whitelist', 'file,pipe', '-i', str(source_video),
        '-filter_complex', vf,
        '-map', '[vout]', '-map', '0:a?',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-c:a', 'copy',
        '-movflags', '+faststart', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f'Motion trail render failed: {res.stderr[:220]}')
    return out
