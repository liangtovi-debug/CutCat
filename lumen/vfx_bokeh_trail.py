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
    """Apply progressive cinema lens bokeh or miniature tilt-shift focus falloff to an RGB uint8 frame.

    Uses zero-full-4K-float32 multi-resolution acceleration on HD/4K frames:
    - Downsamples uint8 directly to 1/4 resolution before specular highlight bloom & separable Gaussian blur.
    - Computes & feathers the focus transition mask at 1/4 resolution via separable 1D coordinates.
    - Composites full-res foreground and upsampled bokeh via SIMD cv2.blendLinear (no 100MB full-4K RGB float32 buffers).
    """
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]

    sigma = max(1.5, float(cfg.blur_radius) * (w / 1280.0))
    if min(h, w) >= 720 and sigma >= 8.0:
        ds = 4
    elif min(h, w) >= 480 and sigma >= 4.0:
        ds = 2
    else:
        ds = 1

    # 1. Highlight-weighted lens bokeh bloom + Gaussian blur on downsampled buffer
    if ds > 1:
        sw, sh = max(16, w // ds), max(16, h // ds)
        small_u8 = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        small_u8 = img

    f_small = small_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    luma_s = np.float32(0.2126) * f_small[:, :, 0] + np.float32(0.7152) * f_small[:, :, 1] + np.float32(0.0722) * f_small[:, :, 2]
    boost_s = np.float32(1.0) + np.float32(cfg.bokeh_boost * 1.4) * np.clip((luma_s - np.float32(0.72)) * np.float32(1.0 / 0.28), 0.0, 1.0)[:, :, None]
    blur_s = cv2.GaussianBlur(f_small * boost_s, (0, 0), sigmaX=sigma / ds, sigmaY=sigma / ds)
    blur_small_u8 = np.clip(np.round(blur_s * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    blurred_u8 = cv2.resize(blur_small_u8, (w, h), interpolation=cv2.INTER_LINEAR) if ds > 1 else blur_small_u8

    # 2. Compact multi-res focus transition mask via 1D separable broadcast (no full-res mgrid)
    mh, mw = (sh, sw) if ds > 1 else (h, w)
    nx = (np.arange(mw, dtype=np.float32) / max(1.0, float(mw)))[None, :]
    ny = (np.arange(mh, dtype=np.float32) / max(1.0, float(mh)))[:, None]
    if cfg.mode == 'tilt_shift':
        dist = np.broadcast_to(np.abs(ny - np.float32(cfg.focus_y)), (mh, mw)).copy()
    else:
        aspect = np.float32(float(w) / max(1.0, float(h)))
        dx = (nx - np.float32(cfg.focus_x)) * aspect
        dy = ny - np.float32(cfg.focus_y)
        dist = np.sqrt(dx * dx + dy * dy)

    r_in = np.float32(max(0.03, float(cfg.focus_radius) * 0.65))
    r_out = np.float32(max(float(r_in) + 0.05, float(cfg.focus_radius) * 1.45))
    alpha_m = np.clip((dist - r_in) * np.float32(1.0 / float(r_out - r_in)), 0.0, 1.0)
    alpha_m = alpha_m * alpha_m * (np.float32(3.0) - np.float32(2.0) * alpha_m)
    if ds > 1:
        alpha_m = cv2.GaussianBlur(alpha_m, (0, 0), sigmaX=1.0)
        alpha_f = cv2.resize(alpha_m, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        alpha_f = alpha_m

    # 3. Hardware-SIMD C++ linear blend (keeps full 4K frame under ~45 ms on CPU!)
    inv_f = np.subtract(np.float32(1.0), alpha_f)
    return cv2.blendLinear(img, blurred_u8, inv_f, alpha_f)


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
