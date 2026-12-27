"""Lens Distortion Correction, Action-Cam Fisheye Undistort & Cinema Anamorphic Desqueeze."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


LENS_PRESETS: tuple[tuple[str, str, float, float, float], ...] = (
    ('custom', 'Custom Radial & Anamorphic', 0.0, 0.0, 1.0),
    ('action_wide', 'Action Cam Wide 16:9 Defish', -0.28, 0.07, 1.0),
    ('action_superwide', 'Ultra-Wide Fisheye Defish', -0.42, 0.14, 1.0),
    ('vlog_14mm', 'Wide Vlog 14mm Straighten', -0.16, 0.03, 1.0),
    ('pincushion_fix', 'Telephoto Pincushion Fix', 0.14, -0.02, 1.0),
    ('anamorphic_133', 'Cinema Anamorphic 1.33x Desqueeze', -0.04, 0.0, 1.33),
    ('anamorphic_150', 'Cinema Anamorphic 1.50x Desqueeze', -0.05, 0.0, 1.50),
    ('anamorphic_180', 'Cinema Anamorphic 1.80x Desqueeze', -0.06, 0.0, 1.80),
    ('anamorphic_200', 'Cinema Anamorphic 2.00x Desqueeze', -0.07, 0.0, 2.00),
)


@dataclass(frozen=True)
class LensDistortionConfig:
    k1: float = -0.28              # -0.80 .. +0.60 (negative removes barrel/fisheye)
    k2: float = 0.07               # -0.40 .. +0.40
    cx: float = 0.5                # 0.25 .. 0.75 optical center X
    cy: float = 0.5                # 0.25 .. 0.75 optical center Y
    desqueeze: float = 1.0         # 1.0 .. 2.0 anamorphic horizontal stretch
    auto_crop_zoom: bool = True    # zoom cleanly inside valid ROI so no black edges show
    zoom_override: float = 1.0     # 0.8 .. 1.6 manual zoom fine-tune


def lens_preset_config(preset_key: str) -> LensDistortionConfig:
    """Return a LensDistortionConfig for a named preset key."""
    for key, _lbl, k1, k2, desq in LENS_PRESETS:
        if key == preset_key:
            return LensDistortionConfig(k1=k1, k2=k2, desqueeze=desq)
    return LensDistortionConfig(k1=0.0, k2=0.0, desqueeze=1.0)


def output_dimensions_for_lens(width: int, height: int, desqueeze: float) -> tuple[int, int]:
    """Compute even-aligned output dimensions after optional anamorphic desqueeze."""
    desq = max(1.0, min(2.2, float(desqueeze)))
    out_w = max(16, int(round(width * desq)))
    out_h = max(16, int(height))
    out_w = out_w - (out_w % 2)
    out_h = out_h - (out_h % 2)
    return out_w, out_h


def build_undistort_maps(
    width: int,
    height: int,
    cfg: LensDistortionConfig,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Precompute fast cv2.remap float32 lookup maps for radial undistort & crop-safe zoom."""
    w, h = int(width), int(height)
    f = float(max(w, h)) * 0.85
    cx = float(np.clip(cfg.cx, 0.25, 0.75)) * w
    cy = float(np.clip(cfg.cy, 0.25, 0.75)) * h
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    k1 = float(np.clip(cfg.k1, -0.85, 0.65))
    k2 = float(np.clip(cfg.k2, -0.45, 0.45))
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)

    alpha = 0.0 if cfg.auto_crop_zoom else 1.0
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=alpha, newImgSize=(w, h))

    # Adjust focal length for clean edge-free framing when auto_crop_zoom is enabled
    zoom = float(np.clip(cfg.zoom_override, 0.75, 1.80))
    if cfg.auto_crop_zoom and roi[2] > 16 and roi[3] > 16:
        rx, ry, rw, rh = roi
        sx = float(w) / float(rw)
        sy = float(h) / float(rh)
        crop_scale = max(sx, sy)
        new_K = new_K.copy()
        new_K[0, 0] *= crop_scale * zoom
        new_K[1, 1] *= crop_scale * zoom
        new_K[0, 2] = w * 0.5 + (new_K[0, 2] - (rx + rw * 0.5)) * crop_scale * zoom
        new_K[1, 2] = h * 0.5 + (new_K[1, 2] - (ry + rh * 0.5)) * crop_scale * zoom
    elif abs(zoom - 1.0) > 1e-4:
        new_K = new_K.copy()
        new_K[0, 0] *= zoom
        new_K[1, 1] *= zoom

    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_32FC1)
    out_size = output_dimensions_for_lens(w, h, cfg.desqueeze)
    return map1, map2, out_size


def apply_lens_distortion_rgb(
    rgb_u8: np.ndarray,
    cfg: LensDistortionConfig,
    *,
    maps: tuple[np.ndarray, np.ndarray, tuple[int, int]] | None = None,
) -> np.ndarray:
    """Apply radial lens correction and optional anamorphic desqueeze to an RGB uint8 frame."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    has_radial = abs(cfg.k1) > 1e-4 or abs(cfg.k2) > 1e-4 or abs(cfg.zoom_override - 1.0) > 1e-4
    if maps is None:
        map1, map2, (out_w, out_h) = build_undistort_maps(w, h, cfg)
    else:
        map1, map2, (out_w, out_h) = maps

    if has_radial:
        out = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    else:
        out = img.copy()

    if (out_w, out_h) != (w, h):
        out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return out


def render_lens_distortion_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: LensDistortionConfig,
    *,
    max_frames: int = 900,
    cancel=None,
    progress=None,
) -> Path:
    """Render lens-corrected / anamorphic-desqueezed MP4 preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for lens distortion correction')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    maps = build_undistort_maps(w, h, cfg)
    out_w, out_h = maps[2]
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_lens_') as td:
        raw_v = Path(td) / 'lens.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{out_w}x{out_h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        idx = 0
        try:
            assert proc.stdin is not None
            while idx < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Lens correction cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_lens_distortion_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg, maps=maps)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Lens render encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()

        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Lens audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
