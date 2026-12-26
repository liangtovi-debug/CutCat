"""Dynamic Photo Slideshow & Ken Burns Pan/Zoom Generator with Smooth Crossfades."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
from typing import Iterable

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


KEN_BURNS_MODES: tuple[tuple[str, str], ...] = (
    ('alternating', 'Alternating Cinema Zoom & Pan'),
    ('zoom_in', 'Gentle Push-In (Zoom In)'),
    ('zoom_out', 'Smooth Pull-Back (Zoom Out)'),
    ('pan_left_right', 'Horizontal Documentary Drift'),
)


def _load_fitted_overscan(path: Path, width: int, height: int, overscan: float = 1.24) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f'Could not read image: {path.name}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ih, iw = rgb.shape[:2]
    tw = int(round(width * overscan))
    th = int(round(height * overscan))
    scale = max(tw / max(1, iw), th / max(1, ih))
    nw, nh = max(tw, int(round(iw * scale))), max(th, int(round(ih * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = max(0, (nw - tw) // 2)
    y0 = max(0, (nh - th) // 2)
    return resized[y0:y0 + th, x0:x0 + tw].copy()


def _sample_ken_burns_frame(overscan_rgb: np.ndarray, width: int, height: int, t: float, pattern_idx: int, mode: str) -> np.ndarray:
    """Sample a smooth sub-pixel cropped/zoomed frame at normalized progress t in [0, 1]."""
    # Cosine ease-in-out for cinema-smooth start/end deceleration
    e = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))
    oh, ow = overscan_rgb.shape[:2]

    if mode == 'zoom_in':
        z0, z1, px0, px1, py0, py1 = 1.00, 1.16, 0.50, 0.50, 0.50, 0.50
    elif mode == 'zoom_out':
        z0, z1, px0, px1, py0, py1 = 1.16, 1.00, 0.50, 0.50, 0.50, 0.50
    elif mode == 'pan_left_right':
        d = 1 if pattern_idx % 2 == 0 else -1
        z0, z1, px0, px1, py0, py1 = 1.12, 1.12, 0.5 - 0.05 * d, 0.5 + 0.05 * d, 0.50, 0.50
    else:
        variant = pattern_idx % 4
        if variant == 0:
            z0, z1, px0, px1, py0, py1 = 1.00, 1.16, 0.47, 0.53, 0.48, 0.52
        elif variant == 1:
            z0, z1, px0, px1, py0, py1 = 1.16, 1.02, 0.53, 0.47, 0.52, 0.48
        elif variant == 2:
            z0, z1, px0, px1, py0, py1 = 1.06, 1.16, 0.45, 0.55, 0.50, 0.50
        else:
            z0, z1, px0, px1, py0, py1 = 1.14, 1.04, 0.55, 0.45, 0.48, 0.52

    zoom = z0 + (z1 - z0) * e
    cx = (px0 + (px1 - px0) * e) * ow
    cy = (py0 + (py1 - py0) * e) * oh
    crop_w = min(float(ow), float(ow) / zoom)
    crop_h = min(float(oh), float(oh) / zoom)
    x0 = max(0.0, min(ow - crop_w, cx - crop_w * 0.5))
    y0 = max(0.0, min(oh - crop_h, cy - crop_h * 0.5))

    src_tri = np.array([[x0, y0], [x0 + crop_w, y0], [x0, y0 + crop_h]], dtype=np.float32)
    dst_tri = np.array([[0.0, 0.0], [float(width), 0.0], [0.0, float(height)]], dtype=np.float32)
    mat = cv2.getAffineTransform(src_tri, dst_tri)
    return cv2.warpAffine(overscan_rgb, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def render_ken_burns_slideshow_video(
    image_paths: Iterable[str | Path],
    output_mp4: str | Path,
    *,
    slide_sec: float = 3.0,
    crossfade_sec: float = 0.6,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    motion_style: str = 'alternating',
    audio_path: str | Path | None = None,
    cancel=None,
    progress=None,
) -> Path:
    """Render an animated Ken Burns photo slideshow MP4 with smooth crossfade transitions & optional BGM."""
    paths = [Path(p).expanduser() for p in image_paths if Path(p).expanduser().is_file()]
    if not paths:
        raise ValueError('Select at least one photo image for the slideshow.')
    w, h = max(160, int(width) & ~1), max(90, int(height) & ~1)
    fps_i = max(12, min(60, int(fps)))
    slide_f = max(12, int(round(max(1.0, float(slide_sec)) * fps_i)))
    xf_f = min(slide_f // 2, max(0, int(round(max(0.0, float(crossfade_sec)) * fps_i)))) if len(paths) > 1 else 0

    slides = [_load_fitted_overscan(p, w, h) for p in paths]
    total_frames = len(slides) * slide_f - max(0, len(slides) - 1) * xf_f
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_kb_') as td:
        raw_v = Path(td) / 'kb_raw.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps_i),
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        stride = slide_f - xf_f
        for f_idx in range(total_frames):
            if cancel is not None and cancel():
                proc.kill()
                raise InterruptedError('Photo slideshow render cancelled.')
            # Determine active slide(s)
            s_idx = min(len(slides) - 1, f_idx // max(1, stride))
            local = f_idx - s_idx * stride
            frame_a = _sample_ken_burns_frame(slides[s_idx], w, h, local / max(1, slide_f - 1), s_idx, motion_style)
            if xf_f > 0 and s_idx + 1 < len(slides) and local >= slide_f - xf_f:
                xf_pos = (local - (slide_f - xf_f)) / max(1, xf_f)
                next_local = local - stride
                frame_b = _sample_ken_burns_frame(slides[s_idx + 1], w, h, next_local / max(1, slide_f - 1), s_idx + 1, motion_style)
                alpha = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, xf_pos)))
                frame = np.clip(np.round(frame_a.astype(np.float32) * (1.0 - alpha) + frame_b.astype(np.float32) * alpha), 0, 255).astype(np.uint8)
            else:
                frame = frame_a
            proc.stdin.write(frame.tobytes())
            if progress:
                progress(0.85 * (f_idx + 1) / total_frames)
        proc.stdin.close()
        _, err = proc.communicate(timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f'Slideshow encode failed: {err.decode("utf-8", "replace")[:220]}')

        if audio_path and Path(audio_path).expanduser().is_file():
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(raw_v), '-i', str(Path(audio_path).expanduser()),
                '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                '-shortest', '-movflags', '+faststart', str(out_path),
            ], capture_output=True, text=True, timeout=60)
            if mux.returncode != 0:
                raise RuntimeError(f'Slideshow audio mux failed: {mux.stderr[:220]}')
        else:
            # Add clean silent stereo track so timeline import has standard A/V layout
            dur_s = total_frames / float(fps_i)
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(raw_v), '-f', 'lavfi', '-t', f'{dur_s:.3f}', '-i', 'anullsrc=r=48000:cl=stereo',
                '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k',
                '-shortest', '-movflags', '+faststart', str(out_path),
            ], capture_output=True, text=True, timeout=60)
            if mux.returncode != 0:
                raise RuntimeError(f'Slideshow finalize failed: {mux.stderr[:220]}')
        if progress:
            progress(1.0)
    return out_path
