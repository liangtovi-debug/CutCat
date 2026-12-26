"""Offline Sky Replacement & Foreground Harmonization VFX Compositor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


SKY_PRESETS: tuple[tuple[str, str, tuple[int, int, int], tuple[int, int, int]], ...] = (
    ('golden_sunset', 'Golden Sunset Glow', (48, 34, 92), (248, 146, 74)),
    ('azure_clouds', 'Vibrant Azure Sky', (28, 96, 206), (168, 220, 252)),
    ('starry_aurora', 'Starry Night Aurora', (10, 14, 38), (42, 198, 178)),
    ('anime_twilight', 'Anime Twilight Violet', (58, 42, 134), (244, 138, 188)),
)


def generate_procedural_sky(preset_key: str, width: int, height: int) -> np.ndarray:
    """Synthesize a smooth cinematic sky backdrop (RGB uint8) when no custom image is supplied."""
    top_c, bot_c = (48, 34, 92), (248, 146, 74)
    for k, _lbl, tc, bc in SKY_PRESETS:
        if k == preset_key:
            top_c, bot_c = tc, bc
            break
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    grad = np.array(top_c, dtype=np.float32) * (1.0 - t) + np.array(bot_c, dtype=np.float32) * t
    sky = np.broadcast_to(grad, (height, width, 3)).copy()
    if preset_key == 'starry_aurora':
        rng = np.random.default_rng(17)
        ys = rng.integers(0, max(1, height // 2), size=140)
        xs = rng.integers(0, width, size=140)
        sky[ys, xs] = (245, 248, 255)
    return np.clip(np.round(sky), 0, 255).astype(np.uint8)


def estimate_sky_mask(rgb_u8: np.ndarray, *, horizon_ratio: float = 0.62, sensitivity: float = 0.55) -> np.ndarray:
    """Estimate soft [0, 1] upper-sky matte using half-res analysis & feathered upsampling on HD/4K."""
    h, w = rgb_u8.shape[:2]
    use_half = min(h, w) >= 720
    if use_half:
        mw, mh = max(32, w // 2), max(32, h // 2)
        work = cv2.resize(rgb_u8, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        mh, mw = h, w
        work = rgb_u8

    f = work.astype(np.float32) * np.float32(1.0 / 255.0)
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV).astype(np.float32)
    luma = np.float32(0.2126) * f[:, :, 0] + np.float32(0.7152) * f[:, :, 1] + np.float32(0.0722) * f[:, :, 2]

    # Spatial vertical prior: sky lives above horizon_ratio
    yy = np.linspace(0.0, 1.0, mh, dtype=np.float32)[:, None]
    hor = max(0.2, min(0.95, float(horizon_ratio)))
    vert_prior = np.clip((hor - yy) / max(0.08, hor * 0.35) + 0.5, 0.0, 1.0)

    # Low gradient (smooth sky regions) + bright or cool-blue hue
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    smooth = np.clip(1.0 - np.hypot(gx, gy) * 3.5, 0.0, 1.0)

    hue = hsv[:, :, 0]  # 0..179 (blue is ~90..130)
    sat = hsv[:, :, 1] / 255.0
    is_blue_sky = ((hue >= 85) & (hue <= 135) & (sat >= 0.12)).astype(np.float32)
    bright_thr = max(0.35, 0.85 - float(sensitivity) * 0.45)
    is_bright = np.clip((luma - bright_thr) / max(0.08, 1.0 - bright_thr), 0.0, 1.0)

    raw = vert_prior * np.maximum(is_bright, is_blue_sky * 0.9) * (0.45 + 0.55 * smooth)
    matte = cv2.GaussianBlur(raw, (0, 0), sigmaX=max(2.0, mw * 0.008))
    if use_half:
        matte = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(matte, 0.0, 1.0).astype(np.float32)


def composite_sky_replacement_rgb(
    frame_rgb_u8: np.ndarray,
    sky_rgb_u8: np.ndarray,
    *,
    horizon_ratio: float = 0.62,
    sensitivity: float = 0.55,
    harmonize: float = 0.25,
) -> np.ndarray:
    """Replace sky region with ``sky_rgb_u8`` and gently harmonize foreground ambient tint."""
    h, w = frame_rgb_u8.shape[:2]
    sky = cv2.resize(sky_rgb_u8, (w, h), interpolation=cv2.INTER_LINEAR) if sky_rgb_u8.shape[:2] != (h, w) else sky_rgb_u8
    matte = estimate_sky_mask(frame_rgb_u8, horizon_ratio=horizon_ratio, sensitivity=sensitivity)[:, :, None]

    fg = frame_rgb_u8.astype(np.float32) / 255.0
    bg = sky.astype(np.float32) / 255.0
    if harmonize > 1e-3:
        sky_mean = bg[:max(1, h // 2)].mean(axis=(0, 1), keepdims=True)
        fg_shift = fg * (1.0 - float(harmonize) * 0.35) + (fg * (0.55 + sky_mean * 0.85)) * (float(harmonize) * 0.35)
        fg = np.clip(fg_shift, 0.0, 1.0)
    out = fg * (1.0 - matte) + bg * matte
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def render_sky_replacement_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    preset_key: str = 'golden_sunset',
    custom_sky_image: str | Path | None = None,
    horizon_ratio: float = 0.62,
    sensitivity: float = 0.55,
    harmonize: float = 0.25,
    max_frames: int = 450,
    cancel=None,
    progress=None,
) -> Path:
    """Render offline sky-replaced video MP4 preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for sky replacement')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    if custom_sky_image and Path(custom_sky_image).is_file():
        bgr_sky = cv2.imread(str(custom_sky_image))
        sky_rgb = cv2.cvtColor(bgr_sky, cv2.COLOR_BGR2RGB) if bgr_sky is not None else generate_procedural_sky(preset_key, w, h)
    else:
        sky_rgb = generate_procedural_sky(preset_key, w, h)
    sky_rgb = cv2.resize(sky_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_sky_') as td:
        raw_v = Path(td) / 'sky.mp4'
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
                    raise InterruptedError('Sky replacement cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = composite_sky_replacement_rgb(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), sky_rgb,
                    horizon_ratio=horizon_ratio, sensitivity=sensitivity, harmonize=harmonize,
                )
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Sky replacement encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Sky replacement audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
