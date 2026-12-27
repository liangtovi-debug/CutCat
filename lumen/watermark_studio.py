"""Visual Watermark, Corner Logo Bug & Forensic Anti-Leak Proofing Overlay Studio."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import media_process as subprocess
from .media import ffmpeg_binary
from .rich_text import _load_font


WATERMARK_MODES: tuple[tuple[str, str], ...] = (
    ('corner_bug', 'Corner Channel Logo Bug'),
    ('diagonal_tiled', 'Diagonal Tiled Client-Review Draft Proof'),
    ('anti_crop_drift', 'Anti-Crop Smooth Drifting Watermark'),
)

WATERMARK_ANCHORS: tuple[tuple[str, str], ...] = (
    ('top_left', 'Top Left'),
    ('top_right', 'Top Right'),
    ('bottom_left', 'Bottom Left'),
    ('bottom_right', 'Bottom Right'),
    ('center', 'Center'),
)


@dataclass(frozen=True)
class WatermarkConfig:
    mode: str = 'corner_bug'
    text: str = 'CUTCAT STUDIO · DRAFT'
    logo_path: str = ''           # optional PNG/WebP logo with alpha
    anchor: str = 'bottom_right'  # corner_bug anchor
    opacity: float = 0.55         # 0.08 .. 1.0
    scale: float = 1.0            # 0.4 .. 2.2
    margin_ratio: float = 0.04    # safe margin from edge
    tile_angle_deg: float = -28.0 # diagonal_tiled angle


def _build_badge_rgba(w: int, h: int, cfg: WatermarkConfig) -> Image.Image:
    """Build either a scaled logo PNG or a sleek frosted-glass text pill RGBA sprite."""
    lp = Path(cfg.logo_path) if cfg.logo_path else None
    if lp is not None and lp.is_file():
        logo = Image.open(lp).convert('RGBA')
        target_h = max(24, int(round(h * 0.085 * float(np.clip(cfg.scale, 0.35, 2.5)))))
        target_w = max(24, int(round(logo.width * (target_h / max(1.0, float(logo.height))))))
        return logo.resize((target_w, target_h), Image.Resampling.LANCZOS)

    label = (cfg.text or 'CUTCAT STUDIO').strip()
    fsize = max(14, int(round(h * 0.032 * float(np.clip(cfg.scale, 0.4, 2.4)))))
    font = _load_font(fsize, bold=True)
    probe_img = Image.new('RGBA', (16, 16), (0, 0, 0, 0))
    d0 = ImageDraw.Draw(probe_img)
    bb = d0.textbbox((0, 0), label, font=font)
    tw, th = max(10, bb[2] - bb[0]), max(10, bb[3] - bb[1])
    px, py = max(12, fsize // 2), max(7, fsize // 3)
    bw, bh = tw + px * 2, th + py * 2
    badge = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)
    draw.rounded_rectangle((1, 1, bw - 2, bh - 2), radius=max(8, bh // 3), fill=(12, 15, 24, 175), outline=(255, 255, 255, 110), width=max(1, fsize // 14))
    draw.text((px, py - bb[1]), label, font=font, fill=(250, 252, 255, 245))
    return badge


def _build_diagonal_tile_overlay(w: int, h: int, cfg: WatermarkConfig) -> np.ndarray:
    """Precompute an RGBA float32 overlay for diagonal tiled client-review draft watermarks."""
    diag = int(math.ceil(math.hypot(w, h)))
    canvas = Image.new('RGBA', (diag, diag), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    label = (cfg.text or 'CONFIDENTIAL · DRAFT REVIEW').strip()
    fsize = max(16, int(round(h * 0.036 * float(np.clip(cfg.scale, 0.4, 2.2)))))
    font = _load_font(fsize, bold=True)
    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = max(30, bb[2] - bb[0]), max(16, bb[3] - bb[1])
    step_x = int(tw * 1.55) + 48
    step_y = int(th * 3.8) + 40
    alpha_u8 = int(round(255 * float(np.clip(cfg.opacity, 0.05, 1.0))))
    for row, y in enumerate(range(0, diag, max(40, step_y))):
        offset = (step_x // 2) if (row % 2 == 1) else 0
        for x in range(-offset, diag, max(60, step_x)):
            draw.text((x + 2, y + 2), label, font=font, fill=(0, 0, 0, int(alpha_u8 * 0.45)))
            draw.text((x, y), label, font=font, fill=(255, 255, 255, alpha_u8))
    rotated = canvas.rotate(float(cfg.tile_angle_deg), resample=Image.Resampling.BICUBIC, expand=False)
    x0 = (diag - w) // 2
    y0 = (diag - h) // 2
    cropped = rotated.crop((x0, y0, x0 + w, y0 + h))
    return np.asarray(cropped, dtype=np.uint8)


def _blend_rgba_patch(frame: np.ndarray, patch_rgba: np.ndarray, x: int, y: int, opacity: float) -> np.ndarray:
    h, w = frame.shape[:2]
    ph, pw = patch_rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + pw), min(h, y + ph)
    if x1 <= x0 or y1 <= y0:
        return frame
    px0, py0 = x0 - x, y0 - y
    sub = patch_rgba[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
    alpha = (sub[:, :, 3:4].astype(np.float32) / 255.0) * np.float32(np.clip(opacity, 0.0, 1.0))
    out = frame.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    blended = roi * (1.0 - alpha) + sub[:, :, :3].astype(np.float32) * alpha
    out[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def apply_watermark_rgb(
    rgb_u8: np.ndarray,
    frame_idx: int,
    fps: float,
    cfg: WatermarkConfig,
    *,
    cached_sprite: np.ndarray | None = None,
) -> np.ndarray:
    """Apply corner bug, diagonal tiled draft proof, or anti-crop drifting watermark to RGB frame."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    if cfg.mode == 'diagonal_tiled':
        tile = cached_sprite if cached_sprite is not None else _build_diagonal_tile_overlay(w, h, cfg)
        return _blend_rgba_patch(img, tile, 0, 0, 1.0)

    badge = cached_sprite if cached_sprite is not None else np.asarray(_build_badge_rgba(w, h, cfg), dtype=np.uint8)
    bh, bw = badge.shape[:2]
    mx = int(round(w * float(np.clip(cfg.margin_ratio, 0.01, 0.15))))
    my = int(round(h * float(np.clip(cfg.margin_ratio, 0.01, 0.15))))

    if cfg.mode == 'anti_crop_drift':
        sec = float(frame_idx) / max(1.0, float(fps))
        usable_w = max(1, w - bw - 2 * mx)
        usable_h = max(1, h - bh - 2 * my)
        x = mx + int(round(usable_w * (0.5 + 0.42 * math.sin(sec * 0.72 + 0.4))))
        y = my + int(round(usable_h * (0.5 + 0.38 * math.cos(sec * 0.51 + 1.1))))
        return _blend_rgba_patch(img, badge, x, y, cfg.opacity)

    # corner_bug
    if cfg.anchor == 'top_left':
        x, y = mx, my
    elif cfg.anchor == 'top_right':
        x, y = w - bw - mx, my
    elif cfg.anchor == 'bottom_left':
        x, y = mx, h - bh - my
    elif cfg.anchor == 'center':
        x, y = (w - bw) // 2, (h - bh) // 2
    else:
        x, y = w - bw - mx, h - bh - my
    return _blend_rgba_patch(img, badge, x, y, cfg.opacity)


def render_watermark_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: WatermarkConfig,
    *,
    max_frames: int = 900,
    cancel=None,
    progress=None,
) -> Path:
    """Render watermarked MP4 preserving original audio (precomputes sprite once for high speed)."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for watermark rendering')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    sprite = _build_diagonal_tile_overlay(w, h, cfg) if cfg.mode == 'diagonal_tiled' else np.asarray(_build_badge_rgba(w, h, cfg), dtype=np.uint8)
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_wm_') as td:
        raw_v = Path(td) / 'watermarked.mp4'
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
                    raise InterruptedError('Watermark render cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_watermark_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx, fps, cfg, cached_sprite=sprite)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Watermark encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Watermark audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
