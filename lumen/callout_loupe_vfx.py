"""Dynamic Magnifier Zoom Loupe, Spotlight Focus Dimmer & Animated Callout Annotations."""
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
from .rich_text import _hex_rgba, _load_font


CALLOUT_STYLES: tuple[tuple[str, str], ...] = (
    ('magnifier_loupe', 'Circular Magnifier Zoom Loupe (2x-4x)'),
    ('spotlight_focus', 'Animated Spotlight Focus Dimmer'),
    ('arrow_callout', 'Draw-On Arrow & Glass Callout Card'),
)


@dataclass(frozen=True)
class CalloutLoupeConfig:
    style: str = 'magnifier_loupe'
    target_x: float = 0.55        # 0.1 .. 0.9 target point X
    target_y: float = 0.45        # 0.1 .. 0.9 target point Y
    radius: float = 0.14          # 0.05 .. 0.30 relative to frame height
    zoom_factor: float = 2.5      # 1.5 .. 4.5 (magnifier loupe)
    dim_amount: float = 0.62      # 0.0 .. 0.90 (spotlight background dimming)
    label_text: str = 'Key Detail'
    accent_hex: str = '#7C5CFF'
    start_sec: float = 0.3
    duration_sec: float = 3.5


def _ease_out_cubic(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return 1.0 - (1.0 - t) ** 3


def _envelope(sec: float, start_sec: float, duration_sec: float, fade: float = 0.35) -> float:
    end_sec = start_sec + max(0.4, duration_sec)
    if sec < start_sec or sec > end_sec:
        return 0.0
    if sec < start_sec + fade:
        return _ease_out_cubic((sec - start_sec) / max(0.05, fade))
    if sec > end_sec - fade:
        return _ease_out_cubic((end_sec - sec) / max(0.05, fade))
    return 1.0


def apply_callout_loupe_rgb(
    rgb_u8: np.ndarray,
    frame_idx: int,
    fps: float,
    cfg: CalloutLoupeConfig,
) -> np.ndarray:
    """Composite animated Magnifier Loupe, Spotlight Dimmer, or Draw-On Arrow Callout onto RGB frame."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    sec = float(frame_idx) / max(1.0, float(fps))
    env = _envelope(sec, cfg.start_sec, cfg.duration_sec)
    if env <= 1e-3:
        return img

    h, w = img.shape[:2]
    tx = int(round(np.clip(cfg.target_x, 0.08, 0.92) * w))
    ty = int(round(np.clip(cfg.target_y, 0.08, 0.92) * h))
    r_px = max(24, int(round(np.clip(cfg.radius, 0.05, 0.32) * h)))
    ac_r, ac_g, ac_b, _ = _hex_rgba(cfg.accent_hex)

    if cfg.style == 'spotlight_focus':
        # Smooth radial vignette mask centered on (tx, ty)
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt(((xx - tx).astype(np.float32) ** 2) + ((yy - ty).astype(np.float32) ** 2))
        pulse = 1.0 + 0.03 * math.sin(sec * 5.0)
        rad = r_px * (0.7 + 0.3 * env) * pulse
        feather = max(14.0, rad * 0.45)
        outside = np.clip((dist - rad) / feather, 0.0, 1.0)
        outside = outside * outside * (3.0 - 2.0 * outside)
        dim = np.float32(1.0 - float(np.clip(cfg.dim_amount, 0.0, 0.92)) * env)
        factor = 1.0 - outside * (1.0 - dim)
        out = np.clip(np.round(img.astype(np.float32) * factor[:, :, None]), 0, 255).astype(np.uint8)
        # Crisp glowing spotlight ring
        ring_thick = max(2, int(round(h / 240.0)))
        cv2.circle(out, (tx, ty), int(round(rad)), (ac_r, ac_g, ac_b), ring_thick, cv2.LINE_AA)
        if cfg.label_text.strip():
            out = _draw_label_pill(out, cfg.label_text.strip(), tx, max(24, ty - int(rad) - 36), (ac_r, ac_g, ac_b), env)
        return out

    if cfg.style == 'magnifier_loupe':
        # Offset loupe slightly toward frame center so it never clips off edges
        dx_off = -int(r_px * 1.45) if tx > w * 0.55 else int(r_px * 1.45)
        dy_off = -int(r_px * 1.10) if ty > h * 0.55 else int(r_px * 1.10)
        lx = int(np.clip(tx + dx_off, r_px + 14, max(r_px + 14, w - r_px - 14)))
        ly = int(np.clip(ty + dy_off, r_px + 14, max(r_px + 14, h - r_px - 14)))
        cur_r = max(14, int(round(r_px * (0.35 + 0.65 * env))))
        zoom = float(np.clip(cfg.zoom_factor, 1.4, 5.0))
        crop_half = max(8, int(round(cur_r / zoom)))
        x0, x1 = max(0, tx - crop_half), min(w, tx + crop_half)
        y0, y1 = max(0, ty - crop_half), min(h, ty + crop_half)
        patch = img[y0:y1, x0:x1]
        if patch.size == 0:
            return img
        zoomed = cv2.resize(patch, (cur_r * 2, cur_r * 2), interpolation=cv2.INTER_CUBIC)

        out = img.copy()
        # Draw subtle target crosshair & connecting leader line
        lw = max(2, int(round(h / 320.0)))
        cv2.line(out, (tx, ty), (lx, ly), (ac_r, ac_g, ac_b), lw, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), max(5, lw * 3), (ac_r, ac_g, ac_b), lw, cv2.LINE_AA)

        # Circular alpha blend for loupe interior + soft shadow
        bx0, by0 = max(0, lx - cur_r), max(0, ly - cur_r)
        bx1, by1 = min(w, lx + cur_r), min(h, ly + cur_r)
        pw, ph = bx1 - bx0, by1 - by0
        if pw > 4 and ph > 4:
            zx0, zy0 = bx0 - (lx - cur_r), by0 - (ly - cur_r)
            sub_z = zoomed[zy0:zy0 + ph, zx0:zx0 + pw]
            yy, xx = np.ogrid[:ph, :pw]
            cx, cy = cur_r - zx0, cur_r - zy0
            dist = np.sqrt(((xx - cx).astype(np.float32) ** 2) + ((yy - cy).astype(np.float32) ** 2))
            mask = np.clip((cur_r - dist) * 0.8 + 0.5, 0.0, 1.0) * np.float32(env)
            roi = out[by0:by1, bx0:bx1].astype(np.float32)
            out[by0:by1, bx0:bx1] = np.clip(np.round(roi * (1.0 - mask[:, :, None]) + sub_z.astype(np.float32) * mask[:, :, None]), 0, 255).astype(np.uint8)
            cv2.circle(out, (lx, ly), cur_r, (255, 255, 255), max(2, lw + 1), cv2.LINE_AA)
            cv2.circle(out, (lx, ly), cur_r + max(2, lw), (ac_r, ac_g, ac_b), max(2, lw), cv2.LINE_AA)
        if cfg.label_text.strip():
            out = _draw_label_pill(out, f'{cfg.label_text.strip()} ({zoom:.1f}x)', lx, min(h - 24, ly + cur_r + 22), (ac_r, ac_g, ac_b), env)
        return out

    # arrow_callout: animated draw-on shaft + arrowhead + frosted glass pill
    out = img.copy()
    sx = int(np.clip(tx + (-int(w * 0.16) if tx > w * 0.5 else int(w * 0.16)), 40, w - 40))
    sy = int(np.clip(ty + (-int(h * 0.18) if ty > h * 0.45 else int(h * 0.18)), 40, h - 40))
    # Draw-on tip animates from start (sx, sy) toward target (tx, ty)
    draw_p = min(1.0, env * 1.25)
    ex = int(round(sx + (tx - sx) * draw_p))
    ey = int(round(sy + (ty - sy) * draw_p))
    lw = max(3, int(round(h / 200.0)))
    cv2.arrowedLine(out, (sx, sy), (ex, ey), (0, 0, 0), lw + 2, cv2.LINE_AA, tipLength=0.22)
    cv2.arrowedLine(out, (sx, sy), (ex, ey), (ac_r, ac_g, ac_b), lw, cv2.LINE_AA, tipLength=0.22)
    cv2.circle(out, (tx, ty), max(5, lw * 2), (255, 255, 255), max(2, lw // 2), cv2.LINE_AA)
    out = _draw_label_pill(out, cfg.label_text.strip() or 'Highlight', sx, sy - 10, (ac_r, ac_g, ac_b), env)
    return out


def _draw_label_pill(rgb: np.ndarray, text: str, cx: int, cy: int, accent_rgb: tuple[int, int, int], alpha: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    base = Image.fromarray(rgb, mode='RGB').convert('RGBA')
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    fsize = max(14, int(round(h * 0.032)))
    font = _load_font(fsize, bold=True)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = max(12, fsize // 2), max(7, fsize // 3)
    pw, ph = tw + pad_x * 2, th + pad_y * 2
    x0 = int(np.clip(cx - pw // 2, 10, max(10, w - pw - 10)))
    y0 = int(np.clip(cy - ph // 2, 10, max(10, h - ph - 10)))
    a_bg = int(round(212 * alpha))
    a_fg = int(round(255 * alpha))
    draw.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=max(8, ph // 3), fill=(15, 18, 28, a_bg), outline=(*accent_rgb, a_fg), width=max(2, fsize // 10))
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), text, font=font, fill=(248, 250, 255, a_fg))
    return np.asarray(Image.alpha_composite(base, overlay).convert('RGB'), dtype=np.uint8)


def render_callout_loupe_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: CalloutLoupeConfig,
    *,
    max_frames: int = 600,
    cancel=None,
    progress=None,
) -> Path:
    """Render dynamic Magnifier Loupe / Spotlight / Callout video preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for callout/loupe VFX')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_callout_') as td:
        raw_v = Path(td) / 'callout.mp4'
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
                    raise InterruptedError('Callout render cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_callout_loupe_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx, fps, cfg)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Callout encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Callout audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
