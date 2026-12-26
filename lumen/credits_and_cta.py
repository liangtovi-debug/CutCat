"""Animated Movie End-Credits Rolling Crawl & Social Follow/Like CTA Banner Generator."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary
from .thumbnail_maker import _find_bold_cjk_font, _hex_to_rgb


def render_rolling_credits_video(
    credits_text: str,
    output_mp4: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_sec: float = 10.0,
    accent_hex: str = '#7C5CFF',
    cancel=None,
    progress=None,
) -> Path:
    """Render crisp sub-pixel vertical rolling end credits MP4 (supports '# Heading' & 'Role | Name' rows)."""
    w, h = max(320, int(width) & ~1), max(180, int(height) & ~1)
    fps_i = max(15, min(60, int(fps)))
    dur_s = max(2.0, min(180.0, float(duration_sec)))
    total_frames = max(1, int(round(dur_s * fps_i)))
    ar, ag, ab = _hex_to_rgb(accent_hex)

    lines = [ln.rstrip() for ln in credits_text.splitlines()]
    if not any(ln.strip() for ln in lines):
        lines = ['# CAST & CREW', 'Director | Alex Lin', 'Editor | CutCat Studio']

    # Pre-render tall anti-aliased credit scroll strip via Pillow (full CJK support)
    line_h = max(34, int(h * 0.068))
    strip_h = max(h, len(lines) * line_h + h * 2)
    try:
        from PIL import Image, ImageDraw, ImageFont
        strip = Image.new('RGB', (w, strip_h), (8, 10, 16))
        draw = ImageDraw.Draw(strip)
        fp = _find_bold_cjk_font()

        def _font(px: int):
            if fp:
                try:
                    return ImageFont.truetype(fp, px)
                except Exception:
                    pass
            return ImageFont.load_default()

        hf = _font(max(22, int(h * 0.052)))
        bf = _font(max(16, int(h * 0.036)))
        y = h  # start off bottom of screen
        for ln in lines:
            s = ln.strip()
            if not s:
                y += line_h // 2
                continue
            if s.startswith('#'):
                head = s.lstrip('#').strip()
                bb = draw.textbbox((0, 0), head, font=hf)
                tw = bb[2] - bb[0]
                draw.text(((w - tw) // 2, y), head, font=hf, fill=(ar, ag, ab))
                y += int(line_h * 1.25)
            elif '|' in s:
                role, name = [p.strip() for p in s.split('|', 1)]
                rbb = draw.textbbox((0, 0), role, font=bf)
                rw = rbb[2] - rbb[0]
                gap = max(24, w // 28)
                draw.text((w // 2 - gap - rw, y), role, font=bf, fill=(168, 176, 198))
                draw.text((w // 2 + gap, y), name, font=bf, fill=(246, 248, 255))
                y += line_h
            else:
                bb = draw.textbbox((0, 0), s, font=bf)
                tw = bb[2] - bb[0]
                draw.text(((w - tw) // 2, y), s, font=bf, fill=(235, 240, 252))
                y += line_h
        strip_arr = np.asarray(strip, dtype=np.uint8)
        content_bottom = min(strip_h, y + h)
    except Exception:
        strip_arr = np.full((strip_h, w, 3), (8, 10, 16), dtype=np.uint8)
        y = h
        for ln in lines:
            if ln.strip():
                cv2.putText(strip_arr, ln.strip(), (w // 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 244, 255), 2, cv2.LINE_AA)
            y += line_h
        content_bottom = min(strip_h, y + h)

    max_scroll = max(1, content_bottom - h)
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_cred_') as td:
        raw_v = Path(td) / 'credits.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps_i),
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            if cancel is not None and cancel():
                proc.kill()
                raise InterruptedError('Rolling credits render cancelled.')
            pos = (f_idx / max(1, total_frames - 1)) * max_scroll
            y0 = int(math.floor(pos))
            frac = pos - y0
            y1 = min(strip_arr.shape[0] - h, y0 + 1)
            f0 = strip_arr[y0:y0 + h]
            f1 = strip_arr[y1:y1 + h]
            if frac > 1e-3 and y1 != y0:
                frame = np.clip(np.round(f0.astype(np.float32) * (1.0 - frac) + f1.astype(np.float32) * frac), 0, 255).astype(np.uint8)
            else:
                frame = f0
            proc.stdin.write(frame.tobytes())
            if progress:
                progress(0.85 * (f_idx + 1) / total_frames)
        proc.stdin.close()
        _, err = proc.communicate(timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f'Credits encode failed: {err.decode("utf-8", "replace")[:200]}')

        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-f', 'lavfi', '-t', f'{dur_s:.3f}', '-i', 'anullsrc=r=48000:cl=stereo',
            '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k',
            '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Credits finalize failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path


def render_social_cta_frame_rgb(
    bg_rgb_u8: np.ndarray,
    progress_01: float,
    *,
    channel_name: str = 'CutCat Creator',
    cta_text: str = 'FOLLOW + LIKE',
    accent_hex: str = '#EF4444',
) -> np.ndarray:
    """Composite an animated pop-in/pulse Social Follow & Like CTA pill banner onto ``bg_rgb_u8``."""
    img = np.asarray(bg_rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    if progress_01 <= 0.0 or progress_01 >= 1.0:
        return img.copy()
    if progress_01 < 0.18:
        t = progress_01 / 0.18
        anim = 1.0 - (1.0 - t) ** 3
    elif progress_01 > 0.82:
        t = (1.0 - progress_01) / 0.18
        anim = 1.0 - (1.0 - t) ** 3
    else:
        anim = 1.0

    ar, ag, ab = _hex_to_rgb(accent_hex)
    try:
        from PIL import Image, ImageDraw, ImageFont
        base = Image.fromarray(img, mode='RGB').convert('RGBA')
        ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        fp = _find_bold_cjk_font()
        f_main = ImageFont.truetype(fp, max(16, int(h * 0.036))) if fp else ImageFont.load_default()
        f_btn = ImageFont.truetype(fp, max(14, int(h * 0.030))) if fp else ImageFont.load_default()

        c_bb = draw.textbbox((0, 0), channel_name or ' ', font=f_main)
        b_bb = draw.textbbox((0, 0), cta_text or ' ', font=f_btn)
        cw = c_bb[2] - c_bb[0]
        bw = (b_bb[2] - b_bb[0]) + 34
        bh = max(36, (b_bb[3] - b_bb[1]) + 18)
        pill_h = max(56, bh + 18)
        pill_w = min(int(w * 0.86), cw + bw + 72)

        px = (w - pill_w) // 2
        slide_y = int((1.0 - anim) * 48)
        py = h - pill_h - int(h * 0.08) + slide_y
        a_bg = int(232 * anim)
        a_fg = int(255 * anim)

        draw.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=pill_h // 2, fill=(14, 16, 26, a_bg), outline=(72, 82, 110, a_fg), width=2)
        draw.text((px + 24, py + (pill_h - (c_bb[3] - c_bb[1])) // 2 - 2), channel_name, font=f_main, fill=(246, 248, 255, a_fg))

        bx0 = px + pill_w - bw - 14
        by0 = py + (pill_h - bh) // 2
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=bh // 2, fill=(ar, ag, ab, a_fg))
        draw.text((bx0 + 17, by0 + (bh - (b_bb[3] - b_bb[1])) // 2 - 2), cta_text, font=f_btn, fill=(255, 255, 255, a_fg))
        return np.asarray(Image.alpha_composite(base, ov).convert('RGB'), dtype=np.uint8)
    except Exception:
        return img.copy()
