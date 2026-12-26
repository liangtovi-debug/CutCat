"""Broadcast Animated Lower-Third Title Cards & Callout Pointer Overlay Renderer (Full CJK Support)."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary
from .thumbnail_maker import _find_bold_cjk_font, _hex_to_rgb


LOWER_THIRD_STYLES: tuple[tuple[str, str], ...] = (
    ('accent_bar', 'Studio Accent Bar Reveal'),
    ('glass_pill', 'Minimalist Frosted Pill'),
    ('broadcast_ticker', 'Broadcast News Lower-Third'),
    ('callout_tag', 'Spotlight Callout Pointer'),
)


def _ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - u) ** 3


def render_lower_third_frame_rgb(
    bg_rgb_u8: np.ndarray,
    progress_01: float,
    *,
    title: str = 'Guest Speaker',
    subtitle: str = 'Senior Colorist · CutCat Studio',
    style: str = 'accent_bar',
    accent_hex: str = '#7C5CFF',
    position: str = 'bottom_left',
) -> np.ndarray:
    """Composite an animated broadcast lower-third title card onto ``bg_rgb_u8`` at ``progress_01`` in [0, 1]."""
    img = np.asarray(bg_rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    # Smooth 0..0.18 slide-in, 0.18..0.82 hold, 0.82..1.0 slide-out
    if progress_01 <= 0.0 or progress_01 >= 1.0:
        return img.copy()
    if progress_01 < 0.18:
        anim = _ease_out_cubic(progress_01 / 0.18)
    elif progress_01 > 0.82:
        anim = _ease_out_cubic((1.0 - progress_01) / 0.18)
    else:
        anim = 1.0

    ar, ag, ab = _hex_to_rgb(accent_hex)
    try:
        from PIL import Image, ImageDraw, ImageFont
        base = Image.fromarray(img, mode='RGB').convert('RGBA')
        ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        fp = _find_bold_cjk_font()

        def _font(px: int):
            if fp:
                try:
                    return ImageFont.truetype(fp, px)
                except Exception:
                    pass
            return ImageFont.load_default()

        tf = _font(max(18, int(h * 0.044)))
        sf = _font(max(13, int(h * 0.028)))
        tb = draw.textbbox((0, 0), title or ' ', font=tf)
        sb = draw.textbbox((0, 0), subtitle or ' ', font=sf)
        tw = max(tb[2] - tb[0], sb[2] - sb[0])
        box_w = min(int(w * 0.78), tw + 66)
        box_h = max(62, (tb[3] - tb[1]) + (sb[3] - sb[1]) + 34)

        margin_x = int(w * 0.05)
        margin_y = int(h * 0.08)
        slide_dx = int((1.0 - anim) * (-box_w * 0.45))
        if position == 'bottom_right':
            bx = w - margin_x - box_w - slide_dx
            by = h - margin_y - box_h
        elif position == 'top_left':
            bx = margin_x + slide_dx
            by = margin_y
        else:
            bx = margin_x + slide_dx
            by = h - margin_y - box_h

        alpha_bg = int(218 * anim)
        alpha_txt = int(255 * anim)

        if style == 'glass_pill':
            draw.rounded_rectangle([bx, by, bx + box_w, by + box_h], radius=box_h // 2, fill=(14, 18, 28, alpha_bg), outline=(ar, ag, ab, alpha_txt), width=2)
            tx = bx + 28
        elif style == 'broadcast_ticker':
            draw.rectangle([bx, by, bx + box_w, by + box_h], fill=(12, 16, 26, alpha_bg))
            draw.rectangle([bx, by, bx + box_w, by + 5], fill=(ar, ag, ab, alpha_txt))
            tx = bx + 18
        elif style == 'callout_tag':
            draw.rounded_rectangle([bx, by, bx + box_w, by + box_h], radius=10, fill=(16, 18, 30, alpha_bg), outline=(ar, ag, ab, alpha_txt), width=2)
            # Pointer leader line + target dot
            dot_x = min(w - 10, bx + box_w + 38)
            dot_y = max(10, by - 18)
            draw.line([(bx + box_w, by + 18), (dot_x, dot_y)], fill=(ar, ag, ab, alpha_txt), width=3)
            draw.ellipse([dot_x - 6, dot_y - 6, dot_x + 6, dot_y + 6], fill=(255, 255, 255, alpha_txt), outline=(ar, ag, ab, alpha_txt), width=2)
            tx = bx + 20
        else:
            # Classic Studio Accent Bar Reveal
            draw.rounded_rectangle([bx, by, bx + box_w, by + box_h], radius=8, fill=(13, 16, 24, alpha_bg))
            draw.rounded_rectangle([bx, by, bx + 8, by + box_h], radius=3, fill=(ar, ag, ab, alpha_txt))
            tx = bx + 22

        draw.text((tx, by + 10), title, font=tf, fill=(255, 255, 255, alpha_txt))
        if subtitle.strip():
            draw.text((tx, by + 16 + (tb[3] - tb[1])), subtitle, font=sf, fill=(208, 214, 232, alpha_txt))

        merged = Image.alpha_composite(base, ov).convert('RGB')
        return np.asarray(merged, dtype=np.uint8)
    except Exception:
        out = img.copy()
        cv2.rectangle(out, (32, h - 100), (min(w - 32, 420), h - 32), (16, 20, 30), -1)
        cv2.rectangle(out, (32, h - 100), (40, h - 32), (ar, ag, ab), -1)
        cv2.putText(out, title, (52, h - 66), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        return out


def render_lower_third_overlay_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    title: str = 'Guest Speaker',
    subtitle: str = 'CutCat Studio',
    style: str = 'accent_bar',
    accent_hex: str = '#7C5CFF',
    start_sec: float = 0.3,
    duration_sec: float = 3.5,
    position: str = 'bottom_left',
    max_frames: int = 450,
    cancel=None,
    progress=None,
) -> Path:
    """Burn an animated broadcast lower-third title card onto ``source_video`` preserving audio."""
    src = Path(source_video).expanduser()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for lower-third overlay.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur_s = max(0.5, float(duration_sec))
    st_s = max(0.0, float(start_sec))

    with tempfile.TemporaryDirectory(prefix='cutcat_lt_') as td:
        raw_v = Path(td) / 'lt.mp4'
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
                    raise InterruptedError('Lower-third render cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t_sec = idx / max(1.0, fps)
                if st_s <= t_sec <= st_s + dur_s:
                    p01 = (t_sec - st_s) / dur_s
                    rgb = render_lower_third_frame_rgb(
                        rgb, p01, title=title, subtitle=subtitle,
                        style=style, accent_hex=accent_hex, position=position,
                    )
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Lower-third encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Lower-third audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
