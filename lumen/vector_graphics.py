"""Antialiased Vector Graphics & Callout Generator (Arrows, Highlight Boxes, Progress Bars, Counters, Lower Thirds)."""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from .rich_text import _hex_rgba, _load_font


VECTOR_GRAPHIC_KINDS = (
    'arrow',
    'highlight_box',
    'spotlight_circle',
    'progress_bar',
    'number_counter',
    'speech_bubble',
    'lower_third_bar',
)


def render_vector_graphic_png(
    kind: str,
    output_png: str | Path | None = None,
    *,
    width: int = 640,
    height: int = 240,
    primary_color: str = '#7C5CFF',
    accent_color: str = '#38BDF8',
    text: str = 'Highlight',
    subtext: str = 'CutCat Studio',
    progress_pct: float = 65.0,
) -> Image.Image:
    """Generate crisp 2× supersampled transparent PNG vector graphics & callout overlays."""
    if kind not in VECTOR_GRAPHIC_KINDS:
        raise ValueError(f'Unsupported vector graphic kind: {kind}')
    w, h = max(64, int(width)), max(64, int(height))
    sw, sh = w * 2, h * 2
    img = Image.new('RGBA', (sw, sh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c1 = _hex_rgba(primary_color, 255)
    c2 = _hex_rgba(accent_color, 255)
    c_bg = (14, 17, 28, 224)

    if kind == 'arrow':
        cy = sh // 2
        shaft_h = sh // 7
        head_x = int(sw * 0.68)
        pts = [
            (int(sw * 0.10), cy - shaft_h),
            (head_x, cy - shaft_h),
            (head_x, cy - shaft_h * 2),
            (int(sw * 0.90), cy),
            (head_x, cy + shaft_h * 2),
            (head_x, cy + shaft_h),
            (int(sw * 0.10), cy + shaft_h),
        ]
        d.polygon(pts, fill=c1, outline=c2)
        if text:
            fnt = _load_font(int(sh * 0.15), bold=True)
            d.text((int(sw * 0.14), cy - int(sh * 0.08)), text, font=fnt, fill=(255, 255, 255, 255))

    elif kind == 'highlight_box':
        pad = 24
        d.rounded_rectangle([pad, pad, sw - pad, sh - pad], radius=34, fill=(c1[0], c1[1], c1[2], 36), outline=c1, width=14)
        if text:
            fnt = _load_font(int(sh * 0.16), bold=True)
            d.rounded_rectangle([pad + 22, pad - 12, pad + 260, pad + 56], radius=16, fill=c1)
            d.text((pad + 40, pad + 2), text[:18], font=fnt, fill=(255, 255, 255, 255))

    elif kind == 'spotlight_circle':
        r = min(sw, sh) // 2 - 28
        cx, cy = sw // 2, sh // 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(c2[0], c2[1], c2[2], 30), outline=c2, width=16)
        r2 = int(r * 0.88)
        d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=c1, width=6)

    elif kind == 'progress_bar':
        pct = max(0.0, min(100.0, float(progress_pct)))
        bar_y0, bar_y1 = int(sh * 0.44), int(sh * 0.70)
        bar_x0, bar_x1 = 44, sw - 44
        d.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=28, fill=c_bg, outline=(72, 82, 112, 220), width=4)
        fill_x = bar_x0 + int((bar_x1 - bar_x0) * (pct / 100.0))
        if fill_x > bar_x0 + 16:
            d.rounded_rectangle([bar_x0 + 6, bar_y0 + 6, fill_x - 6, bar_y1 - 6], radius=22, fill=c1)
        fnt = _load_font(int(sh * 0.16), bold=True)
        d.text((bar_x0, int(sh * 0.16)), f'{text or "Progress"}  {pct:.0f}%', font=fnt, fill=(245, 247, 255, 255))

    elif kind == 'number_counter':
        d.rounded_rectangle([24, 24, sw - 24, sh - 24], radius=36, fill=c_bg, outline=c1, width=8)
        d.rounded_rectangle([24, 24, 48, sh - 24], radius=12, fill=c2)
        f_big = _load_font(int(sh * 0.34), bold=True)
        f_sub = _load_font(int(sh * 0.15), bold=False)
        d.text((88, int(sh * 0.16)), text or '10,000+', font=f_big, fill=c2)
        d.text((92, int(sh * 0.62)), subtext or 'VIEWS / METRIC', font=f_sub, fill=(220, 226, 245, 235))

    elif kind == 'speech_bubble':
        d.rounded_rectangle([28, 24, sw - 28, int(sh * 0.76)], radius=40, fill=c_bg, outline=c1, width=10)
        tail = [(int(sw * 0.22), int(sh * 0.74)), (int(sw * 0.14), sh - 22), (int(sw * 0.34), int(sh * 0.74))]
        d.polygon(tail, fill=c_bg, outline=c1)
        fnt = _load_font(int(sh * 0.18), bold=True)
        d.text((70, int(sh * 0.28)), text or 'Did you know?', font=fnt, fill=(255, 255, 255, 255))

    elif kind == 'lower_third_bar':
        d.rounded_rectangle([32, int(sh * 0.18), sw - 32, int(sh * 0.86)], radius=24, fill=c_bg, outline=(56, 66, 98, 200), width=4)
        d.rounded_rectangle([32, int(sh * 0.18), 58, int(sh * 0.86)], radius=10, fill=c1)
        d.rounded_rectangle([58, int(sh * 0.56), int(sw * 0.48), int(sh * 0.58)], radius=2, fill=c2)
        f1 = _load_font(int(sh * 0.20), bold=True)
        f2 = _load_font(int(sh * 0.13), bold=False)
        d.text((84, int(sh * 0.26)), text or 'SPEAKER NAME', font=f1, fill=(255, 255, 255, 255))
        d.text((84, int(sh * 0.62)), subtext or 'Director · Producer', font=f2, fill=(185, 198, 230, 240))

    final = img.resize((w, h), resample=Image.Resampling.LANCZOS)
    if output_png is not None:
        out = Path(output_png).expanduser().absolute()
        out.parent.mkdir(parents=True, exist_ok=True)
        final.save(str(out), format='PNG')
    return final
