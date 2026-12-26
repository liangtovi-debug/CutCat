"""Rich Text Multi-Span Renderer (mixed colors/bold/sizes, gradient fill, glow, 3D extrusion & curved arc)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFilter, ImageFont


@dataclass(frozen=True)
class RichSpan:
    text: str
    color: str = '#FFFFFF'
    bold: bool = False
    scale: float = 1.0


_TAG_RE = re.compile(r'(\[b\]|\[/b\]|\[color=#[0-9a-fA-F]{6}\]|\[/color\]|\[size=[0-9.]+\]|\[/size\])')


def parse_rich_markup(markup: str, *, default_color: str = '#FFFFFF') -> list[RichSpan]:
    """Parse lightweight inline rich-text spans ``[b]``, ``[color=#RRGGBB]``, ``[size=1.3]``."""
    color_stack = [default_color]
    bold_depth = 0
    scale_stack = [1.0]
    spans: list[RichSpan] = []
    for tok in _TAG_RE.split(str(markup or '')):
        if not tok:
            continue
        if tok == '[b]':
            bold_depth += 1
        elif tok == '[/b]':
            bold_depth = max(0, bold_depth - 1)
        elif tok.startswith('[color='):
            color_stack.append(tok[7:-1])
        elif tok == '[/color]':
            if len(color_stack) > 1:
                color_stack.pop()
        elif tok.startswith('[size='):
            try:
                scale_stack.append(max(0.4, min(3.0, float(tok[6:-1]))))
            except ValueError:
                pass
        elif tok == '[/size]':
            if len(scale_stack) > 1:
                scale_stack.pop()
        else:
            spans.append(RichSpan(text=tok, color=color_stack[-1], bold=bold_depth > 0, scale=scale_stack[-1]))
    return spans or [RichSpan(text='', color=default_color)]


def _hex_rgba(hx: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hx.lstrip('#')
    if len(h) != 6:
        return (255, 255, 255, alpha)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _load_font(size_px: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r'C:\Windows\Fonts\msyhbd.ttc' if bold else r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\arialbd.ttf' if bold else r'C:\Windows\Fonts\arial.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, max(10, int(size_px)))
            except Exception:
                continue
    return ImageFont.load_default()


def render_rich_text_png(
    markup: str,
    output_png: str | Path | None = None,
    *,
    width: int = 960,
    height: int = 260,
    base_size: int = 56,
    default_color: str = '#FFFFFF',
    gradient_bottom: str | None = None,
    glow_color: str | None = None,
    glow_radius: int = 10,
    extrude_depth: int = 0,
    extrude_color: str = '#261C48',
    arc_degrees: float = 0.0,
) -> Image.Image:
    """Render multi-span rich text with optional gradient, outer glow, 3D extrusion & curved arc."""
    w, h = max(64, int(width)), max(64, int(height))
    spans = parse_rich_markup(markup, default_color=default_color)
    canvas = Image.new('RGBA', (w, h), (0, 0, 0, 0))

    # Measure total width for horizontal centering
    probe = ImageDraw.Draw(canvas)
    measured: list[tuple[RichSpan, ImageFont.ImageFont, float, float]] = []
    total_w = 0.0
    max_h = 0.0
    for sp in spans:
        fnt = _load_font(int(round(base_size * sp.scale)), bold=sp.bold)
        bbox = probe.textbbox((0, 0), sp.text, font=fnt)
        sw = float(bbox[2] - bbox[0])
        sh = float(bbox[3] - bbox[1])
        measured.append((sp, fnt, sw, sh))
        total_w += sw
        max_h = max(max_h, sh)

    fg = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg)

    if abs(arc_degrees) >= 5.0:
        # Curved arc path layout per character
        full_chars = [(ch, sp.color, fnt) for sp, fnt, _, _ in measured for ch in sp.text]
        n = max(1, len(full_chars))
        arc_rad = math.radians(max(-160.0, min(160.0, float(arc_degrees))))
        radius = max(80.0, (total_w / max(0.25, abs(arc_rad))))
        cx = w * 0.5
        cy = (h * 0.55 + radius) if arc_rad > 0 else (h * 0.45 - radius)
        for idx, (ch, col, fnt) in enumerate(full_chars):
            frac = ((idx + 0.5) / n) - 0.5
            theta = frac * arc_rad
            px = cx + radius * math.sin(theta)
            py = cy - radius * math.cos(theta) if arc_rad > 0 else cy + radius * math.cos(theta)
            glyph = Image.new('RGBA', (base_size * 3, base_size * 3), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glyph)
            gd.text((base_size, base_size), ch, font=fnt, fill=_hex_rgba(col))
            rot = glyph.rotate(-math.degrees(theta), resample=Image.Resampling.BICUBIC, expand=True)
            fg.alpha_composite(rot, (int(px - rot.width * 0.5), int(py - rot.height * 0.5)))
    else:
        cursor_x = (w - total_w) * 0.5
        base_y = (h - max_h) * 0.5
        for sp, fnt, sw, sh in measured:
            y_off = base_y + (max_h - sh) * 0.75
            fg_draw.text((cursor_x, y_off), sp.text, font=fnt, fill=_hex_rgba(sp.color), stroke_width=2 if sp.bold else 1, stroke_fill=(12, 12, 20, 230))
            cursor_x += sw

    # Optional vertical linear gradient fill over foreground glyph alpha
    if gradient_bottom:
        c_top = _hex_rgba(default_color)
        c_bot = _hex_rgba(gradient_bottom)
        grad = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(grad)
        for y in range(h):
            t = y / max(1, h - 1)
            r = int(c_top[0] + (c_bot[0] - c_top[0]) * t)
            g = int(c_top[1] + (c_bot[1] - c_top[1]) * t)
            b = int(c_top[2] + (c_bot[2] - c_top[2]) * t)
            gd.line([(0, y), (w, y)], fill=(r, g, b, 255))
        grad.putalpha(fg.getchannel('A'))
        fg = grad

    # Optional 3D extrusion stack behind foreground
    if extrude_depth > 0:
        ext_col = _hex_rgba(extrude_color, 225)
        alpha_mask = fg.getchannel('A')
        solid = Image.new('RGBA', (w, h), ext_col)
        solid.putalpha(alpha_mask)
        for d in range(min(24, int(extrude_depth)), 0, -1):
            canvas.alpha_composite(solid, (d, d))

    # Optional outer glow halo
    if glow_color and glow_radius > 0:
        g_col = _hex_rgba(glow_color, 235)
        glow_layer = Image.new('RGBA', (w, h), g_col)
        glow_layer.putalpha(fg.getchannel('A'))
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=min(30, int(glow_radius))))
        canvas.alpha_composite(glow_layer)

    canvas.alpha_composite(fg)
    if output_png is not None:
        out = Path(output_png).expanduser().absolute()
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(out), format='PNG')
    return canvas
