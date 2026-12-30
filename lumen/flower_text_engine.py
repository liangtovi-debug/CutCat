"""6-Layer Stylized Flower Text Engine + 7-Parameter Directional Bloom + Curved Arc Layout.

Independent clean-room layered text renderer built on Pillow + vectorized NumPy
float32 compositing (using alpha-accurate W3C RGBA blending from blend_modes_27).

6 independent style layers (bottom to top):
  1. BlockBgLayer      - full-line background block (solid / gradient / texture)
  2. SingleCharBgLayer - per-character badge/pill background
  3. ShadowLayer       - directional drop shadow with optional diffuse feather
  4. StrokeLayer       - outer / center / inner outline stroke
  5. FillColorLayer    - glyph fill (solid / directional gradient / texture)
  6. BloomLayer        - 7-parameter directional glow (color, degree, dir_x, dir_y,
                         opacity, range_px, strength)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .blend_modes_27 import composite_rgba_f32


def _parse_hex_rgb(color: str) -> tuple[float, float, float]:
    s = str(color or '#FFFFFF').strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(ch * 2 for ch in s)
    if len(s) < 6:
        s = s.ljust(6, 'F')
    try:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return (1.0, 1.0, 1.0)


@dataclass
class BlockBgLayer:
    enabled: bool = False
    fill_mode: str = 'solid'  # solid | gradient | texture
    color: str = '#181825'
    color_end: str = '#312E81'
    gradient_angle: float = 0.0
    texture_path: str = ''
    alpha: float = 0.85
    padding_x: int = 18
    padding_y: int = 10
    offset_x: int = 0
    offset_y: int = 0
    round_radius: int = 12


@dataclass
class SingleCharBgLayer:
    enabled: bool = False
    color: str = '#6D28D9'
    alpha: float = 0.90
    padding_x: int = 6
    padding_y: int = 4
    round_radius: int = 8


@dataclass
class ShadowLayer:
    enabled: bool = True
    color: str = '#000000'
    alpha: float = 0.65
    angle_deg: float = 135.0
    distance: float = 4.0
    feather: float = 4.0
    use_diffuse: bool = True


@dataclass
class StrokeLayer:
    enabled: bool = True
    color: str = '#0B0B14'
    alpha: float = 1.0
    width: int = 3
    position: str = 'outer'  # outer | center | inner


@dataclass
class FillColorLayer:
    fill_mode: str = 'solid'  # solid | gradient | texture
    color: str = '#FFFFFF'
    color_end: str = '#FDE047'
    gradient_angle: float = 90.0
    texture_path: str = ''
    alpha: float = 1.0


@dataclass
class BloomLayer:
    """7-parameter directional glow layer."""
    enabled: bool = False
    color: str = '#38BDF8'
    degree: float = 8.0      # blur radius
    dir_x: float = 0.0       # directional glow horizontal offset
    dir_y: float = 0.0       # directional glow vertical offset
    opacity: float = 0.85
    range_px: float = 12.0   # dilation spread radius
    strength: float = 1.25   # intensity multiplier


@dataclass
class FlowerTextStyle:
    font_size: int = 48
    font_path: str = ''
    letter_spacing: int = 2
    arc_curve_angle: float = 0.0  # degrees (-120..120), 0 = straight
    block_bg: BlockBgLayer = field(default_factory=BlockBgLayer)
    single_char_bg: SingleCharBgLayer = field(default_factory=SingleCharBgLayer)
    shadow: ShadowLayer = field(default_factory=ShadowLayer)
    stroke: StrokeLayer = field(default_factory=StrokeLayer)
    fill: FillColorLayer = field(default_factory=FillColorLayer)
    bloom: BloomLayer = field(default_factory=BloomLayer)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'FlowerTextStyle':
        d = dict(data or {})
        return cls(
            font_size=int(d.get('font_size', 48)),
            font_path=str(d.get('font_path', '')),
            letter_spacing=int(d.get('letter_spacing', 2)),
            arc_curve_angle=float(d.get('arc_curve_angle', 0.0)),
            block_bg=BlockBgLayer(**dict(d.get('block_bg', {}))),
            single_char_bg=SingleCharBgLayer(**dict(d.get('single_char_bg', {}))),
            shadow=ShadowLayer(**dict(d.get('shadow', {}))),
            stroke=StrokeLayer(**dict(d.get('stroke', {}))),
            fill=FillColorLayer(**dict(d.get('fill', {}))),
            bloom=BloomLayer(**dict(d.get('bloom', {}))),
        )


FLOWER_STYLE_PRESETS: dict[str, FlowerTextStyle] = {
    'neon_cyber': FlowerTextStyle(
        font_size=54,
        stroke=StrokeLayer(enabled=True, color='#0F172A', width=3, position='outer'),
        fill=FillColorLayer(fill_mode='gradient', color='#22D3EE', color_end='#C084FC', gradient_angle=90.0),
        bloom=BloomLayer(enabled=True, color='#38BDF8', degree=10.0, dir_x=0.0, dir_y=0.0, opacity=0.9, range_px=8.0, strength=1.5),
        shadow=ShadowLayer(enabled=True, color='#09090B', alpha=0.75, distance=5.0, feather=5.0),
    ),
    'cinema_gold': FlowerTextStyle(
        font_size=52,
        stroke=StrokeLayer(enabled=True, color='#451A03', width=2, position='outer'),
        fill=FillColorLayer(fill_mode='gradient', color='#FEF08A', color_end='#D97706', gradient_angle=90.0),
        bloom=BloomLayer(enabled=True, color='#F59E0B', degree=6.0, dir_x=0.0, dir_y=1.0, opacity=0.65, range_px=5.0, strength=1.15),
        shadow=ShadowLayer(enabled=True, color='#000000', alpha=0.80, distance=6.0, feather=6.0),
    ),
    'vlog_badge': FlowerTextStyle(
        font_size=44,
        single_char_bg=SingleCharBgLayer(enabled=True, color='#7C3AED', alpha=0.92, padding_x=8, padding_y=5, round_radius=10),
        stroke=StrokeLayer(enabled=True, color='#1E1B4B', width=2, position='outer'),
        fill=FillColorLayer(fill_mode='solid', color='#FFFFFF'),
        shadow=ShadowLayer(enabled=True, color='#000000', alpha=0.5, distance=3.0, feather=3.0),
    ),
    'editorial_clean': FlowerTextStyle(
        font_size=46,
        block_bg=BlockBgLayer(enabled=True, fill_mode='gradient', color='#181825', color_end='#2E1065', alpha=0.88, round_radius=14),
        stroke=StrokeLayer(enabled=False),
        fill=FillColorLayer(fill_mode='solid', color='#F8FAFC'),
        shadow=ShadowLayer(enabled=False),
    ),
    'candy_pop': FlowerTextStyle(
        font_size=56,
        arc_curve_angle=22.0,
        stroke=StrokeLayer(enabled=True, color='#FFFFFF', width=4, position='outer'),
        fill=FillColorLayer(fill_mode='gradient', color='#FB7185', color_end='#F472B6', gradient_angle=45.0),
        shadow=ShadowLayer(enabled=True, color='#881337', alpha=0.7, distance=5.0, feather=2.0, use_diffuse=False),
    ),
}


def _load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    sz = max(8, int(size))
    candidates: list[str] = []
    if font_path:
        candidates.append(font_path)
    candidates.extend([
        'C:/Windows/Fonts/msyhbd.ttc',
        'C:/Windows/Fonts/msyh.ttc',
        'C:/Windows/Fonts/arialbd.ttf',
        'C:/Windows/Fonts/arial.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    ])
    for cand in candidates:
        if cand and Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, sz)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


def _fill_rgb_surface(
    height: int,
    width: int,
    *,
    fill_mode: str,
    color: str,
    color_end: str,
    gradient_angle: float,
    texture_path: str,
) -> np.ndarray:
    c1 = np.array(_parse_hex_rgb(color), dtype=np.float32)
    mode = str(fill_mode or 'solid').lower()
    if mode == 'texture' and texture_path and Path(texture_path).is_file():
        try:
            with Image.open(texture_path) as im:
                tex = im.convert('RGB').resize((width, height), Image.Resampling.BILINEAR)
                return np.asarray(tex, dtype=np.float32) * np.float32(1.0 / 255.0)
        except OSError:
            pass
    if mode == 'gradient':
        c2 = np.array(_parse_hex_rgb(color_end), dtype=np.float32)
        rad = math.radians(float(gradient_angle))
        dx, dy = math.cos(rad), math.sin(rad)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx / max(1.0, float(width - 1))) - 0.5
        ny = (yy / max(1.0, float(height - 1))) - 0.5
        proj = nx * dx + ny * dy
        lo, hi = float(proj.min()), float(proj.max())
        t = (proj - lo) / max(1e-6, hi - lo)
        t = np.clip(t, 0.0, 1.0)[..., None]
        return (c1 * (1.0 - t) + c2 * t).astype(np.float32)
    out = np.empty((height, width, 3), dtype=np.float32)
    out[..., 0], out[..., 1], out[..., 2] = c1[0], c1[1], c1[2]
    return out


def _alpha_layer(mask_f32: np.ndarray, rgb_f32: np.ndarray, alpha_mul: float = 1.0) -> np.ndarray:
    a = np.clip(mask_f32 * np.float32(np.clip(alpha_mul, 0.0, 1.0)), 0.0, 1.0)[..., None]
    return np.concatenate([np.clip(rgb_f32, 0.0, 1.0), a], axis=-1).astype(np.float32, copy=False)


def _dilate_mask(mask_u8: np.ndarray, radius: int) -> np.ndarray:
    r = max(0, int(radius))
    if r == 0:
        return mask_u8
    img = Image.fromarray(mask_u8, mode='L')
    k = max(3, (r * 2) + 1)
    return np.asarray(img.filter(ImageFilter.MaxFilter(size=k)), dtype=np.uint8)


def _erode_mask(mask_u8: np.ndarray, radius: int) -> np.ndarray:
    r = max(0, int(radius))
    if r == 0:
        return mask_u8
    img = Image.fromarray(mask_u8, mode='L')
    k = max(3, (r * 2) + 1)
    return np.asarray(img.filter(ImageFilter.MinFilter(size=k)), dtype=np.uint8)


def _shift_array(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape[:2]
    out = np.zeros_like(arr)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def render_flower_text_rgba(text: str, style: FlowerTextStyle | None = None) -> np.ndarray:
    """Render 6-layer stylized flower text into a uint8 RGBA image (H, W, 4)."""
    st = style if style is not None else FlowerTextStyle()
    content = str(text or '')
    if not content.strip():
        return np.zeros((16, 16, 4), dtype=np.uint8)

    font = _load_font(st.font_path, st.font_size)
    chars = list(content)
    probe = ImageDraw.Draw(Image.new('L', (8, 8), 0))

    glyph_boxes: list[tuple[str, int, int, int, int]] = []
    total_w = 0
    max_h = max(12, st.font_size)
    spacing = int(st.letter_spacing)
    for idx, ch in enumerate(chars):
        bb = probe.textbbox((0, 0), ch, font=font)
        gw = max(4, bb[2] - bb[0])
        gh = max(8, bb[3] - bb[1])
        glyph_boxes.append((ch, bb[0], bb[1], gw, gh))
        total_w += gw + (spacing if idx > 0 else 0)
        max_h = max(max_h, gh)

    bloom_pad = int(math.ceil(st.bloom.degree * 2 + st.bloom.range_px + abs(st.bloom.dir_x) + abs(st.bloom.dir_y))) if st.bloom.enabled else 0
    shadow_pad = int(math.ceil(st.shadow.distance + st.shadow.feather * 2)) if st.shadow.enabled else 0
    stroke_pad = max(0, int(st.stroke.width)) * 2 if st.stroke.enabled else 0
    bg_pad_x = max(st.block_bg.padding_x + abs(st.block_bg.offset_x), st.single_char_bg.padding_x)
    bg_pad_y = max(st.block_bg.padding_y + abs(st.block_bg.offset_y), st.single_char_bg.padding_y)
    arc_extra = int(abs(st.arc_curve_angle) * 0.45) if abs(st.arc_curve_angle) > 0.5 else 0

    margin_x = max(16, bloom_pad, shadow_pad, stroke_pad, bg_pad_x) + 12
    margin_y = max(16, bloom_pad, shadow_pad, stroke_pad, bg_pad_y) + 12 + arc_extra
    width = max(32, total_w + margin_x * 2)
    height = max(32, max_h + margin_y * 2)

    # Render glyph mask and collect per-character boxes
    glyph_img = Image.new('L', (width, height), 0)
    char_bg_img = Image.new('L', (width, height), 0)
    char_bg_draw = ImageDraw.Draw(char_bg_img)

    arc_deg = float(np.clip(st.arc_curve_angle, -120.0, 120.0))
    use_arc = abs(arc_deg) > 0.5 and len(glyph_boxes) > 1
    x_cursor = margin_x
    base_y = margin_y

    for idx, (ch, ox, oy, gw, gh) in enumerate(glyph_boxes):
        cx = x_cursor + gw * 0.5
        cy = base_y + max_h * 0.5
        rot_deg = 0.0
        dy_arc = 0.0
        if use_arc:
            u = (idx / max(1, len(glyph_boxes) - 1)) - 0.5  # -0.5 .. +0.5
            rot_deg = -u * arc_deg
            dy_arc = (u * u) * abs(arc_deg) * 1.15 * (1.0 if arc_deg > 0 else -1.0)

        # Single-character glyph tile
        tile_w = gw + 8
        tile_h = gh + 8
        tile = Image.new('L', (tile_w, tile_h), 0)
        tdraw = ImageDraw.Draw(tile)
        tdraw.text((4 - ox, 4 - oy), ch, font=font, fill=255)
        if abs(rot_deg) > 0.1:
            tile = tile.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)

        px = int(round(cx - tile.width * 0.5))
        py = int(round(cy + dy_arc - tile.height * 0.5))
        glyph_img.paste(tile, (px, py), tile)

        if st.single_char_bg.enabled and not ch.isspace():
            bx0 = int(round(cx - gw * 0.5 - st.single_char_bg.padding_x))
            by0 = int(round(cy + dy_arc - max_h * 0.5 - st.single_char_bg.padding_y))
            bx1 = int(round(cx + gw * 0.5 + st.single_char_bg.padding_x))
            by1 = int(round(cy + dy_arc + max_h * 0.5 + st.single_char_bg.padding_y))
            char_bg_draw.rounded_rectangle(
                [bx0, by0, bx1, by1],
                radius=max(0, int(st.single_char_bg.round_radius)),
                fill=255,
            )

        x_cursor += gw + spacing

    glyph_u8 = np.asarray(glyph_img, dtype=np.uint8)
    glyph_f32 = glyph_u8.astype(np.float32) * np.float32(1.0 / 255.0)

    canvas = np.zeros((height, width, 4), dtype=np.float32)

    # Layer 1: Full-line Block Background
    if st.block_bg.enabled:
        blk_img = Image.new('L', (width, height), 0)
        bdraw = ImageDraw.Draw(blk_img)
        bx0 = margin_x - st.block_bg.padding_x + st.block_bg.offset_x
        by0 = base_y - st.block_bg.padding_y + st.block_bg.offset_y
        bx1 = margin_x + total_w + st.block_bg.padding_x + st.block_bg.offset_x
        by1 = base_y + max_h + st.block_bg.padding_y + st.block_bg.offset_y
        bdraw.rounded_rectangle([bx0, by0, bx1, by1], radius=max(0, int(st.block_bg.round_radius)), fill=255)
        blk_mask = np.asarray(blk_img, dtype=np.float32) * np.float32(1.0 / 255.0)
        blk_rgb = _fill_rgb_surface(
            height, width,
            fill_mode=st.block_bg.fill_mode,
            color=st.block_bg.color,
            color_end=st.block_bg.color_end,
            gradient_angle=st.block_bg.gradient_angle,
            texture_path=st.block_bg.texture_path,
        )
        canvas = composite_rgba_f32(canvas, _alpha_layer(blk_mask, blk_rgb, st.block_bg.alpha), mode='normal')

    # Layer 2: Single-Char Background Badges
    if st.single_char_bg.enabled:
        cbg_mask = np.asarray(char_bg_img, dtype=np.float32) * np.float32(1.0 / 255.0)
        cbg_rgb = _fill_rgb_surface(
            height, width, fill_mode='solid', color=st.single_char_bg.color,
            color_end=st.single_char_bg.color, gradient_angle=0.0, texture_path='',
        )
        canvas = composite_rgba_f32(canvas, _alpha_layer(cbg_mask, cbg_rgb, st.single_char_bg.alpha), mode='normal')

    # Prepare stroke mask early so shadow & bloom embrace the silhouette naturally
    stroke_mask_f32 = np.zeros((height, width), dtype=np.float32)
    if st.stroke.enabled and int(st.stroke.width) > 0:
        sw = max(1, int(st.stroke.width))
        pos = str(st.stroke.position or 'outer').lower()
        if pos == 'inner':
            inner = _erode_mask(glyph_u8, sw)
            stroke_u8 = np.clip(glyph_u8.astype(np.int16) - inner.astype(np.int16), 0, 255).astype(np.uint8)
        elif pos == 'center':
            half = max(1, sw // 2)
            outer = _dilate_mask(glyph_u8, half)
            inner = _erode_mask(glyph_u8, max(1, sw - half))
            stroke_u8 = np.clip(outer.astype(np.int16) - inner.astype(np.int16), 0, 255).astype(np.uint8)
        else:  # outer
            outer = _dilate_mask(glyph_u8, sw)
            stroke_u8 = np.clip(outer.astype(np.int16) - glyph_u8.astype(np.int16), 0, 255).astype(np.uint8)
        stroke_mask_f32 = stroke_u8.astype(np.float32) * np.float32(1.0 / 255.0)

    silhouette_u8 = np.clip(np.rint(np.maximum(glyph_f32, stroke_mask_f32) * 255.0), 0, 255).astype(np.uint8)

    # Layer 3: Shadow (with optional diffuse feather)
    if st.shadow.enabled and st.shadow.alpha > 1e-4:
        ang = math.radians(float(st.shadow.angle_deg))
        sdx = int(round(math.cos(ang) * float(st.shadow.distance)))
        sdy = int(round(math.sin(ang) * float(st.shadow.distance)))
        sh_img = Image.fromarray(_shift_array(silhouette_u8, sdx, sdy), mode='L')
        if st.shadow.use_diffuse and st.shadow.feather > 0.1:
            sh_img = sh_img.filter(ImageFilter.GaussianBlur(radius=float(st.shadow.feather)))
        sh_mask = np.asarray(sh_img, dtype=np.float32) * np.float32(1.0 / 255.0)
        sh_rgb = _fill_rgb_surface(
            height, width, fill_mode='solid', color=st.shadow.color,
            color_end=st.shadow.color, gradient_angle=0.0, texture_path='',
        )
        canvas = composite_rgba_f32(canvas, _alpha_layer(sh_mask, sh_rgb, st.shadow.alpha), mode='normal')

    # Layer 6a (halo behind glyph): 7-Parameter Directional Bloom
    if st.bloom.enabled and st.bloom.opacity > 1e-4 and st.bloom.strength > 1e-4:
        spread = max(0, int(round(st.bloom.range_px * 0.5)))
        b_u8 = _dilate_mask(silhouette_u8, spread) if spread > 0 else silhouette_u8
        b_u8 = _shift_array(b_u8, int(round(st.bloom.dir_x)), int(round(st.bloom.dir_y)))
        b_img = Image.fromarray(b_u8, mode='L')
        if st.bloom.degree > 0.1:
            b_img = b_img.filter(ImageFilter.GaussianBlur(radius=float(st.bloom.degree)))
        b_mask = np.clip(
            (np.asarray(b_img, dtype=np.float32) * np.float32(1.0 / 255.0)) * np.float32(st.bloom.strength),
            0.0, 1.0,
        )
        b_rgb = _fill_rgb_surface(
            height, width, fill_mode='solid', color=st.bloom.color,
            color_end=st.bloom.color, gradient_angle=0.0, texture_path='',
        )
        canvas = composite_rgba_f32(canvas, _alpha_layer(b_mask, b_rgb, st.bloom.opacity), mode='screen')

    # Layer 4 (outer stroke sits beneath fill; inner/center sits above fill)
    stroke_pos = str(st.stroke.position or 'outer').lower()
    if st.stroke.enabled and stroke_pos == 'outer' and st.stroke.width > 0:
        st_rgb = _fill_rgb_surface(
            height, width, fill_mode='solid', color=st.stroke.color,
            color_end=st.stroke.color, gradient_angle=0.0, texture_path='',
        )
        canvas = composite_rgba_f32(canvas, _alpha_layer(stroke_mask_f32, st_rgb, st.stroke.alpha), mode='normal')

    # Layer 5: Glyph Fill (solid / gradient / texture)
    fill_rgb = _fill_rgb_surface(
        height, width,
        fill_mode=st.fill.fill_mode,
        color=st.fill.color,
        color_end=st.fill.color_end,
        gradient_angle=st.fill.gradient_angle,
        texture_path=st.fill.texture_path,
    )
    canvas = composite_rgba_f32(canvas, _alpha_layer(glyph_f32, fill_rgb, st.fill.alpha), mode='normal')

    if st.stroke.enabled and stroke_pos in ('inner', 'center') and st.stroke.width > 0:
        st_rgb = _fill_rgb_surface(
            height, width, fill_mode='solid', color=st.stroke.color,
            color_end=st.stroke.color, gradient_angle=0.0, texture_path='',
        )
        canvas = composite_rgba_f32(canvas, _alpha_layer(stroke_mask_f32, st_rgb, st.stroke.alpha), mode='normal')

    return np.clip(np.rint(canvas * np.float32(255.0)), 0, 255).astype(np.uint8)
