"""Worker-only, random-access caption overlay for an RGBA playback frame.

Time is always the *project* frame, including the first frame after a seek.
We wrap in project pixels with the exporter's verified face, then downsample
only the glyph tile. No Qt font database, frame files or FFmpeg render loop.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from copy import copy, deepcopy
from dataclasses import dataclass
import math
import tempfile
import threading

import numpy as np

from .caption_render import CaptionRenderError, caption_render_padding, prepare_font
from .model import validate_caption_style, validate_captions

# Bound per-session work even when the input is valid for an offline export.
_MAX_TILE_PIXELS = 4 * 1024 * 1024
_CACHE_BYTES = 24 * 1024 * 1024
_CACHE_ITEMS = 96


def _dimensions(width, height):
    return (type(width) is int and type(height) is int and
            0 < width <= 8192 and 0 < height <= 8192 and width * height <= 8192 * 4320)


def supports(project):
    """Fast preflight. Do not discover fonts or shape a project on the UI thread.

    Family, glyph and wrap failures still raise CaptionRenderError in the worker.
    The playback owner must fall back to the normal renderer on those failures.
    """
    try:
        if not _dimensions(project.width, project.height):
            return False
        captions = project.captions
        if not isinstance(captions, list):
            return False
        if not captions:
            return True
        if (len(captions) > 4096 or any(len(c.text) > 2048 for c in captions)
                or sum(len(c.text) for c in captions) > 262144
                or sum(len(c.tracking_keyframes) for c in captions) > 65536):
            return False
        validate_caption_style(project.caption_style)
        validate_captions(captions)
        from .caption_layout import features
        return bool(features.check_feature('raqm'))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _check(cancel):
    if cancel is not None and cancel.is_set():
        from .render import RenderCancelled
        raise RenderCancelled('Render cancelled.')


def _position(cue, local):
    """Key interpolation belongs to the destination key, as in drawtext."""
    keys = cue.tracking_keyframes
    if not keys:
        return cue.pos_x, cue.pos_y
    idx = bisect_right(keys, local, key=lambda k: k['frame'])
    left = keys[max(0, idx - 1)]
    if idx == 0 or idx == len(keys) or keys[idx]['interpolation'] == 'hold':
        return left['x'], left['y']
    right = keys[idx]
    t = (local - left['frame']) / (right['frame'] - left['frame'])
    return (left['x'] + t * (right['x'] - left['x']),
            left['y'] + t * (right['y'] - left['y']))


def _remaining(t, easing):
    if easing == 'linear':
        return 1 - t
    if easing == 'ease-in':
        return 1 - t * t
    if easing == 'ease-in-out':
        return 1 - t * t * (3 - 2 * t)
    return (1 - t) ** 2


def _animation(style, cue, local, text, height):
    """Numeric equivalent of caption_render._animated_caption_filters."""
    size, span, anim = style.font_size, cue.duration, style.animation
    if anim in ('none', 'karaoke') or span == 1:
        return text, size, 1., 0., 0.
    n = style.animation_frames
    fi = max(1, min(n, span // 2))
    fo = min(max(2, n // 2), span - fi) if span > 2 else 1
    if anim == 'fade':
        fo = min(n, span - fi)
    alpha = min(1., (local + 1) / fi, (span - local) / fo)
    dx = dy = 0.
    if anim.startswith('slide_'):
        remaining = _remaining(min(1., local / fi), cue.slide_easing)
        if anim in ('slide_up', 'slide_down'):
            dy = max(16, min(height // 4, round(size * .85))) * remaining
            if anim == 'slide_down':
                dy = -dy
        else:
            dx = max(24, min(height // 2, round(size * 2.2))) * remaining
            if anim == 'slide_right':
                dx = -dx
    elif anim == 'glitch_in' and local < fi:
        dx = max(8, min(42, round(size * .45))) * math.sin((local + 1) * 9.5) * (1 - local / fi)
        alpha = .35 if local % 2 == 0 else .95
    elif anim in ('pop_in', 'zoom_in'):
        pop = anim == 'pop_in'
        minimum = 3 if pop else 4
        if span <= minimum:
            return text, size, 1., 0., 0.
        entrance = max(minimum, min(n, span - 1))
        s0 = max(1, round(entrance * .30))
        s1 = max(1, round(entrance * (.38 if pop else .34)))
        end = s0 + s1 + max(1, entrance - s0 - s1)
        if local < end:
            index = 0 if local < s0 else 1 if local < s0 + s1 else 2
            stages = ((.72, .70), (1.12, 1.), (.96, 1.)) if pop else (
                (.58, .45), (.78, .78), (.93, .95))
            scale, alpha = stages[index]
            size = max(1, min(height - 2, round(size * scale)))
        else:
            alpha = min(1., (span - local) / min(fo, span - end))
    elif anim == 'typewriter':
        visible = [i + 1 for i, ch in enumerate(text) if not ch.isspace()]
        if len(visible) < 2 or span < 3:
            return text, size, 1., 0., 0.
        reveal = max(2, min(span - 1, max(n, round(span * .65))))
        steps = min(16, len(visible), reveal)
        # Invert floor(step * reveal / steps) for nonuniform frame runs.
        step = min(steps - 1, ((local + 1) * steps - 1) // reveal)
        alpha = 1.
        if step < steps - 1:
            text = text[:visible[round((step + 1) * len(visible) / steps) - 1]]
        else:
            tail = span - ((steps - 1) * reveal) // steps
            if tail > 2:
                alpha = min(1., (span - local) / min(fo, tail - 1))
    return text, size, alpha, dx, dy


@dataclass(frozen=True)
class _Tile:
    image: object
    width: int
    height: int
    left: int
    top: int

    @property
    def cost(self):
        return self.image.width * self.image.height * 4


class CaptionStage:
    """An owned, bounded font snapshot and sprite cache. Close after playback."""

    def __init__(self, project, width, height, cancel):
        _check(cancel)
        if not _dimensions(width, height) or not supports(project):
            raise CaptionRenderError('Live caption layout is unavailable for this project.')
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._width, self._height = width, height
        self._w, self._h = project.width, project.height
        self._sx, self._sy = width / self._w, height / self._h
        self._style = copy(project.caption_style)
        self._cache = OrderedDict()
        self._layouts = OrderedDict()
        self._karaoke = OrderedDict()
        self._bytes = 0
        self._lanes = []
        self._tmp = None
        if not project.captions:
            return

        def check():
            _check(cancel)

        def lookup(*args, **kwargs):
            from .media_process import run_cancellable
            return run_cancellable(*args, check_cancel=check, **kwargs)

        lanes = [[] for _ in range(8)]
        for cue in project.captions:
            check()
            lanes[cue.layer].append(deepcopy(cue))
        for cues in lanes:
            if cues:
                cues.sort(key=lambda cue: cue.start)
                self._lanes.append(([cue.start for cue in cues], cues))
        self._tmp = tempfile.TemporaryDirectory(prefix='cutcat-live-caption-')
        try:
            self._font = prepare_font(self._style, [c for _, lane in self._lanes for c in lane],
                                      self._tmp.name, check=check, run_process=lookup)
            check()
        except BaseException:
            self.close()
            raise

    def close(self):
        self._closed.set()
        with self._lock:
            self._lanes.clear()
            self._cache.clear()
            self._layouts.clear()
            self._karaoke.clear()
            self._bytes = 0
            if self._tmp is not None:
                self._tmp.cleanup()
                self._tmp = None

    def _layout(self, cue, check):
        from .caption_layout import CaptionLayoutError, layout_caption
        custom = cue.pos_y is not None or bool(cue.tracking_keyframes)
        key = (cue.text, custom)
        if key in self._layouts:
            self._layouts.move_to_end(key)
            return self._layouts[key]
        s = self._style
        pad = s.outline_width + 1
        margin = (max(pad, math.ceil(self._w * s.safe_margin_percent / 100))
                  + caption_render_padding(s.font_size, s.outline_width, cue.text))
        bottom = pad if custom else max(pad, s.margin_bottom)
        try:
            layout = layout_caption(cue.text, self._font, s.font_size, self._w - 2 * margin,
                                    self._h - bottom - pad, outline_width=s.outline_width,
                                    max_lines=s.max_lines, check=check)
        except CaptionLayoutError as exc:
            raise CaptionRenderError(f'Caption {cue.id} cannot fit safely: {exc}') from exc
        self._layouts[key] = (layout, margin)
        if len(self._layouts) > _CACHE_ITEMS:
            self._layouts.popitem(last=False)
        return layout, margin

    def _highlight(self, cue, layout, local, check):
        from PIL import ImageFont
        from .caption_karaoke import plan

        # Two otherwise identical captions can have different durations.
        key = cue.text, cue.duration, layout.text
        if key not in self._karaoke:
            check()
            font = ImageFont.truetype(str(self._font), self._style.font_size,
                                      layout_engine=ImageFont.Layout.RAQM)
            self._karaoke[key] = plan(cue, layout, font, check)
            if len(self._karaoke) > _CACHE_ITEMS:
                self._karaoke.popitem(last=False)
        self._karaoke.move_to_end(key)
        spec = self._karaoke[key]
        return spec, spec.step(local)

    def _tile(self, text, size, spacing, check, highlight=None):
        from PIL import ImageFont
        key = text, size, spacing, highlight
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        check()
        font = ImageFont.truetype(str(self._font), size, layout_engine=ImageFont.Layout.RAQM)
        if highlight is not None:
            tile = self._highlight_tile(font, *highlight, check)
        else:
            tile = self._plain_tile(text, font, spacing, check)
        while self._cache and (len(self._cache) >= _CACHE_ITEMS or self._bytes + tile.cost > _CACHE_BYTES):
            self._bytes -= self._cache.popitem(last=False)[1].cost
        if tile.cost <= _CACHE_BYTES:
            self._cache[key] = tile
            self._bytes += tile.cost
        return tile

    def _plain_tile(self, text, font, spacing, check):
        from PIL import Image, ImageDraw
        s = self._style
        lines = text.replace('\t', '    ').split('\n')
        advance = font.font.height + spacing
        # Like drawtext, align line starts at a common x and place baselines
        # one face height apart. Do not use Pillow's default multiline spacing.
        boxes = []
        width = 0
        for i, line in enumerate(lines):
            check()
            x0, y0, x1, y1 = font.getbbox(line, anchor='ls')
            boxes.append((x0, y0 + i * advance, x1, y1 + i * advance))
            width = max(width, math.ceil(font.getlength(line)))
        top = min(b[1] for b in boxes)
        bottom = max(b[3] for b in boxes)
        edge = s.outline_width + 1
        x0 = min(0, min(b[0] for b in boxes)) - edge
        x1 = max(width, max(b[2] for b in boxes)) + edge
        sw, sh = x1 - x0, bottom - top + 2 * edge
        tw, th = max(1, round(sw * self._sx)), max(1, round(sh * self._sy))
        if max(sw * sh, tw * th) > _MAX_TILE_PIXELS:
            raise CaptionRenderError('Live caption tile exceeds its memory budget.')
        image = Image.new('RGBA', (sw, sh))
        draw = ImageDraw.Draw(image)
        for i, line in enumerate(lines):
            check()
            if line:
                draw.text((-x0, edge - top + i * advance), line, anchor='ls',
                          fill=s.color, font=font, stroke_width=s.outline_width,
                          stroke_fill=s.outline_color)
        check()
        # Pillow's baseline-relative bbox can extend to the baseline even
        # when all ink is above it (e.g. a one-character cue "一"). Drawtext
        # anchors to the ink, so remove only that unused trailing space.
        ink = image.getbbox()
        if ink and lines[-1].strip():
            bottom -= max(0, sh - ink[3] - (edge - s.outline_width))
        if (sw, sh) != (tw, th):
            image = image.resize((tw, th), Image.Resampling.LANCZOS)
        return _Tile(image, width, bottom - top, x0, -edge)

    def _highlight_tile(self, font, spec, step, check):
        from PIL import Image, ImageDraw
        style = self._style
        box = style.box_padding if style.box_enabled else 0
        shadow = style.shadow_offset if style.shadow_enabled else 0
        edge = max(style.outline_width, box) + 1
        left, right = 0, spec.width
        for run in spec.runs:
            l, _, r, _ = font.getbbox(run.text, anchor='ls')
            left, right = min(left, run.x + l), max(right, run.x + r)
        x0 = left - edge
        sw = right - x0 + edge + shadow
        sh = spec.height + 2 * edge + shadow
        tw, th = max(1, round(sw * self._sx)), max(1, round(sh * self._sy))
        if max(sw * sh, tw * th) > _MAX_TILE_PIXELS:
            raise CaptionRenderError('Live caption tile exceeds its memory budget.')
        image = Image.new('RGBA', (sw, sh))
        if style.box_enabled and style.box_opacity:
            fill = bytes.fromhex(style.box_color[1:])
            image.paste((*fill, round(style.box_opacity * 255)),
                        (-x0-box, edge-box, -x0+spec.width+box, edge+spec.height+box))
        if shadow:
            layer = Image.new('RGBA', image.size)
            draw = ImageDraw.Draw(layer)
            for run in spec.runs:
                check()
                draw.text((run.x-x0+shadow, edge+run.baseline+shadow), run.text, font=font,
                          anchor='ls', fill=style.shadow_color+'CC')
            image = Image.alpha_composite(image, layer)
            del layer, draw
        ink = Image.new('RGBA', image.size) if style.box_enabled or shadow else image
        draw = ImageDraw.Draw(ink)
        for run in spec.runs:
            check()
            color = style.karaoke_highlight_color if run.start <= step else style.color
            draw.text((run.x-x0, edge+run.baseline), run.text, anchor='ls',
                      fill=color, font=font, stroke_width=style.outline_width,
                      stroke_fill=style.outline_color)
        if image is not ink:
            image = Image.alpha_composite(image, ink)
        check()
        if (sw, sh) != (tw, th):
            image = image.resize((tw, th), Image.Resampling.LANCZOS)
        return _Tile(image, spec.width, spec.height, x0, -edge)

    def _placement(self, cue, local, check):
        """Shared glyph raster, project-clock position and fade before clipping."""
        layout, margin = self._layout(cue, check)
        s = self._style
        text, size, alpha, dx, dy = _animation(s, cue, local, layout.text, self._h)
        highlight = self._highlight(cue, layout, local, check) if s.animation == 'karaoke' else None
        tile = self._tile(text, size, layout.line_spacing, check, highlight)
        px, py = _position(cue, local)
        if px is None:
            cx = self._w / 2 + s.offset_x
        else:
            cx = px * self._w if cue.tracking_keyframes else round(px * self._w)
        x = max(margin, min(self._w - tile.width - margin, cx - tile.width / 2))
        pad = s.outline_width + 1
        if py is None:
            bottom = max(0, max(s.margin_bottom, pad) - round((size - s.font_size) / 2))
            y = self._h - tile.height - bottom
        else:
            cy = py * self._h if cue.tracking_keyframes else round(py * self._h)
            y = max(pad, min(self._h - tile.height - pad, cy - tile.height / 2))
        x0 = round((int(x + dx) + tile.left) * self._sx)
        y0 = round((int(y + dy) + tile.top) * self._sy)
        return tile, x0, y0, alpha

    def _draw(self, output, cue, local, check):
        from PIL import Image
        tile, x0, y0, alpha = self._placement(cue, local, check)
        image = tile.image
        left, top = max(0, x0), max(0, y0)
        right, bottom = min(self._width, x0 + image.width), min(self._height, y0 + image.height)
        if right <= left or bottom <= top:
            return
        check()
        if (right - left, bottom - top) != image.size:
            image = image.crop((left - x0, top - y0, right - x0, bottom - y0))
        if alpha < 1.:
            # Never alter a cached glyph while fading. Pillow operates on
            # straight alpha and keeps partially transparent source footage.
            image = image.copy()
            image.putalpha(image.getchannel('A').point(lambda a: a * alpha))
        region = output[top:bottom, left:right]
        # fromarray otherwise falls back to ndarray.tobytes() on a strided
        # frame slice, which walks every channel instead of copying rows.
        background = Image.fromarray(np.ascontiguousarray(region))
        region[:] = np.asarray(Image.alpha_composite(background, image))
        check()

    def apply(self, frame, rgba, cancel):
        """Composite over straight-alpha RGBA without mutating a reused input."""
        def check():
            _check(cancel)
            if self._closed.is_set():
                raise CaptionRenderError('Live caption stage is closed.')

        check()
        if (type(frame) is not int or frame < 0 or not isinstance(rgba, np.ndarray)
                or rgba.dtype != np.uint8 or rgba.shape != (self._height, self._width, 4)):
            raise CaptionRenderError('Expected a project frame and a matching uint8 RGBA image.')
        with self._lock:
            check()
            output = None
            for starts, lane in self._lanes:
                index = bisect_right(starts, frame) - 1
                if index < 0 or frame >= lane[index].end:
                    continue
                if output is None:
                    output = rgba.copy(order='C')
                cue = lane[index]
                self._draw(output, cue, frame - cue.start, check)
            check()
            return np.ascontiguousarray(rgba) if output is None else output
