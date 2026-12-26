"""Draw cached caption tiles into the monitor's full-size RGBA framebuffer.

The serial GL worker owns every texture. Font/glyph/layout/animation handling
uses CaptionStage's renderer, including its verified font snapshot and static
glyph cache. Each visible tile is rasterized before output resizing. Never
place captions underneath a later CPU sticker or an adjustment-track pass.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import weakref

import numpy as np

from . import live_captions as live
from .caption_render import CaptionRenderError

_ANIMATIONS = frozenset(('none', 'fade', 'slide_up', 'slide_down', 'slide_left', 'slide_right',
                         'typewriter', 'pop_in', 'zoom_in', 'glitch_in', 'karaoke'))
_MAX_BYTES = 24 * 1024 * 1024
_MAX_TEXTURES = 64


def supports(project):
    if not live.supports(project) or project.caption_style.animation not in _ANIMATIONS:
        return False
    if any(sticker.enabled for sticker in project.overlays):
        return False
    return not any(track.enabled and any(fx.enabled and fx.amount > 0 and fx.kind != 'portrait_cutout'
                                         for fx in track.effects) for track in project.effect_clips)


@dataclass(frozen=True)
class Glyph:
    tile: object
    x: int
    y: int
    alpha: float


class TitleStage(live.CaptionStage):
    """CaptionStage.apply remains available for the original CPU route."""

    def __init__(self, project, width, height, cancel):
        if not supports(project):
            raise CaptionRenderError('Live caption layout is unavailable for this project.')
        super().__init__(project, width, height, cancel)

    def tiles(self, frame, cancel):
        """Random access on the project clock. No canvas-sized staging image."""
        def check():
            live._check(cancel)
            if self._closed.is_set():
                raise CaptionRenderError('Live caption stage is closed.')

        check()
        if type(frame) is not int or frame < 0:
            raise CaptionRenderError('Expected a project frame and a matching uint8 RGBA image.')
        with self._lock:
            check()
            result = []
            for starts, lane in self._lanes:
                index = bisect_right(starts, frame) - 1
                if index < 0 or frame >= lane[index].end:
                    continue
                cue = lane[index]
                result.append(Glyph(*self._placement(cue, frame-cue.start, check)))
            check()
            return tuple(result)


_FRAGMENT = """#version 330 core
uniform sampler2D glyph;
uniform ivec2 origin;
uniform float fade;
out vec4 color;
void main() {
    vec4 ink = texelFetch(glyph, ivec2(gl_FragCoord.xy) - origin, 0);
    // The CPU compositor rounds the faded mask to an 8-bit alpha first.
    float alpha = roundEven(ink.a * 255. * fade) / 255.;
    color = vec4(ink.rgb * alpha, alpha);
}
"""


class TitleRenderer:
    """Lazy worker-side shader. Cache glyphs by tile identity, never by text alone."""

    def __init__(self, vertex):
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
        self.cache = OrderedDict()
        self.uploads = self.hits = self.bytes = 0
        self.program = program = QOpenGLShaderProgram()
        for kind, text in ((QOpenGLShader.ShaderTypeBit.Vertex, vertex),
                           (QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT)):
            if not program.addShaderFromSourceCode(kind, text):
                raise RuntimeError('Caption shader compilation failed')
        if not program.link() or not program.bind():
            raise RuntimeError('Caption shader link failed')
        self.uniform = {k: program.uniformLocation(k) for k in ('glyph', 'origin', 'fade')}
        if min(self.uniform.values()) < 0:
            raise RuntimeError('Missing caption uniform')

    def _bind(self, device, tile):
        from shiboken6 import VoidPtr
        key = id(tile)
        entry = self.cache.get(key)
        if entry and entry[0]() is tile:
            self.cache.move_to_end(key)
            entry[1].bind(0)
            self.hits += 1
            return
        if entry:
            self._release(key)
        image = tile.image
        w, h = image.size
        if image.mode != 'RGBA' or min(w,h) <= 0 or w*h*4 > _MAX_BYTES:
            raise CaptionRenderError('Live caption tile exceeds its memory budget.')
        while self.cache and (len(self.cache) >= _MAX_TEXTURES or self.bytes + tile.cost > _MAX_BYTES):
            self._release(next(iter(self.cache)))
        pixels = np.ascontiguousarray(image, dtype=np.uint8)
        if pixels.shape != (h,w,4):
            raise CaptionRenderError('Live caption layout is unavailable for this project.')
        texture = device._texture(w,h)
        try:
            texture.bind(0)
            device.gl.glTexSubImage2D(0x0DE1, 0, 0, 0, w, h, 0x1908, 0x1401,
                                      VoidPtr(pixels.ctypes.data, pixels.nbytes, False))
            device._check()
        except Exception:
            texture.destroy()
            raise
        self.cache[key] = weakref.ref(tile), texture, tile.cost
        self.uploads += 1
        self.bytes += tile.cost

    def draw(self, device, titles, width, height):
        if not self.program.bind():
            raise RuntimeError('Cannot bind caption shader')
        gl = device.gl
        gl.glActiveTexture(0x84C0)
        gl.glUniform1i(self.uniform['glyph'], 0)
        try:
            for item in titles:
                if (not isinstance(item, Glyph) or type(item.x) is not int or type(item.y) is not int
                        or not 0 <= item.alpha <= 1):
                    raise CaptionRenderError('Live caption layout is unavailable for this project.')
                w, h = item.tile.image.size
                x, y = item.x, item.y
                left, top = max(0,x), max(0,y)
                right, bottom = min(width,x+w), min(height,y+h)
                if right <= left or bottom <= top or not item.alpha:
                    continue
                self._bind(device, item.tile)
                gl.glUniform2i(self.uniform['origin'], x, y)
                gl.glUniform1f(self.uniform['fade'], float(item.alpha))
                # Clip with the viewport, leaving the cached texture intact.
                gl.glViewport(left, top, right-left, bottom-top)
                gl.glDrawArrays(0x0004, 0, 3)
        finally:
            gl.glViewport(0, 0, width, height)

    def _release(self, key):
        _, texture, size = self.cache.pop(key)
        texture.destroy()
        self.bytes -= size

    def close(self):
        while self.cache:
            self._release(next(iter(self.cache)))
        self.program = None
