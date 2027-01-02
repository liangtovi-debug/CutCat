"""Zero-Copy Hardware OpenGL 3.3 QOpenGLWidget Monitor Surface for VideoViewer.

Supports TWO zero-readback GPU presentation paths:
1. Direct Full-GPU Multi-Track ``GpuFrameGraph`` execution via ``FullGpuShaderCompositor``:
   renders all 7 shader stages into an offscreen VRAM FBO texture and blits directly into
   ``defaultFramebufferObject()`` with exact aspect-ratio letterbox + interactive zoom/pan
   and **ZERO ``glReadPixels`` CPU readback**.
2. Direct RGBA/QImage upload via native ctypes ``glTexSubImage2D`` with optional hardware
   3D LUT color grading.
"""
from __future__ import annotations

import ctypes
import sys

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QSurfaceFormat, QVector4D
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .gpu_realtime_engine import GLSL_VERTEX_SHADER, lut_to_gl_atlas

_GL_TEXTURE_2D = 0x0DE1
_GL_RGBA = 0x1908
_GL_RGBA8 = 0x8058
_GL_UNSIGNED_BYTE = 0x1401
_GL_TEXTURE0 = 0x84C0
_GL_TEXTURE1 = 0x84C1
_GL_TEXTURE_MIN_FILTER = 0x2801
_GL_TEXTURE_MAG_FILTER = 0x2800
_GL_TEXTURE_WRAP_S = 0x2802
_GL_TEXTURE_WRAP_T = 0x2803
_GL_LINEAR = 0x2601
_GL_NEAREST = 0x2600
_GL_CLAMP_TO_EDGE = 0x812F
_GL_UNPACK_ALIGNMENT = 0x0CF5
_GL_TRIANGLES = 0x0004
_GL_COLOR_BUFFER_BIT = 0x00004000

_MONITOR_FRAGMENT_SHADER = """#version 330 core
in vec2 vTex;
out vec4 FragColor;
uniform sampler2D uFrame;
uniform sampler2D uLutAtlas;
uniform float uLutSize;
uniform int uUseLut;
uniform int uFlipY;
uniform vec4 uViewportRect; // (x0, y0, w, h) in top-down normalized [0..1]

vec3 samplePacked3DLUT(vec3 rgb) {
    vec3 c = clamp(rgb, 0.0, 1.0);
    float n = uLutSize;
    float maxIdx = n - 1.0;
    float bScaled = c.b * maxIdx;
    float b0 = floor(bScaled);
    float b1 = min(b0 + 1.0, maxIdx);
    float bFrac = bScaled - b0;
    float invW = 1.0 / (n * n);
    float invH = 1.0 / n;
    float u0 = (b0 * n + c.r * maxIdx + 0.5) * invW;
    float u1 = (b1 * n + c.r * maxIdx + 0.5) * invW;
    float v  = (c.g * maxIdx + 0.5) * invH;
    return mix(texture(uLutAtlas, vec2(u0, v)).rgb, texture(uLutAtlas, vec2(u1, v)).rgb, bFrac);
}

void main() {
    vec2 screenUv = vec2(vTex.x, 1.0 - vTex.y);
    vec2 localUv = (screenUv - uViewportRect.xy) / max(uViewportRect.zw, vec2(0.0001));
    if (localUv.x < 0.0 || localUv.x > 1.0 || localUv.y < 0.0 || localUv.y > 1.0) {
        FragColor = vec4(0.027, 0.031, 0.043, 1.0);
        return;
    }
    vec2 sampleUv = (uFlipY > 0) ? localUv : vec2(localUv.x, 1.0 - localUv.y);
    vec4 src = texture(uFrame, sampleUv);
    vec3 col = (uUseLut > 0) ? samplePacked3DLUT(src.rgb) : src.rgb;
    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def _gl_functype(restype, *argtypes):
    if sys.platform == 'win32':
        return ctypes.WINFUNCTYPE(restype, *argtypes)
    return ctypes.CFUNCTYPE(restype, *argtypes)


class GpuMonitorSurface(QOpenGLWidget):
    """Hardware-accelerated OpenGL 3.3 Core video presentation surface (zero glReadPixels readback)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setSwapInterval(0)
        self.setFormat(fmt)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._gl_ready: bool = False
        self._gl_version: str = ''
        self._prog: QOpenGLShaderProgram | None = None
        self._gl = None
        self._vao = 0
        self._tex_frame = 0
        self._tex_lut = 0
        self._tex_w = 0
        self._tex_h = 0
        self._lut_n = 0
        self._pending_rgba: np.ndarray | None = None
        self._pending_lut_atlas: np.ndarray | None = None
        self._pending_lut_n: int = 0
        self._use_lut: bool = False
        self._frame_dirty: bool = False
        self._lut_dirty: bool = False
        self._nearest_filter: bool = False
        self._viewport_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self._c_tex_image_2d = None
        self._c_tex_sub_image_2d = None
        self._c_gen_vaos = None
        self._c_bind_vao = None
        self._c_gen_textures = None
        self._c_del_textures = None
        self._c_bind_fbo = None
        self._loc: dict[str, int] = {}
        self._pending_graph = None
        self._graph_dirty: bool = False
        self._shader_compositor = None
        self._presented_graph_tex: int = 0
        self._presented_graph_size: tuple[int, int] = (0, 0)
        self.frames_presented: int = 0

    @property
    def is_gpu_ready(self) -> bool:
        return bool(self._gl_ready)

    @property
    def gl_version(self) -> str:
        return self._gl_version

    @property
    def has_live_graph(self) -> bool:
        return self._pending_graph is not None or self._presented_graph_tex != 0

    def set_viewport_rect_norm(self, x0: float, y0: float, w: float, h: float, *, nearest: bool = False) -> None:
        self._viewport_norm = (float(x0), float(y0), max(1e-4, float(w)), max(1e-4, float(h)))
        self._nearest_filter = bool(nearest)

    def submit_rgba_array(self, rgba_u8: np.ndarray) -> None:
        """Queue an HxWx4 uint8 RGBA frame for zero-readback GPU upload on next paintGL."""
        if rgba_u8 is None or rgba_u8.ndim != 3 or rgba_u8.shape[2] != 4:
            return
        self._pending_graph = None
        self._presented_graph_tex = 0
        self._pending_rgba = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
        self._frame_dirty = True
        self.update()

    def submit_frame_graph(self, graph) -> None:
        """Queue a Full-GPU multi-track GpuFrameGraph rendered via offscreen FBO -> aspect-fit screen blit."""
        self._pending_graph = graph
        self._graph_dirty = True
        self.update()

    def clear_frame_graph(self) -> None:
        self._pending_graph = None
        self._graph_dirty = False
        self._presented_graph_tex = 0

    def submit_qimage(self, image: QImage) -> bool:
        """Upload a QImage directly to the GPU texture without round-tripping through QPainter."""
        if image is None or image.isNull():
            return False
        rgba_img = image if image.format() == QImage.Format.Format_RGBA8888 else image.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = rgba_img.width(), rgba_img.height()
        bpl = rgba_img.bytesPerLine()
        buf = rgba_img.constBits()
        arr = np.frombuffer(buf, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
        rgba = np.ascontiguousarray(arr[:, : w * 4].reshape((h, w, 4)))
        self.submit_rgba_array(rgba)
        return True

    def set_3d_lut(self, lut_u8: np.ndarray | None) -> None:
        """Attach or clear a baked (N,N,N,3) uint8 3D LUT applied directly in the display shader."""
        if lut_u8 is None:
            self._use_lut = False
            self._pending_lut_atlas = None
            self.update()
            return
        atlas = lut_to_gl_atlas(lut_u8)
        self._pending_lut_atlas = np.ascontiguousarray(atlas, dtype=np.uint8)
        self._pending_lut_n = int(lut_u8.shape[0])
        self._use_lut = True
        self._lut_dirty = True
        self.update()

    def initializeGL(self) -> None:  # noqa: N802
        try:
            ctx = self.context()
            if ctx is None or not ctx.isValid():
                return
            fmt = ctx.format()
            self._gl_version = f'{fmt.majorVersion()}.{fmt.minorVersion()}'
            from PySide6.QtOpenGL import QOpenGLFunctions_3_3_Core
            gl = QOpenGLFunctions_3_3_Core()
            if not gl.initializeOpenGLFunctions():
                return
            self._gl = gl

            def _bind(name: bytes, restype, *argtypes):
                addr = ctx.getProcAddress(name)
                if not addr:
                    return None
                return _gl_functype(restype, *argtypes)(addr)

            self._c_tex_image_2d = _bind(
                b'glTexImage2D', None,
                ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
            )
            self._c_tex_sub_image_2d = _bind(
                b'glTexSubImage2D', None,
                ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
            )
            self._c_gen_vaos = _bind(b'glGenVertexArrays', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
            self._c_bind_vao = _bind(b'glBindVertexArray', None, ctypes.c_uint)
            self._c_gen_textures = _bind(b'glGenTextures', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
            self._c_del_textures = _bind(b'glDeleteTextures', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
            self._c_bind_fbo = _bind(b'glBindFramebuffer', None, ctypes.c_uint, ctypes.c_uint)
            if not all((self._c_tex_image_2d, self._c_tex_sub_image_2d, self._c_gen_vaos, self._c_bind_vao, self._c_gen_textures)):
                return

            prog = QOpenGLShaderProgram(self)
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, GLSL_VERTEX_SHADER):
                return
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _MONITOR_FRAGMENT_SHADER):
                return
            if not prog.link():
                return
            self._prog = prog
            for uname in ('uFrame', 'uLutAtlas', 'uLutSize', 'uUseLut', 'uFlipY', 'uViewportRect'):
                self._loc[uname] = prog.uniformLocation(uname)

            vao = ctypes.c_uint(0)
            self._c_gen_vaos(1, ctypes.byref(vao))
            self._vao = int(vao.value)

            texs = (ctypes.c_uint * 2)()
            self._c_gen_textures(2, texs)
            self._tex_frame = int(texs[0])
            self._tex_lut = int(texs[1])
            self._gl_ready = True
        except Exception:
            self._gl_ready = False

    def _blit_texture(self, tex_id: int, *, flip_y: int, apply_lut: bool) -> None:
        gl = self._gl
        dpr = max(1.0, float(self.devicePixelRatioF()))
        vw = max(1, int(round(self.width() * dpr)))
        vh = max(1, int(round(self.height() * dpr)))
        if self._c_bind_fbo is not None:
            self._c_bind_fbo(0x8D40, int(self.defaultFramebufferObject()))
        gl.glViewport(0, 0, vw, vh)
        gl.glClearColor(0.027, 0.031, 0.043, 1.0)
        gl.glClear(_GL_COLOR_BUFFER_BIT)

        self._prog.bind()
        gl.glActiveTexture(_GL_TEXTURE0)
        gl.glBindTexture(_GL_TEXTURE_2D, tex_id)
        filt = _GL_NEAREST if self._nearest_filter else _GL_LINEAR
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, filt)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, filt)
        self._prog.setUniformValue1i(self._loc['uFrame'], 0)
        self._prog.setUniformValue1i(self._loc['uFlipY'], int(flip_y))
        if apply_lut and self._use_lut and self._lut_n > 0:
            gl.glActiveTexture(_GL_TEXTURE1)
            gl.glBindTexture(_GL_TEXTURE_2D, self._tex_lut)
            self._prog.setUniformValue1i(self._loc['uLutAtlas'], 1)
            self._prog.setUniformValue1f(self._loc['uLutSize'], float(self._lut_n))
            self._prog.setUniformValue1i(self._loc['uUseLut'], 1)
        else:
            self._prog.setUniformValue1i(self._loc['uUseLut'], 0)
            self._prog.setUniformValue1f(self._loc['uLutSize'], 33.0)
        x0, y0, rw, rh = self._viewport_norm
        self._prog.setUniformValue(self._loc['uViewportRect'], QVector4D(x0, y0, rw, rh))
        self._c_bind_vao(self._vao)
        gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
        self._c_bind_vao(0)
        self._prog.release()
        self.frames_presented += 1

    def paintGL(self) -> None:  # noqa: N802
        if not self._gl_ready or self._gl is None or self._prog is None:
            return
        gl = self._gl

        # Path 1: Zero-Readback Full-GPU 7-Stage Multi-Track FrameGraph
        if self._pending_graph is not None:
            from .gpu_shader_compositor import FullGpuShaderCompositor
            if self._shader_compositor is None:
                comp = FullGpuShaderCompositor(own_context=False)
                if comp.initialize(existing_ctx=self.context()):
                    self._shader_compositor = comp
            if self._shader_compositor is not None and self._shader_compositor.is_ready:
                if self._graph_dirty:
                    self._shader_compositor.composite_graph(
                        self._pending_graph, target_fbo=None, readback=False,
                    )
                    self._presented_graph_tex = int(self._shader_compositor.last_output_texture)
                    self._presented_graph_size = self._shader_compositor.last_output_size
                    self._graph_dirty = False
                if self._presented_graph_tex:
                    self._blit_texture(self._presented_graph_tex, flip_y=1, apply_lut=False)
                    return

        if self._pending_rgba is None:
            dpr = max(1.0, float(self.devicePixelRatioF()))
            gl.glViewport(0, 0, max(1, int(round(self.width() * dpr))), max(1, int(round(self.height() * dpr))))
            gl.glClearColor(0.027, 0.031, 0.043, 1.0)
            gl.glClear(_GL_COLOR_BUFFER_BIT)
            return

        if self._frame_dirty:
            h, w = self._pending_rgba.shape[:2]
            gl.glActiveTexture(_GL_TEXTURE0)
            gl.glBindTexture(_GL_TEXTURE_2D, self._tex_frame)
            gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, 1)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_CLAMP_TO_EDGE)
            ptr = ctypes.c_void_p(int(self._pending_rgba.ctypes.data))
            if w != self._tex_w or h != self._tex_h:
                self._c_tex_image_2d(_GL_TEXTURE_2D, 0, _GL_RGBA8, w, h, 0, _GL_RGBA, _GL_UNSIGNED_BYTE, ptr)
                self._tex_w, self._tex_h = w, h
            else:
                self._c_tex_sub_image_2d(_GL_TEXTURE_2D, 0, 0, 0, w, h, _GL_RGBA, _GL_UNSIGNED_BYTE, ptr)
            self._frame_dirty = False

        if self._lut_dirty and self._pending_lut_atlas is not None:
            lh, lw = self._pending_lut_atlas.shape[:2]
            gl.glActiveTexture(_GL_TEXTURE1)
            gl.glBindTexture(_GL_TEXTURE_2D, self._tex_lut)
            gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, 1)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, _GL_LINEAR)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, _GL_LINEAR)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_CLAMP_TO_EDGE)
            ptr = ctypes.c_void_p(int(self._pending_lut_atlas.ctypes.data))
            self._c_tex_image_2d(_GL_TEXTURE_2D, 0, _GL_RGBA8, lw, lh, 0, _GL_RGBA, _GL_UNSIGNED_BYTE, ptr)
            self._lut_n = self._pending_lut_n
            self._lut_dirty = False

        self._blit_texture(self._tex_frame, flip_y=1, apply_lut=True)
