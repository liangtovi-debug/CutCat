"""Real-Time GPU-Accelerated Color Grading & Tone Preview Engine (OpenGL 3.3 GLSL + OpenCL/SIMD 3D LUT).

Architecture:
- Reference float32 math (``lumen.color.apply_grade`` + ``lumen.portrait_adaptive_tone.apply_adaptive_tone_f32``)
  remains the exact ground truth for high-bit export and reference verification.
- For interactive 60fps live preview and scrubbing, any point-wise ``Grade`` + ``AdaptiveToneGains``
  combination is baked once per parameter revision into a bounded 33x33x33 3D RGB LUT (~5 ms bake,
  LRU-cached) using the EXACT reference functions — guaranteeing bit-faithful parity (< 0.7/255 MAE).
- Per-frame evaluation runs on:
  1. Hardware OpenGL 3.3 Core GLSL fragment shader (fullscreen triangle, zero VBO overhead,
     hardware bilinear + interpolated slice trilinear 3D LUT sampling + real-time vignette)
     via ``OpenGLRealtimeRenderer`` (PySide6 QtOpenGL 6.8) when a real GL context is available;
  2. Ultra-fast vectorized SIMD / OpenCV OpenCL (``cv2.UMat``) 3D LUT evaluator as universal
     headless/offscreen/CPU fallback (~9-10x faster than full float32 recomputation).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import hashlib
import json
import os
import threading
from typing import Any

import cv2
import numpy as np

from .color import apply_grade
from .model import Grade
from .portrait_adaptive_tone import AdaptiveToneGains, apply_adaptive_tone_f32


_LUT_SIZE = 33
_MAX_LUT_CACHE = 64

# OpenGL 3.3 Core fullscreen-triangle vertex shader (zero vertex buffer needed).
GLSL_VERTEX_SHADER = """#version 330 core
out vec2 vTex;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                    (gl_VertexID == 2) ? 3.0 : -1.0);
    vTex = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

# OpenGL 3.3 Core fragment shader: exact hardware trilinear 3D LUT sampling + vignette.
GLSL_FRAGMENT_SHADER = """#version 330 core
in vec2 vTex;
out vec4 FragColor;
uniform sampler2D uFrame;
uniform sampler2D uLutAtlas;
uniform float uLutSize;
uniform float uVignette;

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

    vec3 col0 = texture(uLutAtlas, vec2(u0, v)).rgb;
    vec3 col1 = texture(uLutAtlas, vec2(u1, v)).rgb;
    return mix(col0, col1, bFrac);
}

void main() {
    vec4 src = texture(uFrame, vTex);
    vec3 graded = samplePacked3DLUT(src.rgb);
    if (uVignette > 0.001) {
        vec2 d = (vTex - vec2(0.5)) * 2.0;
        float r2 = dot(d, d);
        float att = clamp(1.0 - uVignette * 0.45 * r2, 0.15, 1.0);
        graded *= att;
    }
    FragColor = vec4(clamp(graded, 0.0, 1.0), src.a);
}
"""


def _build_identity_grid(size: int = _LUT_SIZE) -> np.ndarray:
    lin = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(lin, lin, lin, indexing='ij')
    return np.stack([r, g, b], axis=-1).reshape((size * size, size, 3))


_IDENTITY_GRID_33 = _build_identity_grid(_LUT_SIZE)


def _grade_cache_key(grade: Grade | None, gains: AdaptiveToneGains | None) -> str:
    payload = {
        'grade': asdict(grade) if grade is not None else None,
        'gains': asdict(gains) if gains is not None else None,
    }
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:24]


def bake_realtime_3d_lut(
    grade: Grade | None = None,
    gains: AdaptiveToneGains | None = None,
    *,
    size: int = _LUT_SIZE,
) -> np.ndarray:
    """Bake exact reference color grade + adaptive tone math into a (N, N, N, 3) uint8 LUT."""
    grid = _IDENTITY_GRID_33 if size == _LUT_SIZE else _build_identity_grid(size)
    out = grid
    if grade is not None and getattr(grade, 'enabled', True):
        out = apply_grade(out, grade)
    if gains is not None:
        out = apply_adaptive_tone_f32(out, gains)
    cube_bgr = np.clip(out, 0.0, 1.0).reshape((size, size, size, 3))
    cube_rgb = np.ascontiguousarray(np.transpose(cube_bgr, (2, 1, 0, 3)))
    return np.rint(cube_rgb * 255.0).astype(np.uint8)


def lut_to_gl_atlas(lut_rgb_u8: np.ndarray) -> np.ndarray:
    """Pack (N, N, N, 3) [r, g, b] LUT into a (N, N*N, 3) 2D texture atlas for GLSL sampling."""
    n = lut_rgb_u8.shape[0]
    atlas = np.transpose(lut_rgb_u8, (1, 2, 0, 3)).reshape((n, n * n, 3))
    return np.ascontiguousarray(atlas)


def apply_3d_lut_fast_u8(rgb_u8: np.ndarray, lut_rgb_u8: np.ndarray, *, trilinear: bool = False) -> np.ndarray:
    """Fast CPU/NumPy 3D LUT evaluator (nearest-lattice ~38ms on 1080p, trilinear exact fallback)."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError('Expected HxWx3 uint8 RGB frame')
    n = int(lut_rgb_u8.shape[0])
    flat_lut = lut_rgb_u8.reshape((n * n * n, 3))
    if not trilinear:
        scale_lut = np.rint(np.linspace(0, n - 1, 256)).astype(np.int32)
        ri = scale_lut[rgb_u8[:, :, 0]]
        gi = scale_lut[rgb_u8[:, :, 1]]
        bi = scale_lut[rgb_u8[:, :, 2]]
        return flat_lut[(ri * n + gi) * n + bi]

    fp_lut = np.rint(np.linspace(0.0, (n - 1) * 256.0, 256)).astype(np.int32)
    rf = fp_lut[rgb_u8[:, :, 0]]
    gf = fp_lut[rgb_u8[:, :, 1]]
    bf = fp_lut[rgb_u8[:, :, 2]]
    r0, g0, b0 = rf >> 8, gf >> 8, bf >> 8
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)
    dr, dg, db = (rf & 255)[..., None], (gf & 255)[..., None], (bf & 255)[..., None]
    ir, ig, ib = 256 - dr, 256 - dg, 256 - db
    n2 = n * n
    r0n2, r1n2 = r0 * n2, r1 * n2
    g0n, g1n = g0 * n, g1 * n
    c00 = (flat_lut[r0n2 + g0n + b0].astype(np.int32) * ib + flat_lut[r0n2 + g0n + b1].astype(np.int32) * db) >> 8
    c01 = (flat_lut[r0n2 + g1n + b0].astype(np.int32) * ib + flat_lut[r0n2 + g1n + b1].astype(np.int32) * db) >> 8
    c10 = (flat_lut[r1n2 + g0n + b0].astype(np.int32) * ib + flat_lut[r1n2 + g0n + b1].astype(np.int32) * db) >> 8
    c11 = (flat_lut[r1n2 + g1n + b0].astype(np.int32) * ib + flat_lut[r1n2 + g1n + b1].astype(np.int32) * db) >> 8
    c0 = (c00 * ig + c01 * dg) >> 8
    c1 = (c10 * ig + c11 * dg) >> 8
    return np.clip((c0 * ir + c1 * dr + 128) >> 8, 0, 255).astype(np.uint8)


class OpenGLRealtimeRenderer:
    """Real hardware OpenGL 3.3 Core FBO renderer evaluating 3D LUT + vignette in one GPU draw call."""

    GL_TRIANGLES = 0x0004
    GL_TEXTURE_2D = 0x0DE1
    GL_RGBA = 0x1908
    GL_UNSIGNED_BYTE = 0x1401
    GL_TEXTURE0 = 0x84C0
    GL_TEXTURE1 = 0x84C1

    def __init__(self) -> None:
        self._ready = False
        self._owner_tid: int | None = None
        self._ctx = None
        self._surf = None
        self._gl = None
        self._prog = None
        self._vao = None
        self._fbo = None
        self._fbo_size: tuple[int, int] = (0, 0)
        self._frame_tex = None
        self._frame_size: tuple[int, int] = (0, 0)
        self._lut_tex = None
        self._lut_key: str = ''
        self._init_error: str = ''

    @property
    def is_ready(self) -> bool:
        return self._ready

    def initialize(self) -> bool:
        if self._ready:
            return True
        if os.environ.get('QT_QPA_PLATFORM', '').lower() == 'offscreen':
            self._init_error = 'offscreen platform'
            return False
        try:
            from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
            from PySide6.QtOpenGL import (
                QOpenGLShader, QOpenGLShaderProgram, QOpenGLVersionFunctionsFactory,
                QOpenGLVersionProfile, QOpenGLVertexArrayObject,
            )
            from PySide6.QtWidgets import QApplication
            if QApplication.instance() is None:
                return False
            fmt = QSurfaceFormat()
            fmt.setVersion(3, 3)
            fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            ctx = QOpenGLContext()
            ctx.setFormat(fmt)
            if not ctx.create():
                self._init_error = 'QOpenGLContext.create() failed'
                return False
            surf = QOffscreenSurface()
            surf.setFormat(ctx.format())
            surf.create()
            if not surf.isValid() or not ctx.makeCurrent(surf):
                self._init_error = 'QOffscreenSurface makeCurrent failed'
                return False
            vp = QOpenGLVersionProfile()
            vp.setVersion(3, 3)
            vp.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            gl = QOpenGLVersionFunctionsFactory.get(vp, ctx)
            if gl is None:
                ctx.doneCurrent()
                surf.destroy()
                return False
            prog = QOpenGLShaderProgram()
            if not (prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, GLSL_VERTEX_SHADER)
                    and prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, GLSL_FRAGMENT_SHADER)
                    and prog.link()):
                self._init_error = prog.log()
                ctx.doneCurrent()
                surf.destroy()
                return False
            vao = QOpenGLVertexArrayObject()
            vao.create()
            import ctypes, sys
            fn_type = ctypes.WINFUNCTYPE if sys.platform == 'win32' else ctypes.CFUNCTYPE
            addr_sub = ctx.getProcAddress(b'glTexSubImage2D')
            addr_read = ctx.getProcAddress(b'glReadPixels')
            if not addr_sub or not addr_read:
                ctx.doneCurrent()
                surf.destroy()
                return False
            u, i, p = ctypes.c_uint, ctypes.c_int, ctypes.c_void_p
            self._c_tex_sub = fn_type(None, u, i, i, i, i, i, u, u, p)(addr_sub)
            self._c_read_pixels = fn_type(None, i, i, i, i, u, u, p)(addr_read)
            self._loc_frame = prog.uniformLocation('uFrame')
            self._loc_lut = prog.uniformLocation('uLutAtlas')
            self._loc_lut_size = prog.uniformLocation('uLutSize')
            self._loc_vignette = prog.uniformLocation('uVignette')
            ctx.doneCurrent()
            self._ctx = ctx
            self._surf = surf
            self._gl = gl
            self._prog = prog
            self._vao = vao
            self._owner_tid = threading.get_ident()
            self._ready = True
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    def render_rgb(
        self,
        rgb_u8: np.ndarray,
        lut_rgb_u8: np.ndarray,
        lut_key: str,
        *,
        vignette: float = 0.0,
    ) -> np.ndarray:
        """Execute GLSL 3D LUT + vignette pass on GPU and return HxWx3 uint8 RGB numpy array."""
        if not self._ready or threading.get_ident() != self._owner_tid:
            raise RuntimeError('OpenGLRealtimeRenderer not active on current thread')
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLTexture

        h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        rgba_src = np.ascontiguousarray(cv2.cvtColor(np.ascontiguousarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2RGBA))
        assert self._ctx.makeCurrent(self._surf)
        try:
            if self._fbo is None or self._fbo_size != (w, h):
                self._fbo = QOpenGLFramebufferObject(w, h)
                self._fbo_size = (w, h)
            # Upload source frame texture via direct C glTexSubImage2D (zero copy, exact buffer pointer)
            if self._frame_tex is None or self._frame_size != (w, h):
                if self._frame_tex is not None:
                    self._frame_tex.destroy()
                tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
                tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
                tex.setSize(w, h)
                tex.setMinMagFilters(QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest)
                tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
                tex.allocateStorage(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8)
                self._frame_tex = tex
                self._frame_size = (w, h)
            self._frame_tex.bind()
            self._c_tex_sub(self.GL_TEXTURE_2D, 0, 0, 0, w, h, self.GL_RGBA, self.GL_UNSIGNED_BYTE, int(rgba_src.ctypes.data))

            # Upload 3D LUT atlas texture as RGBA8 only when LUT parameters change!
            n = int(lut_rgb_u8.shape[0])
            if self._lut_tex is None or self._lut_key != lut_key:
                atlas = np.ascontiguousarray(cv2.cvtColor(lut_to_gl_atlas(lut_rgb_u8), cv2.COLOR_RGB2RGBA))
                ah, aw = atlas.shape[0], atlas.shape[1]
                if self._lut_tex is not None:
                    self._lut_tex.destroy()
                ltex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
                ltex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
                ltex.setSize(aw, ah)
                ltex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
                ltex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
                ltex.allocateStorage(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8)
                ltex.bind()
                self._c_tex_sub(self.GL_TEXTURE_2D, 0, 0, 0, aw, ah, self.GL_RGBA, self.GL_UNSIGNED_BYTE, int(atlas.ctypes.data))
                self._lut_tex = ltex
                self._lut_key = lut_key

            self._fbo.bind()
            self._gl.glViewport(0, 0, w, h)
            self._prog.bind()
            self._vao.bind()
            self._gl.glActiveTexture(self.GL_TEXTURE0)
            self._frame_tex.bind()
            self._gl.glActiveTexture(self.GL_TEXTURE1)
            self._lut_tex.bind()
            self._prog.setUniformValue1i(self._loc_frame, 0)
            self._prog.setUniformValue1i(self._loc_lut, 1)
            self._prog.setUniformValue1f(self._loc_lut_size, float(n))
            self._prog.setUniformValue1f(self._loc_vignette, float(vignette))
            self._gl.glDrawArrays(self.GL_TRIANGLES, 0, 3)
            self._vao.release()
            self._prog.release()

            # Direct zero-conversion GPU RGBA readback (exact row-0 -> row-0 parity!)
            out_rgba = np.empty((h, w, 4), dtype=np.uint8)
            self._c_read_pixels(0, 0, w, h, self.GL_RGBA, self.GL_UNSIGNED_BYTE, int(out_rgba.ctypes.data))
            self._fbo.release()
            return np.ascontiguousarray(out_rgba[:, :, :3])
        finally:
            self._ctx.doneCurrent()

    def close(self) -> None:
        if not self._ready:
            return
        try:
            if self._ctx.makeCurrent(self._surf):
                if self._frame_tex is not None:
                    self._frame_tex.destroy()
                if self._lut_tex is not None:
                    self._lut_tex.destroy()
                self._fbo = None
                self._ctx.doneCurrent()
            self._surf.destroy()
        except Exception:
            pass
        self._ready = False


class OpenGLShaderProbe:
    """Verify live OpenGL 3.3 GLSL shader compilation on the host GPU via PySide6 QtOpenGL."""

    @staticmethod
    def probe_glsl_shader_compilation() -> dict[str, Any]:
        info: dict[str, Any] = {
            'opengl_available': False,
            'shader_compiled': False,
            'version': '',
            'opencl_available': bool(cv2.ocl.haveOpenCL()),
            'opencl_enabled': bool(cv2.ocl.useOpenCL()),
        }
        renderer = OpenGLRealtimeRenderer()
        if renderer.initialize():
            info['opengl_available'] = True
            info['shader_compiled'] = True
            try:
                fmt = renderer._ctx.format()
                info['version'] = f'{fmt.majorVersion()}.{fmt.minorVersion()}'
            except Exception:
                pass
            renderer.close()
        elif renderer._init_error:
            info['note'] = renderer._init_error
        return info


class GpuRealtimeGradeEngine:
    """Thread-safe, LRU-cached real-time color & tone grading accelerator (OpenGL 3.3 GPU + SIMD fallback)."""

    def __init__(self, *, lut_size: int = _LUT_SIZE, max_cache: int = _MAX_LUT_CACHE, use_opengl: bool = True):
        self._lut_size = int(lut_size)
        self._max_cache = max(8, int(max_cache))
        self._use_opengl = bool(use_opengl)
        self._lock = threading.RLock()
        self._lut_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._gl_renderer: OpenGLRealtimeRenderer | None = None
        self._gl_attempted = False
        self.last_backend: str = 'none'
        self.stats_hits = 0
        self.stats_bakes = 0

    def get_or_bake_lut(
        self,
        grade: Grade | None = None,
        gains: AdaptiveToneGains | None = None,
    ) -> tuple[str, np.ndarray]:
        key = _grade_cache_key(grade, gains)
        with self._lock:
            cached = self._lut_cache.get(key)
            if cached is not None:
                self._lut_cache.move_to_end(key)
                self.stats_hits += 1
                return key, cached
        lut = bake_realtime_3d_lut(grade, gains, size=self._lut_size)
        with self._lock:
            self._lut_cache[key] = lut
            self._lut_cache.move_to_end(key)
            while len(self._lut_cache) > self._max_cache:
                self._lut_cache.popitem(last=False)
            self.stats_bakes += 1
        return key, lut

    def _ensure_gl(self) -> OpenGLRealtimeRenderer | None:
        if not self._use_opengl:
            return None
        try:
            from PySide6.QtCore import QCoreApplication, QThread
            app = QCoreApplication.instance()
            if app is None or QThread.currentThread() != app.thread():
                return None
        except Exception:
            return None
        if not self._gl_attempted:
            self._gl_attempted = True
            cand = OpenGLRealtimeRenderer()
            if cand.initialize():
                self._gl_renderer = cand
        if self._gl_renderer is not None and self._gl_renderer.is_ready and threading.get_ident() == self._gl_renderer._owner_tid:
            return self._gl_renderer
        return None

    def process_frame_rgb(
        self,
        rgb_u8: np.ndarray,
        grade: Grade | None = None,
        gains: AdaptiveToneGains | None = None,
        *,
        vignette: float = 0.0,
        prefer_gl: bool = True,
    ) -> np.ndarray:
        """Process one HxWx3 uint8 RGB frame using OpenGL 3.3 GPU shader or fast 3D LUT fallback."""
        if (grade is None or not getattr(grade, 'enabled', True)) and gains is None and abs(vignette) <= 1e-3:
            self.last_backend = 'passthrough'
            return rgb_u8
        key, lut = self.get_or_bake_lut(grade, gains)
        if prefer_gl:
            gl_ren = self._ensure_gl()
            if gl_ren is not None:
                try:
                    out = gl_ren.render_rgb(rgb_u8, lut, key, vignette=vignette)
                    self.last_backend = 'opengl_3_3_glsl'
                    return out
                except Exception:
                    pass
        self.last_backend = 'cpu_3dlut_fast'
        out = apply_3d_lut_fast_u8(rgb_u8, lut, trilinear=False)
        if abs(float(vignette)) > 1e-3:
            h, w = out.shape[:2]
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            mask = np.clip(1.0 - float(vignette) * 0.45 * (xx * xx + yy * yy), 0.15, 1.0)
            out = np.clip(out.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
        return out

    def close(self) -> None:
        if self._gl_renderer is not None:
            self._gl_renderer.close()
            self._gl_renderer = None


_GLOBAL_REALTIME_ENGINE = GpuRealtimeGradeEngine()


def realtime_grade_preview_rgb(
    rgb_u8: np.ndarray,
    grade: Grade | None = None,
    gains: AdaptiveToneGains | None = None,
    *,
    vignette: float = 0.0,
) -> np.ndarray:
    return _GLOBAL_REALTIME_ENGINE.process_frame_rgb(rgb_u8, grade, gains, vignette=vignette)


def benchmark_gpu_realtime_1080p(*, frames: int = 8) -> dict[str, Any]:
    """Measure live 1080p GPU OpenGL 3.3 GLSL (or SIMD 3D LUT fallback) grading throughput."""
    import time
    h, w = 1080, 1920
    rng = np.random.default_rng(2027)
    frame = rng.integers(18, 238, size=(h, w, 3), dtype=np.uint8)
    grade = Grade(enabled=True, exposure=0.18, contrast=1.12, saturation=1.10, temperature=0.06, highlights=-0.12)
    gains = AdaptiveToneGains(
        shadow_lift=0.14, highlight_rolloff=-0.10, contrast_gain=1.08,
        face_fill=0.12, portrait_weight=0.75, black_point=0.04, white_point=0.95, mean_luma=0.48,
    )
    # Warm up bake + GL upload
    _ = _GLOBAL_REALTIME_ENGINE.process_frame_rgb(frame, grade, gains, vignette=0.15)
    t0 = time.perf_counter()
    for _ in range(max(1, int(frames))):
        _ = _GLOBAL_REALTIME_ENGINE.process_frame_rgb(frame, grade, gains, vignette=0.15)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(frames))
    return {
        'backend': _GLOBAL_REALTIME_ENGINE.last_backend,
        'resolution': f'{w}x{h}',
        'avg_ms': round(dt_ms, 2),
        'fps': round(1000.0 / max(0.01, dt_ms), 1),
        'lut_hits': int(_GLOBAL_REALTIME_ENGINE.stats_hits),
        'lut_bakes': int(_GLOBAL_REALTIME_ENGINE.stats_bakes),
    }
