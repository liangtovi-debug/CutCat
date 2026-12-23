"""Optional, worker-owned Qt GL compositor for interactive SDR proxies.

Only the monitor opts in. Final stills, rendered ranges, saved media and export
remain on the authoritative timeline renderer. The GL surface is created on
Qt's GUI thread. One serial worker owns every context, texture and GL call.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
from threading import get_ident

import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtGui import QGuiApplication, QOpenGLContext, QOffscreenSurface, QSurfaceFormat

from .clip_mask import ClipMask
from .clip_composite import ClipComposite
from .clip_motion import evaluate_clip_motion
from .clip_transform import ClipTransform
from .gpu_picture import ImageFrame, NativePicture, NATIVE_GLSL, VideoTextures
from .model import Grade


_VERTEX = """#version 330 core
void main() {
    const vec2 corner[3] = vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));
    gl_Position = vec4(corner[gl_VertexID],0,1);
}
"""

_FRAGMENT = """#version 330 core
uniform sampler2D pixels;
""" + NATIVE_GLSL + """
uniform sampler2D look;
uniform sampler2D backdrop;
#ifdef CORRECTED
uniform sampler2D correction;
#endif
uniform int grid;
uniform int blendMode;
uniform vec3 ix;
uniform vec3 iy;
uniform float opacity;
uniform bool clearOutside;
uniform int shape;
uniform vec4 maskBox;       // center and inverse radii
uniform vec4 maskSettings;  // cos, sin, feather, roundness
uniform bool inverted;
out vec4 color;

// LUTs use red-fastest rows, green lines and stacked blue slices.
// Texel centers keep green interpolation inside each blue slice.
vec3 grade(vec3 rgb) {
    if (grid == 0) return rgb;
    if (grid == 1) {
        vec3 t = (rgb*255.0+0.5)/256.0;
        return vec3(texture(look,vec2(t.r,0.5)).r,texture(look,vec2(t.g,0.5)).g,
                    texture(look,vec2(t.b,0.5)).b);
    }
    float n = float(grid);
    vec3 coord = rgb*(n-1.0);
    float z = floor(coord.b);
    vec2 a = vec2((coord.r+.5)/n, (coord.g+.5+z*n)/(n*n));
    vec2 b = a + vec2(0.,1./n);
    return clamp(mix(texture(look,a).rgb,texture(look,b).rgb,fract(coord.b)),0.,1.);
}

vec3 blended(vec3 rgb) {
    if (blendMode == 0) return rgb;
    vec3 bg = texelFetch(backdrop,ivec2(gl_FragCoord.xy),0).rgb;
    if (blendMode == 1) return 1.-(1.-bg)*(1.-rgb);
    if (blendMode == 2) return bg*rgb;
    if (blendMode == 3) return mix(2.*bg*rgb,1.-2.*(1.-bg)*(1.-rgb),step(.5,bg));
    if (blendMode == 4) return max(bg,rgb);
    if (blendMode == 5) return min(bg,rgb);
    return min(bg+rgb,1.);
}

float coverage(vec2 src) {
    if (shape == 0) return 1.0;
    vec2 d = src - maskBox.xy;
    float c = maskSettings.x, s = maskSettings.y;
    vec2 p = vec2(c*d.x+s*d.y,-s*d.x+c*d.y) * maskBox.zw;
    float dist;
    if (shape == 1) {
        float r = min(0.95,maskSettings.w);
        dist = r > 0.01 ? length(max(abs(p)-(1.0-r),vec2(0.0)))-r : max(abs(p.x),abs(p.y))-1.0;
    } else if (shape == 2) {
        dist = length(p)-1.0;
    } else if (shape == 3) {
        dist = p.y;
    } else if (shape == 4) {
        dist = abs(p.y)-1.0;
    } else if (shape == 5) {
        float a = p.x*p.x;
        float b = -p.y*1.05+0.15;
        float q = a+b*b-0.62;
        dist = q*q*q-a*b*b*b;
    } else {
        float angle = dot(p,p) == 0.0 ? 0.0 : atan(p.y,p.x);
        dist = length(p)-(0.70+0.30*cos(5.0*angle+1.570796));
    }
    float a = clamp(1.0-dist/maskSettings.z,0.0,1.0);
    return inverted ? 1.0-a : a;
}

void main() {
    vec3 dst = vec3(gl_FragCoord.xy - vec2(0.5),1.0);
    vec2 src = vec2(dot(dst,ix),dot(dst,iy));
    vec2 size = canvasSize;
    bool inside = all(greaterThanEqual(src,vec2(0.0))) && all(lessThanEqual(src,size-1.0));
    vec4 sampleColor = nativePlane == 0 ? texture(pixels,(src+0.5)/size) : sampleNative(src);
    vec3 rgb = inside ? grade(sampleColor.rgb) : vec3(0.0);
#ifdef CORRECTED
    if (inside) {
        // The field is in fitted canvas coordinates, not rotated decoder
        // coordinates. It is evaluated after the LUT and before the mask.
        vec4 patch = texture(correction,(src+.5)/size);
        rgb = clamp(rgb + patch.rgb, 0., 1.);
        sampleColor.a *= patch.a;
    }
#endif
#ifdef POINT_EFFECTS
    if (inside) rgb = applyEffects(rgb);
#endif
    float a = opacity * (inside ? sampleColor.a * coverage(src) : (clearOutside ? 0.0 : 1.0));
    color = vec4(blended(rgb)*a,a);
}
"""
_SHAPES = ('none', 'rectangle', 'ellipse', 'linear', 'mirror', 'heart', 'star')
_GL_TEXTURE_2D, _GL_RGBA, _GL_UNSIGNED_BYTE = 0x0DE1, 0x1908, 0x1401
_GL_RGBA8, _GL_BLEND, _GL_DITHER, _GL_TRIANGLES = 0x8058, 0x0BE2, 0x0BD0, 4
_GL_ONE, _GL_ONE_MINUS_SRC_ALPHA, _GL_COLOR_BUFFER_BIT = 1, 0x0303, 0x4000


def eligible_layers(project, frame):
    """Pure conservative admission. Never substitute raw pixels for a missing stage."""
    from .beauty import has_active_beauty
    if (type(frame) is not int or frame < 0 or project.video_transitions
            or any(e.enabled and e.start <= frame < e.end for e in project.effect_clips)):
        return ()
    clips = [c for c in project.clips if project.is_video_track(c.track) and c.start <= frame < c.end]
    if not 2 <= len(clips) <= 8:
        return ()
    media = {m.id: m for m in project.media}
    for clip in clips:
        m = media.get(clip.media_id)
        if (m is None or not m.has_video or m.compound_id or m.input_encoding != 'rec709'
                or m.color_transfer not in ('bt709','unknown')
                or m.color_space not in ('bt709','unknown')
                or m.color_primaries not in ('bt709','unknown')
                or clip.grade.input_encoding != 'rec709' or clip.grade.qualifier.window_keyframes
                or clip.composite.split_side or clip.composite.blend_mode != 'normal'
                or clip.spatial_key.is_active() or clip.stabilization.enabled or clip.restoration.enabled
                or clip.frame_interpolation != 'none' or has_active_beauty(clip)
                or any(e.enabled and e.amount > 0 for e in clip.effects)
                or clip.mask.shape not in _SHAPES):
            return ()
    return sorted(clips, key=lambda c: project.video_tracks.index(c.track))


def _layer_parameters(clip, frame, scale_x, scale_y):
    transform = clip.transform
    opacity = clip.composite.opacity
    local = frame - clip.start
    if clip.motion_keyframes:
        x, y, scale, opacity = evaluate_clip_motion(clip.motion_keyframes, local)
        transform = replace(transform, x=x, y=y, scale=scale)
    transform = replace(transform, x=transform.x*scale_x, y=transform.y*scale_y)
    mask = clip.mask
    if mask.center_keys:
        x, y = mask.center_at(local)
        mask = replace(mask, center_x=x, center_y=y, center_keys=[])
    return transform, opacity, mask, clip.composite.transparent_outside_transform or mask.is_active()


def _pixels(project, clip, frame, bypass, cancel):
    """Use the existing bounded file-only decoder and RAM cache, before geometry."""
    from .source_playback import capture_scrub_frame, _apply_live_grade_rgb24, _is_grade_active
    plain = replace(clip, mask=ClipMask(), effects=[], transform=ClipTransform(),
                    motion_keyframes=[], grade=Grade(), composite=ClipComposite())
    single = replace(project, clips=[plain], effect_clips=[])
    w, h, data = capture_scrub_frame(single, frame, cancel=cancel, bypass_adjustments=True)
    if not bypass and _is_grade_active(clip.grade):
        data = _apply_live_grade_rgb24(data, w, h, clip.grade)
    import cv2
    return cv2.cvtColor(np.frombuffer(data, np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2RGBA)


def _inverse(transform, w, h):
    cx, cy = (w-1)/2, (h-1)/2
    phi = math.radians(transform.rotation)
    co, si = math.cos(phi), math.sin(phi)
    co, si = (0. if abs(co)<1e-12 else co), (0. if abs(si)<1e-12 else si)
    sx = (-1. if transform.mirror_x else 1.) / transform.scale
    sy = (-1. if transform.mirror_y else 1.) / transform.scale
    a, b, c, d = co*sx, si*sx, -si*sy, co*sy
    return ((a, b, cx-a*(cx+transform.x)-b*(cy+transform.y)),
            (c, d, cy-c*(cx+transform.x)-d*(cy+transform.y)))


def _scissor(transform, mask, transparent, w, h):
    """Conservative canvas-space footprint, with a two-pixel error guard.

    Outside a legacy opaque transform the compositor writes black. Only a
    transparent layer can skip that area. A finite un-inverted matte may
    narrow the footprint further; leave unbounded and nonlinear masks alone.
    """
    if not transparent:
        return 0, 0, w, h
    cx, cy = (w-1)*.5, (h-1)*.5
    angle = math.radians(transform.rotation)
    co, si = math.cos(angle), math.sin(angle)
    sx = -transform.scale if transform.mirror_x else transform.scale
    sy = -transform.scale if transform.mirror_y else transform.scale
    a, b, c, d = co*sx, -si*sy, si*sx, co*sy
    x, y = cx+transform.x, cy+transform.y
    rx, ry = abs(a)*cx+abs(b)*cy, abs(c)*cx+abs(d)*cy
    left, right, top, bottom = x-rx, x+rx, y-ry, y+ry
    if not mask.invert and mask.shape in ('rectangle', 'ellipse', 'star'):
        dx, dy = mask.center_x*w-cx, mask.center_y*h-cy
        ox, oy = x+a*dx+b*dy, y+c*dx+d*dy
        curve = math.radians(mask.rotation)
        u, v = math.cos(curve), math.sin(curve)
        factor = 1. + max(.004, mask.feather*.75)
        rw, rh = max(2.,mask.width*w*.5)*factor, max(2.,mask.height*h*.5)*factor
        rx = abs(a*u+b*v)*rw + abs(b*u-a*v)*rh
        ry = abs(c*u+d*v)*rw + abs(d*u-c*v)*rh
        left, right = max(left,ox-rx), min(right,ox+rx)
        top, bottom = max(top,oy-ry), min(bottom,oy+ry)
    x0, y0 = max(0,math.floor(left)-2), max(0,math.floor(top)-2)
    x1, y1 = min(w,math.ceil(right)+3), min(h,math.ceil(bottom)+3)
    return x0, y0, max(0,x1-x0), max(0,y1-y0)


class _WorkerTransfers:
    """Call the current Windows context's two blocking core transfers without the GIL.

    Qt still owns the context and resolves the public entry points. Both
    calls are synchronous on the serial render worker. Their inputs and
    destinations remain strongly referenced until the driver returns. No
    pixel buffer is bound, so every pointer is a checked host span.
    """
    def __init__(self, qt, read, upload):
        self.qt = qt
        self._read = read
        self._upload = upload
        self._row = 0

    @classmethod
    def for_context(cls, context):
        qt = context.functions()
        app = QGuiApplication.instance()
        if (os.name != 'nt' or app is None or QThread.currentThread() == app.thread()
                or os.environ.get('CUTCAT_DISABLE_GL_TRANSFERS') == '1'):
            return qt
        try:
            import ctypes as ct
            if ct.sizeof(ct.c_void_p) != 8:
                return qt
            def bind(name, *signature):
                pointer = int(context.getProcAddress(name))
                if not 65536 <= pointer < 2**63:
                    raise ValueError('Invalid OpenGL procedure')
                return ct.WINFUNCTYPE(None, *signature)(pointer)
            i, u, p = ct.c_int, ct.c_uint, ct.c_void_p
            read = bind(b'glReadPixels', i, i, i, i, u, u, p)
            upload = bind(b'glTexSubImage2D', u, i, i, i, i, i, u, u, p)
            return cls(qt, read, upload)
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
            return qt

    def __getattr__(self, name):
        return getattr(self.qt, name)

    def glPixelStorei(self, parameter, value):
        if parameter == 0x0CF2:  # GL_UNPACK_ROW_LENGTH, in texels
            self._row = value
        self.qt.glPixelStorei(parameter, value)

    def glReadPixels(self, x, y, w, h, fmt, kind, pointer):
        if (fmt != _GL_RGBA or kind != _GL_UNSIGNED_BYTE or w <= 0 or h <= 0
                or int(pointer) < 65536 or len(pointer) < w*h*4):
            raise ValueError('Invalid monitor readback buffer')
        self._read(x, y, w, h, fmt, kind, int(pointer))

    def glTexSubImage2D(self, target, level, x, y, w, h, fmt, kind, pointer):
        channels = {0x1903: 1, 0x8227: 2, _GL_RGBA: 4}.get(fmt)  # RED, RG, RGBA
        item = {_GL_UNSIGNED_BYTE: 1, 0x1403: 2, 0x1406: 4}.get(kind)
        pitch = self._row or w
        if (target != _GL_TEXTURE_2D or not channels or not item or w <= 0 or h <= 0
                or pitch < w or int(pointer) < 65536
                or len(pointer) < ((h-1)*pitch+w)*channels*item):
            raise ValueError('Invalid monitor upload buffer')
        self._upload(target, level, x, y, w, h, fmt, kind, int(pointer))


class _GL:
    shader_looks = True

    def __init__(self, surface):
        # Keep the optional QtOpenGL module out of the ordinary CPU path.
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram, QOpenGLVertexArrayObject
        self.owner = get_ident()
        self.surface = surface
        self.context = context = QOpenGLContext()
        context.setFormat(surface.requestedFormat())
        self.fbo = self.texture = self.program = self.vao = None
        self.size = None
        self.background = None
        self.video = VideoTextures()
        self._resolves = []
        self._analysis = (None, None, None, None, [])
        self._backup = self._retained = None
        self.base_reuses = 0
        self.pack = None
        self._variants = {}
        self.effect_rounding = 'unknown'
        self._filters = self._field_texture = None
        self._field_size = None
        self.title_renderer = None
        self.looks = {}
        if not context.create() or context.isOpenGLES() or not context.makeCurrent(surface):
            raise RuntimeError('No native desktop context')
        try:
            self.gl = gl = _WorkerTransfers.for_context(context)
            self.native_transfers = isinstance(gl, _WorkerTransfers)
            if (self.native_transfers and os.environ.get('CUTCAT_PIN_PACK')!='0' and
                    context.hasExtension(b'GL_AMD_pinned_memory')):
                from .gpu_readback import Pack
                try:
                    self.pack=Pack(self)
                except (AttributeError,TypeError,ValueError,OverflowError):
                    self.pack=None
            self.renderer = gl.glGetString(0x1F01)
            self.version = gl.glGetString(0x1F02)
            if not self.renderer or any(s in self.renderer.lower() for s in (
                    'llvmpipe', 'softpipe', 'swiftshader', 'software', 'basic render', 'gdi generic')):
                raise RuntimeError('No hardware renderer')
            self.program = program = QOpenGLShaderProgram()
            for kind, text in ((QOpenGLShader.ShaderTypeBit.Vertex,_VERTEX),
                               (QOpenGLShader.ShaderTypeBit.Fragment,_FRAGMENT)):
                if not program.addShaderFromSourceCode(kind,text):
                    raise RuntimeError('Shader compilation failed')
            if not program.link() or not program.bind():
                raise RuntimeError('Shader link failed')
            self.vao = QOpenGLVertexArrayObject()
            if not self.vao.create():
                raise RuntimeError('No vertex array')
            self.uniform = {k:program.uniformLocation(k) for k in (
                'pixels','look','backdrop','grid','blendMode','ix','iy','opacity','shape','clearOutside','maskBox','maskSettings','inverted',
                'chroma','chromaV','nativePlane','transferMode','turn','wide','ranges','fitted','canvasSize')}
            if min(self.uniform.values()) < 0:
                raise RuntimeError('Missing uniform')
            gl.glUniform1i(self.uniform['pixels'], 0)
            gl.glUniform1i(self.uniform['look'], 1)
            gl.glUniform1i(self.uniform['backdrop'], 2)
            gl.glUniform1i(self.uniform['chroma'], 3)
            gl.glUniform1i(self.uniform['chromaV'], 4)
            gl.glPixelStorei(0x0CF5, 1)  # GL_UNPACK_ALIGNMENT: even luma can have odd chroma width.
            gl.glDisable(_GL_DITHER)
            gl.glEnable(_GL_BLEND)
            gl.glBlendFunc(_GL_ONE,_GL_ONE_MINUS_SRC_ALPHA)
            self._check()
        finally:
            context.doneCurrent()

    def _check(self):
        if self.gl.glGetError():
            raise RuntimeError('OpenGL operation failed')

    @staticmethod
    def _texture(width,height,*,floating=False):
        from PySide6.QtOpenGL import QOpenGLTexture as Texture
        obj = Texture(Texture.Target.Target2D)
        obj.setSize(width,height)
        obj.setFormat(Texture.TextureFormat.RGBA32F if floating else Texture.TextureFormat.RGBA8_UNorm)
        obj.allocateStorage(Texture.PixelFormat.RGBA,
                            Texture.PixelType.Float32 if floating else Texture.PixelType.UInt8)
        obj.setMinificationFilter(Texture.Filter.Linear)
        obj.setMagnificationFilter(Texture.Filter.Linear)
        obj.setWrapMode(Texture.WrapMode.ClampToEdge)
        return obj

    def _look(self, table):
        from shiboken6 import VoidPtr
        key = id(table)
        if key in self.looks:
            _,texture,n = self.looks[key]
            texture.bind(1)
            return n
        if isinstance(table,np.ndarray):
            n = 1
            data = np.ascontiguousarray(table.reshape(1,256,4),np.float32)/255
        else:
            n = table.size[0]
            if tuple(table.size)!=(n,n,n) or not 2<=n<=65:
                raise ValueError('Unsupported color lattice')
            data = np.ones((n*n,n,4),np.float32)
            data[:,:,:3] = np.asarray(table.table,dtype=np.float32).reshape(n*n,n,3)
        h,w = data.shape[:2]
        texture = self._texture(w,h,floating=True)
        texture.bind(1)
        self.gl.glActiveTexture(0x84C1)
        self.gl.glTexSubImage2D(_GL_TEXTURE_2D,0,0,0,w,h,_GL_RGBA,0x1406,
                                VoidPtr(data.ctypes.data,data.nbytes,False))
        self._check()
        if len(self.looks)>=6:
            self.looks.pop(next(iter(self.looks)))[1].destroy()
        self.looks[key] = (table,texture,n)
        return n

    def _configure(self, w, h, *, clear=True):
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
        if self.size != (w,h):
            if self.background is not None:
                self.background.destroy()
                self.background = None
            if self.texture is not None:
                self.texture.destroy()
                self.texture = None
            self._resolves.clear()
            options = QOpenGLFramebufferObjectFormat()
            options.setInternalTextureFormat(_GL_RGBA8)
            self.fbo = QOpenGLFramebufferObject(w,h,options)
            if not self.fbo.isValid():
                raise RuntimeError('No RGBA target')
            self.size = w,h
        if not self.fbo.bind() or not self.program.bind():
            raise RuntimeError('Cannot bind offscreen target')
        self.vao.bind()
        self.gl.glUniform2f(self.uniform['canvasSize'], w, h)
        self.gl.glViewport(0,0,w,h)
        self.gl.glClearColor(0.,0.,0.,1.)
        if clear:
            self.gl.glClear(_GL_COLOR_BUFFER_BIT)

    def _resolve(self, vw, vh):
        """Only resize the completed FBO. Large reductions use successive 2x filters."""
        from PySide6.QtCore import QRect
        from PySide6.QtOpenGL import QOpenGLFramebufferObject as FBO, QOpenGLFramebufferObjectFormat
        width, height = self.size
        source = self.fbo
        index = 0
        while (width, height) != (vw, vh):
            w, h = max(vw, (width+1)//2), max(vh, (height+1)//2)
            if index < len(self._resolves) and self._resolves[index][:2] != (w, h):
                del self._resolves[index:]
            if index == len(self._resolves):
                fmt = QOpenGLFramebufferObjectFormat()
                fmt.setInternalTextureFormat(_GL_RGBA8)
                target = FBO(w, h, fmt)
                if not target.isValid():
                    raise RuntimeError('Cannot allocate monitor framebuffer')
                self._resolves.append((w, h, target))
            target = self._resolves[index][2]
            FBO.blitFramebuffer(target, QRect(0,0,w,h), source, QRect(0,0,width,height),
                                _GL_COLOR_BUFFER_BIT, 0x2601)  # GL_LINEAR
            index += 1
            width, height, source = w, h, target
        if not source.bind():
            raise RuntimeError('Cannot read monitor framebuffer')

    def _swap_targets(self):
        targets = (self.fbo, self.texture, self.size, self.background, self._resolves)
        self.fbo, self.texture, self.size, self.background, self._resolves = self._analysis
        self._analysis = targets

    def _variant(self, field, effects):
        """Compile only the requested correction passes. Plain video is unchanged."""
        if not field and not effects:
            if not self.program.bind():
                raise RuntimeError('Cannot restore video shader')
            return self.uniform
        key = field, effects
        if key not in self._variants:
            from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
            names = list(self.uniform)
            header = '#version 330 core\n'
            if field:
                names.append('correction')
                header += '#define CORRECTED\n'
            if effects:
                from .gpu_effects import GLSL, FilterCache
                if self.effect_rounding == 'unknown':
                    raise RuntimeError('Unsupported framebuffer quantization')
                if self.effect_rounding == 'fp16_rtz':
                    header += '#define FRAMEBUFFER_RTZ\n'
                header += '#define POINT_EFFECTS\n' + GLSL
                names.extend(('effects', 'effectMix', 'effectKinds'))
                names.extend(f'mixer[{i}]' for i in range(12))
                if self._filters is None:
                    self._filters = FilterCache()
            fragment = _FRAGMENT.replace('#version 330 core', header, 1)
            program = QOpenGLShaderProgram()
            for kind, text in ((QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX),
                               (QOpenGLShader.ShaderTypeBit.Fragment, fragment)):
                if not program.addShaderFromSourceCode(kind, text):
                    raise RuntimeError('Correction shader compilation failed')
            if not program.link() or not program.bind():
                raise RuntimeError('Correction shader link failed')
            loc = {name: program.uniformLocation(name) for name in names}
            if min(loc.values()) < 0:
                raise RuntimeError('Missing correction uniform')
            for unit, name in enumerate(('pixels', 'look', 'backdrop', 'chroma', 'chromaV',
                                         'correction', 'effects')):
                if name in loc:
                    self.gl.glUniform1i(loc[name], unit)
            self._variants[key] = program, loc
        elif not self._variants[key][0].bind():
            raise RuntimeError('Cannot bind correction shader')
        return self._variants[key][1]

    def _upload_field(self, field):
        from shiboken6 import VoidPtr
        if (not isinstance(field, np.ndarray) or field.dtype != np.float32 or field.ndim != 3
                or field.shape[2] != 4 or not field.flags.c_contiguous
                or not all(1 <= n <= 8192 for n in field.shape[:2]) or field.size > 4*16_777_216
                or not (-1 <= field.min() and field.max() <= 1 and field[..., 3].min() >= 0)):
            raise ValueError('Invalid RGBA correction field')
        h, w = field.shape[:2]
        gl = self.gl
        gl.glActiveTexture(0x84C5)
        if self._field_size != (w, h):
            if self._field_texture is not None:
                self._field_texture.destroy()
            self._field_texture = self._texture(w, h, floating=True)
            self._field_size = (w, h)
        self._field_texture.bind(5)
        gl.glTexSubImage2D(_GL_TEXTURE_2D, 0, 0, 0, w, h, _GL_RGBA, 0x1406,
                           VoidPtr(field.ctypes.data, field.nbytes, False))
        gl.glActiveTexture(0x84C0)

    @staticmethod
    def _preservable(layers, titles, w, h):
        """Only a small transparent foreground over an immutable HDR picture."""
        if titles or len(layers) != 2:
            return None
        base, top = layers
        pic = base[0]
        if (not isinstance(pic, NativePicture) or pic.transfer not in ('arib-std-b67','smpte2084')
                or not base[1].is_identity() or base[2] != 1 or base[3].is_active() or base[4]
                or len(base) not in (5,7,8,9) or (len(base) >= 7 and (base[5] or base[6] is not None))
                or (len(base) >= 8 and base[7] is not None) or (len(base) == 9 and base[8])
                or len(top) not in (5,7,8,9) or not top[4] or not top[2]):
            return None
        if isinstance(pic.pixels, tuple):
            if any(plane.flags.writeable for plane in pic.pixels):
                return None
        elif pic.pixels.flags.writeable or not pic.pixels.flags.owndata:
            return None
        rect = _scissor(top[1], top[3], True, w, h)
        return rect if 0 < rect[2]*rect[3] <= w*h//4 else None

    def _copy_base(self, rect, save):
        from PySide6.QtCore import QRect
        from PySide6.QtOpenGL import QOpenGLFramebufferObject as FBO, QOpenGLFramebufferObjectFormat
        if save and (self._backup is None or
                     (self._backup.width(), self._backup.height()) != self.size):
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(_GL_RGBA8)
            self._backup = FBO(*self.size, fmt)
            if not self._backup.isValid():
                raise RuntimeError('Cannot allocate monitor framebuffer')
        destination, source = (self._backup, self.fbo) if save else (self.fbo, self._backup)
        area = QRect(*rect)
        FBO.blitFramebuffer(destination, area, source, area, _GL_COLOR_BUFFER_BIT, 0x2600)
        if not self.fbo.bind():
            raise RuntimeError('Cannot bind offscreen target')

    def render(self, layers, *, canvas=None, viewport=None, titles=(), owned_image=False,
               analysis=False, retain_base=False, deferred=False):
        """Composite at the requested (width, height), then read the optional display raster.

        NativePicture layers retain coded dimensions and fit after display
        rotation. CPU-processed RGBA layers already occupy the canvas. Title
        tiles are composited after the video but before reducing the viewport.
        With owned_image, glReadPixels writes straight into a new QImage.
        The eighth layer field, when present, is a straight RGBA32F correction.
        An analysis pass reuses the original inputs and a separate FBO.
        retain_base requests one-frame reuse only. The following render
        consumes the snapshot even if it does not request a new one.
        """
        if not analysis:
            return self._render(layers, canvas, viewport, titles, owned_image, retain_base, deferred)
        if get_ident() != self.owner or canvas is None or viewport is not None or titles:
            raise ValueError('Invalid analysis render')
        self._swap_targets()
        try:
            return self._render(layers, canvas, None, (), owned_image, False)
        finally:
            self._swap_targets()

    def _render(self, layers, canvas, viewport, titles, owned_image, retain_base, deferred=False):
        from shiboken6 import VoidPtr
        if self.owner != get_ident() or not self.context.makeCurrent(self.surface):
            raise RuntimeError('Wrong thread or context lost')
        try:
            gl, loc = self.gl, self.uniform
            previous, self._retained = self._retained, None
            if canvas is None:
                first = layers[0][0]
                canvas = first.display_size if isinstance(first, NativePicture) else first.shape[1::-1]
            w, h = canvas
            vw, vh = (w, h) if viewport is None else viewport
            if (any(type(n) is not int or not 1 <= n <= 8192 for n in (w, h, vw, vh))
                    or vw > w or vh > h or w*h > 16_777_216):
                raise ValueError('Invalid monitor canvas or viewport')
            rect = self._preservable(layers,titles,w,h) if retain_base or previous else None
            reuse = (rect is not None and previous is not None and self.size == (w,h)
                     and previous[0]() is layers[0][0])
            save = retain_base and rect is not None
            self._configure(w,h,clear=not reuse)
            if reuse:
                # Restore the entire old footprint, not the intersection with
                # the new one. A moving layer may reveal any formerly covered pixel.
                self._copy_base(previous[1], False)
                self.base_reuses += 1
            variant = (False, False)
            for index, layer in enumerate(layers):
                if index == 0 and reuse:
                    continue
                if index == 1 and save:
                    self._copy_base(rect, True)
                pixels,transform,opacity,mask,transparent = layer[:5]
                x0, y0, rw, rh = _scissor(transform, mask, transparent, w, h)
                if not rw or not rh or not opacity:
                    continue
                if len(layer) not in (5, 7, 8, 9):
                    raise ValueError('Invalid video layer layout')
                mode,table = layer[5:7] if len(layer)>=7 else (0,None)
                field = layer[7] if len(layer)>=8 else None
                effect = layer[8] if len(layer)==9 else None
                if effect is not None:
                    from .gpu_effects import PixelFilter
                    if not isinstance(effect, PixelFilter):
                        raise ValueError('Invalid monitor point effect')
                requested = field is not None, bool(effect)
                if requested != variant:
                    loc = self._variant(*requested)
                    gl.glUniform2f(loc['canvasSize'], w, h)
                    variant = requested
                if field is not None:
                    self._upload_field(field)
                if effect:
                    self._filters.bind(self, loc, effect)
                gl.glUniform1i(loc['grid'], self._look(table) if table is not None else 0)
                gl.glUniform1i(loc['blendMode'], mode)
                if mode:
                    if self.background is None:
                        self.background = self._texture(w,h)
                    self.background.bind(2)
                    gl.glActiveTexture(0x84C2)
                    gl.glCopyTexSubImage2D(_GL_TEXTURE_2D,0,x0,y0,x0,y0,rw,rh)
                gl.glActiveTexture(0x84C0)
                if isinstance(pixels, NativePicture):
                    self.video.bind(gl, loc, pixels, w, h)
                else:
                    if (pixels.shape != (h,w,4) or pixels.dtype != np.uint8 or not pixels.flags.c_contiguous):
                        raise ValueError('Invalid RGBA surface')
                    if self.texture is None:
                        self.texture = self._texture(w,h)
                    self.texture.bind(0)
                    gl.glUniform1i(loc['nativePlane'], 0)
                    gl.glTexSubImage2D(_GL_TEXTURE_2D,0,0,0,w,h,_GL_RGBA,_GL_UNSIGNED_BYTE,
                                       VoidPtr(pixels.ctypes.data,pixels.nbytes,False))
                row_x, row_y = _inverse(transform,w,h)
                gl.glUniform3f(loc['ix'],*row_x)
                gl.glUniform3f(loc['iy'],*row_y)
                gl.glUniform1f(loc['opacity'],float(opacity))
                gl.glUniform1i(loc['clearOutside'],int(transparent))
                gl.glUniform1i(loc['shape'],_SHAPES.index(mask.shape))
                angle = math.radians(mask.rotation)
                feather = (max(.02,mask.feather*.55) if mask.shape == 'heart'
                           else max(.004,mask.feather*.75))
                gl.glUniform4f(loc['maskBox'],mask.center_x*w,mask.center_y*h,
                               1/max(2.,mask.width*w*.5),1/max(2.,mask.height*h*.5))
                gl.glUniform4f(loc['maskSettings'],math.cos(angle),math.sin(angle),feather,mask.roundness)
                gl.glUniform1i(loc['inverted'],int(mask.invert))
                if (rw, rh) == (w, h):
                    gl.glDrawArrays(_GL_TRIANGLES,0,3)
                else:
                    gl.glEnable(0x0C11)  # GL_SCISSOR_TEST
                    try:
                        gl.glScissor(x0,y0,rw,rh)
                        gl.glDrawArrays(_GL_TRIANGLES,0,3)
                    finally:
                        gl.glDisable(0x0C11)
            if titles:
                from .gpu_titles import TitleRenderer
                if self.title_renderer is None:
                    self.title_renderer = TitleRenderer(_VERTEX)
                self.title_renderer.draw(self, titles, w, h)
            if (vw, vh) != (w, h):
                self._resolve(vw, vh)
            ticket=None
            if deferred and owned_image and self.pack is not None:
                ticket=self.pack.submit(vw,vh)
            if ticket is not None:
                output=ticket
            else:
                output = ImageFrame.allocate(vw, vh, device=self) if owned_image else np.empty((vh,vw,4),np.uint8)
                gl.glReadPixels(0,0,vw,vh,_GL_RGBA,_GL_UNSIGNED_BYTE,
                                VoidPtr(output.ctypes.data,output.nbytes,True))
            self._check()
            if save:
                from weakref import ref
                self._retained = ref(layers[0][0]), rect
            return output
        finally:
            self.context.doneCurrent()

    def probe(self):
        red = np.full((32,48,4),[255,0,0,255],np.uint8)
        blue = np.full_like(red,[0,0,255,255])
        image = self.render([(red,ClipTransform(),1.,ClipMask(),False),
                             (blue,ClipTransform(x=8,scale=.5),.5,ClipMask(shape='ellipse'),True)])
        if (not np.array_equal(image[16,24],red[0,0])
                or np.max(abs(image[16,32].astype(int)-[128,0,128,255])) > 1):
            raise RuntimeError('Hardware failed the mask/opacity pixel check')
        from .gpu_effects import framebuffer_rounding
        self.effect_rounding = framebuffer_rounding(self)

    def close(self):
        if self.pack is not None:
            self.pack.close()
        if self.context.makeCurrent(self.surface):
            try:
                for _ in range(2):
                    if self.texture is not None:
                        self.texture.destroy()
                    if self.background is not None:
                        self.background.destroy()
                    self._resolves.clear()
                    self.texture = self.fbo = self.background = self.size = None
                    self._swap_targets()
                if self._field_texture is not None:
                    self._field_texture.destroy()
                self._backup = self._retained = None
                self._field_texture = None
                self._variants.clear()
                if self._filters is not None:
                    self._filters.close()
                    self._filters = None
                for _,texture,_ in self.looks.values():
                    texture.destroy()
                self.looks.clear()
                self.video.close()
                if self.title_renderer is not None:
                    self.title_renderer.close()
                    self.title_renderer = None
                if self.vao is not None:
                    self.vao.destroy()
                self.texture = self.fbo = self.vao = self.program = None
            finally:
                self.context.doneCurrent()
        self.context = None


class MonitorGPU:
    """Lazy preview-only acceleration. Failed hardware stays off for this viewer."""
    def __init__(self):
        self.surface = None
        self.device = None
        self.disabled = False
        self.renderer = ''
        self.frames = 0
        self.playback_frames = 0
        self.media_proofs = {}
        self.sessions = {}

    def prepare(self, project, frame):
        """GUI thread only. A native surface is required by Qt on Windows."""
        if not eligible_layers(project, frame):
            return False
        return self.prepare_surface()

    def prepare_surface(self):
        """Create the surface after either the still or stream preflight."""
        if self.disabled:
            return False
        if self.surface is not None:
            return True
        app = QGuiApplication.instance()
        if (not app or app.platformName() != 'windows' or QThread.currentThread() != app.thread()
                or os.environ.get('CUTCAT_DISABLE_GL_COMPOSITOR') == '1'):
            self.disabled = True
            return False
        try:
            fmt = QSurfaceFormat()
            fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
            fmt.setVersion(3,3)
            fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            surface = QOffscreenSurface()
            surface.setParent(app)
            surface.setFormat(fmt)
            surface.create()
            if not surface.isValid():
                surface.deleteLater()
                self.disabled = True
                return False
            self.surface = surface
            return True
        except (RuntimeError, OSError, TypeError):
            self.disabled = True
            return False

    def ensure_device(self):
        """Create, validate, and reuse one GL context on the serial worker."""
        if self.disabled or self.surface is None:
            return False
        if self.device is None:
            try:
                self.device = _GL(self.surface)
                self.device.probe()
                self.renderer = self.device.renderer
            except Exception:
                self.disabled = True
                return False
        return True

    def capture(self, project, frame, bypass, cancel):
        """Serial worker only. None requests the existing CPU composite."""
        if self.disabled or self.surface is None or cancel.is_set():
            return None
        clips = eligible_layers(project,frame)
        if not clips or not self.ensure_device():
            return None
        try:
            if cancel.is_set():
                return None
            from .color_picker_source import _source_identity
            media = {m.id:m for m in project.media}
            before = {media[c.media_id].path:_source_identity(media[c.media_id].path) for c in clips}
            layers = []
            for c in clips:
                if cancel.is_set():
                    return None
                rgba = _pixels(project,c,frame,bypass,cancel)
                h,w = rgba.shape[:2]
                layers.append((rgba,*_layer_parameters(c,frame,w/project.width,h/project.height)))
            if cancel.is_set():
                return None
            try:
                image = self.device.render(layers)
            except Exception:
                self.disabled = True
                return None
            if cancel.is_set() or any(_source_identity(path) != identity for path,identity in before.items()):
                return None
            self.frames += 1
            import cv2
            return w,h,cv2.cvtColor(image,cv2.COLOR_RGBA2RGB).tobytes()
        except Exception:
            # A source or LUT may have gone offline. Let the ordinary CPU
            # pipeline provide its diagnostic. This is not a driver failure.
            return None

    def close(self):
        """Release the context on its worker. Delete the surface on its GUI thread."""
        try:
            if self.device is not None:
                self.device.close()
                self.device = None
        finally:
            self.sessions.clear()
            self.media_proofs.clear()
            if self.surface is not None:
                self.surface.deleteLater()
                self.surface = None
