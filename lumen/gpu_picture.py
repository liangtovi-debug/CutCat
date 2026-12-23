"""Validated raw, decoder-owned 4:2:0 pictures and SDR monitor conversion.

Use a tightly packed slab or read-only (Y,U,V) / (Y,UV) plane views whose
rows may include decoder padding. Store 10-bit planar codes
in the low bits of little-endian uint16 and P010 in the high ten bits. Rotation
uses ffprobe's display-matrix convention (positive 90 is counterclockwise).
The decoder may reuse an immutable picture object across repeated frames.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class _ImageStorage:
    """Keep a Qt allocation alive even through np.asarray and sliced views."""
    def __init__(self, width, height, reusable=None):
        from PySide6.QtGui import QImage
        self.image = reusable if reusable is not None else QImage(width,height,QImage.Format.Format_RGBA8888)
        if self.image.isNull() or self.image.bytesPerLine() != width*4:
            raise MemoryError('Cannot allocate monitor picture')
        self.bits = self.image.bits()
        if self.bits.nbytes != width*height*4 or self.bits.readonly:
            raise RuntimeError('Invalid monitor picture allocation')
        # QImage.bits() in PySide may expose memoryview.obj == None. Make
        # this holder the ndarray's base owner instead of relying on that view.
        self.__array_interface__ = {
            'shape': (height, width, 4), 'typestr': '|u1', 'version': 3,
            'data': (np.frombuffer(self.bits, np.uint8).ctypes.data, False),
        }


class ImageFrame(np.ndarray):
    """Qt-owned RGBA storage. Publish the original qimage without copying.

    Treat the published image as immutable. Derived arrays do not inherit
    qimage, which would otherwise point at stale pixels after a crop or copy.
    """
    @classmethod
    def allocate(cls, width, height, *, device=None):
        from PySide6.QtGui import QImage
        import weakref
        # Large, transient RGBA pages can cost several milliseconds per
        # frame on Windows. Reuse only after BOTH the last NumPy view and
        # the last presented Python QImage have gone away. A separate Qt
        # copy held by a signal, eyedropper or secondary monitor is still
        # protected by QImage.bits() detaching shared data before the write.
        pool = None
        image = None
        if device is not None and width*height>=1920*1080:
            size = width,height
            if getattr(device,'_read_size',None)!=size:
                device._read_size=size
                device._read_pool=[]
            pool=device._read_pool
            for index,(owner,view,qt) in enumerate(pool):
                if view() is None and qt() is None:
                    image=pool.pop(index)[0]
                    break
        storage = _ImageStorage(width,height,image)
        result = np.asarray(storage).view(cls)
        result.qimage = QImage(storage.image)
        if pool is not None and len(pool)<min(6,192*1024**2//(width*height*4)):
            pool.append((storage.image,weakref.ref(storage),weakref.ref(result.qimage)))
        return result


@dataclass(frozen=True, eq=False)
class NativePicture:
    supports_plane_views = True
    width: int
    height: int
    pixels: np.ndarray | tuple[np.ndarray, ...]
    format: str = 'yuv420p'
    transfer: str = 'bt709'
    matrix: str = 'bt709'
    rotation: int = 0
    full_range: bool = False

    def __post_init__(self):
        w, h = self.width, self.height
        if (any(type(n) is not int or n % 2 or not 2 <= n <= 8192 for n in (w, h))
                or w*h > 16_777_216 or self.format not in ('yuv420p', 'nv12', 'yuv420p10le', 'p010le')
                or self.transfer not in ('bt709', 'arib-std-b67', 'smpte2084')
                or self.matrix not in ('bt709', 'bt2020nc')
                or type(self.rotation) is not int or self.rotation % 90
                or type(self.full_range) is not bool):
            raise ValueError('Unsupported native video picture')
        object.__setattr__(self, 'rotation', self.rotation % 360)
        if isinstance(self.pixels, tuple):
            self.check_planes()
            return
        dtype = self.dtype
        pixels = self.pixels
        if isinstance(pixels, (bytes, bytearray, memoryview)):
            pixels = np.frombuffer(pixels, dtype=dtype)
        shape = (h * 3 // 2, w)
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != dtype
                or pixels.shape not in (shape, (w*h*3//2,)) or not pixels.flags.c_contiguous):
            raise ValueError('Invalid native video plane layout')
        if pixels is not self.pixels or pixels.shape != shape:
            object.__setattr__(self, 'pixels', pixels.reshape(shape))

    @property
    def dtype(self):
        return np.dtype('<u2' if self.format in ('yuv420p10le', 'p010le') else 'u1')

    def check_planes(self):
        """Prove row padding, sample type and contiguous rows before upload."""
        w, h, dtype = self.width, self.height, self.dtype
        shapes = [(h, w), (h//2, w)] if self.interleaved else [(h, w), (h//2, w//2), (h//2, w//2)]
        if len(self.pixels) != len(shapes):
            raise ValueError('Invalid native video plane count')
        for index, (plane, shape) in enumerate(zip(self.pixels, shapes)):
            item = dtype.itemsize
            pixel_size = item * (2 if self.interleaved and index else 1)
            if (not isinstance(plane, np.ndarray) or plane.dtype != dtype or plane.shape != shape
                    or plane.flags.writeable or plane.strides[1] != item
                    or not shape[1]*item <= plane.strides[0] <= 1_048_576
                    or plane.strides[0] % pixel_size):
                raise ValueError('Invalid native video plane layout')
            # Padding is excluded from ndarray.nbytes. Check the actual span
            # against the object exporting the buffer, e.g. a PyAV VideoPlane.
            if not plane.flags.owndata:
                try:
                    owner = np.frombuffer(plane.base, dtype=np.uint8)
                except (TypeError, ValueError, BufferError) as exc:
                    raise ValueError('No contiguous owner for video plane') from exc
                offset = plane.ctypes.data - owner.ctypes.data
                span = (shape[0]-1)*plane.strides[0] + shape[1]*item
                if offset < 0 or offset+span > owner.nbytes:
                    raise ValueError('Incomplete native video plane')

    @property
    def display_size(self):
        return (self.height, self.width) if self.rotation % 180 else (self.width, self.height)

    @property
    def interleaved(self):
        return self.format in ('nv12', 'p010le')


    def range_coefficients(self):
        """Scale normalized R8/R16 samples directly to Y and signed Cb/Cr."""
        high = self.dtype.itemsize == 2
        storage = (65535./64 if self.format == 'p010le' else 65535.) if high else 255.
        if self.full_range:
            white = 1023. if high else 255.
            return storage/white, 0., storage/white, -(512. if high else 128.)/white
        unit = 4. if high else 1.
        return storage/(219.*unit), -16./219., storage/(224.*unit), -128./224.


# HLG: scene OETF inverse and 1000 nit display OOTF at 100 nit reference
# white. PQ: ST 2084 inverse at the same reference white. Hable on the
# maximum linear component preserves the color ratios (desat=0). This is
# the monitor's SDR transform, not HDR mastering or metadata-aware delivery.
NATIVE_GLSL = """
uniform sampler2D chroma;
uniform sampler2D chromaV;
uniform int nativePlane;
uniform int transferMode;
uniform int turn;
uniform bool wide;
uniform vec4 ranges;
uniform vec4 fitted;
uniform vec2 canvasSize;

vec3 hlgLinear(vec3 signal) {
    signal = min(signal, vec3(1.5));
    vec3 e = mix(signal*signal/3.,
                 (exp((signal-.55991073)/.17883277)+.28466892)/12.,
                 step(.5,signal));
    // Match the existing zscale t=linear:npl=100 path, which applies
    // system gamma independently per channel for this conversion.
    return 10.*pow(e,vec3(1.2));
}
vec3 pqLinear(vec3 signal) {
    vec3 p = pow(min(signal,vec3(1.)),vec3(32./2523.));
    vec3 legal = 100.*pow(max(p-3424./4096.,0.) / (2413./128. - (2392./128.)*p),
                           vec3(16384./2610.));
    // Chroma reconstruction may push one channel above 1 at saturated
    // edges. Keep ST 2084 inside its domain. Approximate the finite zscale
    // extension only above white (measured at 100 nit reference white).
    vec3 x = clamp(signal-1.,0.,1.25);
    return legal + x*(955.698 + x*(4741.551 + x*(16363.493 + x*38326.210)));
}
float hable(float v) {
    return (v*(.15*v+.05)+.004)/(v*(.15*v+.50)+.06)-.02/.30;
}
vec3 displayRGB(vec3 rgb) {
    if (transferMode == 0 && !wide)
        return clamp(rgb,0.,1.);
    rgb = max(rgb,0.);
    if (transferMode != 0) {
        vec3 linear = transferMode == 1 ? hlgLinear(rgb) : pqLinear(rgb);
        float v = max(1e-6,max(linear.r,max(linear.g,linear.b)));
        rgb = linear * (hable(v)/(v*hable(10.)));
    } else {
        rgb = pow(rgb,vec3(2.4));
    }
    if (wide) {
        rgb = vec3(dot(rgb,vec3( 1.660491,-.587641,-.072850)),
                   dot(rgb,vec3(-.124550,1.132900,-.008350)),
                   dot(rgb,vec3(-.018151,-.100579,1.118730)));
    }
    return pow(clamp(rgb,0.,1.),vec3(1./2.4));
}
vec4 sampleNative(vec2 source) {
    vec2 pos = (source + .5 - fitted.xy) / fitted.zw;
    if (any(lessThan(pos,vec2(0.))) || any(greaterThanEqual(pos,vec2(1.))))
        return vec4(0.,0.,0.,1.);
    if (turn == 1) pos = vec2(1.-pos.y,pos.x);
    else if (turn == 2) pos = 1.-pos;
    else if (turn == 3) pos = vec2(pos.y,1.-pos.x);
    float y = texture(pixels,pos).r*ranges.x+ranges.y;
    // MPEG 4:2:0 chroma is left-sited and centered between adjacent rows.
    vec2 uvpos = pos + vec2(.5/float(textureSize(pixels,0).x),0.);
    vec2 pair = texture(chroma,uvpos).rg;
    if (nativePlane == 1) pair.g = texture(chromaV,uvpos).r;
    vec2 uv = pair*ranges.z+ranges.w;
    vec3 rgb = wide ? vec3(y+1.4746*uv.y, y-.164553*uv.x-.571353*uv.y, y+1.8814*uv.x)
                    : vec3(y+1.5748*uv.y, y-.187324*uv.x-.468124*uv.y, y+1.8556*uv.x);
    return vec4(displayRGB(rgb),1.);
}
"""


class _PlaneSet:
    """Bounded worker-owned textures. Never hold a decoder's backing array."""
    def __init__(self, picture):
        from PySide6.QtOpenGL import QOpenGLTexture as Texture
        width, height = picture.width, picture.height
        self.layout = width, height, picture.format
        self.last = None
        self.planes = []
        high = picture.dtype.itemsize == 2
        dtype = Texture.PixelType.UInt16 if high else Texture.PixelType.UInt8
        # Units 1 and 2 are reserved for the existing LUT and backdrop.
        planes = [(0, width, height, False), (3, width//2, height//2, picture.interleaved)]
        if not picture.interleaved:
            planes.append((4, width//2, height//2, False))
        try:
            for unit, w, h, pair in planes:
                tex = Texture(Texture.Target.Target2D)
                tex.setSize(w, h)
                if pair:
                    fmt = Texture.TextureFormat.RG16_UNorm if high else Texture.TextureFormat.RG8_UNorm
                    channels = Texture.PixelFormat.RG
                else:
                    fmt = Texture.TextureFormat.R16_UNorm if high else Texture.TextureFormat.R8_UNorm
                    channels = Texture.PixelFormat.Red
                tex.setFormat(fmt)
                tex.allocateStorage(channels, dtype)
                if not tex.isStorageAllocated():
                    raise RuntimeError('Cannot allocate video plane')
                tex.setMinificationFilter(Texture.Filter.Linear)
                tex.setMagnificationFilter(Texture.Filter.Linear)
                tex.setWrapMode(Texture.WrapMode.ClampToEdge)
                size = w*h*(2 if pair else 1)*picture.dtype.itemsize
                self.planes.append((tex, unit, w, h, channels.value, dtype.value, size))
        except Exception:
            self.close()
            raise

    def close(self):
        for tex, *_ in self.planes:
            tex.destroy()
        self.planes.clear()

    def bind(self, gl, picture, upload, cache_key):
        from shiboken6 import VoidPtr
        pixels = picture.pixels
        offset = 0
        if upload:
            self.last = None
        row_length = 0
        try:
            for i, (tex, unit, w, h, channels, dtype, size) in enumerate(self.planes):
                tex.bind(unit)
                if not upload:
                    continue
                if isinstance(pixels, tuple):
                    plane = pixels[i]
                    pixel_size = size//(w*h)
                    stride = plane.strides[0]
                    length = stride//pixel_size if stride != w*pixel_size else 0
                    if length != row_length:
                        gl.glPixelStorei(0x0CF2, length)  # GL_UNPACK_ROW_LENGTH in texels
                        row_length = length
                    data = VoidPtr(plane.ctypes.data, (h-1)*stride+w*pixel_size, False)
                else:
                    data = VoidPtr(pixels.ctypes.data+offset, size, False)
                    offset += size
                gl.glActiveTexture(0x84C0 + unit)
                gl.glTexSubImage2D(0x0DE1, 0, 0, 0, w, h, channels, dtype, data)
        finally:
            if row_length:
                gl.glPixelStorei(0x0CF2, 0)
        if upload and cache_key is not None:
            from weakref import ref
            self.last = ref(cache_key)


class VideoTextures:
    """Two-slot texture rotation, keyed by immutable plane identity for holds."""
    def __init__(self):
        self.slots = []
        self.uploads = self.hits = 0

    def close(self):
        for slot in self.slots:
            slot.close()
        self.slots.clear()

    def bind(self, gl, loc, picture, width, height):
        layout = picture.width, picture.height, picture.format
        pixels = picture.pixels
        # An owning ndarray may have been resized after validation. Check
        # the actual allocation again before creating any native pointers.
        if isinstance(pixels, tuple):
            picture.check_planes()
            key = picture
        elif (pixels.shape != (picture.height*3//2, picture.width)
                or pixels.dtype != picture.dtype or not pixels.flags.c_contiguous):
            raise ValueError('Invalid native video plane layout')
        else:
            key = pixels if not pixels.flags.writeable and pixels.flags.owndata else None
        if key is None:
            for cached in self.slots:
                if cached.last is not None and cached.last() is pixels:
                    cached.last = None
        slot = next((s for s in self.slots if key is not None and s.layout == layout
                     and s.last is not None and s.last() is key), None)
        upload = slot is None
        if upload:
            self.uploads += 1
            if len(self.slots) == 2:
                slot = self.slots.pop(0)
                if slot.layout != layout:
                    slot.close()
                    slot = None
            if slot is None:
                slot = _PlaneSet(picture)
        else:
            self.hits += 1
            self.slots.remove(slot)
        self.slots.append(slot)
        slot.bind(gl, picture, upload, key)
        src_w, src_h = picture.display_size
        if width*src_h <= height*src_w:
            fw, fh = width, max(1, round(width*src_h/src_w))
        else:
            fw, fh = max(1, round(height*src_w/src_h)), height
        gl.glUniform4f(loc['fitted'], (width-fw)//2, (height-fh)//2, fw, fh)
        gl.glUniform4f(loc['ranges'], *picture.range_coefficients())
        gl.glUniform1i(loc['nativePlane'], 2 if picture.interleaved else 1)
        gl.glUniform1i(loc['turn'], picture.rotation//90)
        gl.glUniform1i(loc['wide'], int(picture.matrix == 'bt2020nc'))
        gl.glUniform1i(loc['transferMode'], {'bt709': 0, 'arib-std-b67': 1, 'smpte2084': 2}[picture.transfer])
        gl.glActiveTexture(0x84C0)
