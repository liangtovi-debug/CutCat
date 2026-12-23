"""Byte-domain point effects for a native GL monitor layer.

The CPU reference is live_effects.EffectStage. Stage ordering and intermediate
8-bit saturation matter: a single combined affine matrix is not equivalent.
For sepia use OpenCV's 10-bit fixed coefficients. For grayscale and saturation
use its 15-bit RGB luma and a per-channel table of actual addWeighted results.
A track's animated mix applies once to the final chain, not to each effect.
No grade fields, spatial kernels, masks or temporal effects are inferred here.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .clip_motion import evaluate_clip_motion
from .effect_track import EffectTrackClip
from .model import validate_clip_effects

_KINDS = frozenset(('negative', 'monochrome', 'saturation_boost', 'sepia_tone'))
_MAX_STAGES = 4
_SEPIA = np.float32([[.393, .769, .189], [.349, .686, .168], [.272, .534, .131]])


@dataclass(frozen=True)
class PixelFilter:
    operations: tuple[tuple[str, float], ...] = ()
    mix: float = 1.

    def __post_init__(self):
        if (not isinstance(self.operations, tuple) or len(self.operations) > _MAX_STAGES
                or type(self.mix) not in (float, int) or not 0 <= self.mix <= 1
                or any(kind not in _KINDS or type(amount) not in (int, float)
                       or not 0 < amount <= 1 for kind, amount in self.operations)):
            raise ValueError('Invalid monitor point effect')

    def __bool__(self):
        return bool(self.operations and self.mix)


_IDENTITY = PixelFilter()


def framebuffer_rounding(device):
    """Identify this context's RGB8 write boundary instead of guessing a driver.

    Some GPUs round their fragment result to half precision towards zero
    before storing UNORM8. Reproduce that boundary before the byte kernels
    so an inline effect matches reading the framebuffer and applying it on CPU.
    """
    from .clip_mask import ClipMask
    from .clip_transform import ClipTransform
    from .gpu_picture import NativePicture
    pixels = np.full((24,16), 128, np.uint8)
    pixels[:16] = np.arange(256,dtype=np.uint8).reshape(16,16)
    ramp = NativePicture(16,16,pixels)
    observed = device.render([(ramp, ClipTransform(), 1., ClipMask(), False)])[...,0]
    linear = np.clip((pixels[:16].astype(np.float32)-16.) / 219., 0., 1.)
    if np.array_equal(observed, np.rint(linear*255)):
        return 'nearest'
    truncated = (linear.view(np.uint32) & np.uint32(0xffffe000)).view(np.float32)
    if np.array_equal(observed, np.rint(truncated*255)):
        return 'fp16_rtz'
    return 'unknown'


def clip_filter(clip, frame):
    """Return a ninth layer item, or None for CPU-only effect stacks.

    Ordinary clip effects are static. Clip motion keys never double as an
    effect strength. For EffectTrackClip, pass the *composited* picture at
    that FX track position, not a single arbitrary input clip.
    """
    if type(frame) is not int:
        return None
    try:
        if not clip.start <= frame < clip.end:
            return _IDENTITY
        track = isinstance(clip, EffectTrackClip)
        if track and not clip.enabled:
            return _IDENTITY
        validate_clip_effects(clip.effects, 0, is_audio=False)
        active = tuple((fx.kind, float(fx.amount)) for fx in clip.effects if fx.enabled and fx.amount > 0)
        if not active:
            return _IDENTITY
        if len(active) > _MAX_STAGES or any(kind not in _KINDS for kind, _ in active):
            return None
        weight = 1.
        if track:
            if clip.mix_keys:
                weight = evaluate_clip_motion(clip.mix_keys, frame-clip.start)[3]
        else:
            transform = clip.transform
            x, y, scale = transform.x, transform.y, transform.scale
            if clip.motion_keyframes:
                x, y, scale, _ = evaluate_clip_motion(clip.motion_keyframes, frame-clip.start)
            # Sampling before an effect can differ from resampling its clamped
            # output. Only admit pixel-preserving geometric transformations.
            if (scale != 1 or not float(x).is_integer() or not float(y).is_integer()
                    or transform.rotation not in (0, 180, -180)):
                return None
        return PixelFilter(active, weight) if weight else _IDENTITY
    except (AttributeError, ValueError, TypeError, ArithmeticError):
        return None


def compile_table(spec):
    """Compile one R8 lookup atlas and up to four integer color matrices."""
    import cv2
    if not isinstance(spec, PixelFilter) or not spec:
        raise ValueError('Expected an active point filter')
    ramp = np.arange(256, dtype=np.uint8)
    x = np.broadcast_to(ramp, (256, 256)).copy()
    y = x.T.copy()
    types = [0] * _MAX_STAGES
    tiles = []
    matrices = {}
    for i, (kind, amount) in enumerate(spec.operations):
        if kind == 'sepia_tone':
            types[i] = -1
            matrix = (1-amount)*np.eye(3, dtype=np.float32) + amount*_SEPIA
            matrices[i] = np.rint(matrix * 1024).astype(np.int32)
        else:
            # Positive values refer to a one-based block within the atlas.
            types[i] = 1 + len(tiles)
            if kind == 'negative':
                values = (1-2*amount)*ramp.astype(np.float32) + 255*amount
                tile = np.broadcast_to(np.clip(np.rint(values), 0, 255).astype(np.uint8), x.shape)
            else:
                sat = 1-amount if kind == 'monochrome' else 1+1.4*amount
                tile = cv2.addWeighted(x, sat, y, 1-sat, 0)
            tiles.append(tile)
    mix = 0
    if spec.mix != 1.:
        mix = 1 + len(tiles)
        tiles.append(cv2.addWeighted(x, 1-spec.mix, y, spec.mix, 0))
    atlas = np.vstack(tiles) if tiles else np.zeros((1,256),np.uint8)
    return tuple(types), matrices, mix, np.ascontiguousarray(atlas)


GLSL = """
uniform sampler2D effects;
uniform ivec4 effectKinds;
uniform int effectMix;
uniform ivec3 mixer[12];

int channel(int block, int x, int y) {
    return int(roundEven(texelFetch(effects,ivec2(x,(block-1)*256+y),0).r*255.));
}
int fixedColor(ivec3 pixel, ivec3 coefficients) {
    ivec3 components = coefficients * pixel;
    return clamp((components.x+components.y+components.z+512) >> 10, 0, 255);
}
vec3 applyEffects(vec3 source) {
#ifdef FRAMEBUFFER_RTZ
    source = uintBitsToFloat(floatBitsToUint(source) & uvec3(0xffffe000u));
#endif
    ivec3 original = ivec3(roundEven(clamp(source,0.,1.)*255.));
    ivec3 p = original;
    for (int i=0;i<4;++i) {
        int kind = effectKinds[i];
        if (kind == 0) break;
        if (kind < 0) {
            p = ivec3(fixedColor(p,mixer[3*i]),fixedColor(p,mixer[3*i+1]),
                      fixedColor(p,mixer[3*i+2]));
        } else {
            int gray = (p.r*9798 + p.g*19235 + p.b*3735 + 16384) >> 15;
            p = ivec3(channel(kind,p.r,gray),channel(kind,p.g,gray),channel(kind,p.b,gray));
        }
    }
    if (effectMix > 0)
        p = ivec3(channel(effectMix,original.r,p.r),channel(effectMix,original.g,p.g),
                  channel(effectMix,original.b,p.b));
    return vec3(p)/255.;
}
"""


class FilterCache:
    """Worker-local texture cache. At most 8 x 320 KiB per device."""
    def __init__(self):
        self.cache = OrderedDict()

    @staticmethod
    def _prepare(device, spec):
        from PySide6.QtOpenGL import QOpenGLTexture as Texture
        from shiboken6 import VoidPtr
        types, matrices, mix, data = compile_table(spec)
        texture = Texture(Texture.Target.Target2D)
        try:
            texture.setSize(data.shape[1], data.shape[0])
            texture.setFormat(Texture.TextureFormat.R8_UNorm)
            texture.allocateStorage(Texture.PixelFormat.Red, Texture.PixelType.UInt8)
            texture.setMinificationFilter(Texture.Filter.Nearest)
            texture.setMagnificationFilter(Texture.Filter.Nearest)
            texture.bind(6)
            device.gl.glTexSubImage2D(0x0DE1, 0, 0, 0, data.shape[1], data.shape[0], 0x1903, 0x1401,
                                      VoidPtr(data.ctypes.data, data.nbytes, False))
            device._check()
        except Exception:
            texture.destroy()
            raise
        return types, matrices, mix, texture

    def bind(self, device, loc, spec):
        gl = device.gl
        gl.glActiveTexture(0x84C6)
        if spec not in self.cache:
            if len(self.cache) >= 8:
                self.cache.popitem(last=False)[1][3].destroy()
            self.cache[spec] = self._prepare(device, spec)
        self.cache.move_to_end(spec)
        types, matrices, mix, texture = self.cache[spec]
        texture.bind(6)
        gl.glUniform4i(loc['effectKinds'], *types)
        gl.glUniform1i(loc['effectMix'], mix)
        for index, matrix in matrices.items():
            for row, values in enumerate(matrix):
                gl.glUniform3i(loc[f'mixer[{3*index+row}]'], *map(int, values))
        gl.glActiveTexture(0x84C0)

    def close(self):
        for _, _, _, texture in self.cache.values():
            texture.destroy()
        self.cache.clear()
