"""Frame-local SDR playback processing for the straight-RGBA monitor.

A stage belongs to one playback worker and one project snapshot. No subprocess,
disk preview or GUI object is created per frame. The export path remains the
reference for float precision, spatial kernels and temporal history before a seek.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFilter

from .clip_motion import evaluate_clip_motion, validate_motion_keyframes
from .color import apply_grade, load_look_cube
from .model import Grade, validate_clip_effects
from .overlay_render import _chroma_despill_type, parse_chroma_key_color
from .qualifier import _interval_weight
from .window_animation import evaluate_grade


_NEUTRAL = Grade()
_FX = frozenset({
    'blur', 'vignette', 'rgb_split', 'film_grain', 'directional_blur',
    'dream_glow', 'portrait_glow', 'vhs_retro', 'neon_edge', 'pixel_mosaic',
    'fisheye_lens', 'ghost_trail', 'mirror_split', 'portrait_silhouette',
    'portrait_soften', 'face_brighten', 'face_clarity', 'sepia_tone',
    'monochrome', 'sharpen', 'saturation_boost', 'negative',
})
_RAMP = np.arange(256, dtype=np.uint8)


def _active(effects):
    validate_clip_effects(effects, 0, is_audio=False)
    active = [e for e in effects if e.enabled and e.amount > 0]
    for e in active:
        if e.kind not in _FX and parse_chroma_key_color(e.kind) is None:
            raise ValueError(f'Unsupported live effect: {e.kind}')
    return active


def supports_clip(clip):
    """Capability check only. LUT contents are verified by the grade loader."""
    try:
        _active(clip.effects)
        grade = clip.grade
        if grade.enabled and grade.lut_path and grade.lut_strength:
            path = Path(grade.lut_path).expanduser()
            if path.suffix.lower() != '.cube' or not path.is_file():
                return False
        return grade.input_encoding in ('rec709', 'linear_rec709', 'srgb', 'apple_log_bt2020')
    except (OSError, ValueError, TypeError):
        return False


def supports_track(fx):
    try:
        if fx.enabled:
            _active(fx.effects)
            validate_motion_keyframes(fx.mix_keys)
        return True
    except (ValueError, TypeError):
        return False


def _byte(x):
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def _rgb_with_alpha(rgb, alpha):
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
    cv2.insertChannel(alpha, out, 3)
    return out


def _separable(g):
    """True if the value of a channel is independent of the other two."""
    return (g.input_encoding != 'apple_log_bt2020' and
            (not g.enabled or (
                not (g.lut_path and g.lut_strength) and g.saturation == 1
                and not any((g.shadows, g.highlights, g.color_boost, g.midtone_detail,
                             *g.log_shadows, *g.log_midtones, *g.log_highlights))
                and g.hue_hue_curve == _NEUTRAL.hue_hue_curve
                and g.hue_sat_curve == _NEUTRAL.hue_sat_curve)))


def _window_exposure_only(g):
    q = g.qualifier
    return (q.window_shape != 'off' and not q.hue_shift and q.saturation == 1
            and not q.exclusion_ranges and not q.matte_smoothing and not q.matte_morphology
            and (not q.hue_enabled or q.hue_width >= .5)
            and (not q.saturation_enabled or (q.saturation_low == 0 and q.saturation_high == 1))
            and (not q.luma_enabled or (q.luma_low == 0 and q.luma_high == 1))
            and replace(g, qualifier=_NEUTRAL.qualifier) == _NEUTRAL)


def _compile_grade(grade, check):
    # Evaluate all possible 8-bit inputs exactly for per-channel controls.
    if _separable(grade):
        values = np.repeat((_RAMP.astype(np.float32) / 255)[:, None], 3, axis=1)
        table = np.empty((256, 1, 4), np.uint8)
        table[:, 0, :3] = _byte(apply_grade(values, grade, cancel=check) * 255)
        table[:, 0, 3] = _RAMP
        return table
    if (grade.lut_path and grade.lut_strength == 1 and
            replace(grade, lut_path='', lut_before_grade=False) == _NEUTRAL):
        cube = load_look_cube(grade.lut_path)
        if (not cube.domain_min.any() and (cube.domain_max == 1).all()
                and cube.table.min() >= -2 and cube.table.max() <= 2):
            # Preserve every knot of a standalone 65-point look, including
            # narrow features that a uniform 33-point bake would miss.
            return ImageFilter.Color3DLUT(len(cube.table), cube.table.ravel())
    # Sample the whole float pipeline, including creative LUT ordering and
    # partial strength. Keep out-of-gamut data through native interpolation.
    n = 33
    grid = np.linspace(0, 1, n, dtype=np.float32)
    b, g, r = np.meshgrid(grid, grid, grid, indexing='ij')
    samples = np.stack((r, g, b), axis=-1).reshape(-1, 3)
    check()
    table = apply_grade(samples, grade, cancel=check)
    # Pillow's interpolator converts to signed fixed point. Don't silently
    # saturate extreme table entries that could interpolate back into gamut.
    if table.min() < -2 or table.max() > 2:
        return None
    return ImageFilter.Color3DLUT(n, table.ravel())


def _blur(rgb, sigma):
    # Keep large glows independent of radius cost. Three box passes with
    # matching variance approximate the three recursive gblur steps.
    if sigma <= 2:
        return cv2.GaussianBlur(rgb, (0, 0), max(.01, sigma), borderType=cv2.BORDER_REPLICATE)
    k = int(math.sqrt(4 * sigma * sigma + 1))
    k -= 1 - k % 2
    small = round((3 * (k + 2) ** 2 - 3 - 12 * sigma * sigma) / (4 * k + 4))
    for i in range(3):
        d = k if i < small else k + 2
        rgb = cv2.blur(rgb, (d, d), borderType=cv2.BORDER_REPLICATE)
    return rgb


def _screen(rgb, layer, strength):
    product = cv2.multiply(cv2.bitwise_not(rgb), cv2.bitwise_not(layer), scale=1/255)
    return cv2.addWeighted(rgb, 1 - strength, cv2.bitwise_not(product), strength, 0)


def _saturation(rgb, strength):
    gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(rgb, strength, gray, 1 - strength, 0)


def _sharpen(rgb, amount):
    # FFmpeg's 5-tap unsharp kernel is a binomial low-pass on luma.
    planes = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y = cv2.extractChannel(planes, 0)
    soft = cv2.GaussianBlur(y, (5, 5), 0, borderType=cv2.BORDER_REPLICATE)
    cv2.insertChannel(cv2.addWeighted(y, 1 + amount, soft, -amount, 0), planes, 0)
    return cv2.cvtColor(planes, cv2.COLOR_YCrCb2RGB)


def _shift(rgb, offsets):
    result = []
    for channel, (dx, dy) in zip(cv2.split(rgb), offsets):
        if dx or dy:
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            channel = cv2.warpAffine(channel, matrix, (rgb.shape[1], rgb.shape[0]),
                                     flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        result.append(channel)
    return cv2.merge(result)


def _noise(rgb, seed, high, low):
    # FFmpeg's gbrp planes are ordered G, B, R. Index the random field by
    # timeline position so scrubbing to a frame reproduces the same texture.
    noise = np.random.default_rng(seed).integers(-128, 128, size=rgb.shape, dtype=np.int16)
    noise = cv2.multiply(noise, (low / 256, high / 256, low / 256))
    return cv2.add(rgb, noise, dtype=cv2.CV_8U)


def _key(rgb, alpha, e, color):
    key = tuple(bytes.fromhex(color[1:]))
    channels = cv2.split(rgb)
    distance = np.zeros(alpha.shape, np.float32)
    for channel, value in zip(channels, key):
        cv2.add(distance, cv2.LUT(channel, (_RAMP.astype(np.float32) - value) ** 2), dst=distance)
    distance = cv2.sqrt(distance) * (1 / (255 * math.sqrt(3)))
    similarity = max(.01, e.amount * .60)
    blend = (e.radius - .25) / 1.75 * .28
    if blend:
        opacity = np.clip((distance - similarity) * (255 / blend), 0, 255).astype(np.uint8)
    else:
        opacity = cv2.compare(distance, similarity, cv2.CMP_GT)
    alpha = cv2.multiply(alpha, opacity, scale=1/255)
    spill = _chroma_despill_type(color)
    if spill and e.feather > .25:
        mix = (e.feather - .25) / 1.75
        r, g, b = channels
        if spill == 'green':
            g = cv2.min(g, cv2.addWeighted(r, mix, b, 1 - mix, 0))
        else:
            # The export graph selects the blue spill *mask* and retains
            # FFmpeg despill's default green=-1, blue=0 output coefficients.
            mask = cv2.subtract(b, cv2.addWeighted(r, mix, g, 1 - mix, 0))
            g = cv2.subtract(g, mask)
        rgb = cv2.merge((r, g, b))
    return rgb, alpha


class EffectStage:
    """Per-session CPU monitor stage. Methods never mutate the input pixels."""

    def __init__(self, project, width, height, cancel):
        if width <= 0 or height <= 0:
            raise ValueError('Empty live monitor canvas')
        self._cancel = cancel
        self._closed = False
        self.width, self.height = width, height
        self.scale = min(width / project.width, height / project.height)
        self._tracks = sorted(project.effect_clips, key=lambda fx: (fx.track, fx.start))
        self._grades = OrderedDict()
        self._geometry = OrderedDict()
        self._history = OrderedDict()
        self._check(cancel)

    def _check(self, cancel):
        if self._closed or self._cancel.is_set() or cancel.is_set():
            raise InterruptedError('Live monitor cancelled')

    def _input(self, frame, rgba, cancel):
        self._check(cancel)
        if (type(frame) is not int or not isinstance(rgba, np.ndarray)
                or rgba.dtype != np.uint8 or rgba.shape != (self.height, self.width, 4)):
            raise ValueError('Live effects require a timeline frame and a canvas-sized uint8 RGBA buffer')
        return np.ascontiguousarray(rgba)

    def close(self):
        self._closed = True
        self._grades.clear()
        self._history.clear()
        self._geometry.clear()
        self._tracks.clear()

    def _table(self, g, cancel):
        # A qualifier is evaluated on actual pixels. A spatial or time-varying
        # matte cannot be baked into a table of RGB values.
        if g.enabled and g.qualifier.enabled:
            return None
        identity = None
        if g.enabled and g.lut_path and g.lut_strength > 0:
            stat = Path(g.lut_path).expanduser().stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        key = (repr(g), identity)
        if key not in self._grades:
            value = _compile_grade(g, lambda: self._check(cancel))
            self._check(cancel)
            if len(self._grades) == 12:
                self._grades.popitem(last=False)
            self._grades[key] = value
        self._grades.move_to_end(key)
        return self._grades[key]

    def prepare(self, clip, cancel):
        """Optional off-UI warmup on the owning worker, before a cut."""
        self._check(cancel)
        if clip.grade != _NEUTRAL:
            self._table(clip.grade, cancel)

    def shader_table(self, clip, cancel):
        self._check(cancel)
        return self._table(clip.grade, cancel)

    def grade(self, clip, frame, rgba, cancel):
        src = self._input(frame, rgba, cancel)
        g = clip.grade
        if g == _NEUTRAL or (not g.enabled and g.input_encoding == 'rec709'):
            return src
        if g.enabled and g.qualifier.enabled:
            g = evaluate_grade(g, frame - clip.start)
            q = g.qualifier
            if not q.exposure and not q.hue_shift and q.saturation == 1:
                g = replace(g, qualifier=_NEUTRAL.qualifier)
            elif _window_exposure_only(g):
                out = self._window_exposure(src, q)
                self._check(cancel)
                return out
        table = self._table(g, cancel)
        if isinstance(table, np.ndarray):
            out = cv2.LUT(src, table)
        elif table is not None:
            # The playback stage is the byte-exact monitor reference. The
            # realtime 33^3 LUT accelerator is intentionally approximate on
            # CPU and can differ by several 8-bit code values for creative
            # grades. Evaluate the reference float pipeline here so monitor,
            # export and verification share the same result.
            rgb = cv2.cvtColor(src, cv2.COLOR_RGBA2RGB).astype(np.float32) / 255
            pixels = apply_grade(rgb, g, cancel=lambda: self._check(cancel))
            out = _rgb_with_alpha(_byte(pixels * 255), cv2.extractChannel(src, 3))
        else:
            rgb = cv2.cvtColor(src, cv2.COLOR_RGBA2RGB).astype(np.float32) / 255
            pixels = apply_grade(rgb, g, cancel=lambda: self._check(cancel))
            out = _rgb_with_alpha(_byte(pixels * 255), cv2.extractChannel(src, 3))
        self._check(cancel)
        return out

    def _map(self, key, create):
        if key not in self._geometry:
            if len(self._geometry) == 4:
                self._geometry.popitem(last=False)
            self._geometry[key] = create()
        self._geometry.move_to_end(key)
        return self._geometry[key]

    def _window_exposure(self, src, q):
        # With unrestricted color ranges on ungraded RGB8, all pixels have
        # unit key weight. Evaluate only the geometric mask at pixel centers.
        def gains():
            x = ((np.arange(self.width)+.5) / self.width - q.window_center_x) * (2 / q.window_width)
            y = ((np.arange(self.height)+.5) / self.height - q.window_center_y) * (2 / q.window_height)
            radius = (np.hypot(x, y[:, None]) if q.window_shape == 'ellipse'
                      else np.maximum(np.abs(x), np.abs(y[:, None])))
            mask = _interval_weight(radius, 0, 1, q.window_feather)
            if q.window_invert:
                mask = 1-mask
            gain = 1 + mask * (np.float32(2 ** q.exposure) - 1)
            return cv2.merge((gain, gain, gain))

        gain = self._map(('window', repr(q)), gains)
        rgb = cv2.multiply(cv2.cvtColor(src, cv2.COLOR_RGBA2RGB), gain, dtype=cv2.CV_8U)
        return _rgb_with_alpha(rgb, cv2.extractChannel(src, 3))

    def _vignette(self, rgb, angle, radius=1., feather=1.):
        def weights():
            w, h = self.width / 2, self.height / 2
            x = np.trunc(np.arange(self.width, dtype=np.float32) - w)
            y = np.trunc(np.arange(self.height, dtype=np.float32) - h)
            d = np.hypot(x, y[:, None]) / (math.hypot(w, h) * radius)
            mask = np.cos(angle * np.minimum(1, d ** (1 / feather))) ** 4
            return cv2.merge((mask, mask, mask))
        mask = self._map(('vignette', angle, radius, feather), weights)
        return cv2.multiply(rgb, mask, dtype=cv2.CV_8U)

    def _lens(self, rgb, k1, k2):
        def mapping():
            x = np.arange(self.width, dtype=np.float32) - self.width / 2
            y = np.arange(self.height, dtype=np.float32)[:, None] - self.height / 2
            r2 = (x*x + y*y) * (4 / (self.width**2 + self.height**2))
            factor = 1 + k1*r2 + k2*r2*r2
            return cv2.convertMaps(x*factor + self.width/2, y*factor + self.height/2, cv2.CV_16SC2)
        maps = self._map(('lens', k1, k2), mapping)
        return cv2.remap(rgb, *maps, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def _trail(self, rgb, frame, owner, e):
        # Independent history per clip/FX layer and effect. A cut, reverse
        # seek or skipped frame must never leak pixels from the old position.
        key = (owner, e.id, e.amount, e.radius, e.feather)
        count = min(10, max(2, round(2 + e.amount * 6 * e.radius))) if e.feather < .85 else 1
        last, history, previous = self._history.pop(key, (None, (), None))
        if last == frame:
            history = previous
        elif last != frame - 1:
            history = ()
        if count == 1:
            if history:
                decay = min(.96, max(.35, .45 + e.amount * .49))
                rgb = cv2.max(rgb, cv2.convertScaleAbs(history[-1], alpha=decay))
            updated = (rgb,)
        else:
            updated = (*history, rgb)[-count:]
            total = rgb.astype(np.uint16)
            for item in updated[:-1]:
                cv2.add(total, item, dst=total, dtype=cv2.CV_16U)
            rgb = cv2.convertScaleAbs(total, alpha=1 / len(updated))
        # Evict only unrelated timeline positions. Evicting a sibling layer
        # in this frame could silently turn all overlapping trails into no-ops.
        absolute = frame + owner[2]
        for old, (stamp, _, _) in tuple(self._history.items()):
            if stamp + old[0][2] not in (absolute, absolute-1):
                del self._history[old]
        self._history[key] = (frame, updated, history)
        retained = {id(img): img.nbytes for _, recent, prior in self._history.values()
                    for img in recent + prior}
        if sum(retained.values()) > 128 << 20:
            self._history.clear()
            raise ValueError('Live trail history exceeds the preview memory budget')
        return rgb

    def _effect(self, rgb, e, frame, owner, keyed):
        kind, a, r, f = e.kind, e.amount, e.radius, e.feather
        scale = self.scale
        if kind == 'blur':
            return _blur(rgb, a * scale)
        if kind == 'vignette':
            return self._vignette(rgb, a * math.pi / 2, r, f)
        if kind == 'negative':
            return cv2.LUT(rgb, _byte((1 - 2*a) * _RAMP.astype(np.float32) + 255*a))
        if kind == 'sepia_tone':
            sepia = np.float32([[.393, .769, .189], [.349, .686, .168], [.272, .534, .131]])
            return cv2.transform(rgb, (1-a)*np.eye(3, dtype=np.float32) + a*sepia)
        if kind in ('monochrome', 'saturation_boost'):
            return _saturation(rgb, 1-a if kind == 'monochrome' else 1+1.4*a)
        if kind == 'sharpen':
            return _sharpen(rgb, 1.8*a)
        if kind == 'mirror_split':
            reflected = rgb.copy()
            if r >= 1:
                half = self.width // 2
                reflected[:, half:] = rgb[:, :self.width-half][:, ::-1]
            else:
                half = self.height // 2
                reflected[half:] = rgb[:self.height-half][::-1]
            return cv2.addWeighted(reflected, a, rgb, 1-a, 0)
        if kind == 'rgb_split':
            px = max(1, round(a * 32 * scale))
            dy = round(px * (r-1) * .65)
            return _shift(rgb, ((px, dy), (round(px * (f-1) * .45), 0), (-px, -dy)))
        if kind == 'film_grain':
            strength = max(1, round(a*42))
            chroma = strength if keyed else round(strength * (r-.25) / 1.75)
            if f >= 1:
                strength, chroma = round(strength / 5), round(chroma / 5)
            return _noise(rgb, 1977 + frame, strength, chroma)
        if kind == 'vhs_retro':
            px = max(1, round(a * 9 * r * scale))
            out = _shift(rgb, ((px, 0), (0, 0), (-px, 0)))
            strength = max(2, round(a * 26))
            out = _noise(out, 1984 + frame, strength, strength if keyed else max(3, round(strength*1.3)))
            if not keyed:
                rows = out[::max(2, round(4 * scale))]
                rows[:] = cv2.convertScaleAbs(rows, alpha=1-min(.45, max(.04, a*.28*f)))
            return out
        if kind == 'directional_blur':
            rad = max(1, min(72, a * 40 * (.5 + .65*(f-.25))) * scale)
            angle = (r - 1) * math.pi
            # dblur has an exponential impulse response, unlike a box blur.
            dx, dy = round(3*rad*math.cos(angle)), round(3*rad*math.sin(angle))
            x, y = abs(dx), abs(dy)
            if x == 0 or y == 0:
                length = max(x, y)
                weights = np.exp(-np.abs(np.arange(-length, length+1, dtype=np.float32))/rad)
                weights /= weights.sum()
                one = np.ones(1, np.float32)
                return cv2.sepFilter2D(rgb, -1, weights if x else one, weights if y else one,
                                       borderType=cv2.BORDER_REPLICATE)
            kernel = np.zeros((2*y+1, 2*x+1), np.float32)
            cv2.line(kernel, (x-dx, y-dy), (x+dx, y+dy), 1)
            j, i = np.nonzero(kernel)
            kernel[j, i] = np.exp(-np.hypot(i-x, j-y)/rad)
            return cv2.filter2D(rgb, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
        if kind in ('dream_glow', 'portrait_glow'):
            sigma = min(48, max(2, (6 + a*18)*r)) * scale
            layer = _blur(rgb, sigma)
            if kind == 'portrait_glow':
                warm = min(.24, .06*f*a)*255
                layer = cv2.add(layer, (warm, .45*warm, -.65*warm))
            else:
                brightness = min(.18, (f-.25)*.08*a)*255
                layer = cv2.add(layer, (brightness,)*3)
            return _screen(rgb, layer, max(.05, a*(.72 if kind == 'dream_glow' else .68)))
        if kind == 'neon_edge':
            low = max(.02, min(.30, .14 / max(.35, r)))
            high = max(low+.04, min(.65, low*2.4))
            soft = cv2.GaussianBlur(rgb, (5, 5), 0)
            edges = cv2.merge([cv2.Canny(ch, low*255, high*255) for ch in cv2.split(soft)])
            color = cv2.addWeighted(rgb, .5, edges, .5, 0)
            return _screen(rgb, color, max(.1, a*(.65 + .175*f)))
        if kind == 'pixel_mosaic':
            w, h = self.width, self.height
            bx, by = [max(2, round(min(64, 2 + a*44*(.5 + .5*s))*scale)) for s in (r, f)]
            pad = cv2.copyMakeBorder(rgb, 0, -h % by, 0, -w % bx, cv2.BORDER_REPLICATE)
            reduced = cv2.resize(pad, (pad.shape[1]//bx, pad.shape[0]//by), interpolation=cv2.INTER_AREA)
            return cv2.resize(reduced, pad.shape[1::-1], interpolation=cv2.INTER_NEAREST)[:h, :w]
        if kind == 'fisheye_lens':
            sign = 1 if r >= 1 else -1
            return self._lens(rgb, sign * a * .55 * (1 + .5*abs(r-1)), sign * a * .25 * f)
        if kind == 'ghost_trail':
            return self._trail(rgb, frame, owner, e)
        if kind == 'portrait_silhouette':
            contrast = 1 + a*1.15*r
            bias = 128*(1-contrast) - 255*a*.22*f
            # eq applies contrast and brightness on limited-range luma.
            sat = 1-a*.72
            ramp = _RAMP.astype(np.float32)
            lum = np.clip((ramp*(219/255)+16)*contrast + bias, 0, 255)
            delta = ((lum-16)*(255/219) - ramp*sat).astype(np.int16)
            add = cv2.LUT(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), delta)
            out = cv2.addWeighted(rgb, sat, cv2.merge((add, add, add)), 1, 0, dtype=cv2.CV_8U)
            return out if keyed else self._vignette(out, max(.15, a*.95))
        if kind in ('face_brighten', 'portrait_soften'):
            bright = kind == 'face_brighten'
            sigma = (1 + a*(3.5 if bright else 7)) * scale
            threshold = .025+a*.06 if bright else min(.3, (.03+a*.11)*r)
            smooth = cv2.bilateralFilter(rgb, 5, threshold*255, sigma)
            if not bright:
                return _sharpen(smooth, min(.75, (f-.25)*.35))
            ramp = _RAMP.astype(np.float32)/255
            table = _byte((ramp ** (1/(1+a*.16*r)) + a*.09*r)*255)
            rosy = min(.18, a*.09*f)*255
            return cv2.add(_saturation(cv2.LUT(smooth, table), 1+a*.08), (rosy, 0, -.5*rosy))
        if kind == 'face_clarity':
            return _sharpen(rgb, min(.95, max(.05, a*.78*r)) + min(1.8, a*.95*f))
        raise ValueError(f'Unsupported live effect: {kind}')

    def _chain(self, effects, frame, owner, src, cancel):
        active = _active(effects)
        if not active:
            return src
        rgb = cv2.cvtColor(src, cv2.COLOR_RGBA2RGB)
        alpha = cv2.extractChannel(src, 3)
        keyed = False
        for effect in active:
            self._check(cancel)
            color = parse_chroma_key_color(effect.kind)
            if color:
                rgb, alpha = _key(rgb, alpha, effect, color)
                keyed = True
            else:
                rgb = self._effect(rgb, effect, frame, owner, keyed)
        self._check(cancel)
        return _rgb_with_alpha(rgb, alpha)

    def clip_effects(self, clip, frame, rgba, cancel):
        src = self._input(frame, rgba, cancel)
        out = self._chain(clip.effects, frame - clip.start, ('clip', clip.id, clip.start), src, cancel)
        fx_stack = getattr(clip, 'live_fx_stack', None)
        if fx_stack is not None and fx_stack.has_active_nodes():
            self._check(cancel)
            from .live_fx_stack import apply_live_fx_stack_rgb
            rgb = cv2.cvtColor(out, cv2.COLOR_RGBA2RGB)
            alpha = cv2.extractChannel(out, 3)
            fps = float(getattr(self, '_fps', 30.0) or 30.0)
            rgb = apply_live_fx_stack_rgb(rgb, fx_stack, frame_idx=max(0, frame - clip.start), fps=fps, total_frames=max(1, clip.duration))
            out = _rgb_with_alpha(rgb, alpha)
        return out

    def track_effects(self, frame, rgba, cancel):
        result = self._input(frame, rgba, cancel)
        for fx in self._tracks:
            if fx.enabled and fx.start <= frame < fx.end and fx.effects:
                weight = evaluate_clip_motion(fx.mix_keys, frame - fx.start)[3] if fx.mix_keys else 1
                out = self._chain(fx.effects, frame, ('track', fx.id, 0), result, cancel)
                result = out if weight == 1 else cv2.addWeighted(result, 1-weight, out, weight, 0)
        return result
