"""Face-local skin repair and tonal modelling for normalized display RGB.

These edits have no geometry component. Local statistics exclude protected
features, and illumination changes use the same increment on all channels.
Only the spot repair blends chroma towards nearby skin. Every face samples
the same original image, including in the overlap of two face crops.
"""
from __future__ import annotations

import math

import numpy as np

from .beauty import DETAIL_FIELDS
from .beauty_detail_temporal import Stabilizer, begin_detail_frame, reset_detail
from .face_detect import DetectedFace

# Bound the cost of coarse lighting and spot detection on close-ups. Pores
# and the final protection stencil always use the input's native resolution.
_ANALYSIS_LIMIT = 512


def combine_bilateral_strength(overall: float, side: float, *, deadzone: float = 0.001) -> float:
    """Clean-room balanced blending of global + left/right facial feature controls."""
    g = 0.0 if abs(float(overall)) < deadzone else float(overall)
    s = 0.0 if abs(float(side)) < deadzone else float(side)
    if g != 0.0 and s != 0.0:
        return 0.5 * g + 0.5 * s
    return g + s


def _ramp(value, low, high):
    if np.ndim(value) == 0:
        t = min(1., max(0., (float(value) - low) / (high - low)))
        return np.float32(t * t * (3. - 2. * t))
    t = np.subtract(value, np.float32(low), dtype=np.float32)
    t *= np.float32(1. / (high - low))
    np.clip(t, np.float32(0.), np.float32(1.), out=t)
    t2 = t * t
    t *= np.float32(-2.)
    t += np.float32(3.)
    t *= t2
    return t


def _lobe(u, v, x, y, rx, ry):
    """Compact soft support in the rolled eye/mouth coordinate system."""
    du = (u - np.float32(x)) * np.float32(1. / rx)
    dv = (v - np.float32(y)) * np.float32(1. / ry)
    r = np.float32(1.) - (du * du + dv * dv)
    np.maximum(r, np.float32(0.), out=r)
    r *= r
    return r


class _Pose:
    """Pixels in units of eye separation and eye-to-mouth depth."""

    def __init__(self, face):
        ax, ay = face.right_eye
        bx, by = face.left_eye
        if not all(math.isfinite(v) for v in (face.cx, face.cy, face.w, face.h, ax, ay, bx, by,
                                              *face.nose, *face.left_mouth, *face.right_mouth)):
            raise ValueError('Non-finite face landmarks')
        self.ox, self.oy = (ax + bx) * .5, (ay + by) * .5
        self.span = math.hypot(bx - ax, by - ay)
        if self.span < max(3., face.w * .10):
            raise ValueError('Unreliable face axis')
        self.ux, self.uy = (bx - ax) / self.span, (by - ay) / self.span
        self.vx, self.vy = -self.uy, self.ux
        mx = .5 * (face.right_mouth[0] + face.left_mouth[0])
        my = .5 * (face.right_mouth[1] + face.left_mouth[1])
        self.depth = (mx - self.ox) * self.vx + (my - self.oy) * self.vy
        if self.depth < 0:
            self.depth = -self.depth
            self.vx, self.vy = -self.vx, -self.vy
        if not (max(3., face.h * .13) <= self.depth <= max(face.h, face.w)
                and self.span <= max(face.w, face.h)):
            raise ValueError('Unreliable mouth position')
        self.nose_x, self.nose_y = self.coordinates(*face.nose)
        self.mouths = [self.coordinates(*pt) for pt in (face.right_mouth, face.left_mouth)]
        if not (-.85 < self.nose_x < .85 and -.1 < self.nose_y < 1.25):
            raise ValueError('Unreliable nose position')
        self.rx, self.ry = face.w * .53, face.h * .54
        self.cx, self.cy = face.cx, face.cy

    def coordinates(self, x, y):
        dx, dy = x - self.ox, y - self.oy
        return ((self.ux * dx + self.uy * dy) / self.span,
                (self.vx * dx + self.vy * dy) / self.depth)

    def bounds(self, w, h):
        dx = math.hypot(self.ux * self.rx, self.vx * self.ry)
        dy = math.hypot(self.uy * self.rx, self.vy * self.ry)
        return (max(0, math.floor(self.cx - dx)), max(0, math.floor(self.cy - dy)),
                min(w, math.ceil(self.cx + dx)), min(h, math.ceil(self.cy + dy)))

    def support(self, x, y):
        dx, dy = x - np.float32(self.cx), y - np.float32(self.cy)
        u = (np.float32(self.ux) * dx + np.float32(self.uy) * dy) * np.float32(1. / self.rx)
        v = (np.float32(self.vx) * dx + np.float32(self.vy) * dy) * np.float32(1. / self.ry)
        r2 = u * u
        r2 += v * v
        _ramp_inplace(r2, .58, 1.)
        r2 *= np.float32(-1.)
        r2 += np.float32(1.)
        return r2


def _relief(pose, u, v, base, shadow, strengths):
    """Shape a soft light field. Do not blur the eyes or deform the jaw."""
    bags, trough, smile, forehead, cheek, chin, socket = strengths
    relief = np.zeros_like(base)
    light = 4. * base * (1. - base)
    # A soft local lift in the midtones, with more weight in actual hollows.
    hollow = np.clip(shadow, 0., .135)
    fill = light * .055 + hollow * .27
    nose_x = pose.nose_x
    if forehead:
        relief += forehead * _lobe(u, v, .3 * nose_x, -.46, .84, .45) * fill
    if chin:
        centre = .5 * (pose.mouths[0][0] + pose.mouths[1][0])
        relief += chin * _lobe(u, v, centre, 1.32, .54, .33) * fill

    for side, (mouth_x, mouth_y) in zip((-1., 1.), pose.mouths):
        # A turning nose approaches the far eye: narrow and attenuate that
        # side rather than painting the far cheek onto the background.
        confidence = min(1., max(0., (.53 - side * nose_x) / .37))
        if confidence == 0.:
            continue
        width = .65 + .35 * confidence
        eye_x = .5 * side
        if bags:
            area = _lobe(u, v, eye_x, .255, .42 * width, .205)
            # Attenuate the light ridge as well as the shadow underneath.
            relief += bags * confidence * area * (.012 * light + .59 * np.clip(shadow, -.09, .14))
        if trough:
            start = .26 * side
            line = .215 + side * (u - start) * .42
            area = _lobe(u, v, .37 * side, line, .29 * width, .127)
            relief += trough * confidence * area * (.02 * light + .74 * hollow)
        if smile:
            # Curve from each nose wing to just outside its mouth corner.
            start = min(.68, max(.38, pose.nose_y))
            t = np.clip((v - start) / max(.24, mouth_y + .18 - start), 0., 1.)
            bend = 4. * t * (1. - t)
            x = (nose_x + side * .16 * width) * (1. - t) + (mouth_x + side * .13 * width) * t
            x += side * .08 * width * bend
            ribbon = np.maximum(0., 1. - ((u - x) / (.135 * width)) ** 2) ** 2
            relief += smile * confidence * ribbon * bend * (.009 * light + .76 * hollow)
        if cheek:
            centre = .5 * (eye_x + mouth_x) + side * .23 * width
            area = _lobe(u, v, centre, .515, .47 * width, .36)
            relief += cheek * confidence * area * fill
        if socket:
            area = _lobe(u, v, eye_x + side * .035, -.05, .53 * width, .38)
            relief += socket * confidence * area * (.046 * light + .45 * hollow)
    return relief


def _ramp_inplace(buf, low, high):
    """Smoothstep in-place on a float32 scratch buffer to avoid extra 4K allocations."""
    buf -= np.float32(low)
    buf *= np.float32(1. / (high - low))
    np.clip(buf, np.float32(0.), np.float32(1.), out=buf)
    t2 = buf * buf
    buf *= np.float32(-2.)
    buf += np.float32(3.)
    buf *= t2
    return buf


def _pore_delta(y, gate, span, fine):
    import cv2
    size = 2 * min(4, max(1, round(span * .007))) + 1
    if size != 3 or fine is None:
        mass = cv2.blur(gate, (size, size))
        np.maximum(mass, np.float32(1e-5), out=mass)
        fine = cv2.blur(y * gate, (size, size))
        fine /= mass
    diff = fine - y
    diff[np.abs(diff) < np.float32(1e-6)] = np.float32(0.)
    # Strong lines retain contrast, faint high frequencies are reduced.
    inv_sig = np.float32(1. / .068)
    level = diff * inv_sig
    level *= level
    level *= level
    level += np.float32(1.)
    diff *= np.float32(.52)
    diff /= level
    return diff


def _guard_occluders(gate, channels):
    """Back off at unreliable skin samples before any neighbourhood filtering.

    Soft transitions reduce flicker on antialiased glasses rims. Bright
    *warm* skin can still be de-oiled. RGB alone cannot identify a clear
    lens or a skin-coloured object, so explicit protection takes precedence.
    """
    r, g, b = channels
    other = np.maximum(g, b)
    high = np.maximum(r, other)
    low = np.minimum(g, b)
    np.minimum(r, low, out=low)
    spread = high - low

    # Near-neutral, almost white glints or almost black spectacle rims.
    # Reuse contiguous plane scratch buffers in-place for AVX speed.
    neutral = spread.copy()
    _ramp_inplace(neutral, .035, .12)
    neutral *= np.float32(-1.)
    neutral += np.float32(1.)

    _ramp_inplace(low, .80, .93)
    _ramp_inplace(high, .13, .24)
    high *= np.float32(-1.)
    high += np.float32(1.)
    np.maximum(low, high, out=low)
    neutral *= low  # neutral * extremes

    # A softened face mask can extend across a coloured occluding prop.
    other -= r
    _ramp_inplace(other, .03, .115)
    _ramp_inplace(spread, .55, .69)
    np.maximum(other, spread, out=other)
    np.maximum(other, neutral, out=other)
    other *= np.float32(-1.)
    other += np.float32(1.)
    gate *= other


def _local_detail(rgb, gate, pose, x0, y0, values, *, analysis_limit=_ANALYSIS_LIMIT):
    import cv2
    oil, repair, pore = values[:3]
    height, width = gate.shape
    scale = min(1., analysis_limit / max(width, height))
    w = max(1, round(width * scale))
    h = max(1, round(height * scale))
    x = x0 + (np.arange(w, dtype=np.float32)[None, :] + np.float32(.5)) * np.float32(width / w) - np.float32(.5)
    y = y0 + (np.arange(h, dtype=np.float32)[:, None] + np.float32(.5)) * np.float32(height / h) - np.float32(.5)
    oval = pose.support(x, y)
    # Work in contiguous planes so NumPy ufuncs vectorize cleanly.
    channels = cv2.split(rgb)
    _guard_occluders(gate, channels)
    if scale < 1.:
        # Keep excluded colors out of the analysis even at subpixel edges.
        small_gate = cv2.resize(gate, (w, h), interpolation=cv2.INTER_AREA)
        small_mass = np.maximum(small_gate, np.float32(1e-5))
        small_rgb = cv2.resize(rgb * gate[..., None], (w, h), interpolation=cv2.INTER_AREA)
        small_rgb /= small_mass[..., None]
        gate *= cv2.resize(oval, (width, height))
        weight = small_gate * oval
    else:
        gate *= oval
        weight = gate
        small_rgb = rgb

    luma = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    delta = np.zeros_like(luma)
    tint = fine = None
    if oil or repair or any(values[3:]):
        radius = max(2, round(pose.span * scale * .14))
        kernel = (radius * 2 + 1,) * 2
        density = cv2.blur(weight, kernel)
        mass = np.maximum(density, np.float32(1e-5))
        luma_w = luma * weight
        base = cv2.blur(luma_w, kernel)
        base /= mass
        diff = base - luma
        if oil:
            # Clean-room 3-band multi-scale specular shine attenuation:
            # combines fine hotspot peak, medium oil patch, and broad diffuse reference
            # so oily glare softens cleanly without flattening natural facial shading.
            fine_r = max(1, radius // 2)
            broad_r = min(max(radius * 2, radius + 2), max(w, h))
            k_fine = (fine_r * 2 + 1,) * 2
            k_broad = (broad_r * 2 + 1,) * 2
            base_fine = cv2.blur(luma_w, k_fine) / np.maximum(cv2.blur(weight, k_fine), np.float32(1e-5))
            base_broad = cv2.blur(luma_w, k_broad) / np.maximum(cv2.blur(weight, k_broad), np.float32(1e-5))
            peak_fine = np.maximum(np.float32(0.), luma - base_fine - np.float32(.010))
            peak_med = np.maximum(np.float32(0.), -diff - np.float32(.012))
            peak_broad = np.maximum(np.float32(0.), luma - base_broad - np.float32(.018))
            # Limit the full-strength correction to .164 of display RGB.
            # Diffuse glare should retain headroom over surrounding skin.
            glare = np.minimum(
                np.float32(.20),
                np.float32(.45) * peak_med + np.float32(.35) * peak_fine + np.float32(.20) * peak_broad,
            )
            delta -= np.float32(oil * .82) * glare * _ramp(luma, .42, .84)
        if repair:
            # A compact red or dark outlier against low-variance skin.
            # A broad color boundary instead gives high local variance.
            # Fuse 3-channel box blur into one SIMD-vectorized OpenCV call.
            blurred_rgb = cv2.blur(small_rgb * weight[..., None], kernel)
            blurred_rgb /= mass[..., None]
            blurred_rgb -= small_rgb
            redness = np.float32(.5) * (blurred_rgb[..., 1] + blurred_rgb[..., 2]) - blurred_rgb[..., 0]
            spot = np.maximum(_ramp(diff, .035, .14), _ramp(redness, .035, .16))
            variance = cv2.blur(luma_w * luma, kernel)
            variance /= mass
            variance -= base * base
            np.maximum(variance, np.float32(0.), out=variance)
            trust = _ramp(density, .12, .52) / (np.float32(1.) + np.float32(220.) * variance)
            confidence = np.float32(repair * .86) * spot * trust
            np.clip(blurred_rgb, np.float32(-.21), np.float32(.21), out=blurred_rgb)
            blurred_rgb *= confidence[..., None]
            tint = cv2.split(blurred_rgb)
        if any(values[3:]):
            u, v = pose.coordinates(x, y)
            fine = cv2.blur(luma_w, (3, 3))
            fine /= np.maximum(cv2.blur(weight, (3, 3)), np.float32(1e-5))
            delta += _relief(pose, u, v, base, base - fine, values[3:])
    if scale < 1.:
        delta = cv2.resize(delta, (width, height))
    native_y = luma if scale == 1. else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if pore:
        delta += np.float32(pore) * _pore_delta(native_y, gate, pose.span, fine if scale == 1. else None)
    if tint is not None:
        for channel, edit in zip(channels, tint):
            if scale < 1.:
                edit = cv2.resize(edit, (width, height))
            channel += edit * gate
            np.clip(channel, np.float32(0.), np.float32(1.), out=channel)
    # Move all three channels by the same bounded amount. No RGB clipping
    # or hue shifts on saturated highlights, shadows or warm skin tones.
    change = delta * gate
    r, g, b = channels
    hi = np.maximum(np.maximum(r, g), b)
    lo = np.minimum(np.minimum(r, g), b)
    np.minimum(change, np.float32(1.) - hi, out=change)
    np.maximum(change, -lo, out=change)
    for channel in channels:
        channel += change
    return cv2.merge(channels), native_y


def apply_detail(rgb, settings, faces: tuple[DetectedFace, ...], protected_skin, masks, *,
                 tracker=None, canvas=None, in_place=False, analysis_limit=_ANALYSIS_LIMIT):
    """Return an independent RGB float32 frame. Faces must already be selected.

    A zero skin confidence or protected eye/brow/lip is never overwritten.
    The function does not synthesize a face when the detector loses tracking.
    """
    dx,dy,shape,absolute = canvas if canvas is not None else (0,0,rgb.shape,faces)
    temporal = Stabilizer(tracker, settings, shape, absolute) if tracker is not None else None
    if (in_place and len(faces) <= 1 and isinstance(rgb, np.ndarray)
            and rgb.dtype == np.float32 and rgb.flags.c_contiguous and rgb.flags.writeable):
        out = rgb
    else:
        out = np.array(rgb, dtype=np.float32, order='C', copy=True)
    if out.ndim != 3 or out.shape[2] != 3:
        raise ValueError('Expected a three-channel RGB image')
    master = float(settings.master_strength)
    values = tuple(float(getattr(settings, field, 0.)) * master for field in DETAIL_FIELDS)
    if not faces or not getattr(settings, 'enabled', True) or not any(values):
        return out
    if protected_skin.shape != out.shape[:2]:
        raise ValueError('Skin mask dimensions do not match the image')
    h, w = out.shape[:2]
    covered = []
    for face,reference in zip(faces,absolute,strict=True):
        # The legacy skin-centroid fallback carries score 0. A shirt or wall
        # with a skin-like hue should not receive facial feature corrections.
        if face.w < 8 or face.h < 10 or not (0. < face.score <= 1.):
            continue
        try:
            pose = _Pose(face)
            x0, y0, x1, y1 = pose.bounds(w, h)
        except (ValueError, OverflowError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        area = np.s_[y0:y1, x0:x1]
        gate = np.clip(protected_skin[area], np.float32(0.), np.float32(1.)).astype(np.float32, copy=False)
        if 'face_oval' in masks:
            gate *= _ramp(masks['face_oval'][area], .22, .74)
        protect = np.zeros_like(gate)
        for name in ('protected', 'eyes', 'brows', 'mouth', 'inner_mouth', 'iris',
                     'occlusion', 'accessories', 'glasses', 'hair'):
            if name in masks:
                np.maximum(protect, masks[name][area], out=protect)
        _ramp_inplace(protect, .18, .55)
        protect *= np.float32(-1.)
        protect += np.float32(1.)
        gate *= protect
        if not np.any(gate):
            continue
        src = np.asarray(rgb[area], dtype=np.float32)
        result, native_y = _local_detail(src, gate, pose, x0, y0, values, analysis_limit=analysis_limit)
        if temporal is not None:
            world = _Pose(reference) if canvas is not None else pose
            temporal.filter(face.index,world,(x0+dx,y0+dy),src,result,gate,luma=native_y)
        if any(x0 < r and l < x1 and y0 < b and t < y1 for l, t, r, b in covered):
            # Competing face detections may overlap. Select the stronger edit,
            # never stack the same adjustment two or more times.
            replace = (np.max(np.abs(result - src), axis=2)
                       > np.max(np.abs(out[area] - src), axis=2))
            np.copyto(out[area], result, where=replace[..., None])
        else:
            out[area] = result
        covered.append((x0, y0, x1, y1))
    if temporal is not None:
        temporal.finish()
    return out
