"""Deterministic, frame-indexed sticker composition shared by preview and export.

Transforms are evaluated in project frames. QPainter composites the 8-bit art
in source-over order, using a wider accumulator for 10-bit delivery. The
boundary exports straight RGBA to a lossless FFV1/BGRA stream. Blending uses
SDR code values. No asset name or user expression enters an FFmpeg filter.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import hmac
import math
from pathlib import Path
import re
from . import media_process as subprocess
import tempfile
import threading
import time

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from .media import ffmpeg_binary
from .vignette_shape import shaped_vignette_filter, validated_vignette_shape

MAX_CANVAS_PIXELS = 16_777_216


class OverlayRenderError(RuntimeError):
    pass


class OverlayRenderCancelled(OverlayRenderError):
    pass


def validate_canvas(project):
    """Refuse an excessive full-frame allocation before creating Qt/codec data."""
    if (type(project.width) is not int or type(project.height) is not int
            or project.width <= 0 or project.height <= 0
            or project.width * project.height > MAX_CANVAS_PIXELS):
        raise OverlayRenderError(
            'Sticker composition supports at most 16,777,216 canvas pixels. '
            'Choose a smaller project resolution, such as 3840 x 2160 UHD.')


@dataclass(frozen=True)
class OverlayPose:
    x: float
    y: float
    scale: float
    opacity: float
    local_frame: int


def evaluate_overlay(overlay, timeline_frame: int) -> OverlayPose | None:
    """Evaluate the half-open active interval and linearly interpolate keyframes.

    X/Y are the asset's top-left corner in project pixels, scale is uniform, and
    keyframe frame numbers are relative to overlay.start. Outside the keyframe
    interval the nearest endpoint is held. Integer frame selection avoids drift
    at 24, 30, and 30000/1001 fps alike.
    """
    if type(timeline_frame) is not int:
        raise OverlayRenderError('Overlay evaluation requires an integer project frame.')
    local = timeline_frame - overlay.start
    if not overlay.enabled or not 0 <= local < overlay.duration:
        return None
    points = overlay.keyframes
    if not points:
        raise OverlayRenderError('An overlay needs at least one keyframe.')
    right = bisect_right([point.frame for point in points], local)
    if right == 0:
        left = after = points[0]
    elif right == len(points):
        left = after = points[-1]
    else:
        left, after = points[right - 1], points[right]
    ratio = 0.0 if left.frame == after.frame else (local - left.frame) / (after.frame - left.frame)
    values = [float(getattr(left, name)) + ratio * (float(getattr(after, name)) - float(getattr(left, name)))
              for name in ('x', 'y', 'scale', 'opacity')]
    return OverlayPose(*values, local_frame=local)


def animation_frame(asset, local_frame: int) -> int:
    """Select animation frame; non-looping animations hold their final image."""
    index = local_frame // asset.frame_duration
    return index % len(asset.frames) if asset.loop else min(index, len(asset.frames) - 1)


class FrameImageCache:
    """Bound decoded image storage, even for a long sequence or many overlays."""
    def __init__(self, max_bytes=64 * 1024 * 1024, cancel=None, *, rgb16=False):
        self.rgb16 = rgb16
        self.max_bytes = max_bytes
        self.cancel = cancel
        self._images = OrderedDict()
        self._bytes = 0

    def get(self, path, expected_sha256=None):
        key = (str(path), expected_sha256 or '')
        if key in self._images:
            image = self._images.pop(key)
            self._images[key] = image
            return image
        from .sticker_assets import read_sticker_frame
        data = read_sticker_frame(Path(path), cancel=self.cancel)
        if expected_sha256 is not None and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_sha256):
            raise OverlayRenderError('Sticker frame changed after verification. Import the sticker again to approve new content.')
        image = QImage.fromData(data, 'PNG')
        if image.isNull():
            raise OverlayRenderError(f'Cannot decode verified sticker frame: {Path(path).name}')
        # Import straight RGBA64 for picture sequences. Qt's direct conversion
        # from an 8-bit PNG to premultiplied RGBA64 can darken opaque pixels
        # next to transparent ones. Let the painter premultiply on the canvas.
        image = image.convertToFormat(QImage.Format.Format_RGBA64 if self.rgb16 else
                                      QImage.Format.Format_ARGB32_Premultiplied)
        size = image.sizeInBytes()
        while self._images and self._bytes + size > self.max_bytes:
            _, removed = self._images.popitem(last=False)
            self._bytes -= removed.sizeInBytes()
        if size <= self.max_bytes:
            self._images[key] = image
            self._bytes += size
        return image


def compose_frame(project, timeline_frame: int, assets, image_cache=None, *, high_bit=False, rgb16=False) -> QImage:
    """Return one project-sized straight RGBA image, transparent outside stickers.

    ``assets`` maps overlay IDs to already verified StickerAsset records.
    Callers must not reuse a decoded-image cache across asset verification runs.
    """
    validate_canvas(project)
    image_cache = image_cache if image_cache is not None else FrameImageCache(rgb16=rgb16)
    # Qt's 8-bit scaled painter can truncate 25% opacity to 62/255.
    # Keep extra precision during blending, then round once into the same
    # straight RGBA8 sticker cache. Preview and 8-bit exports stay byte-stable.
    raster = (QImage.Format.Format_RGBA64_Premultiplied if high_bit or rgb16
              else QImage.Format.Format_ARGB32_Premultiplied)
    canvas = QImage(project.width, project.height, raster)
    if canvas.isNull():
        raise OverlayRenderError('Cannot allocate the overlay frame.')
    canvas.fill(0)
    painter = QPainter(canvas)
    try:
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        # Python's sort is stable: equal z_order values preserve project order.
        for overlay in sorted(project.overlays, key=lambda item: item.z_order):
            pose = evaluate_overlay(overlay, timeline_frame)
            if pose is None or pose.opacity <= 0:
                continue
            asset = assets[overlay.id]
            width, height = asset.width * pose.scale, asset.height * pose.scale
            if pose.x >= project.width or pose.y >= project.height or pose.x + width <= 0 or pose.y + height <= 0:
                continue
            index = animation_frame(asset, pose.local_frame)
            if len(asset.frame_sha256) != len(asset.frames):
                raise OverlayRenderError('Sticker frame identity is missing. Verify the asset before rendering.')
            source = image_cache.get(asset.frames[index], asset.frame_sha256[index])
            if source.width() != asset.width or source.height() != asset.height:
                raise OverlayRenderError('Sticker frame dimensions changed after verification.')
            painter.setOpacity(pose.opacity)
            painter.drawImage(QRectF(pose.x, pose.y, width, height), source)
    finally:
        painter.end()
    result = canvas.convertToFormat(QImage.Format.Format_RGBA64 if rgb16 else QImage.Format.Format_RGBA8888)
    if result.isNull():
        raise OverlayRenderError('Cannot convert the overlay frame.')
    return result


ALPHA_EFFECT_KINDS = ('chroma_key_green', 'chroma_key_blue')
_CUSTOM_CHROMA_RE = re.compile(r'^chroma_key:#([0-9a-f]{6})$')


def parse_chroma_key_color(kind: str) -> str | None:
    """Return normalized '#rrggbb' for green/blue/custom chroma-key kinds, else None."""
    if kind == 'chroma_key_green':
        return '#00ff00'
    if kind == 'chroma_key_blue':
        return '#0000ff'
    if isinstance(kind, str):
        match = _CUSTOM_CHROMA_RE.fullmatch(kind)
        if match:
            return '#' + match.group(1)
    return None


def format_custom_chroma_kind(hex_color: str) -> str:
    """Format a '#rrggbb' color into a validated custom chroma-key kind string."""
    if not isinstance(hex_color, str):
        raise ValueError('Chroma key color must be a #rrggbb hex string.')
    cleaned = hex_color.strip().lower()
    if not re.fullmatch(r'#[0-9a-f]{6}', cleaned):
        raise ValueError('Chroma key color must be a #rrggbb hex string.')
    return f'chroma_key:{cleaned}'


def _chroma_despill_type(hex_color: str) -> str | None:
    """Pick green/blue spill suppression when the key color is dominantly green or blue."""
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    if g >= b and g > r + 16:
        return 'green'
    if b > g and b > r + 16:
        return 'blue'
    return None


def has_active_alpha_effect(effects) -> bool:
    """Return True when any enabled chroma-key effect produces straight RGBA alpha."""
    return any(effect.enabled and parse_chroma_key_color(effect.kind) is not None and effect.amount > 0
               for effect in effects)


RGB8_EFFECT_KINDS = frozenset({
    'rgb_split', 'dream_glow', 'vhs_retro', 'neon_edge', 'pixel_mosaic',
    'fisheye_lens', 'ghost_trail', 'mirror_split',
    'portrait_glow', 'portrait_silhouette', 'face_brighten', 'face_clarity',
    'sepia_tone', 'monochrome', 'sharpen', 'saturation_boost', 'negative',
})


def has_active_rgb8_effect(effects) -> bool:
    """Return True when an enabled 8-bit effect requires planar RGB8."""
    return any(effect.enabled and effect.kind in RGB8_EFFECT_KINDS and effect.amount > 0
               for effect in effects)


def effect_filters(effects, *, pad_prefix: str = '') -> list[str]:
    """Build ordered real FFmpeg effects from a fixed, numeric-only vocabulary.

    Zero amount and disabled effects are exact graph bypasses. Blur amount is
    Gaussian sigma in project pixels; vignette amount maps to 0..pi/2 radians.
    Chroma-key effects (green, blue, or custom chroma_key:#rrggbb) output
    straight RGBA alpha with automatic spill suppression; studio unit effects
    operate deterministically on 0..1 amounts with shape parameters 0.25..2.0.
    """
    studio_unit_kinds = (
        'vignette', 'portrait_soften', 'rgb_split', 'film_grain', 'directional_blur',
        'dream_glow', 'vhs_retro', 'neon_edge', 'pixel_mosaic', 'fisheye_lens',
        'ghost_trail', 'mirror_split', 'portrait_glow', 'portrait_silhouette',
        'face_brighten', 'face_clarity', 'sepia_tone', 'monochrome', 'sharpen',
        'saturation_boost', 'negative',
    )
    alpha_active = False
    for effect in effects:
        is_chroma = parse_chroma_key_color(effect.kind) is not None
        limit = 30 if effect.kind == 'blur' else (
            1 if (effect.kind in studio_unit_kinds or is_chroma) else None
        )
        amount = effect.amount
        if limit is None or isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount <= limit or not math.isfinite(amount):
            raise OverlayRenderError('Invalid clip effect kind or amount.')
        try:
            validated_vignette_shape(effect)
        except ValueError as exc:
            raise OverlayRenderError(str(exc)) from exc
        if effect.enabled and amount > 0 and is_chroma:
            alpha_active = True

    result = []
    shaped = False
    has_alpha_so_far = False
    chroma_stage = 0
    for effect in effects:
        amount = effect.amount
        radius, feather = validated_vignette_shape(effect)
        if not effect.enabled or amount == 0:
            continue
        chroma_hex = parse_chroma_key_color(effect.kind)
        if effect.kind == 'blur':
            if has_alpha_so_far:
                result.extend(['format=gbrap', f'gblur=sigma={format(float(amount), ".12g")}:steps=3'])
            else:
                result.append(f'gblur=sigma={format(float(amount), ".12g")}:steps=3')
        elif effect.kind == 'vignette':
            if has_alpha_so_far:
                result.extend(['format=gbrap', shaped_vignette_filter(amount, radius, feather) + ":a='alpha(X,Y)'",
                               'format=gbrap'])
            elif radius != 1 or feather != 1:
                shaped = True
                # Preview/H.264 intentionally uses the same new RGB falloff as
                # native RGB16, but at its explicit eight-bit effect boundary.
                result.extend(['format=gbrp', shaped_vignette_filter(amount, radius, feather),
                               'format=gbrp'])
            else:
                angle = amount * math.pi / 2
                result.append(f'vignette=angle={format(angle, ".12g")}:mode=forward:eval=init:dither=0')
        elif chroma_hex is not None:
            key_color = '0x' + chroma_hex[1:]
            despill_type = _chroma_despill_type(chroma_hex)
            similarity = max(0.01, float(amount) * 0.60)
            blend = ((radius - 0.25) / 1.75) * 0.28
            spill_mix = (feather - 0.25) / 1.75
            key_filter = f'colorkey=color={key_color}:similarity={similarity:.12g}:blend={blend:.12g}'
            if has_alpha_so_far:
                chroma_stage += 1
                prior_pad = f'{pad_prefix}prior_key_{chroma_stage}'
                input_pad = f'{pad_prefix}key_input_{chroma_stage}'
                new_pad = f'{pad_prefix}new_key_{chroma_stage}'
                # colorkey replaces alpha. Keep the keyed RGB and multiply its
                # matte by the incoming matte (plane 3 of planar GBRA).
                key_filter = (
                    f'split[{prior_pad}][{input_pad}];[{input_pad}]{key_filter}[{new_pad}];'
                    f'[{new_pad}][{prior_pad}]blend=c3_mode=multiply,format=gbrap'
                )
            result.extend(['format=rgba', key_filter])
            if despill_type is not None and spill_mix > 0:
                result.append(f'despill=type={despill_type}:mix={format(spill_mix, ".12g")}')
            has_alpha_so_far = True
        elif effect.kind == 'portrait_soften':
            sigma_s = 1.0 + float(amount) * 7.0
            sigma_r = min(0.30, (0.03 + float(amount) * 0.11) * radius)
            if has_alpha_so_far:
                result.append('format=gbrap')
            result.append(f'bilateral=sigmaS={format(sigma_s, ".12g")}:sigmaR={format(sigma_r, ".12g")}:planes=7')
            if feather > 0.25:
                cas_strength = min(0.75, (feather - 0.25) * 0.35)
                result.append(f'cas=strength={format(cas_strength, ".12g")}:planes=7')
        elif effect.kind == 'rgb_split':
            px = max(1, min(48, int(round(float(amount) * 32.0))))
            rv = int(round(px * (radius - 1.0) * 0.65))
            gh = int(round(px * (feather - 1.0) * 0.45))
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'rgbashift=rh={px}:bh={-px}:rv={rv}:bv={-rv}:gh={gh}:edge=smear')
        elif effect.kind == 'film_grain':
            luma_s = max(1, min(60, int(round(float(amount) * 42.0))))
            chroma_ratio = max(0.0, (radius - 0.25) / 1.75)
            chroma_s = min(60, int(round(luma_s * chroma_ratio)))
            flags = 't+u+a' if feather >= 1.0 else 't+u'
            if has_alpha_so_far:
                result.append('format=gbrap')
                result.append(f'noise=c0s={luma_s}:c1s={luma_s}:c2s={luma_s}:c3s=0:allf={flags}:all_seed=1977')
            else:
                result.append(f'noise=c0s={luma_s}:c1s={chroma_s}:c2s={chroma_s}:c3s=0:allf={flags}:all_seed=1977')
        elif effect.kind == 'directional_blur':
            blur_len = max(1.0, min(72.0, float(amount) * 40.0 * (0.5 + 0.65 * (feather - 0.25))))
            angle_deg = ((radius - 1.0) * 180.0) % 360.0
            if has_alpha_so_far:
                result.append('format=gbrap')
            result.append(f'dblur=angle={format(angle_deg, ".12g")}:radius={format(blur_len, ".12g")}:planes=7')
        elif effect.kind in ('dream_glow', 'portrait_glow'):
            chroma_stage += 1
            safe_id = re.sub(r'[^a-zA-Z0-9]', '', str(effect.id))[:8] or 'fx'
            tag = f'{pad_prefix}{chroma_stage}_{safe_id}'
            sigma = max(2.0, min(48.0, (6.0 + float(amount) * 18.0) * radius))
            op = max(0.05, min(0.88, float(amount) * (0.72 if effect.kind == 'dream_glow' else 0.68)))
            if has_alpha_so_far:
                result.append('format=gbrap')
                blend_expr = (
                    f'blend=c0_mode=screen:c1_mode=screen:c2_mode=screen:c3_mode=normal:'
                    f'c0_opacity={op:.4f}:c1_opacity={op:.4f}:c2_opacity={op:.4f}'
                )
            else:
                shaped = True
                result.append('format=gbrp')
                blend_expr = f'blend=all_mode=screen:all_opacity={op:.4f}'
            if effect.kind == 'portrait_glow':
                warm = max(0.0, min(0.24, 0.06 * feather * float(amount)))
                warm_g = warm * 0.45
                branch = f'gblur=sigma={sigma:.4f}:steps=3,colorbalance=rm={warm:.4f}:gm={warm_g:.4f}:bm={-warm * 0.65:.4f}'
            else:
                boost = max(0.0, min(0.18, (feather - 0.25) * 0.08 * float(amount)))
                branch = f'gblur=sigma={sigma:.4f}:steps=3,eq=brightness={boost:.4f}'
            result.append(f'split[ga_{tag}][gb_{tag}];[gb_{tag}]{branch}[gl_{tag}];[ga_{tag}][gl_{tag}]{blend_expr}')
        elif effect.kind == 'vhs_retro':
            px = max(1, min(18, int(round(float(amount) * 9.0 * radius))))
            luma_g = max(2, min(44, int(round(float(amount) * 26.0))))
            chroma_g = max(3, min(52, int(round(luma_g * 1.3))))
            scan_alpha = max(0.04, min(0.45, float(amount) * 0.28 * (feather / 1.0)))
            if has_alpha_so_far:
                result.append('format=gbrap')
                result.append(f'rgbashift=rh={px}:bh={-px}:edge=smear')
                result.append(f'noise=c0s={luma_g}:c1s={luma_g}:c2s={luma_g}:c3s=0:allf=t+u:all_seed=1984')
            else:
                shaped = True
                result.append('format=gbrp')
                result.append(f'rgbashift=rh={px}:bh={-px}:edge=smear')
                result.append(f'noise=c0s={luma_g}:c1s={chroma_g}:c2s={chroma_g}:c3s=0:allf=t+u:all_seed=1984')
                result.append(f'drawgrid=w=0:h=4:t=1:c=black@{scan_alpha:.4f}')
        elif effect.kind == 'neon_edge':
            chroma_stage += 1
            safe_id = re.sub(r'[^a-zA-Z0-9]', '', str(effect.id))[:8] or 'fx'
            tag = f'{pad_prefix}{chroma_stage}_{safe_id}'
            lo = max(0.02, min(0.30, 0.14 / max(0.35, radius)))
            hi = max(lo + 0.04, min(0.65, lo * 2.4))
            op = max(0.10, min(1.0, float(amount) * (0.65 + 0.35 * (feather / 2.0))))
            if has_alpha_so_far:
                result.append('format=gbrap')
                blend_expr = (
                    f'blend=c0_mode=screen:c1_mode=screen:c2_mode=screen:c3_mode=normal:'
                    f'c0_opacity={op:.4f}:c1_opacity={op:.4f}:c2_opacity={op:.4f}'
                )
            else:
                shaped = True
                result.append('format=gbrp')
                blend_expr = f'blend=all_mode=screen:all_opacity={op:.4f}'
            result.append(
                f'split[na_{tag}][nb_{tag}];[nb_{tag}]edgedetect=low={lo:.4f}:high={hi:.4f}:mode=colormix[ne_{tag}];'
                f'[na_{tag}][ne_{tag}]{blend_expr}'
            )
        elif effect.kind == 'pixel_mosaic':
            blk_w = max(2, min(64, int(round(2 + float(amount) * 44.0 * (0.5 + 0.5 * radius)))))
            blk_h = max(2, min(64, int(round(2 + float(amount) * 44.0 * (0.5 + 0.5 * feather)))))
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'pixelize=w={blk_w}:h={blk_h}:m=avg')
        elif effect.kind == 'fisheye_lens':
            sign = 1.0 if radius >= 1.0 else -1.0
            k1 = max(-0.95, min(0.95, sign * float(amount) * 0.55 * (0.5 + 0.5 * abs(radius - 1.0) + 0.5)))
            k2 = max(-0.65, min(0.65, sign * float(amount) * 0.25 * (feather / 1.0)))
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'lenscorrection=cx=0.5:cy=0.5:k1={k1:.4f}:k2={k2:.4f}:i=bilinear')
        elif effect.kind == 'ghost_trail':
            decay = max(0.35, min(0.96, 0.45 + float(amount) * 0.49))
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            if feather < 0.85:
                frames = max(2, min(10, int(round(2 + float(amount) * 6.0 * radius))))
                result.append(f'tmix=frames={frames}')
            else:
                result.append(f'lagfun=decay={decay:.4f}:planes=7')
        elif effect.kind == 'mirror_split':
            chroma_stage += 1
            safe_id = re.sub(r'[^a-zA-Z0-9]', '', str(effect.id))[:8] or 'fx'
            tag = f'{pad_prefix}{chroma_stage}_{safe_id}'
            # In normal mode FFmpeg weights the first input by opacity.
            # Put the mirrored picture first so full strength is all mirror.
            op = float(amount)
            if has_alpha_so_far:
                result.append('format=gbrap')
                blend_expr = (
                    f'blend=c0_mode=normal:c1_mode=normal:c2_mode=normal:c3_mode=normal:'
                    f'c0_opacity={op:.4f}:c1_opacity={op:.4f}:c2_opacity={op:.4f}:c3_opacity={op:.4f}'
                )
            else:
                shaped = True
                result.append('format=gbrp')
                blend_expr = f'blend=all_mode=normal:all_opacity={op:.4f}'
            if radius >= 1.0:
                mirror_graph = (
                    f'split[mo_{tag}][mw_{tag}];[mw_{tag}]split[ml_{tag}][mr_{tag}];'
                    f'[ml_{tag}]crop=floor(iw/2):ih:0:0[ma_{tag}];'
                    f'[mr_{tag}]crop=iw-floor(iw/2):ih:0:0,hflip[mb_{tag}];'
                    f'[ma_{tag}][mb_{tag}]hstack=inputs=2[mm_{tag}];'
                    f'[mm_{tag}][mo_{tag}]{blend_expr}'
                )
            else:
                mirror_graph = (
                    f'split[mo_{tag}][mw_{tag}];[mw_{tag}]split[mt_{tag}][mb2_{tag}];'
                    f'[mt_{tag}]crop=iw:floor(ih/2):0:0[ma_{tag}];'
                    f'[mb2_{tag}]crop=iw:ih-floor(ih/2):0:0,vflip[mb_{tag}];'
                    f'[ma_{tag}][mb_{tag}]vstack=inputs=2[mm_{tag}];'
                    f'[mm_{tag}][mo_{tag}]{blend_expr}'
                )
            result.append(mirror_graph)
        elif effect.kind == 'portrait_silhouette':
            contrast = 1.0 + float(amount) * 1.15 * radius
            bright = -float(amount) * 0.22 * (feather / 1.0)
            sat = max(0.0, 1.0 - float(amount) * 0.72)
            angle = max(0.15, min(math.pi / 2, float(amount) * 0.95))
            if has_alpha_so_far:
                result.append('format=gbrap')
                result.append(f'eq=contrast={contrast:.4f}:brightness={bright:.4f}:saturation={sat:.4f}')
            else:
                shaped = True
                result.append('format=gbrp')
                result.append(f'eq=contrast={contrast:.4f}:brightness={bright:.4f}:saturation={sat:.4f}')
                result.append(f'vignette=angle={angle:.4f}:mode=forward:eval=init:dither=0')
        elif effect.kind == 'face_brighten':
            sigma_s = 1.0 + float(amount) * 3.5
            sigma_r = min(0.20, 0.025 + float(amount) * 0.06)
            bright = float(amount) * 0.09 * radius
            gam = 1.0 + float(amount) * 0.16 * radius
            rosy = max(0.0, min(0.18, float(amount) * 0.09 * feather))
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'bilateral=sigmaS={sigma_s:.4f}:sigmaR={sigma_r:.4f}:planes=7')
            result.append(f'eq=brightness={bright:.4f}:gamma={gam:.4f}:saturation={1.0 + float(amount) * 0.08:.4f}')
            if rosy > 0.002:
                result.append(f'colorbalance=rm={rosy:.4f}:bm={-rosy * 0.5:.4f}')
        elif effect.kind == 'face_clarity':
            cas_s = max(0.05, min(0.95, float(amount) * 0.78 * radius))
            unsharp_a = max(0.0, min(1.8, float(amount) * 0.95 * (feather / 1.0)))
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'cas=strength={cas_s:.4f}:planes=7')
            if unsharp_a > 0.02:
                result.append(f'unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount={unsharp_a:.4f}')
        elif effect.kind == 'sepia_tone':
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            strength = float(amount)
            inv = 1.0 - strength
            result.append(
                'colorchannelmixer='
                f'rr={inv + strength * .393:.4f}:rg={strength * .769:.4f}:rb={strength * .189:.4f}:'
                f'gr={strength * .349:.4f}:gg={inv + strength * .686:.4f}:gb={strength * .168:.4f}:'
                f'br={strength * .272:.4f}:bg={strength * .534:.4f}:bb={inv + strength * .131:.4f}'
            )
        elif effect.kind == 'monochrome':
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'hue=s={max(0.0, 1.0 - float(amount)):.4f}')
        elif effect.kind == 'sharpen':
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount={float(amount) * 1.8:.4f}')
        elif effect.kind == 'saturation_boost':
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            result.append(f'eq=saturation={1.0 + float(amount) * 1.4:.4f}')
        elif effect.kind == 'negative':
            if has_alpha_so_far:
                result.append('format=gbrap')
            else:
                shaped = True
                result.append('format=gbrp')
            # Crossfade each RGB code toward its inverse, leaving alpha alone.
            a = format(float(amount), '.12g')
            expr = f"'round(val+{a}*(maxval-2*val))'"
            result.append(f'lutrgb=r={expr}:g={expr}:b={expr}')
    if alpha_active:
        if result[-1] != 'format=rgba':
            result.append('format=rgba')
        return result
    if shaped:
        # A mixed legacy/new chain must not negotiate an implicit RGB/YUV
        # conversion between effects. vf_vignette supports packed RGB8, not
        # planar GBR8. Pin only these newly opted-in chains to RGB throughout;
        # pure legacy/default projects retain their exact previous filters.
        ordered = []
        for item in result:
            ordered.extend(['format=rgb24', item, 'format=gbrp']
                           if item.startswith('vignette=') else [item])
        if ordered[0] != 'format=gbrp':
            ordered.insert(0, 'format=gbrp')
        if ordered[-1] != 'format=gbrp':
            ordered.append('format=gbrp')
        result = ordered
    return result


def render_chroma_matte_frame(project, clip_id: str, timeline_frame: int, *,
                              override_effect=None, timeout: float = 15.0) -> tuple[QImage, dict[str, float]]:
    """Render a real single-frame FFmpeg straight-alpha matte for the selected clip.

    Returns ``(grayscale_qimage, stats)`` where white (255) = opaque subject,
    black (0) = keyed-out transparent background, and gray (1..254) = feathered edge.
    ``override_effect`` may supply a staged ClipEffect replacing the same-id entry
    without mutating the project.
    """
    import numpy as np
    from .frame_grade_preview import capture_grade_preview_snapshot

    clip = next((c for c in project.clips if c.id == clip_id), None)
    if clip is None:
        raise OverlayRenderError('Selected clip is no longer on the timeline.')
    clamped_frame = max(clip.start, min(clip.end - 1, int(timeline_frame)))
    effects = [
        override_effect if (override_effect is not None and e.id == override_effect.id) else e
        for e in clip.effects
    ]
    filters = effect_filters(effects)
    if not has_active_alpha_effect(effects):
        raise OverlayRenderError('Enable a chroma key effect with similarity above 0 to inspect its alpha matte.')

    snapshot = capture_grade_preview_snapshot(project, clip.id, clamped_frame, None, timeout)
    height, width = snapshot.frame.shape[:2]
    encoded = np.rint(np.clip(snapshot.frame, 0, 1) * np.float32(65535)).astype('<u2')
    raw_in = encoded[..., [1, 2, 0]].transpose(2, 0, 1).tobytes()

    vf = ','.join(['format=gbrp', *filters, 'format=rgba', 'alphaextract', 'format=gray'])
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', f'{width}x{height}', '-r', '1',
        '-i', 'pipe:0', '-vf', vf, '-frames:v', '1',
        '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1',
    ]
    proc = subprocess.run(cmd, input=raw_in, capture_output=True, timeout=timeout)
    if proc.returncode != 0 or len(proc.stdout) != width * height:
        detail = proc.stderr.decode('utf-8', errors='replace').strip()
        raise OverlayRenderError(f'Alpha matte render failed: {detail or proc.returncode}')

    alpha = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(height, width)
    total = float(alpha.size) or 1.0
    stats = {
        'foreground_pct': float(np.count_nonzero(alpha >= 240)) * 100.0 / total,
        'background_pct': float(np.count_nonzero(alpha <= 15)) * 100.0 / total,
        'feather_pct': float(np.count_nonzero((alpha > 15) & (alpha < 240))) * 100.0 / total,
        'frame': int(clamped_frame),
    }
    rgb = np.repeat(alpha[:, :, None], 3, axis=2)
    qimg = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    return qimg, stats


def render_overlay_segment(project, assets, target, timeout, cancel=None, progress=None, *, frame_window=None, high_bit=False, rgb16=False, output_fd=None):
    """Stream bounded-memory frames into FFV1; reap on failure/cancel/timeout.

    The caller supplies a unique temporary target and owns atomic publication.
    This function deletes an incomplete target, never publishes cache entries.
    """
    validate_canvas(project)
    target = Path(target)
    if cancel is not None and cancel.is_set():
        raise OverlayRenderCancelled('Render cancelled.')
    process = None
    watcher = None
    finished = threading.Event()
    failures = []
    began = time.monotonic()

    def stop():
        if process is not None and process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def check():
        if cancel is not None and cancel.is_set():
            raise OverlayRenderCancelled('Render cancelled.')
        if time.monotonic() - began > timeout:
            raise OverlayRenderError('Render timed out composing stickers.')

    def watch():
        while not finished.wait(.025):
            try:
                check()
            except OverlayRenderError as exc:
                failures.append(exc)
                stop()
                return

    succeeded = False
    with tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen([
                ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-threads', '1',
                '-f', 'rawvideo', '-pix_fmt', 'rgba64le' if rgb16 else 'rgba', '-s', f'{project.width}x{project.height}',
                '-r', f'{project.fps_num}/{project.fps_den}', '-protocol_whitelist', 'file,pipe',
                '-i', 'pipe:0', '-an', '-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrap16le' if rgb16 else 'bgra', '-threads', '1',
                '-color_range', 'pc', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'rgb',
                *([str(target)] if output_fd is None else ['-f', 'matroska', f'/dev/fd/{output_fd}'])],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                **({'pass_fds': (output_fd,)} if output_fd is not None else {}))
            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            cache = FrameImageCache(cancel=cancel, rgb16=True) if rgb16 else FrameImageCache(cancel=cancel)
            first, end = frame_window if frame_window is not None else (0, project.duration_frames)
            for frame in range(first, end):
                check()
                image = compose_frame(project, frame, assets, cache, high_bit=high_bit,
                                      **({'rgb16': True} if rgb16 else {}))
                check()
                # RGBA rows are width * 4 or width * 8 bytes and therefore need no Qt padding.
                process.stdin.write(image.constBits())
                if progress:
                    progress((frame - first + 1) / (end - first))
            process.stdin.close()
            process.wait()
            if failures:
                raise failures[0]
            check()
            if process.returncode:
                log.seek(0)
                raise OverlayRenderError(log.read().decode(errors='replace')[-6000:] or 'Sticker encoding failed.')
            succeeded = True
        except Exception as exc:
            if failures:
                raise failures[0] from exc
            if cancel is not None and cancel.is_set():
                raise OverlayRenderCancelled('Render cancelled.') from exc
            if isinstance(exc, OverlayRenderError):
                raise
            raise OverlayRenderError(f'Sticker composition failed: {exc}') from exc
        finally:
            finished.set()
            stop()
            if watcher is not None:
                watcher.join(timeout=2)
            if process is not None:
                process.wait()
                if process.stdin and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except (BrokenPipeError, OSError):
                        pass
            if not succeeded and output_fd is None:
                target.unlink(missing_ok=True)
