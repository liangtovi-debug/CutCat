"""Video clip masks (geometric & Bezier power-window shapes), blend modes & spatial keying.

Every parameter compiles into real, deterministic FFmpeg video filters in preview
and 8-bit H.264/HEVC export. Default settings are strict no-ops and omitted from
saved project JSON for 100% backward compatibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
import re
from typing import Any


MASK_SHAPES = ('none', 'rectangle', 'ellipse', 'linear', 'mirror', 'heart', 'star', 'bezier')
SPATIAL_KEY_MODES = ('none', 'chroma', 'luma', 'color_key')
BLEND_MODES = ('normal', 'screen', 'multiply', 'overlay', 'lighten', 'darken', 'addition')

_HEX_COLOR_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


@dataclass(frozen=True)
class MaskCenterKey:
    """Normalized center at a clip-local output frame, including trimmed keys."""
    frame: int
    x: float
    y: float


@dataclass
class ClipMask:
    shape: str = 'none'
    center_x: float = 0.5
    center_y: float = 0.5
    width: float = 0.6
    height: float = 0.6
    rotation: float = 0.0
    feather: float = 0.05
    invert: bool = False
    roundness: float = 0.0
    center_keys: list[MaskCenterKey] = field(default_factory=list, kw_only=True)
    bezier_points: list = field(default_factory=list, kw_only=True)
    bezier_keys: list = field(default_factory=list, kw_only=True)

    def __post_init__(self) -> None:
        validate_clip_mask(self)

    def is_active(self) -> bool:
        if self.shape == 'bezier':
            return len(self.bezier_points) >= 3 or bool(self.bezier_keys)
        return self.shape != 'none'

    def is_default(self) -> bool:
        return (
            self.shape == 'none'
            and self.center_x == 0.5 and self.center_y == 0.5
            and self.width == 0.6 and self.height == 0.6
            and self.rotation == 0.0 and self.feather == 0.05
            and not self.invert and self.roundness == 0.0 and not self.center_keys
            and not self.bezier_points and not self.bezier_keys
        )

    def center_at(self, frame: int):
        if not self.center_keys:
            return self.center_x, self.center_y
        left = self.center_keys[0]
        for right in self.center_keys[1:]:
            if frame < right.frame:
                t = max(0, frame - left.frame) / (right.frame - left.frame)
                return left.x + (right.x - left.x)*t, left.y + (right.y - left.y)*t
            left = right
        return left.x, left.y

    def to_dict(self) -> dict[str, Any]:
        validate_clip_mask(self)
        data = asdict(self)
        if not self.center_keys:
            data.pop('center_keys')
        if not self.bezier_points:
            data.pop('bezier_points', None)
        else:
            data['bezier_points'] = [p.to_dict() for p in self.bezier_points]
        if not self.bezier_keys:
            data.pop('bezier_keys', None)
        else:
            data['bezier_keys'] = [k.to_dict() for k in self.bezier_keys]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipMask:
        if not isinstance(data, dict):
            raise ValueError('Clip mask must be a mapping')
        valid = {f.name for f in fields(cls)}
        if not set(data) <= valid:
            raise ValueError('Unknown clip mask field')
        data = dict(data)
        if 'center_keys' in data:
            keys = data['center_keys']
            if (not isinstance(keys, list) or len(keys) > 128
                    or any(not isinstance(k, dict) or set(k) != {'frame', 'x', 'y'} for k in keys)):
                raise ValueError('Invalid mask center keyframes.')
            data['center_keys'] = [MaskCenterKey(**k) for k in keys]
        if 'bezier_points' in data:
            from .bezier_mask import BezierMaskPoint
            data['bezier_points'] = [BezierMaskPoint.from_dict(p) for p in data['bezier_points']]
        if 'bezier_keys' in data:
            from .bezier_mask import BezierMaskKeyframe
            data['bezier_keys'] = [BezierMaskKeyframe.from_dict(k) for k in data['bezier_keys']]
        return cls(**data)


def validate_clip_mask(mask: ClipMask) -> None:
    if not isinstance(mask, ClipMask):
        raise ValueError('Invalid clip mask')
    if mask.shape not in MASK_SHAPES:
        raise ValueError('Unsupported clip mask shape')
    if type(mask.invert) is not bool:
        raise ValueError('Clip mask invert must be a boolean')
    if not isinstance(mask.center_keys, list) or len(mask.center_keys) > 128:
        raise ValueError('Invalid mask center keyframes.')
    previous = -(2**53)
    for key in mask.center_keys:
        if (not isinstance(key, MaskCenterKey) or type(key.frame) is not int
                or not previous < key.frame < 2**53
                or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (key.x, key.y))):
            raise ValueError('Invalid mask center keyframes.')
        previous = key.frame
    bounds = (
        ('center_x', 0.0, 1.0), ('center_y', 0.0, 1.0),
        ('width', 0.02, 2.0), ('height', 0.02, 2.0),
        ('rotation', -180.0, 180.0), ('feather', 0.0, 1.0),
        ('roundness', 0.0, 1.0),
    )
    for name, lo, hi in bounds:
        val = getattr(mask, name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= float(val) <= hi:
            raise ValueError(f'Clip mask "{name}" must be finite and in {lo}..{hi}')
    if mask.bezier_points:
        from .bezier_mask import validate_bezier_points
        validate_bezier_points(mask.bezier_points)
    if mask.bezier_keys:
        from .bezier_mask import validate_bezier_keyframes
        validate_bezier_keyframes(mask.bezier_keys)


def rasterize_geometric_mask(mask: ClipMask, width: int, height: int, *, local_frame: int = 0):
    """Rasterize any geometric ClipMask to float32 alpha in [0, 1] for live preview."""
    import numpy as np
    if not mask.is_active():
        return np.ones((height, width), dtype=np.float32)
    if mask.shape == 'bezier':
        from .bezier_mask import rasterize_bezier_mask
        return rasterize_bezier_mask(mask, width, height, local_frame=local_frame)
    cx_n, cy_n = mask.center_at(local_frame)
    cx, cy = float(cx_n) * width, float(cy_n) * height
    rx = max(2.0, float(mask.width) * width * 0.5)
    ry = max(2.0, float(mask.height) * height * 0.5)
    rad = math.radians(float(mask.rotation))
    ca, sa = math.cos(rad), math.sin(rad)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = (ca * dx + sa * dy) / rx
    v = (-sa * dx + ca * dy) / ry
    if mask.shape == 'ellipse':
        dist = np.hypot(u, v) - 1.0
    elif mask.shape == 'rectangle':
        dist = np.maximum(np.abs(u), np.abs(v)) - 1.0
    elif mask.shape == 'linear':
        dist = v
    elif mask.shape == 'mirror':
        dist = np.abs(v) - 1.0
    elif mask.shape == 'heart':
        hv = -v * 1.05 + 0.15
        dist = (u * u + hv * hv - 0.62) ** 3 - (u * u) * (hv ** 3)
    elif mask.shape == 'star':
        dist = np.hypot(u, v) - (0.70 + 0.30 * np.cos(5.0 * np.arctan2(v, u) + math.pi * 0.5))
    else:
        return np.ones((height, width), dtype=np.float32)
    fn = max(0.004, float(mask.feather) * 0.75)
    cov = np.clip(1.0 - dist / fn, 0.0, 1.0)
    return (1.0 - cov) if mask.invert else cov


@dataclass
class SpatialKeySettings:
    mode: str = 'none'
    key_color: str = '#00b140'
    similarity: float = 0.25
    blend: float = 0.12
    despill: float = 0.35
    luma_threshold: float = 0.15
    luma_tolerance: float = 0.12
    luma_softness: float = 0.08
    invert: bool = False

    def __post_init__(self) -> None:
        self.key_color = str(self.key_color).lower()
        validate_spatial_key(self)

    def is_active(self) -> bool:
        return self.mode != 'none'

    def is_default(self) -> bool:
        return (
            self.mode == 'none'
            and self.key_color == '#00b140'
            and self.similarity == 0.25 and self.blend == 0.12
            and self.despill == 0.35
            and self.luma_threshold == 0.15 and self.luma_tolerance == 0.12
            and self.luma_softness == 0.08 and not self.invert
        )

    def to_dict(self) -> dict[str, Any]:
        validate_spatial_key(self)
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpatialKeySettings:
        if not isinstance(data, dict):
            raise ValueError('Spatial key settings must be a mapping')
        valid = {f.name for f in fields(cls)}
        if not set(data) <= valid:
            raise ValueError('Unknown spatial key field')
        return cls(**data)


def validate_spatial_key(settings: SpatialKeySettings) -> None:
    if not isinstance(settings, SpatialKeySettings):
        raise ValueError('Invalid spatial key settings')
    if settings.mode not in SPATIAL_KEY_MODES:
        raise ValueError('Unsupported spatial key mode')
    if not isinstance(settings.key_color, str) or not _HEX_COLOR_RE.fullmatch(settings.key_color):
        raise ValueError('Spatial key color must be a #rrggbb hex string')
    if type(settings.invert) is not bool:
        raise ValueError('Spatial key invert must be a boolean')
    for name, lo, hi in (
        ('similarity', 0.01, 1.0), ('blend', 0.0, 1.0), ('despill', 0.0, 1.0),
        ('luma_threshold', 0.0, 1.0), ('luma_tolerance', 0.0, 1.0), ('luma_softness', 0.0, 1.0),
    ):
        val = getattr(settings, name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= float(val) <= hi:
            raise ValueError(f'Spatial key "{name}" must be finite and in {lo}..{hi}')


def has_active_mask(clip) -> bool:
    mask = getattr(clip, 'mask', None)
    return bool(isinstance(mask, ClipMask) and mask.is_active())


def has_active_spatial_key(clip) -> bool:
    sk = getattr(clip, 'spatial_key', None)
    return bool(isinstance(sk, SpatialKeySettings) and sk.is_active())


def spatial_key_filters(settings: SpatialKeySettings, *, has_alpha: bool = False) -> list[str]:
    """Compile Chroma, RGB Color, or Luma Spatial Keying into FFmpeg alpha filters."""
    validate_spatial_key(settings)
    if not settings.is_active():
        return []
    out: list[str] = []
    if settings.mode == 'chroma':
        hex_c = '0x' + settings.key_color.lstrip('#')
        sim = max(0.01, min(1.0, float(settings.similarity)))
        bl = max(0.0, min(1.0, float(settings.blend)))
        out.append('format=rgba')
        out.append(f'chromakey=color={hex_c}:similarity={sim:.4f}:blend={bl:.4f}')
        if settings.despill > 0.01:
            r = int(settings.key_color[1:3], 16)
            g = int(settings.key_color[3:5], 16)
            b = int(settings.key_color[5:7], 16)
            if g >= b and g >= r:
                out.append(f'despill=type=green:mix={min(1.0, settings.despill):.4f}:expand=0.0')
            elif b > g and b >= r:
                out.append(f'despill=type=blue:mix={min(1.0, settings.despill):.4f}:expand=0.0')
    elif settings.mode == 'color_key':
        hex_c = '0x' + settings.key_color.lstrip('#')
        sim = max(0.01, min(1.0, float(settings.similarity)))
        bl = max(0.0, min(1.0, float(settings.blend)))
        out.append('format=rgba')
        out.append(f'colorkey=color={hex_c}:similarity={sim:.4f}:blend={bl:.4f}')
    elif settings.mode == 'luma':
        th = max(0.0, min(1.0, float(settings.luma_threshold)))
        tol = max(0.0, min(1.0, float(settings.luma_tolerance)))
        soft = max(0.0, min(1.0, float(settings.luma_softness)))
        out.append('format=yuva444p')
        out.append(f'lumakey=threshold={th:.4f}:tolerance={tol:.4f}:softness={soft:.4f}')
        out.append('format=rgba')
    if settings.invert:
        out.append("geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='255-alpha(X,Y)'")
    out.append('format=gbrap')
    return out


def mask_alpha_filters(mask: ClipMask, width: int, height: int, *, frame_offset: int = 0) -> list[str]:
    """Compile a feathered geometric video mask into deterministic FFmpeg gbrap geq."""
    validate_clip_mask(mask)
    if not mask.is_active():
        return []
    cx = float(mask.center_x) * max(1, int(width))
    cy = float(mask.center_y) * max(1, int(height))
    rx = max(2.0, float(mask.width) * max(1, int(width)) * 0.5)
    ry = max(2.0, float(mask.height) * max(1, int(height)) * 0.5)
    rad = math.radians(float(mask.rotation))
    c_ang = math.cos(rad)
    s_ang = math.sin(rad)
    # Feather in normalized shape distance units (smooth, never zero-div)
    f_norm = max(0.004, float(mask.feather) * 0.75)

    def n(v: float) -> str:
        return format(v, '.8g')

    # Local rotated normalized coordinates u, v in [-1..1] inside shape bounds
    dx = f'(X-{n(cx)})'
    dy = f'(Y-{n(cy)})'
    if mask.center_keys:
        from .clip_motion import ClipMotionKeyframe
        from .clip_motion_render import motion_expression
        keys = [ClipMotionKeyframe(k.frame - frame_offset, k.x*width, k.y*height)
                for k in mask.center_keys]
        dx = f'(X-({motion_expression(keys, "x")}))'
        dy = f'(Y-({motion_expression(keys, "y")}))'
    u = f'(({n(c_ang)}*{dx}+{n(s_ang)}*{dy})/{n(rx)})'
    v = f'((-{n(s_ang)}*{dx}+{n(c_ang)}*{dy})/{n(ry)})'
    setup = f'st(0,{u});st(1,{v});'

    if mask.shape == 'ellipse':
        # Inside when hypot(u, v) <= 1
        dist = 'hypot(ld(0),ld(1))-1'
    elif mask.shape == 'rectangle':
        # Rounded rectangle SDF in normalized space
        cr = min(0.95, max(0.0, float(mask.roundness)))
        if cr > 0.01:
            lim = n(1.0 - cr)
            dist = f'hypot(max(abs(ld(0))-{lim},0),max(abs(ld(1))-{lim},0))-{n(cr)}'
        else:
            dist = 'max(abs(ld(0)),abs(ld(1)))-1'
    elif mask.shape == 'linear':
        # Half-plane wipe along local vertical axis (v <= 0 is visible)
        dist = 'ld(1)'
    elif mask.shape == 'mirror':
        # Dual-edge horizontal/rotated band |v| <= 1
        dist = 'abs(ld(1))-1'
    elif mask.shape == 'heart':
        # Smooth implicit heart curve in normalized coords (flip y so heart points down)
        # (u^2 + (-v)^2 - 0.65)^3 - u^2 * (-v)^3 <= 0
        dist = 'st(2,ld(0)*ld(0));st(3,-ld(1)*1.05+0.15);pow(ld(2)+ld(3)*ld(3)-0.62,3)-ld(2)*ld(3)*ld(3)*ld(3)'
        f_norm = max(0.02, float(mask.feather) * 0.55)
    elif mask.shape == 'star':
        # 5-point star radial modulation: r <= 0.72 + 0.28*cos(5*atan2(v,u) + pi/2)
        dist = 'hypot(ld(0),ld(1))-(0.70+0.30*cos(5*atan2(ld(1),ld(0))+1.570796))'
    else:
        return []

    # Smooth linear coverage in [0..1] across [-f_norm..+f_norm]
    # Inside (dist < 0) -> 1.0; outside (dist > f_norm) -> 0.0
    cov = f'clip(1-({dist})/{n(f_norm)},0,1)'
    if mask.invert:
        cov = f'(1-{cov})'
    alpha_expr = f'{setup}alpha(X,Y)*{cov}'
    return [
        'format=rgba',
        f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='{alpha_expr}'",
        'format=gbrap',
    ]
