"""27 Industry-Standard W3C Compositing & Blending Modes (Vectorized Float32 RGB).

Pure textbook W3C Compositing & Blending Level 1 + standard creative compositing
operations implemented in fast vectorized NumPy float32 for live preview,
compositing, 9-entity studio makeup, and non-destructive Live FX nodes.
"""
from __future__ import annotations

import numpy as np


BLEND_MODES_27: tuple[tuple[str, str], ...] = (
    ('normal', 'Normal'),
    ('darken', 'Darken'),
    ('multiply', 'Multiply'),
    ('color_burn', 'Color Burn'),
    ('linear_burn', 'Linear Burn'),
    ('darker_color', 'Darker Color'),
    ('lighten', 'Lighten'),
    ('screen', 'Screen'),
    ('color_dodge', 'Color Dodge'),
    ('linear_dodge', 'Linear Dodge (Add)'),
    ('lighter_color', 'Lighter Color'),
    ('overlay', 'Overlay'),
    ('soft_light', 'Soft Light'),
    ('hard_light', 'Hard Light'),
    ('vivid_light', 'Vivid Light'),
    ('linear_light', 'Linear Light'),
    ('pin_light', 'Pin Light'),
    ('hard_mix', 'Hard Mix'),
    ('difference', 'Difference'),
    ('exclusion', 'Exclusion'),
    ('subtract', 'Subtract'),
    ('divide', 'Divide'),
    ('hue', 'Hue'),
    ('saturation', 'Saturation'),
    ('color', 'Color'),
    ('luminosity', 'Luminosity'),
    ('average', 'Average'),
)

VALID_BLEND_MODES_27: frozenset[str] = frozenset(k for k, _ in BLEND_MODES_27)


def _lum(c: np.ndarray) -> np.ndarray:
    return np.float32(0.299) * c[..., 0] + np.float32(0.587) * c[..., 1] + np.float32(0.114) * c[..., 2]


def _sat(c: np.ndarray) -> np.ndarray:
    return np.max(c, axis=-1) - np.min(c, axis=-1)


def _clip_color(c: np.ndarray) -> np.ndarray:
    l = _lum(c)[..., None]
    n = np.min(c, axis=-1, keepdims=True)
    x = np.max(c, axis=-1, keepdims=True)
    out = c.copy()
    low = n < 0.0
    denom_low = np.where(low, np.maximum(l - n, 1e-6), 1.0)
    out = np.where(low, l + ((out - l) * l) / denom_low, out)
    high = x > 1.0
    denom_hi = np.where(high, np.maximum(x - l, 1e-6), 1.0)
    out = np.where(high, l + ((out - l) * (1.0 - l)) / denom_hi, out)
    return np.clip(out, 0.0, 1.0)


def _set_lum(c: np.ndarray, target_l: np.ndarray) -> np.ndarray:
    d = target_l[..., None] - _lum(c)[..., None]
    return _clip_color(c + d)


def _set_sat(c: np.ndarray, target_s: np.ndarray) -> np.ndarray:
    c_min = np.min(c, axis=-1, keepdims=True)
    c_max = np.max(c, axis=-1, keepdims=True)
    cur_s = c_max - c_min
    ts = target_s[..., None]
    scaled = np.where(cur_s > 1e-6, (c - c_min) * (ts / np.maximum(cur_s, 1e-6)), np.float32(0.0))
    return scaled


def blend_rgb_f32(
    base_f32: np.ndarray,
    top_f32: np.ndarray,
    mode: str = 'normal',
    opacity: float = 1.0,
) -> np.ndarray:
    """Blend two float32 RGB arrays in [0..1] using any of the 27 standard blend modes."""
    a = np.clip(np.asarray(base_f32, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(top_f32, dtype=np.float32), 0.0, 1.0)
    op = float(np.clip(opacity, 0.0, 1.0))
    if op <= 1e-5:
        return a
    m = str(mode or 'normal').lower()
    if m == 'add':
        m = 'linear_dodge'

    if m == 'normal':
        res = b
    elif m == 'darken':
        res = np.minimum(a, b)
    elif m == 'multiply':
        res = a * b
    elif m == 'color_burn':
        res = np.where(b <= 1e-5, 0.0, 1.0 - np.minimum(1.0, (1.0 - a) / np.maximum(b, 1e-5)))
    elif m == 'linear_burn':
        res = np.clip(a + b - 1.0, 0.0, 1.0)
    elif m == 'darker_color':
        res = np.where((_lum(a) <= _lum(b))[..., None], a, b)
    elif m == 'lighten':
        res = np.maximum(a, b)
    elif m == 'screen':
        res = 1.0 - (1.0 - a) * (1.0 - b)
    elif m == 'color_dodge':
        res = np.where(b >= 1.0 - 1e-5, 1.0, np.minimum(1.0, a / np.maximum(1.0 - b, 1e-5)))
    elif m == 'linear_dodge':
        res = np.clip(a + b, 0.0, 1.0)
    elif m == 'lighter_color':
        res = np.where((_lum(a) >= _lum(b))[..., None], a, b)
    elif m == 'overlay':
        res = np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b))
    elif m == 'soft_light':
        # W3C Pegtop/W3C smooth soft light
        d = np.where(a <= 0.25, ((16.0 * a - 12.0) * a + 4.0) * a, np.sqrt(np.maximum(a, 0.0)))
        res = np.where(b <= 0.5, a - (1.0 - 2.0 * b) * a * (1.0 - a), a + (2.0 * b - 1.0) * (d - a))
    elif m == 'hard_light':
        res = np.where(b < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b))
    elif m == 'vivid_light':
        cb = np.where(b <= 1e-5, 0.0, 1.0 - np.minimum(1.0, (1.0 - a) / np.maximum(2.0 * b, 1e-5)))
        cd = np.where(b >= 1.0 - 1e-5, 1.0, np.minimum(1.0, a / np.maximum(2.0 * (1.0 - b), 1e-5)))
        res = np.where(b <= 0.5, cb, cd)
    elif m == 'linear_light':
        res = np.clip(a + 2.0 * b - 1.0, 0.0, 1.0)
    elif m == 'pin_light':
        res = np.where(b <= 0.5, np.minimum(a, 2.0 * b), np.maximum(a, 2.0 * b - 1.0))
    elif m == 'hard_mix':
        res = np.where(a + b >= 1.0, np.float32(1.0), np.float32(0.0))
    elif m == 'difference':
        res = np.abs(a - b)
    elif m == 'exclusion':
        res = a + b - 2.0 * a * b
    elif m == 'subtract':
        res = np.clip(a - b, 0.0, 1.0)
    elif m == 'divide':
        res = np.clip(a / np.maximum(b, 1e-5), 0.0, 1.0)
    elif m == 'hue':
        res = _set_lum(_set_sat(b, _sat(a)), _lum(a))
    elif m == 'saturation':
        res = _set_lum(_set_sat(a, _sat(b)), _lum(a))
    elif m == 'color':
        res = _set_lum(b, _lum(a))
    elif m == 'luminosity':
        res = _set_lum(a, _lum(b))
    elif m == 'average':
        res = 0.5 * (a + b)
    else:
        raise ValueError(f'Unsupported blend mode: {mode}')

    res = np.clip(res, 0.0, 1.0)
    if op >= 0.999:
        return res.astype(np.float32, copy=False)
    return (a * np.float32(1.0 - op) + res * np.float32(op)).astype(np.float32, copy=False)


def blend_rgb_u8(
    base_u8: np.ndarray,
    top_u8: np.ndarray,
    mode: str = 'normal',
    opacity: float = 1.0,
) -> np.ndarray:
    """Blend two uint8 RGB images using any of the 27 standard blend modes."""
    a = np.asarray(base_u8, dtype=np.float32) * np.float32(1.0 / 255.0)
    b = np.asarray(top_u8, dtype=np.float32) * np.float32(1.0 / 255.0)
    out = blend_rgb_f32(a, b, mode=mode, opacity=opacity)
    return np.clip(np.rint(out * np.float32(255.0)), 0, 255).astype(np.uint8)


ALPHA_MODES: frozenset[str] = frozenset(('straight', 'premultiplied'))


def to_premultiplied_rgba(rgba_f32: np.ndarray) -> np.ndarray:
    """Convert straight RGBA float32 [0..1] to premultiplied RGBA float32."""
    arr = np.clip(np.asarray(rgba_f32, dtype=np.float32), 0.0, 1.0)
    if arr.ndim < 3 or arr.shape[-1] != 4:
        raise ValueError('Expected RGBA array with shape (..., 4)')
    out = arr.copy()
    out[..., :3] *= out[..., 3:4]
    return out


def to_straight_rgba(rgba_f32: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Convert premultiplied RGBA float32 [0..1] to straight RGBA float32 without dark-fringe NaNs."""
    arr = np.clip(np.asarray(rgba_f32, dtype=np.float32), 0.0, 1.0)
    if arr.ndim < 3 or arr.shape[-1] != 4:
        raise ValueError('Expected RGBA array with shape (..., 4)')
    alpha = arr[..., 3:4]
    safe_a = np.maximum(alpha, np.float32(eps))
    rgb = np.where(alpha > np.float32(eps), arr[..., :3] / safe_a, np.float32(0.0))
    return np.concatenate([np.clip(rgb, 0.0, 1.0), alpha], axis=-1).astype(np.float32, copy=False)


def composite_rgba_f32(
    bg_rgba: np.ndarray,
    fg_rgba: np.ndarray,
    mode: str = 'normal',
    opacity: float = 1.0,
    *,
    fg_alpha_mode: str = 'straight',
    bg_alpha_mode: str = 'straight',
    out_alpha_mode: str = 'straight',
) -> np.ndarray:
    """Full W3C Porter-Duff + 27-mode RGBA compositing supporting straight and premultiplied alpha.

    Implements the exact alpha-aware compositing equation:
        out_a = a_s + a_b * (1 - a_s)
        out_rgb_premul = (1 - a_b) * (a_s * C_s) + (1 - a_s) * (a_b * C_b) + (a_s * a_b) * B(C_b, C_s)

    This avoids dark halos and washed-out borders on feathered masks, translucent
    stickers, directional glows, and soft text strokes regardless of whether inputs
    arrive straight or premultiplied.
    """
    if fg_alpha_mode not in ALPHA_MODES or bg_alpha_mode not in ALPHA_MODES or out_alpha_mode not in ALPHA_MODES:
        raise ValueError(f'Alpha mode must be one of {sorted(ALPHA_MODES)}')

    bg = np.clip(np.asarray(bg_rgba, dtype=np.float32), 0.0, 1.0)
    fg = np.clip(np.asarray(fg_rgba, dtype=np.float32), 0.0, 1.0)
    if bg.ndim < 3 or bg.shape[-1] != 4 or fg.ndim < 3 or fg.shape[-1] != 4:
        raise ValueError('Expected RGBA arrays with shape (..., 4)')
    if bg.shape != fg.shape:
        raise ValueError(f'Mismatched RGBA shapes: bg={bg.shape} vs fg={fg.shape}')

    bg_s = to_straight_rgba(bg) if bg_alpha_mode == 'premultiplied' else bg
    fg_s = to_straight_rgba(fg) if fg_alpha_mode == 'premultiplied' else fg

    op = np.float32(np.clip(opacity, 0.0, 1.0))
    c_b = bg_s[..., :3]
    a_b = bg_s[..., 3:4]
    c_s = fg_s[..., :3]
    a_s = fg_s[..., 3:4] * op

    blended = blend_rgb_f32(c_b, c_s, mode=mode, opacity=1.0)
    out_a = np.clip(a_s + a_b * (np.float32(1.0) - a_s), 0.0, 1.0)
    out_premul_rgb = (
        (np.float32(1.0) - a_b) * (a_s * c_s)
        + (np.float32(1.0) - a_s) * (a_b * c_b)
        + (a_s * a_b) * blended
    )
    out_premul_rgb = np.clip(out_premul_rgb, 0.0, 1.0)
    out_premul = np.concatenate([out_premul_rgb, out_a], axis=-1).astype(np.float32, copy=False)
    if out_alpha_mode == 'premultiplied':
        return out_premul
    return to_straight_rgba(out_premul)


def composite_rgba_u8(
    bg_rgba_u8: np.ndarray,
    fg_rgba_u8: np.ndarray,
    mode: str = 'normal',
    opacity: float = 1.0,
    *,
    fg_alpha_mode: str = 'straight',
    bg_alpha_mode: str = 'straight',
    out_alpha_mode: str = 'straight',
) -> np.ndarray:
    """Uint8 convenience wrapper around ``composite_rgba_f32``."""
    bg = np.asarray(bg_rgba_u8, dtype=np.float32) * np.float32(1.0 / 255.0)
    fg = np.asarray(fg_rgba_u8, dtype=np.float32) * np.float32(1.0 / 255.0)
    out = composite_rgba_f32(
        bg, fg, mode=mode, opacity=opacity,
        fg_alpha_mode=fg_alpha_mode, bg_alpha_mode=bg_alpha_mode, out_alpha_mode=out_alpha_mode,
    )
    return np.clip(np.rint(out * np.float32(255.0)), 0, 255).astype(np.uint8)
