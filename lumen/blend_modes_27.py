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
