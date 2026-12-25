"""Area fit of already oriented, scene-linear BT.2020 RGB. No transfer or clipping."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

_MAX_SIDE = 8192
_MAX_PIXELS = 16_777_216
_TILE_PIXELS = 65_536


def _dimensions(width, height):
    if (type(width) is not int or type(height) is not int
            or not 1 <= width <= _MAX_SIDE or not 1 <= height <= _MAX_SIDE
            or width * height > _MAX_PIXELS):
        raise ValueError('Unsupported linear picture dimensions.')


def _validate(rgb, width, height, cancel_check=None):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Linear picture must be float32 HWC RGB.')
    h, w, _ = rgb.shape
    _dimensions(w, h)
    _dimensions(width, height)
    rows = _TILE_PIXELS // w
    for start in range(0, h, rows):
        if cancel_check is not None:
            cancel_check()
        if not np.isfinite(rgb[start:start + rows]).all():
            raise ValueError('Linear picture must be finite.')


def _column_spans(source, target):
    # Express both grids in integer ticks. Each interval between adjacent
    # edges belongs to one input pixel and one destination footprint.
    boundaries = np.arange(target + 1) * source
    edges = np.union1d(np.arange(source + 1) * target, boundaries)
    return edges[:-1] // target, np.diff(edges), np.searchsorted(edges, boundaries[:-1])


def fit_linear(rgb: np.ndarray, width: int, height: int, *,
               cancel_check: Callable[[], None] | None = None) -> np.ndarray:
    """Average the complete source footprint of each output sample.

    Width and height are the analysis plan's active display size. Integer
    overlap weights and float64 sums avoid rounding between axes. Only the
    result is frame-sized; temporary stripes are bounded by the source width.
    Equal dimensions preserve the input array exactly.
    """
    _validate(rgb, width, height, cancel_check)
    h, w, _ = rgb.shape
    if width > w or height > h:
        raise ValueError('Linear fit cannot enlarge the picture.')
    if (width, height) == (w, h):
        return rgb

    # For small integer ratios, equally weighted strided sums avoid gathering
    # samples or expanding the input along either axis (notably UHD to HD).
    dy = h // height if h % height == 0 and h // height <= 8 else None
    dx = w // width if w % width == 0 and w // width <= 8 else None
    if dx is None:
        indices, overlaps, starts = _column_spans(w, width)
    area = (dy or h) * (dx or w)
    output = np.empty((height, width, 3), dtype=np.float32)
    rows = _TILE_PIXELS // w
    for first in range(0, height, rows):
        if cancel_check is not None:
            cancel_check()
        stop = min(first + rows, height)
        if dy is not None:
            block = rgb[first * dy:stop * dy:dy].astype(np.float64)
            for offset in range(1, dy):
                block += rgb[first * dy + offset:stop * dy:dy]
        else:
            block = np.empty((stop - first, w, 3), dtype=np.float64)
            for y in range(first, stop):
                # All interior rows have full weight. Only the two boundary
                # rows may be split. Contract in place even for very tall fits.
                start, skip = divmod(y * h, height)
                end, tail = divmod((y + 1) * h + height - 1, height)
                weights = np.full(end - start, height, dtype=np.float64)
                weights[0] -= skip
                weights[-1] = tail + 1
                np.einsum('i,ijk->jk', weights, rgb[start:end], dtype=np.float64,
                          out=block[y - first])
        if dx is None:
            expanded = np.take(block, indices, axis=1)
            expanded *= overlaps[None, :, None]
            sums = np.add.reduceat(expanded, starts, axis=1)
        elif dx == 1:
            sums = block
        else:
            sums = block[:, ::dx].copy()
            for offset in range(1, dx):
                sums += block[:, offset::dx]
        np.divide(sums, area, out=output[first:stop])
    return output


def centered_canvas(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pad the active picture symmetrically with scene-linear RGB zero."""
    _validate(rgb, width, height)
    h, w, _ = rgb.shape
    dx, dy = width - w, height - h
    if min(dx, dy) < 0 or dx % 2 or dy % 2:
        raise ValueError('Canvas requires equal whole-pixel margins on opposite sides.')
    if not dx and not dy:
        return rgb
    x, y = dx // 2, dy // 2
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    canvas[y:y + h, x:x + w] = rgb
    return canvas
