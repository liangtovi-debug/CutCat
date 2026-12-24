"""Opt-in packaged Qt checks. Synthetic RGB patches, no display changes."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRectF
from PySide6.QtGui import QImage, QPainter

from .color_scopes import analyze_rgb
from .ui_layouts import QuadScopesDeck


def _raster(deck, data, *, vector_only=False):
    deck.set_analysis(data)
    image = QImage(240, 240, QImage.Format.Format_RGB32) if vector_only else QImage(
        deck.width() * 2, deck.height() * 2, QImage.Format.Format_RGB32)
    image.fill(0xff090a0e)
    if not vector_only:
        image.setDevicePixelRatio(2.)
    painter = QPainter(image)
    try:
        if vector_only:
            deck._paint_vectorscope(painter, QRectF(10, 10, 220, 220))
        else:
            deck.render(painter, QPoint())
    finally:
        painter.end()
    return image


def _empty(d):
    return replace(d, **{name: np.zeros_like(getattr(d, name)) for name in
                         ('waveform', 'histogram', 'parade', 'vectorscope')})


def scope_checks(folder):
    deck = QuadScopesDeck()
    deck.resize(1120, 210)
    patches = []
    for v in (255, 191):
        patches.extend(((v, 0, 0), (v, v, 0), (0, v, 0), (0, v, v), (0, 0, v), (v, 0, v)))
    patches.append((128, 128, 128))
    try:
        for rgb in patches:
            data = analyze_rgb(np.full((32, 32, 3), rgb, dtype=np.uint8))
            r, g, b = rgb
            y = (2126*r + 7152*g + 722*b) / 10000.
            x_bin = round(128 + 128*(b-y)/(.9278*255))
            y_bin = round(128 - 128*(r-y)/(.7874*255))
            if data.vectorscope[y_bin, x_bin] != 1024 or data.waveform[255-round(y)].sum() != 1024:
                raise RuntimeError(f'Incorrect scope samples for RGB {rgb}')
            blank = _raster(deck, _empty(data), vector_only=True)
            actual = _raster(deck, data, vector_only=True)
            x, y = (round(14 + 211*b/256) for b in (x_bin, y_bin))
            if not any(actual.pixel(i, j) != blank.pixel(i, j)
                       for i in range(x-2, x+3) for j in range(y-2, y+3)):
                raise RuntimeError(f'Clipped vectorscope trace for RGB {rgb}')
        rgb = np.repeat(np.array([patches + [(0, 0, 0), (255, 255, 255)]], np.uint8), 10, axis=1)
        bars = analyze_rgb(np.repeat(rgb, 64, axis=0))
        for name, data in (('scope-deck.png', bars), ('scope-blank.png', _empty(bars))):
            if not _raster(deck, data).save(str(Path(folder) / name)):
                raise RuntimeError(f'Unable to save {name}')
        return {'points': len(patches), 'passed': True}
    finally:
        deck.close()
        deck.deleteLater()
