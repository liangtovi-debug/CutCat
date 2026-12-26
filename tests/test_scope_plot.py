"""Pixel and sampling contracts independent of window geometry and screen profiles."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from lumen import color_scopes as scopes


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("fmt", ["RGB888", "BGR888", "RGBA8888", "RGBX8888", "ARGB32",
                                 "ARGB32_Premultiplied", "RGB32", "RGBA8888_Premultiplied"])
@pytest.mark.parametrize("size", [(512, 512), (514, 109), (128, 513)])
def test_qimage_and_rgb_preview_choose_the_same_center_samples(fmt, size):
    w, h = size
    arr = np.random.default_rng(12).integers(0, 256, (h, w, 3), np.uint8)
    image = QImage(arr.data, w, h, 3*w, QImage.Format.Format_RGB888).copy()
    image = image.convertToFormat(getattr(QImage.Format, 'Format_'+fmt))
    actual = scopes.analyze_qimage(image)
    expected = scopes.analyze_rgb(arr)
    image.fill(0)
    assert actual.source_size == expected.source_size == size
    assert actual.sampled_size == expected.sampled_size
    for mode in ("parade", "waveform", "histogram", "vectorscope"):
        np.testing.assert_array_equal(getattr(actual, mode), getattr(expected, mode), verbose=False)


@pytest.mark.parametrize("rgb", [(0,14,76), (1,42,45), (0,0,255), (0,255,255), (247,123,31)])
def test_luma_bin_rounds_exact_decimal_bt709_coefficients(rgb):
    r, g, b = rgb
    expected = round(Fraction(r*2126 + g*7152 + b*722, 10000))
    data = scopes.analyze_rgb(np.array([[rgb]], np.uint8))
    assert data.waveform[255-expected, 0] == 1


def _main_paint(widget, mode, data, width=364, height=119, dpr=1.):
    widget._accept_data(data)
    widget.canvas.resize(width, height)
    image = QImage(round(width*dpr), round(height*dpr), QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(dpr)
    image.fill(0xff090b10)
    p = QPainter(image)
    try:
        getattr(widget.canvas, '_'+mode)(p)
    finally:
        p.end()
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[...,2::-1].copy()


@pytest.mark.parametrize("dpr", [1., 1.25, 1.5, 2.])
def test_main_histogram_coincident_gray_is_neutral_and_zero_bins_draw_nothing(app, dpr):
    widget = scopes.Scopes()
    data = scopes.analyze_rgb(np.full((4, 5, 3), 128, np.uint8))
    actual = _main_paint(widget, 'histogram_waveform', data, dpr=dpr)
    empty = _main_paint(widget, 'histogram_waveform',
                        replace(data, histogram=np.zeros_like(data.histogram)), dpr=dpr)
    diff = (actual != empty).any(axis=2)
    y, x = np.nonzero(diff)
    assert x.size and np.ptp(x) <= 3*dpr
    assert np.ptp(y) > 65*dpr
    assert np.percentile(actual[diff].min(axis=1), 80) >= 180
    widget.close()


@pytest.mark.parametrize("dpr", [1., 1.25, 1.5, 2.])
def test_two_column_picture_stays_inside_each_main_parade(app, dpr):
    widget = scopes.Scopes()
    data = scopes.analyze_rgb(np.full((4, 2, 3), 144, np.uint8))
    actual = _main_paint(widget, 'parade', data, dpr=dpr)
    diff = (actual != _main_paint(widget, 'parade', replace(data, parade=np.zeros_like(data.parade)), dpr=dpr)).any(axis=2)
    assert diff.any()
    assert not diff[:, :round(14*dpr)].any(), "first channel paints across Y′ labels"
    for ch in range(3):
        channel = actual[..., ch].astype(int)
        others = actual[..., (ch+1)%3]
        assert np.count_nonzero(diff & (channel > 1.3*others)) >= 60*dpr
    widget.close()



@pytest.mark.parametrize("mode", ["parade", "waveform", "histogram", "vectorscope"])
def test_oversized_type_does_not_collapse_short_scope_panels(app, mode):
    rgb = np.zeros((2, 256, 3), np.uint8)
    rgb[1] = 255
    data = scopes.analyze_rgb(rgb)
    bounds = QRectF(8, 8, 145, 26)
    image = QImage(165, 48, QImage.Format.Format_RGB32)
    image.fill(0xff090b10)
    painter = QPainter(image)
    try:
        font = painter.font()
        font.setPixelSize(32)
        painter.setFont(font)
        plots = scopes.paint_scope(painter, mode, bounds, data, {})
        assert painter.font() == font
        assert not painter.hasClipping()
    finally:
        painter.end()
    for plot in plots:
        assert bounds.contains(plot)
        assert plot.height() >= 16 and plot.width() >= 16


@pytest.mark.parametrize("fmt", ["RGBA8888_Premultiplied", "ARGB32_Premultiplied"])
def test_packed_alpha_unpremultiplied_at_selected_positions_only(fmt):
    rgba = np.random.default_rng(8821).integers(0, 256, (130, 512, 4), np.uint8)
    image = QImage(rgba.data, 512, 130, 2048, QImage.Format.Format_RGBA8888)
    packed = image.convertToFormat(getattr(QImage.Format, 'Format_'+fmt))
    complete = packed.convertToFormat(QImage.Format.Format_RGB888)
    expected = np.frombuffer(complete.constBits(), np.uint8).reshape(130, 512, 3)[1::2, 1::2]
    np.testing.assert_array_equal(scopes.rgb_from_qimage(packed), expected)
