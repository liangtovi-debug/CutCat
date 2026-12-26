"""Photometric regressions for actual Qt paint paths on the four-scope monitor.

All reference points are calculated from encoded RGB independently of the
application's scope math. The background is the *same plot* with its samples
removed so target squares, axis marks and labels cannot pass as signal.
"""
from dataclasses import replace
import math
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, QRectF
from PySide6.QtGui import QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QApplication

from lumen.color_scopes import analyze_rgb
from lumen.i18n import set_locale, tr
from lumen.ui_layouts import QuadScopesDeck


BARS = dict(R=(1, 0, 0), Y=(1, 1, 0), G=(0, 1, 0), C=(0, 1, 1), B=(0, 0, 1), M=(1, 0, 1))
MODES = ('parade', 'waveform', 'vectorscope', 'histogram')
SIZES = [(220, 220, 1.), (62, 43, 1.), (99, 177, 1.25), (263, 92, 1.5), (376, 351, 2.)]


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _raster(w, h, dpr):
    target = QImage(round(w*dpr), round(h*dpr), QImage.Format.Format_RGB32)
    target.setDevicePixelRatio(dpr)
    target.fill(0xff090a0e)
    return target


def _pixels(image):
    converted = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(converted.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[..., :3].copy()


def _paint(mode, data, width=220, height=220, dpr=1., antialias=True):
    deck = QuadScopesDeck()
    deck._data = data
    image = _raster(width+20, height+20, dpr)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, antialias)
        rects = getattr(deck, '_paint_'+mode)(painter, QRectF(10, 10, width, height))
    finally:
        painter.end()
    return _pixels(image), rects


def _contrast(signal, blank):
    return np.abs(signal.astype(np.int16) - blank).max(axis=-1)


def _isolated(mode, data, width, height, dpr):
    background = replace(data, **{mode: np.zeros_like(getattr(data, mode))})
    measured, rects = _paint(mode, data, width, height, dpr)
    blank, controls = _paint(mode, background, width, height, dpr)
    assert rects == controls and len(rects) == (3 if mode == 'parade' else 1)
    for region in rects:
        assert QRectF(10, 10, width, height).contains(region)
        assert region.width() >= 8 and region.height() >= 8
    return measured, _contrast(measured, blank), rects


def _window(x, y, dpr, radius):
    # Distance in logical pixels from physical pixel centers. Include both
    # neighbors at a half-pixel boundary and round only after mapping.
    return (slice(math.ceil((y-radius)*dpr-.5), math.floor((y+radius)*dpr-.5)+1),
            slice(math.ceil((x-radius)*dpr-.5), math.floor((x+radius)*dpr-.5)+1))


def _near(signal, x, y, dpr, radius=1.5):
    peak = signal[_window(x, y, dpr, radius)].max()
    assert peak >= 20, (x, y, dpr, peak)


def _cb_cr(r, g, b):
    y = (.2126*r + .7152*g + .0722*b)
    return (b-y)/1.8556, (r-y)/1.5748


@pytest.mark.parametrize('antialias', [False, True])
@pytest.mark.parametrize('name', [*BARS, 'gray', 'red75'])
def test_secondary_visible_patch(app, name, antialias):
    rgb = dict(gray=(128, 128, 128), red75=(191, 0, 0)).get(name)
    if rgb is None:
        rgb = tuple(c*255 for c in BARS[name])
    data = analyze_rgb(np.full((32, 32, 3), rgb, np.uint8))
    assert int(data.vectorscope.max()) == 1024
    empty = replace(data, vectorscope=np.zeros_like(data.vectorscope))
    diff = (_paint('vectorscope', data, antialias=antialias)[0]
            != _paint('vectorscope', empty, antialias=antialias)[0]).any(axis=-1)
    print(name, 'antialias', antialias, 'raw', int(data.vectorscope.sum()), 'pixels', int(diff.sum()))
    assert diff.any(), f'{name} absent despite 1,024 coincident samples'


@pytest.mark.parametrize('width,height,dpr', SIZES)
def test_single_sample_six_bars_two_levels_and_neutral(app, width, height, dpr):
    # A single 1x1 input must be visible. 191 is nearest to 75% of 255;
    # it is *not* the exact reference target amplitude.
    colors = [tuple(code*v for v in rgb) for code in (191, 255) for rgb in BARS.values()]
    for rgb in colors + [(v, v, v) for v in (0, 128, 255)]:
        data = analyze_rgb(np.array([[rgb]], np.uint8))
        cb, cr = _cb_cr(*(value/255. for value in rgb))
        col, row = round((cb+.5)*256), round((.5-cr)*256)
        assert data.vectorscope[row, col] == data.vectorscope.sum() == 1
        _, diff, (plot,) = _isolated('vectorscope', data, width, height, dpr)
        assert plot.width() == plot.height()
        assert plot.width() > min(width, height) * .60
        x = plot.left() + plot.width()*col/256
        y = plot.top() + plot.height()*row/256
        _near(diff, x, y, dpr)
        ys, xs = np.nonzero(diff)
        assert np.abs((xs+.5)/dpr-x).max() < 2.5
        assert np.abs((ys+.5)/dpr-y).max() < 2.5


def test_ideal_target_boxes_are_at_encoded_amplitude(app):
    dpr = 2.
    data = analyze_rgb(np.zeros((1, 1, 3), np.uint8))
    empty = replace(data, vectorscope=np.zeros_like(data.vectorscope))
    grid, (plot,) = _paint('vectorscope', empty, 520, 470, dpr)
    for amplitude in (1., .75):
        for name, rgb in BARS.items():
            cb, cr = _cb_cr(*(amplitude*v for v in rgb))
            x = plot.center().x() + plot.width()*cb
            y = plot.center().y() - plot.height()*cr
            local = grid[_window(x, y, dpr, 4.25)].astype(np.int16)
            # Colored outlines sit on opposite sides of each ideal target,
            # unlike gray axes or a generic inscribed circle.
            primary = [i for i, high in enumerate(rgb) if high]
            secondary = [i for i, high in enumerate(rgb) if not high]
            contrast = local[..., primary].min(axis=-1) - local[..., secondary].max(axis=-1)
            iy, ix = np.nonzero(contrast > 22)
            assert ix.size, (name, amplitude, x, y)
            assert (np.ptp(ix) >= 4*dpr and np.ptp(iy) >= 4*dpr), (name, amplitude, x, y)
            for indices, dim in ((ix, 1), (iy, 0)):
                center = (indices.max()+indices.min()+1.)/2.
                assert abs(center-local.shape[dim]/2.) <= dpr


@pytest.mark.parametrize('width,height,dpr', SIZES)
def test_one_outlier_on_dense_gray_survives_sampling_and_plot_reduction(app, width, height, dpr):
    rgb = np.full((256, 256, 3), 128, np.uint8)
    rgb[-1, -1] = (255, 0, 0)
    data = analyze_rgb(rgb)
    assert data.vectorscope[128, 128] == 65535
    _, diff, (plot,) = _isolated('vectorscope', data, width, height, dpr)
    _near(diff, plot.center().x(), plot.center().y(), dpr)
    cb, _ = _cb_cr(1., 0., 0.)
    _near(diff, plot.left()+round((cb+.5)*256)*plot.width()/256, plot.top(), dpr)
    _, diff, (wave,) = _isolated('waveform', data, width, height, dpr)
    _near(diff, wave.right(), wave.bottom()-wave.height()*54/255, dpr)
    _, diff, plots = _isolated('parade', data, width, height, dpr)
    for plot, code in zip(plots, rgb[-1, -1]):
        _near(diff, plot.right(), plot.bottom()-plot.height()*int(code)/255, dpr)


@pytest.mark.parametrize('width,height,dpr', SIZES)
def test_luma_and_ordered_parade_keep_dark_light_chromatic_and_spatial_extremes(app, width, height, dpr):
    # Three straight sections with distinct chroma, plus the black and
    # white endpoints. Use full-width sampled runs to avoid any interpolation.
    stripes = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
    rgb = np.array([[stripes[min(4, i*5//256)] for i in range(256)]], np.uint8)
    data = analyze_rgb(rgb)
    _, luma, (wave,) = _isolated('waveform', data, width, height, dpr)
    parade, channels, plots = _isolated('parade', data, width, height, dpr)
    assert plots[0].right() < plots[1].left() < plots[1].right() < plots[2].left()
    for i in (0, 76, 128, 179, 255):
        codes = list(map(int, rgb[0, i]))
        level = round(sum(c*k for c, k in zip(codes, (.2126, .7152, .0722))))
        _near(luma, wave.left()+i*wave.width()/255, wave.bottom()-level*wave.height()/255, dpr)
        for ch, (plot, code) in enumerate(zip(plots, codes)):
            x, y = plot.left()+i*plot.width()/255, plot.bottom()-code*plot.height()/255
            _near(channels, x, y, dpr)
            local = parade[_window(x, y, dpr, 1.5)].astype(np.int16)
            assert (local[..., ch]-np.delete(local, ch, axis=-1).max(axis=-1)).max() >= 16


@pytest.mark.parametrize('width,height,dpr', SIZES)
def test_histogram_endpoints_isolated_counts_and_uninvented_codes(app, width, height, dpr):
    # Nine isolated codes, with exactly 1, 15 and 240 hits per channel.
    # A synthetic smoothing kernel would add bars at absent codes.
    values = [(0, 32, 64), (96, 128, 160), (192, 224, 255)]
    rgb = np.repeat(np.array(values, np.uint8), [1, 15, 240], axis=0)
    data = analyze_rgb(rgb.reshape(1, 256, 3))
    pixels, delta, (plot,) = _isolated('histogram', data, width, height, dpr)
    for codes, count in zip(values, (1, 15, 240)):
        for ch, code in enumerate(codes):
            x = plot.left()+code*plot.width()/255
            y = plot.bottom()-math.log1p(count)/math.log1p(240)*plot.height()
            _near(delta, x, y, dpr)
            strip = _window(x, y, dpr, 1.5)[1]
            peaks = np.nonzero(delta[:, strip] >= 20)[0]
            assert abs((peaks.min()+.5)/dpr-y) <= 2., (code, count, y, peaks.min())
            local = pixels[_window(x, y, dpr, 1.5)].astype(np.int16)
            assert (local[..., ch]-np.delete(local, ch, axis=-1).max(axis=-1)).max() >= 16
    # Distinct clusters of nonzero columns only; the 16-code gaps have
    # no measured signal. The 0, 128, and 255 samples exercise grid lines.
    mid_y = plot.bottom()-.08*plot.height()
    for code in range(16, 255, 32):
        x = plot.left()+code*plot.width()/255
        assert delta[int(mid_y*dpr), int(x*dpr)] < 20
    if width > 300:
        # On the enlarged plot, adjacent absent codes must stay empty too.
        for code in (94, 98, 126, 130, 253):
            x = plot.left()+code*plot.width()/255
            assert delta[int(mid_y*dpr), int(x*dpr)] < 20


def _render(data, width, height, dpr):
    """Use QWidget.render to exercise paintEvent without activating a display."""
    deck = QuadScopesDeck()
    deck._data = data
    deck.resize(width, height)
    assert (deck.width(), deck.height()) == (width, height)
    image = _raster(width, height, dpr)
    p = QPainter(image)
    try:
        deck.render(p, QPoint())
    finally:
        p.end()
    panes = deck._pane_rects()
    names = tuple(deck._titles())
    assert names == tuple(tr(k) for k in ('RGB Parade', 'Luma Waveform', 'Vectorscope', 'RGB Histogram'))
    metrics = QFontMetricsF(deck._title_font(), image)
    for text, (title, _) in zip(names, panes):
        assert metrics.horizontalAdvance(text) <= title.width(), text
        assert metrics.tightBoundingRect(text).height() <= title.height(), text
    return image, panes


DECK_SIZES = [(320, 180, 1.), (519, 320, 1.25), (1120, 132, 1.5), (1377, 270, 2.)]


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
@pytest.mark.parametrize('width,height,dpr', DECK_SIZES)
def test_quad_paint_event_places_each_signal_only_in_its_own_pane(app, width, height, dpr, locale):
    set_locale(locale)
    rgb = np.zeros((48, 256, 3), np.uint8)
    rgb[..., 0] = np.arange(256, dtype=np.uint8)
    rgb[..., 1] = 255-rgb[..., 0]
    rgb[..., 2] = 100
    data = analyze_rgb(rgb)
    full, panes = _render(data, width, height, dpr)
    assert len(panes) == 4
    seen = []
    for title, inner in panes:
        assert title.bottom() <= inner.top()
        for rect in (title, inner):
            assert rect.width() > 8 and rect.height() > 8
            assert QRectF(0, 0, width, height).contains(rect)
            assert not any(rect.intersects(other) for other in seen)
            seen.append(rect)
        # Each title has actual foreground pixels at this locale and DPR.
        roi = _pixels(full)[math.ceil(title.top()*dpr):int(title.bottom()*dpr),
                            math.ceil(title.left()*dpr):int(title.right()*dpr)]
        assert (roi.max(axis=2) > 75).sum() > 5
    order = [(inner.top(), inner.left()) for _, inner in panes]
    assert order == sorted(order)
    for mode, (_, pane) in zip(MODES, panes):
        omit = replace(data, **{mode: np.zeros_like(getattr(data, mode))})
        blank, same = _render(omit, width, height, dpr)
        assert same == panes
        changed = _contrast(_pixels(full), _pixels(blank)) >= 20
        ys, xs = np.nonzero(changed)
        assert len(xs) > 6, (mode, pane)
        assert ((xs+.5)/dpr >= pane.left()-1).all() and ((xs+.5)/dpr <= pane.right()+1).all()
        assert ((ys+.5)/dpr >= pane.top()-1).all() and ((ys+.5)/dpr <= pane.bottom()+1).all()



@pytest.mark.parametrize('mode', ['parade', 'waveform'])
@pytest.mark.parametrize('dpr', [1., 1.25, 1.5, 2.])
def test_occupied_top_and_bottom_rows_survive_fractional_geometry(app, mode, dpr):
    # Both extrema are present at every source x. A Qt raster fast path
    # truncated the last row in just one of the three fractional-width panels.
    stripes = np.zeros((2, 256, 3), np.uint8)
    stripes[1] = 255
    data = analyze_rgb(stripes)
    blank = replace(data, **{mode: np.zeros_like(getattr(data, mode))})
    deck = QuadScopesDeck()
    background = QuadScopesDeck()
    deck._data, background._data = data, blank

    def render(widget, bounds):
        image = _raster(bounds.width()+8, bounds.height()+8, dpr)
        p = QPainter(image)
        try:
            plots = getattr(widget, '_paint_'+mode)(p, bounds)
        finally:
            p.end()
        return _pixels(image), plots

    for side in (42, 61, 93, 117, 152, 187, 211, 220, 259, 271):
        for x in (3., 3.5):
            for span in (side, side+.5):
                bounds = QRectF(x, x, span, span)
                actual, plots = render(deck, bounds)
                control, reference = render(background, bounds)
                assert plots == reference
                diff = _contrast(actual, control)
                for plot in plots:
                    for y in (plot.top(), plot.bottom()):
                        _near(diff, plot.center().x(), y, dpr)
