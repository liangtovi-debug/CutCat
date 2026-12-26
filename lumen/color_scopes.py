"""Bounded, display-referred scopes of the decoded 8-bit preview, not a meter.

The renderer's Rec.709 preview is already decoded to RGB by the preview converter. These scopes
neither expand video range a second time nor linearize the encoded R'G'B'.
Y', Cb and Cr use the BT.709 coefficients (not the BT.601 matrix). The RGB
parade displays those same decoded channel codes, not three luma waveforms.

At most 256 x 256 nearest-neighbour samples are examined. Sampling is explicit:
small details may be missed, and values clipped upstream cannot be recovered.
Counts stay integer and unnormalized; only trace brightness is logarithmic.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PySide6.QtCore import Signal, QEvent, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QBoxLayout, QHBoxLayout, QSizePolicy, QVBoxLayout

from .i18n import locale_events, tr
from .i18n_widgets import QComboBox, QLabel, QWidget


SAMPLE_SIDE = 256
CODE_BINS = 256
VECTOR_BINS = 257  # An odd grid has an exact neutral center.
_R, _G, _B, _UNIT = 2126, 7152, 722, 10000
KR, KG, KB = _R / _UNIT, _G / _UNIT, _B / _UNIT
CHANNEL_COLORS = ('#ef7979', '#79d5a1', '#7aa9ed')
TARGET_COLORS = ('#ef7979', '#e7d37d', '#79d5a1', '#79d5d5', '#7aa9ed', '#d495dc')
TARGET_RGB = (
    ('R', (1., 0., 0.)), ('Y', (1., 1., 0.)), ('G', (0., 1., 0.)),
    ('C', (0., 1., 1.)), ('B', (0., 0., 1.)), ('M', (1., 0., 1.)),
)
SKIN_TONE_ANGLE_DEG = 123.0


def skin_tone_line_endpoints(rect: QRectF) -> tuple[QPointF, QPointF]:
    """Return start/end screen points for the canonical 123° Rec.709 skin-tone I-line."""
    center = rect.center()
    rad = math.radians(SKIN_TONE_ANGLE_DEG)
    dx, dy = math.cos(rad), -math.sin(rad)
    # Start outside the central neutral spot so neutral density spots stay unobstructed.
    r0 = 0.06 * min(rect.width(), rect.height())
    r1 = 0.47 * min(rect.width(), rect.height())
    return QPointF(center.x() + dx * r0, center.y() + dy * r0), QPointF(center.x() + dx * r1, center.y() + dy * r1)
SCOPE_LIMITS = (
    'Scopes use sampled 8-bit RGB from the decoded Rec.709 preview, not source '
    'or 10-bit export values. The preview converter has already decoded video range; no second '
    'range expansion is applied. Sampling can miss small details. Upstream '
    'clipping, HDR, and display calibration cannot be measured here. '
    'Supported YUV frames use explicit matrix/range conversion; already-RGB backend frames are passed through, not color-verified. '
    'These scopes do not guarantee colorimetric equivalence.'
)
VECTOR_EXPLANATION = (
    'Cb is horizontal and Cr is vertical, using encoded Rec.709 R′G′B′. '
    'Targets are ideal color bars at 75% and 100% encoded RGB amplitude '
    '(low channels are zero), not saturation percentages or legal-range limits.'
)


@dataclass(frozen=True)
class ScopeData:
    """Raw sample counts; all arrays are read-only, without intensity clipping."""

    histogram: np.ndarray  # [channel, code]
    waveform: np.ndarray  # [255 - rounded Y' code, sampled x]
    parade: np.ndarray  # [channel, 255 - code, sampled x]
    vectorscope: np.ndarray  # [Cr descending, Cb ascending]
    source_size: tuple[int, int]  # width, height before sampling
    sampled_size: tuple[int, int]

    @property
    def sample_count(self) -> int:
        return self.sampled_size[0] * self.sampled_size[1]


def _validate_rgb(rgb: np.ndarray) -> None:
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.shape[0] == 0 or rgb.shape[1] == 0):
        raise ValueError('Scopes require a nonempty H x W x 3 uint8 RGB image.')


def _sample_size(width: int, height: int) -> tuple[int, int]:
    longest = max(width, height)
    if longest <= SAMPLE_SIDE:
        return width, height
    return max(1, width * SAMPLE_SIDE // longest), max(1, height * SAMPLE_SIDE // longest)


def _samples(pixels: np.ndarray) -> np.ndarray:
    height, width = pixels.shape[:2]
    sw, sh = _sample_size(width, height)
    xs = ((2 * np.arange(sw, dtype=np.int64) + 1) * width) // (2 * sw)
    ys = ((2 * np.arange(sh, dtype=np.int64) + 1) * height) // (2 * sh)
    return np.ascontiguousarray(pixels[ys[:, None], xs[None, :]])


def sample_rgb(rgb: np.ndarray) -> np.ndarray:
    """Bounded center-of-cell point samples; never interpolate new RGB codes."""
    _validate_rgb(rgb)
    return _samples(rgb)


def rgb_from_qimage(image: QImage) -> np.ndarray:
    """Sample packed preview pixels before format conversion or unpremultiplication.

    Qt fast scaling chooses the lower neighbor at some cell boundaries; a
    512→256 conversion could otherwise sample the opposite checkerboard phase
    to the RGB worker. Both use the same center indices and ignore row padding.
    """
    if image.isNull():
        raise ValueError('Cannot analyze an empty preview image.')
    width, height = _sample_size(image.width(), image.height())
    if (width, height) != (image.width(), image.height()):
        if image.depth() >= 8 and image.format() != QImage.Format.Format_Indexed8:
            step = image.depth() // 8
            pixels = np.ndarray((image.height(), image.width(), step), dtype=np.uint8,
                                buffer=image.constBits(), strides=(image.bytesPerLine(), step, 1))
            selected = _samples(pixels)
            image = QImage(selected.data, width, height, selected.strides[0], image.format())
        else:
            # Mono and palette images are not decoder outputs. Keep their
            # color tables intact and bound the subsequent RGB conversion.
            image = image.scaled(width, height, Qt.AspectRatioMode.IgnoreAspectRatio,
                                 Qt.TransformationMode.FastTransformation)
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8,
                        count=image.height() * image.bytesPerLine())
    rows = raw.reshape(image.height(), image.bytesPerLine())
    return rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


def _encoded_components(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalized encoded RGB to Y', signed Cb and Cr, without clipping."""
    y = KR * rgb[..., 0] + KG * rgb[..., 1] + KB * rgb[..., 2]
    cb = (rgb[..., 2] - y) / (2 * (1 - KB))
    cr = (rgb[..., 0] - y) / (2 * (1 - KR))
    return y, cb, cr


def rec709_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Y' in [0, 1], Cb/Cr in [-0.5, 0.5] for uint8 RGB samples."""
    _validate_rgb(rgb)
    return _encoded_components(rgb.astype(np.float64) / 255.)


def vector_targets(amplitude: float = 1.) -> dict[str, tuple[float, float]]:
    """Ideal zero-low Rec.709 color bars, with the specified encoded amplitude.

    0.75 is exactly 75% signal amplitude, not a claim about HSL saturation and
    not an 8-bit quantized 191/255 patch. Traces may differ by a quantization bin.
    """
    if (isinstance(amplitude, (bool, np.bool_)) or not isinstance(amplitude, (int, float))
            or not math.isfinite(amplitude) or not 0 <= amplitude <= 1):
        raise ValueError('Reference amplitude must be finite and between 0 and 1.')
    rgb = np.array([color for _name, color in TARGET_RGB], dtype=np.float64) * amplitude
    _y, cb, cr = _encoded_components(rgb)
    return {name: (float(cb[i]), float(cr[i])) for i, (name, _color) in enumerate(TARGET_RGB)}


def analyze_rgb(rgb: np.ndarray) -> ScopeData:
    """Compute exact integer counts from bounded point samples of RGB codes."""
    _validate_rgb(rgb)
    source_size = (rgb.shape[1], rgb.shape[0])
    data = sample_rgb(rgb)
    height, width = data.shape[:2]
    histogram = np.stack([np.bincount(data[..., ch].ravel(), minlength=CODE_BINS)
                          for ch in range(3)]).astype(np.uint32)
    x = np.broadcast_to(np.arange(width, dtype=np.int64), (height, width))
    parade = np.stack([
        np.bincount(((255 - data[..., ch].astype(np.int64)) * width + x).ravel(),
                    minlength=CODE_BINS * width).reshape(CODE_BINS, width)
        for ch in range(3)
    ]).astype(np.uint32)
    # Preserve exact half-code ties until round-to-nearest-even. For
    # example, (0,14,76) has Y′ = 15.5, not 15.499999999999998.
    r, g, b = data.astype(np.int32).transpose(2, 0, 1)
    y = _R*r + _G*g + _B*b
    y_codes = np.rint(y / _UNIT).astype(np.int64)
    waveform = np.bincount(((255 - y_codes) * width + x).ravel(),
                           minlength=CODE_BINS * width).reshape(CODE_BINS, width).astype(np.uint32)
    half = (VECTOR_BINS - 1) // 2
    vx = half + np.rint((b*_UNIT - y) * half / (255*(_UNIT - _B))).astype(np.int64)
    vy = half - np.rint((r*_UNIT - y) * half / (255*(_UNIT - _R))).astype(np.int64)
    # Valid uint8 input fits the full square. Never clamp hidden outliers into
    # an edge bin if the math/input contract is changed later.
    if (np.any(vx < 0) or np.any(vx >= VECTOR_BINS)
            or np.any(vy < 0) or np.any(vy >= VECTOR_BINS)):
        raise ValueError('Decoded RGB chroma exceeds the scope coordinate range.')
    vectorscope = np.bincount((vy * VECTOR_BINS + vx).ravel(),
                             minlength=VECTOR_BINS ** 2).reshape(VECTOR_BINS, VECTOR_BINS).astype(np.uint32)
    for array in (histogram, waveform, parade, vectorscope):
        array.setflags(write=False)
    return ScopeData(histogram, waveform, parade, vectorscope, source_size, (width, height))


def analyze_qimage(image: QImage) -> ScopeData:
    """Analyze the already decoded RGB preview, preserving original dimensions."""
    data = analyze_rgb(rgb_from_qimage(image))
    return ScopeData(data.histogram, data.waveform, data.parade, data.vectorscope,
                     (image.width(), image.height()), data.sampled_size)


def _color_image(codes: np.ndarray, palette: np.ndarray) -> QImage:
    # Native QRgb words avoid per-pixel RGBA shuffling on every cached repaint.
    argb = palette[codes]
    height, width = codes.shape
    return QImage(argb.data, width, height, width * 4, QImage.Format.Format_ARGB32).copy()


def _density_image(counts: np.ndarray, color: str, maximum: int | None = None) -> QImage:
    maximum = max(1, int(counts.max()) if maximum is None else maximum)
    # An occupied bin must also contrast with the dotted grid, even next to
    # one bin containing most of the samples. Leave empty bins transparent.
    ink = np.array(QColor(color).getRgb()[:3])
    paper = np.array([16, 21, 27])
    rgb = np.rint(paper + np.linspace(.4, 1., 256)[:, None] * (ink-paper)).astype(np.uint32)
    palette = 0xff000000 | (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    palette[0] = 0
    level = np.log1p(counts) * (255 / math.log1p(maximum))
    return _color_image(np.minimum(np.ceil(level), 255).astype(np.uint8), palette)


def _rebin_counts(counts: np.ndarray, width: int, height: int) -> np.ndarray:
    """Aggregate bins before display reduction, never drop single-bin traces.

    QPainter's image downscaling can otherwise skip a saturated endpoint or a
    neutral vector spot completely. Each source bin maps to its nearest screen
    bin with endpoints preserved. Counts, not rendered RGB colors, are summed.
    No upsampling/allocation beyond the original grid is needed.
    """
    sh, sw = counts.shape
    width, height = max(1, min(sw, width)), max(1, min(sh, height))
    if (sw, sh) == (width, height):
        return counts
    xs = np.rint(np.arange(sw) * (width - 1) / max(1, sw - 1)).astype(np.int64)
    ys = np.rint(np.arange(sh) * (height - 1) / max(1, sh - 1)).astype(np.int64)
    indices = ys[:, None] * width + xs[None, :]
    return np.bincount(indices.ravel(), weights=counts.ravel(),
                       minlength=height * width).reshape(height, width).astype(np.uint32)


def scope_images(data: ScopeData, cache: dict, mode: str, rect: QRectF) -> list[QImage]:
    """One bounded per-frame cache for either monitor. Clear on data changes."""
    # At least one logical pixel between adjacent output bins. Rounding up
    # can produce a second reduction (and unmeasured omissions) in QPainter.
    width, height = int(rect.width()) + 1, int(rect.height()) + 1
    key = (mode, width, height)
    if key not in cache:
        if mode == 'parade':
            arrays = [_rebin_counts(counts, width, height) for counts in data.parade]
            maximum = max(int(counts.max()) for counts in arrays)
            images = [_density_image(counts, color, maximum)
                      for counts, color in zip(arrays, CHANNEL_COLORS)]
        else:
            counts = data.waveform if mode == 'waveform' else data.vectorscope
            color = '#a6dec3' if mode == 'waveform' else '#d4e6dd'
            images = [_density_image(_rebin_counts(counts, width, height), color)]
        if len(cache) >= 6:
            cache.clear()
        cache[key] = images
    return cache[key]


def _draw_density(painter, rect, image):
    # Snap the *edges* to whole device pixels. A half-pixel offset can
    # make Qt skip an endpoint, even if the image is not being downscaled.
    # Each logical cell is at least one pixel at 1x, more at HiDPI.
    device = painter.deviceTransform()
    inverse, ok = device.inverted()
    if not ok:
        return
    plane = device.mapRect(rect)
    x, y = math.floor(plane.left()), math.floor(plane.top())
    w = math.floor(plane.right()) - x + 1
    h = math.floor(plane.bottom()) - y + 1
    aperture = QRectF(x, y, w, h)
    # The extrema are bin centers. Clip the outer half cells, e.g. a
    # two-column source would otherwise extend 50% into adjacent panels.
    dx = round((w-image.width()) / (2*(image.width()-1))) if image.width() > 1 else 0
    dy = round((h-image.height()) / (2*(image.height()-1))) if image.height() > 1 else 0
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setClipRect(inverse.mapRect(aperture), Qt.ClipOperation.IntersectClip)
        painter.drawImage(inverse.mapRect(aperture.adjusted(-dx, -dy, dx, dy)), image)
    finally:
        painter.restore()


def vector_plot_rect(rect: QRectF) -> QRectF:
    """Cb/Cr from -0.5 to +0.5 with equal scales and room for target boxes."""
    side = max(1., min(rect.width(), rect.height()) - 8.)
    return QRectF(rect.center().x() - side/2, rect.center().y() - side/2, side, side)


def _vectors(painter, bounds, rect):
    painter.fillRect(rect, QColor('#10151b'))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    center = rect.center()
    painter.setPen(QPen(QColor('#35404d'), 1, Qt.PenStyle.DotLine))
    painter.drawLine(QPointF(rect.left(), center.y()), QPointF(rect.right(), center.y()))
    painter.drawLine(QPointF(center.x(), rect.top()), QPointF(center.x(), rect.bottom()))
    # Canonical 123° Skin-Tone I-Line indicator (between Red & Yellow targets)
    p_start, p_end = skin_tone_line_endpoints(rect)
    painter.setPen(QPen(QColor(242, 179, 124, 175), 1.2, Qt.PenStyle.DashLine))
    painter.drawLine(p_start, p_end)
    if rect.width() >= 96:
        painter.setPen(QColor(242, 179, 124, 195))
        painter.drawText(QPointF(p_end.x() - 16, max(rect.top() + 10, p_end.y() - 3)), 'I')
    painter.setBrush(Qt.BrushStyle.NoBrush)
    radius = min(3., max(1., rect.width()/20))
    for amplitude in (1., .75):
        style = Qt.PenStyle.SolidLine if amplitude == 1. else Qt.PenStyle.DotLine
        for (cb, cr), color in zip(vector_targets(amplitude).values(), TARGET_COLORS):
            pos = QPointF(center.x()+cb*rect.width(), center.y()-cr*rect.height())
            painter.setPen(QPen(QColor(color), 1, style))
            painter.drawRect(QRectF(pos.x()-radius, pos.y()-radius, 2*radius, 2*radius))

    # Axis annotations stay outside the square and never obscure samples.
    metrics = painter.fontMetrics()
    captions = ('Cr ↑ ±0.5', 'Cb → ±0.5')
    if (bounds.right()-rect.right() > max(map(metrics.horizontalAdvance, captions))+12
            and bounds.height() >= metrics.height()*2):
        painter.setPen(QColor('#9aabba'))
        for i, label in enumerate(captions):
            painter.drawText(QPointF(rect.right()+8, center.y()+i*metrics.height()-metrics.descent()), label)


def _histogram(painter, bounds, data):
    # Each nonempty code contributes a column. Coincident columns combine
    # by channel maxima (neutral for equal RGB). Do not smooth missing codes.
    fm = painter.fontMetrics()
    font_h = fm.height()
    labels = (bounds.height() >= font_h + 18 and bounds.width() > 54
              and bounds.width() > fm.horizontalAdvance('0  255'))
    rect = bounds.adjusted(3, 2, -3, -font_h-2 if labels else -2)
    painter.fillRect(rect, QColor('#10151b'))
    painter.setPen(QPen(QColor('#35404d'), 1, Qt.PenStyle.DotLine))
    for frac in (.25, .5, .75):
        x = rect.left()+rect.width()*frac
        painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
    if labels:
        painter.setPen(QColor('#9aabba'))
        for text, align in (('0', Qt.AlignmentFlag.AlignLeft), ('255', Qt.AlignmentFlag.AlignRight)):
            painter.drawText(QRectF(bounds.left(), rect.bottom()+1, bounds.width(), font_h),
                             align | Qt.AlignmentFlag.AlignVCenter, text)
    # Union the measured columns before compositing. An 8-entry lookup
    # table handles every combination of overlapping RGB channels, including
    # equal gray, independently of paint order. No lines between empty bins.
    w = min(256, int(rect.width())+1)
    h = min(1024, int(rect.height())+1)
    cols = np.rint(np.arange(256)*(w-1)/255).astype(np.int32)
    rows = np.arange(h-1, -1, -1)[:, None]
    codes = np.zeros((h, w), dtype=np.uint8)
    values = np.log1p(data.histogram) * ((h-1) / math.log1p(max(1, int(data.histogram.max()))))
    for channel, values_ch in enumerate(values):
        peaks = np.zeros(w)
        np.maximum.at(peaks, cols, values_ch)
        codes |= ((peaks > 0) & (rows <= np.rint(peaks))).astype(np.uint8) << channel
    palette = np.array([0, 0xffe75b5b, 0xff5be75b, 0xffe7e75b, 0xff5b5be7,
                        0xffe75be7, 0xff5be7e7, 0xffe7e7e7], dtype=np.uint32)
    _draw_density(painter, rect, _color_image(codes, palette))
    return rect


def _levels(painter, bounds, rgb):
    fm = painter.fontMetrics()
    gutter = fm.horizontalAdvance('255') + 5.
    gap = 5. if bounds.width() < 180 else 9.
    channels = 3 if rgb else 1
    if bounds.width() < gutter+channels*25 or bounds.height() < 2*fm.height()+2:
        gutter = 0.
    heading = 0.
    if rgb and bounds.height() >= fm.height()+28 and bounds.width() >= gutter+3*22:
        heading = 16. if bounds.height() < 100 else 22.
        labels_fit = (fm.tightBoundingRect('R′G′B′').height() <= heading-2
                      and heading+max(16, 1.5*fm.height()) <= bounds.height())
        if not labels_fit:
            heading = 0.
    pad = max(2., fm.height() / 2) if gutter else 2.
    width = max(1., (bounds.width()-gutter-4-gap*(channels-1))/channels)
    top = bounds.top()+max(pad, heading)
    rects = []
    for ch in range(channels):
        rect = QRectF(bounds.left()+gutter+2+ch*(width+gap), top, width,
                      max(1., bounds.bottom()-pad-top))
        rects.append(rect)
        painter.fillRect(rect, QColor('#10151b'))
        if heading:
            painter.setPen(QColor(CHANNEL_COLORS[ch]))
            painter.drawText(QRectF(rect.left(), bounds.top(), width, heading-1),
                             Qt.AlignmentFlag.AlignCenter, ('R′', 'G′', 'B′')[ch])
        levels = (0, 64, 128, 192, 255) if rect.height() >= 4.2*fm.height() else (0, 255)
        for code in levels:
            y = rect.bottom()-rect.height()*code/255
            painter.setPen(QPen(QColor('#35404d'), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            if gutter and not ch:
                painter.setPen(QColor('#9aabba'))
                painter.drawText(QRectF(bounds.left(), y-pad, gutter-3, 2*pad),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(code))
    return tuple(rects)


def paint_scope(painter: QPainter, mode: str, rect: QRectF, data: ScopeData, cache: dict) -> tuple[QRectF, ...]:
    """Draw one panel and expose its sample-center coordinates to both monitors."""
    painter.save()
    try:
        painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
        if mode == 'histogram':
            return (_histogram(painter, rect, data),)
        if mode == 'vectorscope':
            plots = (vector_plot_rect(rect),)
            _vectors(painter, rect, plots[0])
        elif mode in ('waveform', 'parade'):
            plots = _levels(painter, rect, mode == 'parade')
        else:
            raise ValueError('Unknown scope mode.')
        # The data goes last, above all guides, including the neutral cross.
        for plot, image in zip(plots, scope_images(data, cache, mode, plots[0])):
            _draw_density(painter, plot, image)
        return plots
    finally:
        painter.restore()


class _ScopeCanvas(QWidget):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        # The editor's viewer shares vertical space with playback and timeline
        # controls. Never force a 200px graph into its ~100px compact allocation.
        self.setMinimumSize(0, 50)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(400, 100)

    def _text(self, painter, rect, text, color='#9aabba', align=Qt.AlignmentFlag.AlignCenter):
        painter.setPen(QColor(color))
        painter.drawText(rect, align, text)

    def _parade(self, painter):
        return paint_scope(painter, 'parade', QRectF(self.rect()), self.owner.data, self.owner._images)

    def _histogram_waveform(self, painter):
        compact = self.height() < 100
        top = max(16 if compact else 23, painter.fontMetrics().height()+1)
        if top+20 > self.height():
            top = 0
        width = max(1., (self.width()-6)/2)
        for i, (mode, name, short) in enumerate((
                ('histogram', tr('RGB histogram'), 'RGB'),
                ('waveform', tr('Luma waveform'), 'Y′'))):
            left = i*(width+6)
            title = short if compact or painter.fontMetrics().horizontalAdvance(name) > width else name
            if top and painter.fontMetrics().horizontalAdvance(title) <= width:
                self._text(painter, QRectF(left, 0, width, top-1), title)
            paint_scope(painter, mode, QRectF(left, top, width, self.height()-top),
                        self.owner.data, self.owner._images)

    def vector_rect(self) -> QRectF:
        return vector_plot_rect(QRectF(self.rect()))

    def _vectorscope(self, painter):
        return paint_scope(painter, 'vectorscope', QRectF(self.rect()), self.owner.data, self.owner._images)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#090B10'))
        if self.owner.data is None:
            text = tr('Preview out of date · rebuild preview for scopes.') if self.owner.stale else tr('No preview frame · build or play preview.')
            self._text(painter, QRectF(self.rect()).adjusted(12, 6, -12, -6), text,
                       align=Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)
            return
        if self.owner.stale:
            painter.setOpacity(.35)
        if self.owner.mode == 'vectorscope':
            self._vectorscope(painter)
        elif self.owner.mode == 'histogram_waveform':
            self._histogram_waveform(painter)
        else:
            self._parade(painter)
        if self.owner.stale:
            painter.setOpacity(1.)
            rect = QRectF(self.rect()).adjusted(6, 22, -6, -6)
            painter.fillRect(rect, QColor(16, 21, 27, 160))
            self._text(painter, rect, tr('Preview out of date · rebuild preview for scopes.'),
                       '#e9bc78', Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)


def scope_description(proxy, data):
    if data is None:
        return str(tr('No preview frame · build or play preview.'))
    if proxy:
        title = tr('Live proxy · 8-bit RGB · {width}×{height} samples',
                   width=data.sampled_size[0], height=data.sampled_size[1])
        limits = tr('Proxy colors are unverified. BT.709 describes the scope math only. '
                    'Sampling can miss small details. This is not a 10-bit, HDR or calibration measurement.')
    else:
        title = tr('8-bit decoded Rec.709 preview · {width}×{height} samples',
                   width=data.sampled_size[0], height=data.sampled_size[1])
        limits = tr(SCOPE_LIMITS)
    return str(title) + '\n\n' + str(limits)


class _ScopeSourceLabel(QLabel):
    """Reflow this short caption without Qt height-for-width minima.

    Automatic word-wrap makes a custom painted sibling's preferred height a
    minimum-height-for-width in outer QBoxLayouts. An explicit two-line caption
    is enough at narrow widths and leaves the graph normally compressible.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source_text = ''
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_source_text(self, text, short):
        self._source_text = str(text)
        self._short = str(short)
        self._fit_text()

    def _fit_text(self):
        fm = self.fontMetrics()
        text = self._source_text
        short = getattr(self, '_short', text)
        # Keep full wording when possible. Preserve source and trust state
        # even beside a wide native selector. Never elide a warning.
        choices = (text, short.replace('\n', ' · '), short)
        width = self.contentsRect().width()
        text = next((s for s in choices if all(fm.horizontalAdvance(line) <= width
                                               for line in s.split('\n'))), short)
        self.setText(text)
        self.setMinimumHeight(fm.height() + fm.lineSpacing() * text.count('\n'))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, '_source_text'):
            self._fit_text()


class Scopes(QWidget):
    """Selectable preview scopes, with the existing set_image(QImage) interface.

    clear() is for project/source switches or an invalid frame. set_stale(True)
    explicitly marks retained old measurements. set_image does NOT clear that
    flag: only the owner, which knows the preview revision/mode, may do so.
    """

    shown = Signal()

    MODES = (
        ('parade', 'RGB parade'),
        ('vectorscope', 'Vectorscope · Rec.709'),
        ('histogram_waveform', 'Histogram + luma'),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data: ScopeData | None = None
        self.waiting = False
        self.stale = False
        self._live_proxy = False
        self.histogram = self.waveform = self.parade = self.vectorscope = None
        self._images = {}
        self._compact = False
        # An explicit compact floor is necessary: QWidget's wrapped-label
        # height-for-width negotiation can otherwise collapse this whole panel
        # to its selector row while the sibling video consumes all extra space.
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(2)
        row = QHBoxLayout()
        self._header = row
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.source_label = _ScopeSourceLabel()
        self.source_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.source_label, 1)
        self.mode_choice = QComboBox()
        self.mode_choice.setObjectName('scopeMode')
        self.mode_choice.setAccessibleName(tr('Scope mode'))
        for key, label in self.MODES:
            self.mode_choice.addItem(tr(label), key)
        row.addWidget(self.mode_choice, 1)
        layout.addLayout(row)
        self.canvas = _ScopeCanvas(self)
        layout.addWidget(self.canvas, 1)
        self.detail_label = QLabel()
        self.detail_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.detail_label)
        self.setToolTip(tr(SCOPE_LIMITS))
        self.source_label.setToolTip(tr(SCOPE_LIMITS))
        self.mode_choice.currentIndexChanged.connect(self._mode_changed)
        locale_events.changed.connect(self._retranslate)
        self._retranslate()

    @property
    def mode(self) -> str:
        return self.mode_choice.currentData()

    def set_mode(self, mode: str) -> None:
        index = self.mode_choice.findData(mode)
        if index < 0:
            raise ValueError('Unknown scope mode.')
        self.mode_choice.setCurrentIndex(index)

    def sizeHint(self) -> QSize:
        return QSize(480, 210)

    def minimumSizeHint(self) -> QSize:
        # Two real rows in compact mode: native selector/source caption and a
        # reduced graph. Explanatory legends remain available in tooltips.
        margins = self.layout().contentsMargins()
        height = (self._header.minimumSize().height() + self.canvas.minimumHeight()
                  + margins.top() + margins.bottom() + self.layout().spacing())
        return QSize(240, height)

    def _reserve_canvas_height(self):
        # Native/style/font metrics can change after construction. Reserve the
        # actual header plus the graph floor; a fixed panel height steals space
        # from the custom-painted graph when the video sibling stretches.
        height = self.minimumSizeHint().height()
        if self.minimumHeight() != height:
            self.setMinimumHeight(height)
            self.updateGeometry()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest and hasattr(self, 'canvas'):
            self._reserve_canvas_height()
        return result

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._compact = self.height() < 240
        self._retranslate()

    def _plot_images(self, mode, rect):
        return scope_images(self.data, self._images, mode, rect)

    def _mode_changed(self, _index=None):
        self._retranslate()

    def _retranslate(self, _locale=None):
        if self.stale:
            label = tr('Out of date')
        elif self.data is None:
            label = tr('No preview frame')
        elif self.waiting:
            label = tr('Updating · previous proxy') if self._live_proxy else tr('Updating · previous preview')
        elif self._live_proxy:
            label = tr('Live proxy · 8-bit RGB · unverified')
        else:
            label = tr('Current · 8-bit decoded Rec.709 preview')
        if self.stale or self.data is None:
            short = label
        elif self.waiting:
            short = tr('Updating\nPrevious proxy') if self._live_proxy else tr('Updating\nPrevious preview')
        elif self._live_proxy:
            short = tr('Live proxy\nUnverified')
        else:
            short = tr('Current · 8-bit\nRec.709 preview')
        self.source_label.set_source_text(label, short)
        source_tip = scope_description(self._live_proxy, self.data)
        self.source_label.setToolTip(source_tip)
        self.setToolTip(source_tip)
        self.mode_choice.setItemText(1, tr('Vectorscope') if self._live_proxy or self.width() < 410
                                     else tr('Vectorscope · Rec.709'))
        # When the status and the selector no longer fit side by side,
        # give each a full row. Account for both in the graph floor.
        fm = self.source_label.fontMetrics()
        # Keep row direction stable when the playback clock alternates
        # between the last sample and the next measurement.
        minimum = max(fm.horizontalAdvance(line)
                      for sample in (tr('Current · 8-bit\nRec.709 preview'),
                                     tr('Live proxy\nUnverified'), tr('Updating\nPrevious proxy'),
                                     tr('Updating\nPrevious preview'), tr('No preview frame'), tr('Out of date'))
                      for line in str(sample).split('\n'))
        margins = self.layout().contentsMargins()
        row_space = self.width() - margins.left() - margins.right() - self._header.spacing()
        selector = max(self.mode_choice.minimumSizeHint().width(), self.mode_choice.minimumWidth())
        stacked = row_space < minimum + selector + 6
        self._header.setDirection(QBoxLayout.Direction.TopToBottom if stacked
                                  else QBoxLayout.Direction.LeftToRight)
        self._header.setStretch(0, 0 if stacked else 1)
        if self.mode == 'vectorscope':
            self.detail_label.setText(tr('Targets: 75% dotted / 100% solid RGB amplitude · not HDR'))
            self.detail_label.setToolTip(tr(VECTOR_EXPLANATION))
        else:
            self.detail_label.setText(tr('Encoded RGB / Y′ 0–255 · logarithmic density · not HDR'))
            self.detail_label.setToolTip(tr(SCOPE_LIMITS))
        legend_fits = self.detail_label.fontMetrics().horizontalAdvance(self.detail_label.text()) <= self.width() - 12
        self.detail_label.setVisible(not self._compact and legend_fits)
        # The preview boundary stays visible at every size. Compact mode only
        # removes secondary sample counts/legend, never the source description.
        self.canvas.setToolTip(tr(VECTOR_EXPLANATION) if self.mode == 'vectorscope' else source_tip)
        self.canvas.setAccessibleName(self.mode_choice.currentText())
        self.canvas.setAccessibleDescription(tr('Preview out of date · rebuild preview for scopes.')
                                             if self.stale else self.source_label.text())
        self._reserve_canvas_height()
        self.canvas.update()

    def set_image(self, image: QImage, *, _from_live_proxy: bool = False) -> None:
        if image.isNull():
            self.clear()
            return
        if not _from_live_proxy:
            self._live_proxy = False
        self._accept_data(analyze_qimage(image))

    def set_live_analysis(self, data: ScopeData) -> None:
        """Apply a completed analysis on the Qt owner thread only."""
        self.set_measurement(data, proxy=True)

    def showEvent(self, event):
        super().showEvent(event)
        self.shown.emit()

    def set_measurement(self, data: ScopeData, *, proxy: bool):
        self._live_proxy = proxy
        self.stale = False
        self._accept_data(data)

    def set_waiting(self, pending: bool):
        if self.waiting != pending:
            self.waiting = pending
            self._retranslate()

    def _accept_data(self,data: ScopeData) -> None:
        self.waiting = False
        self.data = data
        self.histogram = self.data.histogram
        self.waveform = self.data.waveform
        self.parade = self.data.parade
        self.vectorscope = self.data.vectorscope
        self._images = {}
        self._retranslate()

    def set_live_proxy(self, image: QImage) -> None:
        """Update scopes from a current-revision live proxy monitor frame."""
        if image.isNull():
            return
        self._live_proxy = True
        self.stale = False
        self.set_image(image, _from_live_proxy=True)

    def clear(self) -> None:
        self.data = None
        self.histogram = self.waveform = self.parade = self.vectorscope = None
        self._images = {}
        self.waiting = False
        self.stale = False
        self._live_proxy = False
        self._retranslate()

    def set_stale(self, stale: bool = True) -> None:
        self.waiting = False
        self.stale = bool(stale)
        self._retranslate()
