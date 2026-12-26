"""Crisp vector-painted category & effect card icons for CapCut-style icon grids."""
from __future__ import annotations

from functools import lru_cache
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF, QPixmap, QRadialGradient


def _new_canvas(w: int, h: int, dpr: float = 2.0) -> tuple[QPixmap, QPainter]:
    pm = QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    return pm, p


def _draw_card_base(p: QPainter, w: float, h: float, c1: str, c2: str, border: str) -> QRectF:
    r = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
    grad = QLinearGradient(r.topLeft(), r.bottomRight())
    grad.setColorAt(0.0, QColor(c1))
    grad.setColorAt(1.0, QColor(c2))
    p.setBrush(grad)
    p.setPen(QPen(QColor(border), 1.2))
    p.drawRoundedRect(r, 9, 9)
    return r


SOUND_COLORS = {
    'ui': ('#609bff', '#84e8ff'), 'transitions': ('#9572ff', '#eca7ff'),
    'impacts': ('#ff607e', '#ffc58f'), 'notifications': ('#32c5a4', '#aaffca'),
    'atmosphere': ('#7079ff', '#8eeaff'), 'foley': ('#f89c49', '#ffe495'),
    'local': ('#bb82ff', '#ffb7da'),
}


@lru_cache(maxsize=8)
def sound_filter_icon(key: str) -> QIcon:
    """Small category marks share the accent of the sound's waveform."""
    pm, p = _new_canvas(16, 16)
    color = QColor(SOUND_COLORS[key][1] if key in SOUND_COLORS else '#eeeaff')
    p.setPen(QPen(color, 1.55, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    if key == 'ui':
        p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in ((2, 2), (14, 7), (9, 9), (7, 14))]))
    elif key == 'transitions':
        for x in (3, 9):
            p.drawPolyline(QPolygonF([QPointF(x, 3), QPointF(x + 4, 8), QPointF(x, 13)]))
    elif key == 'impacts':
        p.translate(8, 8)
        for i in range(8):
            p.drawLine(QPointF(0, 3), QPointF(0, 7 if i % 2 == 0 else 5))
            p.rotate(45)
    elif key == 'notifications':
        bell = QPainterPath(QPointF(2, 11))
        bell.cubicTo(5, 8, 2, 2, 8, 2)
        bell.cubicTo(14, 2, 11, 8, 14, 11)
        bell.closeSubpath()
        p.drawPath(bell)
        p.drawLine(7, 14, 9, 14)
    elif key == 'atmosphere':
        moon = QPainterPath()
        moon.addEllipse(QRectF(2, 2, 12, 12))
        cutout = QPainterPath()
        cutout.addEllipse(QRectF(6, -1, 11, 11))
        p.drawPath(moon.subtracted(cutout))
    elif key == 'foley':
        for x, h in ((2, 2), (5, 5), (8, 3), (11, 6), (14, 1)):
            p.drawLine(x, 8 - h, x, 8 + h)
    elif key == 'local':
        p.drawRoundedRect(QRectF(1.5, 5, 13, 9), 2, 2)
        p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in ((2, 6), (2, 2), (6, 2), (9, 5))]))
    else:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        for x in (2, 9):
            for y in (2, 9):
                p.drawRoundedRect(QRectF(x, y, 5, 5), 1.3, 1.3)
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=256)
def sound_waveform_icon(category: str, peaks: tuple[int, ...]) -> QIcon:
    """Draw the peak envelope of a verified sound, with its category palette."""
    w, h = 108, 30
    pm, p = _new_canvas(w, h)
    first, last = SOUND_COLORS.get(category, SOUND_COLORS['local'])
    fill = QLinearGradient(0, 0, w, 0)
    fill.setColorAt(0, QColor(first))
    fill.setColorAt(1, QColor(last))
    p.setBrush(fill)
    p.setPen(Qt.PenStyle.NoPen)
    peaks = peaks or (0,) * 32
    top = max(1, max(peaks))
    stride = w / len(peaks)
    for i, peak in enumerate(peaks):
        height = 2 + (h - 2) * math.sqrt(peak / top)
        p.drawRoundedRect(QRectF((i + .17) * stride, (h - height) / 2, stride * .66, height), 1, 1)
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=32)
def effect_card_icon(kind: str) -> QIcon:
    """Return a crisp visual thumbnail tile icon representing a video effect."""
    w, h = 50, 36
    pm, p = _new_canvas(75, 54)
    p.scale(1.5, 1.5)
    base_key = kind.split(':')[0] if kind else ''

    if base_key == 'blur':
        _draw_card_base(p, w, h, '#22223a', '#131324', '#6b63a8')
        rg = QRadialGradient(QPointF(w / 2, h / 2), 14)
        rg.setColorAt(0.0, QColor(196, 178, 255, 230))
        rg.setColorAt(0.55, QColor(148, 120, 255, 120))
        rg.setColorAt(1.0, QColor(124, 92, 255, 0))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, h / 2), 14, 14)
    elif base_key == 'vignette':
        _draw_card_base(p, w, h, '#2c2947', '#0c0b14', '#7f78b0')
        rg = QRadialGradient(QPointF(w / 2, h / 2), 18)
        rg.setColorAt(0.0, QColor(235, 228, 255, 185))
        rg.setColorAt(0.55, QColor(90, 82, 130, 80))
        rg.setColorAt(1.0, QColor(8, 8, 14, 240))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(4, 4, w - 8, h - 8), 6, 6)
    elif kind == 'chroma_key_green':
        _draw_card_base(p, w, h, '#14472c', '#0d2b1b', '#38d67a')
        p.setBrush(QColor('#46f08c')); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, h / 2 - 4), 5, 5)
        p.drawRoundedRect(QRectF(w / 2 - 8, h / 2 + 2, 16, 10), 5, 5)
    elif kind == 'chroma_key_blue':
        _draw_card_base(p, w, h, '#152e59', '#0e1d3b', '#4e9aff')
        p.setBrush(QColor('#78b7ff')); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, h / 2 - 4), 5, 5)
        p.drawRoundedRect(QRectF(w / 2 - 8, h / 2 + 2, 16, 10), 5, 5)
    elif base_key == 'chroma_key':
        _draw_card_base(p, w, h, '#281d42', '#171226', '#c07bff')
        colors = ('#ff6b8b', '#ffd166', '#4ee0b0', '#5eb3ff')
        p.setPen(Qt.PenStyle.NoPen)
        for i, col in enumerate(colors):
            p.setBrush(QColor(col))
            p.drawEllipse(QPointF(13 + i * 8, h / 2), 5.0, 5.0)
    elif base_key == 'portrait_soften':
        _draw_card_base(p, w, h, '#3d2236', '#211320', '#f08cc4')
        rg = QRadialGradient(QPointF(w / 2, h / 2), 12)
        rg.setColorAt(0.0, QColor('#ffd9ec'))
        rg.setColorAt(1.0, QColor(240, 140, 196, 30))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, h / 2), 11, 11)
        p.setPen(QPen(QColor('#fff0f8'), 1.5))
        p.drawLine(QPointF(w / 2, 9), QPointF(w / 2, 14))
        p.drawLine(QPointF(w / 2 - 2.5, 11.5), QPointF(w / 2 + 2.5, 11.5))
    elif base_key == 'rgb_split':
        _draw_card_base(p, w, h, '#1b1429', '#100c19', '#ff5fa2')
        p.setPen(QPen(QColor(0, 238, 255, 200), 2.2))
        p.drawRoundedRect(QRectF(12, 9, 20, 18), 4, 4)
        p.setPen(QPen(QColor(255, 72, 138, 210), 2.2))
        p.drawRoundedRect(QRectF(18, 9, 20, 18), 4, 4)
    elif base_key == 'film_grain':
        _draw_card_base(p, w, h, '#2c251c', '#181410', '#d4a66a')
        p.setPen(QPen(QColor('#f0cf99'), 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(11, 8, 28, 20))
        p.setBrush(QColor('#f0cf99')); p.setPen(Qt.PenStyle.NoPen)
        for y in (10, 16, 22):
            p.drawRect(QRectF(6, y, 3, 3))
            p.drawRect(QRectF(41, y, 3, 3))
    elif base_key == 'directional_blur':
        _draw_card_base(p, w, h, '#172940', '#0e1726', '#66c2ff')
        for idx, (y, x0, x1, a) in enumerate(((11, 8, 34, 160), (18, 12, 42, 240), (25, 9, 36, 180))):
            p.setPen(QPen(QColor(138, 214, 255, a), 2.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(x0, y), QPointF(x1, y))
    elif base_key == 'dream_glow':
        _draw_card_base(p, w, h, '#30204c', '#181029', '#d2a2ff')
        rg = QRadialGradient(QPointF(w / 2, h / 2), 16)
        rg.setColorAt(0.0, QColor('#ffffff'))
        rg.setColorAt(0.42, QColor(225, 180, 255, 200))
        rg.setColorAt(1.0, QColor(150, 92, 255, 0))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, h / 2), 15, 15)
    elif base_key == 'vhs_retro':
        _draw_card_base(p, w, h, '#241e2e', '#100d16', '#f28c66')
        for y in range(8, 30, 4):
            p.setPen(QPen(QColor(255, 190, 150, 75), 1.0))
            p.drawLine(6, y, 44, y)
        p.setPen(QPen(QColor('#ff7a6b'), 2.0))
        p.drawLine(10, 16, 36, 16)
        p.setPen(QPen(QColor('#6be4ff'), 2.0))
        p.drawLine(14, 22, 40, 22)
    elif base_key == 'neon_edge':
        _draw_card_base(p, w, h, '#101428', '#080a16', '#56f0ff')
        p.setPen(QPen(QColor('#56f0ff'), 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(QPolygonF([QPointF(25, 7), QPointF(39, 28), QPointF(11, 28)]))
        p.setPen(QPen(QColor('#ff54c8'), 1.5))
        p.drawPolygon(QPolygonF([QPointF(25, 12), QPointF(34, 25), QPointF(16, 25)]))
    elif base_key == 'pixel_mosaic':
        _draw_card_base(p, w, h, '#1c2438', '#101422', '#70b8ff')
        p.setPen(Qt.PenStyle.NoPen)
        palette = ('#529dff', '#9378ff', '#58e3c4', '#ffd06b', '#ff7098', '#68c8ff')
        for row in range(3):
            for col in range(4):
                p.setBrush(QColor(palette[(row * 4 + col) % len(palette)]))
                p.drawRect(QRectF(10 + col * 8, 8 + row * 7, 6.5, 5.5))
    elif base_key == 'fisheye_lens':
        _draw_card_base(p, w, h, '#1a2d3d', '#0d1722', '#66e0ff')
        p.setPen(QPen(QColor('#8ce8ff'), 1.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(w / 2, h / 2), 12.5, 12.5)
        p.drawEllipse(QPointF(w / 2, h / 2), 6.5, 12.5)
        p.drawEllipse(QPointF(w / 2, h / 2), 12.5, 6.5)
    elif base_key == 'ghost_trail':
        _draw_card_base(p, w, h, '#241a3d', '#120c22', '#b388ff')
        p.setPen(Qt.PenStyle.NoPen)
        for dx, alpha in ((-10, 65), (-5, 130), (0, 200), (6, 255)):
            p.setBrush(QColor(196, 165, 255, alpha))
            p.drawEllipse(QPointF(24 + dx, 18), 7.5, 7.5)
    elif base_key == 'mirror_split':
        _draw_card_base(p, w, h, '#1c243c', '#101424', '#8aaeff')
        p.setBrush(QColor(126, 174, 255, 170)); p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF([QPointF(23, 9), QPointF(10, 18), QPointF(23, 27)]))
        p.setBrush(QColor(216, 162, 255, 190))
        p.drawPolygon(QPolygonF([QPointF(27, 9), QPointF(40, 18), QPointF(27, 27)]))
        p.setPen(QPen(QColor('#ffffff'), 1.3, Qt.PenStyle.DashLine))
        p.drawLine(25, 6, 25, 30)
    elif base_key == 'portrait_glow':
        _draw_card_base(p, w, h, '#3d2824', '#1d1212', '#ffc185')
        rg = QRadialGradient(QPointF(w / 2, 16), 14)
        rg.setColorAt(0.0, QColor(255, 226, 178, 220))
        rg.setColorAt(1.0, QColor(255, 174, 110, 0))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, 16), 14, 14)
        p.setBrush(QColor('#fff0db'))
        p.drawEllipse(QPointF(w / 2, 13), 4.5, 4.5)
        p.drawRoundedRect(QRectF(w / 2 - 7.5, 19, 15, 9), 4.5, 4.5)
    elif base_key == 'portrait_silhouette':
        _draw_card_base(p, w, h, '#422c4a', '#100c18', '#e59eff')
        p.setPen(QPen(QColor('#ffd2ff'), 1.8))
        p.setBrush(QColor('#110d1b'))
        p.drawEllipse(QPointF(w / 2, 13), 5.0, 5.0)
        p.drawRoundedRect(QRectF(w / 2 - 8.5, 19.5, 17, 10), 5, 5)
    elif base_key == 'portrait_cutout':
        _draw_card_base(p, w, h, '#123c3b', '#0c202d', '#44d4bc')
        p.setPen(Qt.PenStyle.NoPen)
        for y in range(4):
            for x in range(6):
                p.fillRect(QRectF(7 + 6*x, 6 + 6*y, 6, 6),
                           QColor('#286761' if (x+y)%2 else '#1b4547'))
        p.setBrush(QColor('#c7fff4'))
        p.setPen(QPen(QColor('#0f3442'), 1.3))
        p.drawEllipse(QPointF(25, 12.5), 5, 5)
        p.drawRoundedRect(QRectF(16, 18, 18, 11), 5, 5)
    elif base_key == 'sepia_tone':
        _draw_card_base(p, w, h, '#4d3324', '#241810', '#e1ad73')
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#ffdaa1'))
        p.drawEllipse(QPointF(31, 13), 5.5, 5.5)
        p.setBrush(QColor('#cc844b'))
        p.drawPolygon(QPolygonF([QPointF(6, 28), QPointF(18, 12), QPointF(34, 28)]))
        p.setBrush(QColor('#ffe2a9'))
        p.drawPolygon(QPolygonF([QPointF(17, 28), QPointF(33, 17), QPointF(44, 28)]))
    elif base_key == 'monochrome':
        _draw_card_base(p, w, h, '#333846', '#151821', '#b2bbcb')
        p.setPen(Qt.PenStyle.NoPen)
        for i, shade in enumerate((249, 201, 149, 95, 52)):
            p.setBrush(QColor(shade, shade, shade))
            p.drawRoundedRect(QRectF(7.5 + i*7.3, 8, 6, 20), 1.6, 1.6)
    elif base_key == 'sharpen':
        _draw_card_base(p, w, h, '#1c3453', '#101729', '#6eb8fc')
        p.setBrush(Qt.BrushStyle.NoBrush)
        for offset, color in ((0,'#83b5ff'), (6,'#ddf6ff')):
            p.setPen(QPen(QColor(color), 2.6, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.MiterJoin))
            p.drawPolyline(QPolygonF([QPointF(11+offset, 26), QPointF(21+offset, 9),
                                      QPointF(31+offset, 26)]))
    elif base_key == 'saturation_boost':
        _draw_card_base(p, w, h, '#362042', '#1d1429', '#f49ceb')
        p.setPen(Qt.PenStyle.NoPen)
        p.save()
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for x,y,c in ((25,13,'#e32a53'), (19,22,'#16cc7f'), (31,22,'#3245f6')):
            p.setBrush(QColor(c))
            p.drawEllipse(QPointF(x,y), 7.5, 7.5)
        p.restore()
    elif base_key == 'negative':
        _draw_card_base(p, w, h, '#312f56', '#111226', '#b3aafa')
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#ebe9ff'))
        p.drawEllipse(QPointF(25,18), 12, 12)
        p.setBrush(QColor('#171835'))
        p.drawPie(QRectF(14,7,22,22), -90*16, 180*16)
        p.drawEllipse(QPointF(19,18), 2.8, 2.8)
        p.setBrush(QColor('#ebe9ff'))
        p.drawEllipse(QPointF(31,18), 2.8, 2.8)
    elif base_key == 'face_brighten':
        _draw_card_base(p, w, h, '#472838', '#22121b', '#ff9ec4')
        rg = QRadialGradient(QPointF(w / 2, h / 2), 13)
        rg.setColorAt(0.0, QColor('#fff5f9'))
        rg.setColorAt(0.6, QColor(255, 180, 212, 150))
        rg.setColorAt(1.0, QColor(255, 140, 185, 0))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(w / 2, h / 2), 13, 13)
        p.setPen(QPen(QColor('#ffffff'), 1.5))
        p.drawLine(35, 9, 35, 15); p.drawLine(32, 12, 38, 12)
    elif base_key == 'face_clarity':
        _draw_card_base(p, w, h, '#193042', '#0e1a26', '#72dcff')
        p.setPen(QPen(QColor('#9ae8ff'), 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        eye = QPainterPath(QPointF(10, 18))
        eye.quadTo(QPointF(25, 8), QPointF(40, 18))
        eye.quadTo(QPointF(25, 28), QPointF(10, 18))
        p.drawPath(eye)
        p.setBrush(QColor('#dff8ff')); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(25, 18), 4.2, 4.2)
    elif base_key == 'ae_plugin':
        _draw_card_base(p, w, h, '#1b1442', '#0e0a24', '#9d8aff')
        font = QFont()
        font.setPixelSize(16)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor('#cbbaff'))
        p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, 'FX')
    else:
        _draw_card_base(p, w, h, '#23203b', '#141324', '#9d82ff')

    p.end()
    return QIcon(pm)


@lru_cache(maxsize=32)
def color_look_icon(key: str) -> QIcon:
    """Miniature color-graded sky & mountain landscape preview card for 1-click looks."""
    w, h = 50, 36
    pm, p = _new_canvas(75, 54)
    p.scale(1.5, 1.5)
    # (sky_top, sky_bot, sun, mountain_far, mountain_near, border)
    palettes = {
        'anime_vibrant':         ('#2694ff', '#9be2ff', '#fff2a6', '#3d6ee6', '#1e327a', '#6cc8ff'),
        'cinematic_teal_orange': ('#0f4d5e', '#f08b3e', '#ffd494', '#165260', '#0a222c', '#f29f58'),
        'kodak_2383':            ('#2b4a69', '#e2b77d', '#ffe7bd', '#3a4959', '#1c242e', '#d9b078'),
        'warm_sunset':           ('#6e244c', '#ff944d', '#ffe082', '#59233d', '#2b1224', '#ff9f66'),
        'cool_night':            ('#0b1633', '#274885', '#b8dcff', '#162952', '#0a1226', '#6da6ff'),
        'bleach_bypass':         ('#4d5259', '#a5aab0', '#e8ebed', '#373b40', '#1d2024', '#9aa1ab'),
        'cyberpunk_neon':        ('#2a0d4f', '#ff3b9a', '#5ef6ff', '#481b78', '#15082e', '#ff64ba'),
        'film_matte':            ('#454354', '#9c8f99', '#e3d5cc', '#3b3948', '#252430', '#a99cb8'),
        'monochrome_noir':       ('#1e1e24', '#9e9ea8', '#ffffff', '#3a3a42', '#101014', '#b8b8c4'),
        'neutral':               ('#242436', '#363650', '#d6d4e6', '#2a2a40', '#191928', '#7d7a9e'),
    }
    sky_t, sky_b, sun, m_far, m_near, border = palettes.get(key, palettes['neutral'])
    r = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
    clip = QPainterPath()
    clip.addRoundedRect(r, 8, 8)
    p.save()
    p.setClipPath(clip)
    sky = QLinearGradient(0, 0, 0, h * 0.72)
    sky.setColorAt(0.0, QColor(sky_t))
    sky.setColorAt(1.0, QColor(sky_b))
    p.fillRect(r, sky)
    # Glowing sun / highlight orb
    p.setPen(Qt.PenStyle.NoPen)
    rg = QRadialGradient(QPointF(34, 12), 10)
    rg.setColorAt(0.0, QColor(sun))
    c_glow = QColor(sun); c_glow.setAlpha(0)
    rg.setColorAt(1.0, c_glow)
    p.setBrush(rg)
    p.drawEllipse(QPointF(34, 12), 10, 10)
    # Distant & foreground silhouette peaks
    p.setBrush(QColor(m_far))
    p.drawPolygon(QPolygonF([QPointF(0, 36), QPointF(0, 24), QPointF(15, 16), QPointF(28, 22), QPointF(40, 15), QPointF(50, 22), QPointF(50, 36)]))
    p.setBrush(QColor(m_near))
    p.drawPolygon(QPolygonF([QPointF(0, 36), QPointF(0, 28), QPointF(11, 22), QPointF(24, 27), QPointF(37, 21), QPointF(50, 28), QPointF(50, 36)]))
    if key == 'neutral':
        p.setPen(QPen(QColor('#d8d5f0'), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(17, 10, 16, 16), 40 * 16, 280 * 16)
    p.restore()
    p.setPen(QPen(QColor(border), 1.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(r, 8, 8)
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=32)
def caption_style_icon(key: str) -> QIcon:
    """Authentic miniature stroked flower-text preview card (CapCut style)."""
    w, h = 50, 36
    pm, p = _new_canvas(75, 54)
    p.scale(1.5, 1.5)
    # (bg1, bg2, border, text_color, outline_color, stroke_w)
    styles = {
        'viral_yellow':   ('#262218', '#14120c', '#ffe600', '#FFE600', '#000000', 3.4),
        'cinema_white':   ('#1e202c', '#0e1018', '#a0a6bd', '#FFFFFF', '#101014', 2.0),
        'anime_lavender': ('#291e47', '#140f26', '#9d7bff', '#F6F0FF', '#5C3CC4', 3.0),
        'variety_bold':   ('#381826', '#1c0b12', '#f04e6e', '#FFFFFF', '#D92B4B', 3.6),
        'cyber_cyan':     ('#13293d', '#0b1326', '#6cf2ff', '#7CF8FF', '#1A1040', 3.2),
        'makoto_sky':     ('#173252', '#0d1a2e', '#66b8ff', '#FFFFFF', '#2E7BB8', 2.8),
        'sunset_gold':    ('#3b211a', '#1e100c', '#ffb86c', '#FFD89B', '#5A2218', 2.8),
        'minimal_doc':    ('#1f1f29', '#111118', '#787890', '#F5F5F7', '#000000', 1.4),
        'neon_magenta':   ('#341247', '#1a0924', '#ff78e8', '#FF78E8', '#4B0E6E', 3.4),
        'black_gold':     ('#211c12', '#100d08', '#f5d27a', '#F5D27A', '#16120B', 2.8),
        'electric_lime':  ('#143018', '#0a190c', '#b4ff39', '#B4FF39', '#0B2B14', 3.4),
        'flame_red':      ('#3b140d', '#1c0906', '#ff643b', '#FF643B', '#2E0804', 3.4),
        'sakura_pink':    ('#421d32', '#210e19', '#ff9ec8', '#FFD6EB', '#D44A8A', 3.4),
        'retro_film':     ('#332512', '#1a1208', '#f2d074', '#F2D074', '#3D2712', 2.8),
        'ice_crystal':    ('#132d42', '#091724', '#8ce8ff', '#DDF8FF', '#1C6CA8', 3.0),
        'ink_china':      ('#26211c', '#14110e', '#d6c8ad', '#F7F1E1', '#2A241E', 2.8),
    }
    bg1, bg2, border, fg, stroke, sw = styles.get(key, styles['cinema_white'])
    _draw_card_base(p, w, h, bg1, bg2, border)
    font = QFont()
    font.setPixelSize(17)
    font.setBold(True)
    path = QPainterPath()
    path.addText(0, 0, font, 'Aa')
    bounds = path.boundingRect()
    p.save()
    p.translate(w / 2.0 - bounds.center().x(), h / 2.0 - bounds.center().y())
    p.strokePath(path, QPen(QColor(stroke), sw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.fillPath(path, QColor(fg))
    p.restore()
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=16)
def caption_animation_icon(key: str) -> QIcon:
    """Visual motion-diagram icon card for subtitle entrance/exit animation."""
    w, h = 50, 36
    pm, p = _new_canvas(75, 54)
    p.scale(1.5, 1.5)
    if key == 'fade':
        _draw_card_base(p, w, h, '#201c3a', '#121022', '#8c72f0')
        for i, alpha in enumerate((65, 145, 245)):
            p.setBrush(QColor(218, 206, 255, alpha))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(9 + i * 11, 10, 9, 16), 3, 3)
    elif key == 'slide_up':
        _draw_card_base(p, w, h, '#192a42', '#0e1726', '#66bfff')
        p.setPen(QPen(QColor(135, 210, 255, 110), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(14, 27, 36, 27)
        p.setPen(QPen(QColor('#9de0ff'), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(25, 23, 25, 10)
        p.drawPolyline(QPolygonF([QPointF(19, 15), QPointF(25, 9), QPointF(31, 15)]))
    elif key == 'slide_down':
        _draw_card_base(p, w, h, '#17363a', '#0d1f24', '#54e0c8')
        p.setPen(QPen(QColor(120, 240, 220, 110), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(14, 9, 36, 9)
        p.setPen(QPen(QColor('#8cf7e3'), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(25, 13, 25, 26)
        p.drawPolyline(QPolygonF([QPointF(19, 21), QPointF(25, 27), QPointF(31, 21)]))
    elif key == 'pop_in':
        _draw_card_base(p, w, h, '#38251a', '#1e140e', '#ffb866')
        p.setPen(QPen(QColor(255, 204, 128, 120), 1.4, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(25, 18), 12.5, 12.5)
        p.setBrush(QColor('#ffd68a'))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(25, 18), 6.5, 6.5)
    elif key == 'slide_left':
        _draw_card_base(p, w, h, '#192a42', '#0e1726', '#66d0ff')
        p.setPen(QPen(QColor(135, 210, 255, 110), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(37, 10, 37, 26)
        p.setPen(QPen(QColor('#9de0ff'), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(33, 18, 13, 18)
        p.drawPolyline(QPolygonF([QPointF(19, 12), QPointF(13, 18), QPointF(19, 24)]))
    elif key == 'slide_right':
        _draw_card_base(p, w, h, '#17363a', '#0d1f24', '#54e0b8')
        p.setPen(QPen(QColor(120, 240, 210, 110), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(13, 10, 13, 26)
        p.setPen(QPen(QColor('#8cf7da'), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(17, 18, 37, 18)
        p.drawPolyline(QPolygonF([QPointF(31, 12), QPointF(37, 18), QPointF(31, 24)]))
    elif key == 'zoom_in':
        _draw_card_base(p, w, h, '#2c1f4a', '#160f28', '#b88aff')
        p.setPen(QPen(QColor('#d8bfff'), 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(12, 8, 26, 20), 4, 4)
        p.setPen(QPen(QColor(184, 138, 255, 130), 1.4, Qt.PenStyle.DashLine))
        p.drawRoundedRect(QRectF(18, 13, 14, 10), 2, 2)
    elif key == 'glitch_in':
        _draw_card_base(p, w, h, '#2b1429', '#140a16', '#ff64b4')
        p.setPen(QPen(QColor(0, 240, 255, 220), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(10, 13, 30, 13)
        p.drawLine(14, 23, 36, 23)
        p.setPen(QPen(QColor(255, 72, 150, 230), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(16, 16, 39, 16)
        p.drawLine(10, 20, 32, 20)
    elif key == 'karaoke':
        _draw_card_base(p, w, h, '#352A19', '#161220', '#FFD84D')
        p.setPen(Qt.PenStyle.NoPen)
        for x, width, color in ((7, 9, '#FFD84D'), (19, 11, '#FFD84D'), (33, 10, '#EDECF8')):
            p.setBrush(QColor(color))
            p.drawRoundedRect(QRectF(x, 14, width, 7), 2, 2)
    elif key == 'typewriter':
        _draw_card_base(p, w, h, '#1a263e', '#0e1526', '#7ce8ff')
        p.setBrush(QColor('#aef0ff'))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(8, 12, 10, 4), 1.5, 1.5)
        p.drawRoundedRect(QRectF(20, 12, 12, 4), 1.5, 1.5)
        p.drawRoundedRect(QRectF(8, 20, 18, 4), 1.5, 1.5)
        p.setPen(QPen(QColor('#ffb266'), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(30, 18, 30, 26)
    else:
        _draw_card_base(p, w, h, '#1e1d2e', '#12121d', '#6d6990')
        p.setBrush(QColor('#c9c5e0'))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(12, 16, 26, 4.5), 2, 2)
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=32)
def transition_card_icon(kind: str) -> QIcon:
    """Visual 2-frame transition preview card for all 19 video transition kinds."""
    w, h = 50, 36
    pm, p = _new_canvas(75, 54)
    p.scale(1.5, 1.5)
    r = QRectF(1.0, 1.0, w - 2.0, h - 2.0)

    if kind == 'cross_dissolve':
        _draw_card_base(p, w, h, '#2c2254', '#162845', '#a486ff')
        grad = QLinearGradient(6, 0, 44, 0)
        grad.setColorAt(0.0, QColor('#7d61ff'))
        grad.setColorAt(1.0, QColor('#4ecbff'))
        p.setBrush(grad); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(7, 8, 36, 20), 5, 5)
    elif kind == 'dip_to_black':
        _draw_card_base(p, w, h, '#1a1926', '#0c0c12', '#706d8c')
        grad = QLinearGradient(6, 0, 44, 0)
        grad.setColorAt(0.0, QColor('#7e75b8'))
        grad.setColorAt(0.5, QColor('#08080e'))
        grad.setColorAt(1.0, QColor('#58a4c9'))
        p.setBrush(grad); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(7, 8, 36, 20), 5, 5)
    elif kind == 'dip_to_white':
        _draw_card_base(p, w, h, '#2c293d', '#181626', '#f2eeff')
        grad = QLinearGradient(6, 0, 44, 0)
        grad.setColorAt(0.0, QColor('#7e75b8'))
        grad.setColorAt(0.5, QColor('#ffffff'))
        grad.setColorAt(1.0, QColor('#6ec8e8'))
        p.setBrush(grad); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(7, 8, 36, 20), 5, 5)
    elif kind in ('flash_cut', 'flash_zoom'):
        border = '#ffd480' if kind == 'flash_zoom' else '#fff2c2'
        _draw_card_base(p, w, h, '#3a2d1e', '#1c1614', border)
        rg = QRadialGradient(QPointF(25, 18), 16)
        rg.setColorAt(0.0, QColor('#ffffff'))
        rg.setColorAt(0.45, QColor('#ffe8a6'))
        rg.setColorAt(1.0, QColor(124, 92, 255, 25))
        p.setBrush(rg); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(6, 6, 38, 24), 6, 6)
        if kind == 'flash_zoom':
            p.setPen(QPen(QColor('#ffae42'), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(14, 11, 22, 14))
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#ffffff'))
            p.drawPolygon(QPolygonF([
                QPointF(25, 5), QPointF(28, 15), QPointF(38, 18), QPointF(28, 21),
                QPointF(25, 31), QPointF(22, 21), QPointF(12, 18), QPointF(22, 15),
            ]))
    elif kind in ('zoom_in', 'zoom_out'):
        _draw_card_base(p, w, h, '#2b1b4a', '#150f29', '#c78cff')
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(180, 140, 255, 120), 1.3))
        p.drawRoundedRect(QRectF(7, 7, 36, 22), 4, 4)
        p.setPen(QPen(QColor('#f0dcff'), 1.8))
        p.drawRoundedRect(QRectF(15, 12, 20, 12), 3, 3)
        # Inward vs outward corner chevrons
        p.setPen(QPen(QColor('#ffb266'), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if kind == 'zoom_in':
            p.drawLine(9, 9, 14, 13); p.drawLine(41, 9, 36, 13)
            p.drawLine(9, 27, 14, 23); p.drawLine(41, 27, 36, 23)
        else:
            p.drawLine(16, 13, 10, 9); p.drawLine(34, 13, 40, 9)
            p.drawLine(16, 23, 10, 27); p.drawLine(34, 23, 40, 27)
    elif kind.startswith('whip_'):
        _draw_card_base(p, w, h, '#152a4d', '#0e1729', '#73b8ff')
        p.setPen(QPen(QColor('#8cd2ff'), 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if kind == 'whip_left':
            p.drawLine(39, 18, 12, 18)
            p.drawPolyline(QPolygonF([QPointF(18, 12), QPointF(11, 18), QPointF(18, 24)]))
        elif kind == 'whip_right':
            p.drawLine(11, 18, 38, 18)
            p.drawPolyline(QPolygonF([QPointF(32, 12), QPointF(39, 18), QPointF(32, 24)]))
        elif kind == 'whip_up':
            p.drawLine(25, 28, 25, 9)
            p.drawPolyline(QPolygonF([QPointF(18, 15), QPointF(25, 8), QPointF(32, 15)]))
        else:
            p.drawLine(25, 8, 25, 27)
            p.drawPolyline(QPolygonF([QPointF(18, 21), QPointF(25, 28), QPointF(32, 21)]))
    elif kind == 'glitch_cut':
        _draw_card_base(p, w, h, '#291229', '#140b18', '#ff64aa')
        p.setPen(Qt.PenStyle.NoPen)
        for y, col, dx in ((8, '#00e5ff', -3), (14, '#ff4d94', 4), (20, '#ffd166', -2), (25, '#8c6eff', 3)):
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(10 + dx, y, 30, 3.6), 1.5, 1.5)
    elif kind.startswith('wipe_'):
        _draw_card_base(p, w, h, '#183640', '#101f26', '#66d9e8')
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#59c9d8'))
        if kind == 'wipe_left':
            p.drawRoundedRect(QRectF(25, 6, 18, 24), 4, 4)
        elif kind == 'wipe_right':
            p.drawRoundedRect(QRectF(7, 6, 18, 24), 4, 4)
        elif kind == 'wipe_up':
            p.drawRoundedRect(QRectF(7, 18, 36, 12), 4, 4)
        else:
            p.drawRoundedRect(QRectF(7, 6, 36, 12), 4, 4)
        p.setPen(QPen(QColor('#ffffff'), 1.5))
        if kind in ('wipe_left', 'wipe_right'):
            p.drawLine(25, 6, 25, 30)
        else:
            p.drawLine(7, 18, 43, 18)
    elif kind in ('iris_open', 'iris_close'):
        _draw_card_base(p, w, h, '#221e42', '#131126', '#a89cff')
        p.setBrush(QColor('#7f68f2') if kind == 'iris_open' else QColor('#131126'))
        p.setPen(QPen(QColor('#d4cbff'), 1.8))
        p.drawEllipse(QPointF(25, 18), 10.5, 10.5)
    elif kind == 'barn_door_open':
        _draw_card_base(p, w, h, '#1d2d4a', '#11192b', '#8cbcff')
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#6ea4f5'))
        p.drawRoundedRect(QRectF(17, 6, 16, 24), 3, 3)
        p.setPen(QPen(QColor('#d8e8ff'), 1.4))
        p.drawLine(17, 6, 17, 30); p.drawLine(33, 6, 33, 30)
    else:
        _draw_card_base(p, w, h, '#23203b', '#141324', '#9d82ff')
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=48)
def tool_card_icon(key: str) -> QIcon:
    """Compact glowing vector icon for CapCut-style quick-action tool tiles."""
    w, h = 34, 28
    pm, p = _new_canvas(w * 1.5, h * 1.5)
    p.scale(1.5, 1.5)
    palettes = {
        'gizmo':      ('#281f4c', '#16122c', '#a98cff', '#ebe3ff'),
        'speed_ramp': ('#382147', '#1c1229', '#e27dff', '#f9d4ff'),
        'pip':        ('#182e4a', '#0f1b2e', '#61b8ff', '#cce9ff'),
        'motion':     ('#1e3645', '#101f29', '#52e0d4', '#c9fff9'),
        'freeze':     ('#172c47', '#0e1929', '#7ad4ff', '#dff5ff'),
        'reverse':    ('#3a271c', '#1f1510', '#ffb266', '#ffe3c4'),
        'copy_attr':  ('#23223b', '#141324', '#9d98cc', '#e8e6fa'),
        'paste_attr': ('#282147', '#161229', '#b094ff', '#f0e8ff'),
        'normalize':  ('#173832', '#0e211e', '#4ee0b0', '#c7ffeb'),
        'duck':       ('#1a2b4a', '#0f182c', '#6ea8ff', '#d4e6ff'),
        'beat':       ('#3d1e33', '#21101d', '#ff6ea8', '#ffd1e4'),
        'silence':    ('#3a291a', '#1f160e', '#ffba66', '#ffe5c4'),
        'gain_curve': ('#2b1e4a', '#161129', '#a98cff', '#ece3ff'),
        'separate':   ('#1c3342', '#101d26', '#66d4ff', '#d4f3ff'),
        'loudness':   ('#1a3338', '#0e1d22', '#5ee6c8', '#d1fff5'),
        'sound_lib':  ('#2e1f4a', '#181129', '#c08cff', '#f0e0ff'),
        'new_cap':    ('#291f4d', '#16112b', '#a486ff', '#f0eaff'),
        'ai_asr':     ('#173445', '#0e1d29', '#5ce1e6', '#d1fcff'),
        'split_long': ('#3a2a19', '#1f160e', '#ffb866', '#ffe6c7'),
        'srt_import': ('#1c382c', '#10211a', '#5ee09e', '#d1ffe8'),
        'transition': ('#33214d', '#1a122b', '#c28cff', '#f2e0ff'),
        'ai_cut':     ('#351f52', '#19102b', '#c48aff', '#f5e6ff'),
        'ai_models':  ('#1a2f4a', '#0f1a2b', '#66c2ff', '#d6f0ff'),
        'ai_setup':   ('#1a3832', '#0f211e', '#54e0b8', '#d1fff0'),
        'ai_api':     ('#3a271a', '#1f150e', '#ffb866', '#ffe8cc'),
    }
    c1, c2, border, fg = palettes.get(key, ('#23203b', '#141324', '#9d82ff', '#ece8ff'))
    _draw_card_base(p, w, h, c1, c2, border)
    pen = QPen(QColor(fg), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)

    if key == 'gizmo':
        p.drawRect(QRectF(9, 8, 16, 12))
        p.setBrush(QColor(fg)); p.setPen(Qt.PenStyle.NoPen)
        for x, y in ((9, 8), (25, 8), (9, 20), (25, 20)):
            p.drawEllipse(QPointF(x, y), 2.1, 2.1)
    elif key == 'speed_ramp':
        path = QPainterPath(QPointF(6, 9))
        path.cubicTo(QPointF(12, 9), QPointF(13, 21), QPointF(17, 21))
        path.cubicTo(QPointF(21, 21), QPointF(22, 9), QPointF(28, 9))
        p.drawPath(path)
    elif key == 'pip':
        p.drawRoundedRect(QRectF(6, 6, 22, 16), 2.5, 2.5)
        p.setBrush(QColor(border)); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(16, 12, 10, 8), 1.8, 1.8)
    elif key == 'motion':
        p.drawPolygon(QPolygonF([QPointF(17, 6), QPointF(25, 14), QPointF(17, 22), QPointF(9, 14)]))
    elif key == 'freeze':
        p.drawLine(17, 6, 17, 22); p.drawLine(9, 14, 25, 14)
        p.drawLine(12, 9, 22, 19); p.drawLine(22, 9, 12, 19)
    elif key == 'reverse':
        p.drawPolyline(QPolygonF([QPointF(14, 9), QPointF(8, 14), QPointF(14, 19)]))
        p.drawPolyline(QPolygonF([QPointF(23, 9), QPointF(17, 14), QPointF(23, 19)]))
    elif key in ('copy_attr', 'paste_attr'):
        p.drawRoundedRect(QRectF(9, 8, 11, 13), 2, 2)
        p.drawRoundedRect(QRectF(14, 6, 11, 13), 2, 2)
    elif key == 'normalize':
        for x, bh in ((9, 5), (14, 10), (19, 10), (24, 6)):
            p.drawLine(x, 20, x, 20 - bh)
        p.setPen(QPen(QColor('#ffb266'), 1.2, Qt.PenStyle.DashLine))
        p.drawLine(6, 10, 28, 10)
    elif key == 'duck':
        path = QPainterPath(QPointF(6, 10))
        path.lineTo(12, 10); path.lineTo(15, 19); path.lineTo(22, 19); path.lineTo(25, 10); path.lineTo(28, 10)
        p.drawPath(path)
    elif key == 'beat':
        p.drawPolyline(QPolygonF([QPointF(6, 15), QPointF(11, 15), QPointF(14, 7), QPointF(18, 21), QPointF(21, 12), QPointF(24, 15), QPointF(28, 15)]))
    elif key == 'silence':
        p.drawLine(7, 14, 11, 14); p.drawLine(23, 14, 27, 14)
        p.drawLine(14, 9, 20, 19); p.drawLine(20, 9, 14, 19)
    elif key == 'gain_curve':
        p.drawPolyline(QPolygonF([QPointF(6, 19), QPointF(13, 10), QPointF(21, 16), QPointF(28, 8)]))
    elif key == 'separate':
        p.drawRoundedRect(QRectF(7, 6, 20, 6), 2, 2)
        p.drawRoundedRect(QRectF(7, 16, 20, 6), 2, 2)
    elif key == 'loudness':
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#4ee0b0'))
        p.drawRoundedRect(QRectF(9, 13, 4.5, 9), 1.5, 1.5)
        p.drawRoundedRect(QRectF(15, 9, 4.5, 13), 1.5, 1.5)
        p.setBrush(QColor('#ffd166'))
        p.drawRoundedRect(QRectF(21, 7, 4.5, 15), 1.5, 1.5)
        p.setBrush(QColor('#ff6e8a'))
        p.drawRoundedRect(QRectF(21, 5, 4.5, 2.2), 1.0, 1.0)
    elif key == 'sound_lib':
        p.drawLine(13, 19, 13, 8); p.drawLine(13, 8, 23, 6); p.drawLine(23, 6, 23, 17)
        p.setBrush(QColor(fg)); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(11, 19.5), 2.5, 2.0); p.drawEllipse(QPointF(21, 17.5), 2.5, 2.0)
    elif key == 'new_cap':
        p.drawLine(17, 7, 17, 21); p.drawLine(10, 14, 24, 14)
    elif key == 'ai_asr':
        p.drawRoundedRect(QRectF(13, 6, 8, 11), 4, 4)
        p.drawArc(QRectF(10, 10, 14, 11), 190 * 16, 160 * 16)
        p.drawLine(17, 21, 17, 23)
    elif key == 'split_long':
        p.drawLine(7, 11, 14, 11); p.drawLine(20, 11, 27, 11)
        p.drawLine(7, 17, 14, 17); p.drawLine(20, 17, 27, 17)
        p.setPen(QPen(QColor('#ffd480'), 1.4, Qt.PenStyle.DashLine))
        p.drawLine(17, 6, 17, 22)
    elif key == 'srt_import':
        p.drawRoundedRect(QRectF(8, 7, 18, 14), 2.5, 2.5)
        p.drawLine(12, 12, 22, 12); p.drawLine(12, 16, 19, 16)
    elif key == 'ai_cut':
        p.drawPolygon(QPolygonF([
            QPointF(17, 5), QPointF(19.5, 11.5), QPointF(26, 14), QPointF(19.5, 16.5),
            QPointF(17, 23), QPointF(14.5, 16.5), QPointF(8, 14), QPointF(14.5, 11.5),
        ]))
    elif key == 'ai_models':
        p.drawRoundedRect(QRectF(8, 7, 18, 14), 3, 3)
        p.drawLine(13, 11, 21, 11); p.drawLine(13, 15, 21, 15); p.drawLine(13, 18, 18, 18)
    elif key == 'ai_setup':
        p.drawEllipse(QPointF(17, 14), 6.5, 6.5)
        p.drawEllipse(QPointF(17, 14), 2.4, 2.4)
        p.drawLine(17, 5, 17, 7.5); p.drawLine(17, 20.5, 17, 23)
        p.drawLine(8, 14, 10.5, 14); p.drawLine(23.5, 14, 26, 14)
    elif key == 'ai_api':
        p.drawRoundedRect(QRectF(7, 10, 9, 8), 3, 3)
        p.drawRoundedRect(QRectF(18, 10, 9, 8), 3, 3)
        p.drawLine(14, 14, 20, 14)
    else:
        p.drawLine(8, 8, 26, 20); p.drawLine(26, 8, 8, 20)
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=16)
def beauty_preset_icon(key: str) -> QIcon:
    """Studio 2.2 refined warm editorial portrait beauty preset thumbnail card."""
    w, h = 64, 46
    pm, p = _new_canvas(w, h, dpr=2.0)
    # Soft editorial portrait backdrop + warm sculpted skin tone + hair + delicate highlight
    palettes = {
        'natural_clear':    ('#2f2732', '#1b1721', '#484056', '#f2d0be', '#e0a993', '#231b1c', '#f5b8c2'),
        'peach_vitality':   ('#3a252a', '#21151a', '#593d46', '#f7d2c2', '#e89d8b', '#2b1b1c', '#ff969e'),
        'korean_cool':      ('#222738', '#141724', '#3f4966', '#f7e0d8', '#dfc0ba', '#1a1a24', '#c9d9ff'),
        'pure_allure':      ('#382230', '#1e131c', '#56394c', '#f5d2c8', '#e59cad', '#22171e', '#ff8cb8'),
        'editorial_sculpt': ('#332820', '#1a1410', '#544336', '#e8be9e', '#c98e6a', '#1d1612', '#f0c68b'),
        'anime_glow':       ('#2c213d', '#171124', '#4e3c6b', '#f8dfd6', '#dda7cb', '#211830', '#cfa8ff'),
        'reset':            ('#1c1f2b', '#13151e', '#32384c', '#c8c6de', '#8a88a8', '#232636', '#8a88a8'),
    }
    bg1, bg2, border, skin_hi, skin_lo, hair, blush = palettes.get(key, palettes['natural_clear'])
    r = _draw_card_base(p, w, h, bg1, bg2, border)
    clip = QPainterPath()
    clip.addRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8.0, 8.0)
    p.setClipPath(clip)

    if key == 'reset':
        p.setPen(QPen(QColor('#B8BECF'), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(23, 14, 18, 18), 35 * 16, 290 * 16)
        p.drawPolyline(QPolygonF([QPointF(38, 14), QPointF(41, 18), QPointF(36, 19)]))
    else:
        # Soft studio key-light halo behind head
        halo = QRadialGradient(QPointF(w * 0.5, h * 0.42), 26)
        hc = QColor(blush)
        hc.setAlpha(72)
        halo.setColorAt(0.0, hc)
        halo.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo)
        p.drawRect(r)

        # Hair back mass
        p.setBrush(QColor(hair))
        hair_path = QPainterPath()
        hair_path.addEllipse(QPointF(w * 0.5, 22.5), 14.5, 16.0)
        p.drawPath(hair_path)
        p.drawRoundedRect(QRectF(w * 0.5 - 15.0, 22.0, 30.0, 24.0), 8.0, 8.0)

        # Neck & shoulders with warm skin gradient
        sgrad = QLinearGradient(w * 0.35, 12, w * 0.65, 44)
        sgrad.setColorAt(0.0, QColor(skin_hi))
        sgrad.setColorAt(1.0, QColor(skin_lo))
        p.setBrush(sgrad)
        p.drawRoundedRect(QRectF(w * 0.5 - 4.2, 29.0, 8.4, 9.0), 3.0, 3.0)
        shoulders = QPainterPath(QPointF(w * 0.5 - 18.0, 46.0))
        shoulders.quadTo(QPointF(w * 0.5, 33.5), QPointF(w * 0.5 + 18.0, 46.0))
        shoulders.closeSubpath()
        p.drawPath(shoulders)

        # Face oval
        face_grad = QRadialGradient(QPointF(w * 0.47, 19.5), 11.5)
        face_grad.setColorAt(0.0, QColor(skin_hi))
        face_grad.setColorAt(1.0, QColor(skin_lo))
        p.setBrush(face_grad)
        p.drawEllipse(QPointF(w * 0.5, 21.5), 9.2, 11.0)

        # Subtle rosy cheek glow
        cheek = QColor(blush)
        cheek.setAlpha(95)
        p.setBrush(cheek)
        p.drawEllipse(QPointF(w * 0.5 - 4.8, 24.0), 3.2, 2.0)
        p.drawEllipse(QPointF(w * 0.5 + 4.8, 24.0), 3.2, 2.0)

        # Soft bangs framing forehead
        p.setBrush(QColor(hair))
        bangs = QPainterPath(QPointF(w * 0.5 - 10.5, 16.0))
        bangs.quadTo(QPointF(w * 0.5 - 2.0, 12.0), QPointF(w * 0.5 + 10.5, 17.5))
        bangs.quadTo(QPointF(w * 0.5 + 9.0, 8.5), QPointF(w * 0.5, 8.2))
        bangs.quadTo(QPointF(w * 0.5 - 9.0, 8.5), QPointF(w * 0.5 - 10.5, 16.0))
        p.drawPath(bangs)

        # Delicate eyes & lip tint accent
        p.setBrush(QColor('#2c2126'))
        p.drawEllipse(QPointF(w * 0.5 - 3.6, 21.2), 1.15, 0.9)
        p.drawEllipse(QPointF(w * 0.5 + 3.6, 21.2), 1.15, 0.9)
        lip = QColor(blush).darker(115)
        lip.setAlpha(190)
        p.setBrush(lip)
        p.drawRoundedRect(QRectF(w * 0.5 - 2.3, 26.6, 4.6, 1.5), 0.7, 0.7)
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=2)
def beauty_tab_icon() -> QIcon:
    """Crisp 16x16 beauty sparkle icon for the top-level Beauty side tab."""
    pm, p = _new_canvas(16, 16)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor('#f0a8d8'))
    # Primary 4-point star
    sx, sy, sr = 7.2, 8.2, 5.8
    p.drawPolygon(QPolygonF([
        QPointF(sx, sy - sr), QPointF(sx + 1.5, sy - 1.5),
        QPointF(sx + sr, sy), QPointF(sx + 1.5, sy + 1.5),
        QPointF(sx, sy + sr), QPointF(sx - 1.5, sy + 1.5),
        QPointF(sx - sr, sy), QPointF(sx - 1.5, sy - 1.5),
    ]))
    # Secondary small sparkle
    p.setBrush(QColor('#ffe6f5'))
    sx2, sy2, sr2 = 12.6, 3.6, 2.5
    p.drawPolygon(QPolygonF([
        QPointF(sx2, sy2 - sr2), QPointF(sx2 + 0.7, sy2 - 0.7),
        QPointF(sx2 + sr2, sy2), QPointF(sx2 + 0.7, sy2 + 0.7),
        QPointF(sx2, sy2 + sr2), QPointF(sx2 - 0.7, sy2 + 0.7),
        QPointF(sx2 - sr2, sy2), QPointF(sx2 - 0.7, sy2 - 0.7),
    ]))
    p.end()
    return QIcon(pm)


@lru_cache(maxsize=16)
def mask_shape_icon(shape: str) -> QIcon:
    """Crisp DaVinci/CapCut vector preview icon for video mask shapes."""
    w, h = 46, 32
    pm, p = _new_canvas(69, 48)
    p.scale(1.5, 1.5)
    _draw_card_base(p, w, h, '#222138', '#131322', '#7e6dd4' if shape != 'none' else '#484664')
    cx, cy = w / 2.0, h / 2.0
    p.setPen(QPen(QColor('#d8cbff' if shape != 'none' else '#8c89a6'), 1.6))
    p.setBrush(QColor(156, 125, 255, 58) if shape != 'none' else Qt.BrushStyle.NoBrush)
    if shape == 'none':
        p.drawEllipse(QPointF(cx, cy), 8.5, 8.5)
        p.drawLine(QPointF(cx - 6, cy + 6), QPointF(cx + 6, cy - 6))
    elif shape == 'ellipse':
        p.drawEllipse(QPointF(cx, cy), 12.0, 8.5)
    elif shape == 'rectangle':
        p.drawRoundedRect(QRectF(10, 7, 26, 18), 3.0, 3.0)
    elif shape == 'linear':
        grad = QLinearGradient(0, 6, 0, 26)
        grad.setColorAt(0.0, QColor(180, 152, 255, 195))
        grad.setColorAt(0.55, QColor(156, 125, 255, 60))
        grad.setColorAt(1.0, QColor(156, 125, 255, 0))
        p.setBrush(grad)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(7, 6, 32, 20), 3, 3)
        p.setPen(QPen(QColor('#ece4ff'), 1.5, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(7, cy), QPointF(39, cy))
    elif shape == 'mirror':
        p.drawRect(QRectF(7, 10, 32, 12))
        p.setPen(QPen(QColor('#ffd28c'), 1.2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(7, 10), QPointF(39, 10))
        p.drawLine(QPointF(7, 22), QPointF(39, 22))
    elif shape == 'heart':
        path = QPainterPath(QPointF(cx, 24.5))
        path.cubicTo(cx - 13, 17.5, cx - 12, 7.5, cx, 12.2)
        path.cubicTo(cx + 12, 7.5, cx + 13, 17.5, cx, 24.5)
        p.drawPath(path)
    elif shape == 'star':
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = 10.5 if i % 2 == 0 else 4.8
            pts.append(QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        p.drawPolygon(QPolygonF(pts))
    p.end()
    return QIcon(pm)



