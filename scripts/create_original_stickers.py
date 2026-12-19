"""Regenerate the bundled original stickers using only geometric drawing.

Run with the project's pinned PySide6 environment. No fonts, external artwork,
models, downloads, or other image libraries are used. Output uses plain PNG.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF

ROOT = Path(__file__).resolve().parents[1]
SIZE = 256


def _canvas():
    image = QImage(SIZE * 4, SIZE * 4, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(4, 4)
    painter.setPen(Qt.PenStyle.NoPen)
    return image, painter


def _star(cx, cy, outer, inner, points=5, phase=-math.pi / 2):
    return QPolygonF([QPointF(cx + math.cos(phase + n * math.pi / points) * (inner if n % 2 else outer),
                             cy + math.sin(phase + n * math.pi / points) * (inner if n % 2 else outer))
                      for n in range(points * 2)])


def _finish(image, painter, output):
    painter.end()
    result = image.scaled(SIZE, SIZE, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    # Stable PNG resolution metadata: QApplication/screen DPI must not change
    # original asset identity when regenerating identical pixel artwork.
    result.setDotsPerMeterX(3937); result.setDotsPerMeterY(3937)
    if not result.save(str(output), 'PNG'):
        raise RuntimeError(f'Could not save {output}.')


def spark_star(output):
    image, p = _canvas()
    p.setBrush(QColor('#a66a1b'))
    p.drawPolygon(_star(128, 136, 91, 44))
    p.setBrush(QColor('#ffd45c'))
    p.drawPolygon(_star(128, 127, 91, 44))
    highlight = QPainterPath(QPointF(128, 50))
    highlight.lineTo(145, 108)
    highlight.lineTo(128, 98)
    highlight.lineTo(111, 108)
    highlight.closeSubpath()
    p.setBrush(QColor('#fff1ac'))
    p.drawPath(highlight)
    p.setBrush(QColor('#fff1ac'))
    p.drawPolygon(_star(35, 49, 17, 5, points=4))
    p.setBrush(QColor('#ffd45c'))
    p.drawPolygon(_star(218, 77, 13, 4, points=4))
    p.drawPolygon(_star(222, 204, 10, 3, points=4))
    _finish(image, p, output)


def check_bubble(output):
    image, p = _canvas()
    bubble = QPainterPath()
    bubble.addRoundedRect(QRectF(36, 36, 184, 158), 44, 44)
    tail = QPainterPath(QPointF(66, 181))
    tail.lineTo(65, 221)
    tail.lineTo(113, 189)
    tail.closeSubpath()
    bubble = bubble.united(tail)
    p.translate(0, 8)
    p.setBrush(QColor('#0b726c'))
    p.drawPath(bubble)
    p.translate(0, -8)
    p.setBrush(QColor('#31d6b0'))
    p.drawPath(bubble)
    p.setPen(QPen(QColor('#effff9'), 20, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    check = QPainterPath(QPointF(82, 112))
    check.lineTo(113, 142)
    check.lineTo(174, 83)
    p.drawPath(check)
    _finish(image, p, output)


def pulse_frame(output, index):
    image, p = _canvas()
    p.setBrush(Qt.BrushStyle.NoBrush)
    # Two offset waves keep the loop visually continuous at the wrap boundary.
    for offset in (0.0, 0.5):
        phase = (index / 8 + offset) % 1
        radius = 36 + phase * 76
        alpha = round(205 * math.sin(math.pi * phase))
        p.setPen(QPen(QColor(112, 172, 255, alpha), 11 - phase * 5))
        p.drawEllipse(QPointF(128, 128), radius, radius)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor('#508af5'))
    p.drawEllipse(QPointF(128, 128), 34, 34)
    p.setBrush(QColor('#d6eaff'))
    p.drawPolygon(_star(128, 128, 24, 9, points=4, phase=-math.pi / 2 + index * math.pi / 16))
    _finish(image, p, output)


def _outlined(p, shape, fill, shadow):
    p.save()
    p.setPen(QPen(QColor('#fff9ef'), 14, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(QColor(shadow))
    p.translate(0, 9)
    p.drawPath(shape)
    p.translate(0, -9)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(fill))
    p.drawPath(shape)
    p.restore()


def _polygon(points):
    path = QPainterPath()
    path.addPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
    path.closeSubpath()
    return path


def candy_heart(output):
    image, p = _canvas()
    path = QPainterPath(QPointF(128, 215))
    path.cubicTo(-65, 103, 68, -22, 128, 73)
    path.cubicTo(188, -22, 321, 103, 128, 215)
    _outlined(p, path, '#ff5381', '#bf2357')
    p.setPen(QPen(QColor('#ffd7dd'), 12, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawArc(QRectF(55, 58, 57, 70), 100*16, 75*16)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor('#fff8c6'))
    p.drawPolygon(_star(191, 109, 21, 6, 4))
    _finish(image, p, output)


def flash_bolt(output):
    image, p = _canvas()
    bolt = _polygon([(141, 17), (44, 143), (114, 143), (90, 226), (212, 95), (145, 95), (186, 17)])
    _outlined(p, bolt, '#ffdb41', '#e47425')
    p.setBrush(QColor('#fff2ae'))
    p.drawPath(_polygon([(145, 26), (75, 121), (102, 109), (169, 26)]))
    p.setBrush(QColor('#ff9351'))
    p.drawPolygon(_star(52, 60, 21, 6, 4))
    p.drawPolygon(_star(205, 182, 17, 5, 4))
    _finish(image, p, output)


def focus_arrow(output):
    image, p = _canvas()
    arrow = QPainterPath(QPointF(23, 214))
    arrow.quadTo(44, 118, 131, 84)
    for x, y in [(99, 47), (232, 36), (196, 166), (163, 125)]:
        arrow.lineTo(x, y)
    arrow.quadTo(77, 137, 23, 214)
    arrow.closeSubpath()
    _outlined(p, arrow, '#ff6556', '#ad2d49')
    p.setPen(QPen(QColor('#ffc6ad'), 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(139, 57, 204, 52)
    _finish(image, p, output)


def happy_sun(output):
    image, p = _canvas()
    rays = QPainterPath()
    rays.addPolygon(_star(128, 123, 109, 78, 12))
    rays.closeSubpath()
    _outlined(p, rays, '#ffa434', '#da6337')
    p.setBrush(QColor('#ffe46f'))
    p.drawEllipse(QPointF(128, 123), 73, 73)
    p.setBrush(QColor('#ff9971'))
    for x in (82, 174):
        p.drawEllipse(QPointF(x, 137), 13, 8)
    p.setPen(QPen(QColor('#612e46'), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for x in (99, 157):
        p.drawLine(x, 104, x, 117)
    p.drawArc(QRectF(105, 121, 46, 36), 199*16, 142*16)
    _finish(image, p, output)


def chat_dots(output):
    image, p = _canvas()
    bubble = QPainterPath()
    bubble.addEllipse(QRectF(24, 34, 208, 158))
    tail = _polygon([(109, 168), (186, 215), (177, 153)])
    _outlined(p, bubble.united(tail), '#916bff', '#543bc8')
    p.setBrush(QColor('#fff9ef'))
    for x in (79, 128, 177):
        p.drawEllipse(QPointF(x, 114), 16, 16)
    _finish(image, p, output)


def mini_rocket(output):
    image, p = _canvas()
    p.translate(128, 125)
    p.rotate(37)
    p.setBrush(QColor('#ff8b42'))
    p.drawPath(_polygon([(-21, 52), (0, 119), (21, 52)]))
    p.setBrush(QColor('#ffeb7a'))
    p.drawPath(_polygon([(-12, 51), (0, 96), (12, 51)]))
    _outlined(p, _polygon([(-62, 61), (-53, 7), (0, -33), (53, 7), (62, 61), (0, 39)]), '#ff5361', '#b23862')
    body = QPainterPath(QPointF(0, -112))
    body.quadTo(-56, -61, -29, 57)
    body.lineTo(29, 57)
    body.quadTo(56, -61, 0, -112)
    _outlined(p, body, '#e1efff', '#8ca4d4')
    p.setClipPath(body)
    p.fillRect(-44, -112, 88, 54, QColor('#ff5361'))
    p.setBrush(QColor('#60dbf8'))
    p.setPen(QPen(QColor('#385395'), 8))
    p.drawEllipse(QPointF(0, -12), 21, 21)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor('#edffff'))
    p.drawEllipse(QPointF(-6, -18), 7, 7)
    _finish(image, p, output)


def warning_triangle(output):
    image, p = _canvas()
    _outlined(p, _polygon([(128, 24), (226, 210), (30, 210)]), '#ffc857', '#d87c2f')
    p.setPen(QPen(QColor('#5d2c3b'), 15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(128, 82, 128, 145); p.drawEllipse(QPointF(128, 177), 7, 7)
    _finish(image, p, output)


def confetti(output):
    image, p = _canvas()
    colors = ('#ff5f7e', '#5cd9ff', '#ffd15c', '#a88bff', '#64e38d')
    for index in range(24):
        x = 35 + (index * 47) % 190; y = 28 + (index * 71) % 198
        p.save(); p.translate(x, y); p.rotate(index * 23)
        p.setBrush(QColor(colors[index % len(colors)])); p.drawRoundedRect(QRectF(-7, -17, 14, 34), 5, 5); p.restore()
    _finish(image, p, output)


def music_note(output):
    image, p = _canvas()
    p.setPen(QPen(QColor('#e9dbff'), 14, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(155, 45, 155, 170); p.drawLine(155, 45, 213, 30); p.drawLine(213, 30, 213, 146)
    p.setBrush(QColor('#9276ff')); p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QPointF(118, 180), 32, 25); p.drawEllipse(QPointF(176, 155), 32, 25)
    _finish(image, p, output)


def speech_bubble(output):
    image, p = _canvas(); bubble = QPainterPath(); bubble.addRoundedRect(QRectF(28, 36, 200, 145), 36, 36)
    bubble = bubble.united(_polygon([(72, 168), (58, 220), (116, 177)]))
    _outlined(p, bubble, '#5d8dff', '#3452b7')
    p.setBrush(QColor('#f2f6ff')); p.setPen(Qt.PenStyle.NoPen)
    for x in (82, 128, 174): p.drawEllipse(QPointF(x, 108), 10, 10)
    _finish(image, p, output)


def fire_flame(output):
    image, p = _canvas()
    outer = QPainterPath(QPointF(128, 224)); outer.cubicTo(28, 196, 62, 102, 120, 76); outer.cubicTo(116, 40, 145, 24, 164, 18); outer.cubicTo(156, 78, 218, 88, 226, 148); outer.cubicTo(238, 210, 170, 229, 128, 224)
    _outlined(p, outer, '#ff6b42', '#bf3151'); p.setBrush(QColor('#ffe45f')); p.drawPath(_polygon([(127, 195), (94, 168), (130, 124), (143, 82), (179, 150), (169, 190)])); _finish(image, p, output)


def camera(output):
    image, p = _canvas(); p.setBrush(QColor('#546a9f')); p.drawRoundedRect(QRectF(28, 68, 200, 132), 26, 26); p.setBrush(QColor('#9edbff')); p.drawRoundedRect(QRectF(78, 42, 64, 30), 8, 8); p.setBrush(QColor('#17233e')); p.drawEllipse(QPointF(128, 134), 46, 46); p.setBrush(QColor('#b4f1ff')); p.drawEllipse(QPointF(128, 134), 22, 22); _finish(image, p, output)


def location_pin(output):
    image, p = _canvas(); pin = QPainterPath(QPointF(128, 226)); pin.cubicTo(40, 133, 66, 35, 128, 35); pin.cubicTo(190, 35, 216, 133, 128, 226); _outlined(p, pin, '#ff6685', '#bd335e'); p.setBrush(QColor('#fff3f7')); p.drawEllipse(QPointF(128, 101), 24, 24); _finish(image, p, output)


ORIGINAL_STICKERS = (candy_heart, flash_bolt, focus_arrow, happy_sun, chat_dots, mini_rocket)
EXTENDED_STICKERS = (warning_triangle, confetti, music_note, speech_bubble, fire_flame,
                     camera, location_pin)


def generate(destination: Path) -> tuple[Path, ...]:
    destination.mkdir(parents=True, exist_ok=True)
    pulse = destination / 'pulse_ring'
    pulse.mkdir(exist_ok=True)
    spark_star(destination / 'spark_star.png')
    check_bubble(destination / 'check_bubble.png')
    names = [f'frame_{index:02d}.png' for index in range(8)]
    for index, name in enumerate(names):
        pulse_frame(pulse / name, index)
    manifest = {'version': 1, 'frames': names, 'frame_duration': 3, 'loop': True}
    (pulse / 'sticker.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    extras = []
    for draw in ORIGINAL_STICKERS:
        path = destination / (draw.__name__ + '.png')
        draw(path)
        extras.append(path)
    return (destination / 'spark_star.png', destination / 'check_bubble.png', pulse / 'sticker.json', *extras)


def generate_extended(destination: Path) -> tuple[Path, ...]:
    """Write the optional extended sticker pack in its own directory."""
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for draw in EXTENDED_STICKERS:
        path = destination / (draw.__name__ + '.png')
        draw(path)
        paths.append(path)
    return tuple(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'lumen' / 'assets' / 'stickers')
    args = parser.parse_args()
    for path in generate(args.output):
        print(path)


if __name__ == '__main__':
    main()
