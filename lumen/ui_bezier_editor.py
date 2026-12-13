"""Interactive Obsidian + Lavender Cubic-Bezier Easing Curve Editor."""
from __future__ import annotations

import math
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .clip_motion import BEZIER_PRESETS, DEFAULT_BEZIER, cubic_bezier_ease
from .i18n import register_catalog, tr

register_catalog('zh-CN', {
    'Custom Bezier curve': '自定义贝塞尔曲线',
    'Linear': '线性',
    'Ease In': '缓入',
    'Ease Out': '缓出',
    'Smooth S': '丝滑 S',
    'Expo Whip': '鞭甩加速',
    'Overshoot': '弹性过冲',
    'Drag cyan (P1) & pink (P2) handles to shape custom motion easing.': '拖动青色 (P1) 与粉色 (P2) 手柄自定义缓动曲线。',
})

_PRESET_LABELS = (
    ('linear', 'Linear'),
    ('ease_in', 'Ease In'),
    ('ease_out', 'Ease Out'),
    ('ease_in_out', 'Smooth S'),
    ('expo_whip', 'Expo Whip'),
    ('elastic_overshoot', 'Overshoot'),
)


class BezierCurveCanvas(QWidget):
    """Interactive graph plotting cubic-bezier(x1, y1, x2, y2) with draggable P1/P2 handles."""

    changed = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bezier = DEFAULT_BEZIER
        self._dragging: int | None = None  # 1 for P1, 2 for P2
        self._hover: int | None = None
        self.setMinimumHeight(148)
        self.setMaximumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(tr('Drag cyan (P1) & pink (P2) handles to shape custom motion easing.'))

    @property
    def bezier(self) -> tuple[float, float, float, float]:
        return self._bezier

    def set_bezier(self, coords: tuple[float, float, float, float], *, emit: bool = False) -> None:
        x1 = max(0.0, min(1.0, float(coords[0])))
        y1 = max(-0.5, min(1.5, float(coords[1])))
        x2 = max(0.0, min(1.0, float(coords[2])))
        y2 = max(-0.5, min(1.5, float(coords[3])))
        new_val = (round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3))
        if new_val != self._bezier:
            self._bezier = new_val
            self.update()
            if emit:
                self.changed.emit(self._bezier)

    def _unit_rect(self) -> QRectF:
        # Leave headroom above y=1 and below y=0 for overshoot handles (-0.5..1.5)
        pad_x = 22.0
        pad_y = 28.0
        w = max(40.0, self.width() - pad_x * 2)
        h = max(40.0, self.height() - pad_y * 2)
        return QRectF(pad_x, pad_y, w, h)

    def _to_screen(self, x: float, y: float) -> QPointF:
        r = self._unit_rect()
        return QPointF(r.left() + x * r.width(), r.bottom() - y * r.height())

    def _from_screen(self, pt: QPointF) -> tuple[float, float]:
        r = self._unit_rect()
        x = (pt.x() - r.left()) / max(1.0, r.width())
        y = (r.bottom() - pt.y()) / max(1.0, r.height())
        return max(0.0, min(1.0, x)), max(-0.5, min(1.5, y))

    def _hit_handle(self, pos: QPointF) -> int | None:
        x1, y1, x2, y2 = self._bezier
        p1 = self._to_screen(x1, y1)
        p2 = self._to_screen(x2, y2)
        d1 = math.hypot(pos.x() - p1.x(), pos.y() - p1.y())
        d2 = math.hypot(pos.x() - p2.x(), pos.y() - p2.y())
        if d1 <= 14.0 and d1 <= d2:
            return 1
        if d2 <= 14.0:
            return 2
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_handle(event.position())
            if hit is None:
                # Snap nearest handle to click position for quick shaping
                x1, y1, x2, y2 = self._bezier
                p1, p2 = self._to_screen(x1, y1), self._to_screen(x2, y2)
                d1 = math.hypot(event.position().x() - p1.x(), event.position().y() - p1.y())
                d2 = math.hypot(event.position().x() - p2.x(), event.position().y() - p2.y())
                hit = 1 if d1 <= d2 else 2
            self._dragging = hit
            self._apply_drag(event.position())

    def mouseMoveEvent(self, event):
        if self._dragging is not None:
            self._apply_drag(event.position())
        else:
            hit = self._hit_handle(event.position())
            if hit != self._hover:
                self._hover = hit
                self.setCursor(Qt.CursorShape.OpenHandCursor if hit else Qt.CursorShape.CrossCursor)
                self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging is not None:
            self._apply_drag(event.position())
            self._dragging = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()

    def _apply_drag(self, pos: QPointF) -> None:
        x, y = self._from_screen(pos)
        x1, y1, x2, y2 = self._bezier
        if self._dragging == 1:
            self.set_bezier((x, y, x2, y2), emit=True)
        elif self._dragging == 2:
            self.set_bezier((x1, y1, x, y), emit=True)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        p.setBrush(QColor('#11111a'))
        p.setPen(QPen(QColor('#2d2b45'), 1))
        p.drawRoundedRect(outer, 8, 8)

        r = self._unit_rect()
        # Unit [0..1] box fill + subtle 4x4 grid
        p.fillRect(r, QColor('#161624'))
        p.setPen(QPen(QColor('#232236'), 1))
        for i in range(1, 4):
            gx = r.left() + r.width() * (i / 4.0)
            gy = r.top() + r.height() * (i / 4.0)
            p.drawLine(QPointF(gx, r.top()), QPointF(gx, r.bottom()))
            p.drawLine(QPointF(r.left(), gy), QPointF(r.right(), gy))
        p.setPen(QPen(QColor('#302e4a'), 1))
        p.drawRect(r)

        # Diagonal linear reference line
        p0 = self._to_screen(0.0, 0.0)
        p3 = self._to_screen(1.0, 1.0)
        p.setPen(QPen(QColor('#393657'), 1, Qt.PenStyle.DashLine))
        p.drawLine(p0, p3)

        # Sampled exact cubic-bezier spline
        x1, y1, x2, y2 = self._bezier
        path = QPainterPath(p0)
        steps = 48
        for i in range(1, steps + 1):
            t = i / steps
            path.lineTo(self._to_screen(t, cubic_bezier_ease(x1, y1, x2, y2, t)))
        p.setPen(QPen(QColor('#a589ff'), 2.5))
        p.drawPath(path)

        # Tangent stems & draggable handles P1 (cyan) and P2 (pink)
        p1 = self._to_screen(x1, y1)
        p2 = self._to_screen(x2, y2)
        p.setPen(QPen(QColor('#38bdf8'), 1.2, Qt.PenStyle.DotLine))
        p.drawLine(p0, p1)
        p.setPen(QPen(QColor('#f472b6'), 1.2, Qt.PenStyle.DotLine))
        p.drawLine(p3, p2)

        # Anchor endpoints
        p.setPen(QPen(QColor('#e8e4ff'), 1.5))
        p.setBrush(QColor('#24223a'))
        p.drawEllipse(p0, 3.5, 3.5)
        p.drawEllipse(p3, 3.5, 3.5)

        for idx, pt, fill in ((1, p1, '#38bdf8'), (2, p2, '#f472b6')):
            active = self._dragging == idx or self._hover == idx
            radius = 6.5 if active else 5.2
            p.setPen(QPen(QColor('#ffffff'), 2.0 if active else 1.5))
            p.setBrush(QColor(fill))
            p.drawEllipse(pt, radius, radius)

        # Subtle corner axis labels
        font = QFont(p.font())
        font.setPointSize(7)
        p.setFont(font)
        p.setPen(QColor('#7f7b9c'))
        p.drawText(QRectF(4, r.top() - 8, 16, 16), Qt.AlignmentFlag.AlignCenter, '1')
        p.drawText(QRectF(4, r.bottom() - 8, 16, 16), Qt.AlignmentFlag.AlignCenter, '0')


class BezierCurveEditor(QWidget):
    """Complete Cubic-Bezier curve editor with 6 AMV presets and live coordinate readout."""

    bezierChanged = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(6)

        # 6 1-click AMV curve presets across 2 compact rows (narrow-safe!)
        self.preset_buttons: dict[str, QPushButton] = {}
        for chunk in (_PRESET_LABELS[:3], _PRESET_LABELS[3:]):
            row = QHBoxLayout()
            row.setSpacing(4)
            row.setContentsMargins(0, 0, 0, 0)
            for key, label in chunk:
                btn = QPushButton(tr(label))
                btn.setAutoDefault(False)
                btn.setMinimumWidth(0)
                btn.setStyleSheet('padding: 3px 6px; font-size: 8.5pt;')
                btn.clicked.connect(lambda _=False, k=key: self.apply_preset(k))
                row.addWidget(btn, 1)
                self.preset_buttons[key] = btn
            layout.addLayout(row)

        self.canvas = BezierCurveCanvas(self)
        self.canvas.changed.connect(self._on_canvas_changed)
        layout.addWidget(self.canvas)

        self.readout = QLabel()
        self.readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.readout.setStyleSheet(
            'color: #cbbcff; font-family: Consolas, monospace; font-size: 8.5pt; '
            'background: #14141f; border: 1px solid #2b2942; border-radius: 5px; padding: 2px 6px;'
        )
        layout.addWidget(self.readout)
        self._update_readout(DEFAULT_BEZIER)

    @property
    def bezier(self) -> tuple[float, float, float, float]:
        return self.canvas.bezier

    def set_bezier(self, coords: tuple[float, float, float, float]) -> None:
        self.canvas.set_bezier(coords, emit=False)
        self._update_readout(self.canvas.bezier)

    def apply_preset(self, preset_key: str) -> None:
        coords = BEZIER_PRESETS.get(preset_key, DEFAULT_BEZIER)
        self.canvas.set_bezier(coords, emit=True)

    def _on_canvas_changed(self, coords: tuple[float, float, float, float]) -> None:
        self._update_readout(coords)
        self.bezierChanged.emit(coords)

    def _update_readout(self, coords: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = coords
        self.readout.setText(f'cubic-bezier({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})')
