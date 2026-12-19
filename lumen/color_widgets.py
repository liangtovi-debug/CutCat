"""Native DaVinci Resolve-style color widgets; gestures stage locally and commit once on release."""
from __future__ import annotations

import copy
import math
from PySide6.QtCore import Qt, Signal, QPointF, QRectF, QEvent
from PySide6.QtGui import (
    QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient,
)
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout
from .i18n_widgets import QWidget, QLabel, QDoubleSpinBox
from .i18n import tr, locale_events


class ResolveSliderBar(QWidget):
    """Compact DaVinci Resolve-style bipolar studio slider with double-click neutral reset."""

    committed = Signal(float)
    previewed = Signal(float)

    def __init__(
        self,
        low: float,
        high: float,
        neutral: float = 0.0,
        *,
        step: float = 0.05,
        gradient: tuple[str, str, str] | None = None,
        accent: str = '#9c7dff',
        parent=None,
    ):
        super().__init__(parent)
        self.low = float(low)
        self.high = float(high)
        self.neutral = float(neutral)
        self.step = float(step)
        self._gradient = gradient
        self._accent = accent
        self._value = float(neutral)
        self._dragging = False
        self._hovered = False
        self._before = float(neutral)
        self.setMinimumWidth(0)
        self.setMinimumHeight(15)
        self.setMaximumHeight(15)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def value(self) -> float:
        return self._value

    def set_value(self, value: float) -> None:
        clamped = max(self.low, min(self.high, float(value)))
        if abs(clamped - self._value) > 1e-9:
            self._value = clamped
            self.update()

    def _track_rect(self) -> QRectF:
        return QRectF(7.0, self.height() / 2.0 - 3.0, max(1.0, self.width() - 14.0), 6.0)

    def _pos_for(self, val: float) -> float:
        tr_rect = self._track_rect()
        span = max(1e-9, self.high - self.low)
        frac = max(0.0, min(1.0, (val - self.low) / span))
        return tr_rect.left() + frac * tr_rect.width()

    def _val_for(self, x: float) -> float:
        tr_rect = self._track_rect()
        frac = max(0.0, min(1.0, (x - tr_rect.left()) / max(1.0, tr_rect.width())))
        raw = self.low + frac * (self.high - self.low)
        if self.step > 0:
            snapped = round(raw / self.step) * self.step
            if abs(snapped - self.neutral) < self.step * 0.45:
                snapped = self.neutral
            raw = snapped
        return max(self.low, min(self.high, round(raw, 4)))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            p.setOpacity(0.42)
        track = self._track_rect()
        if self._gradient is not None:
            grad = QLinearGradient(track.left(), 0, track.right(), 0)
            grad.setColorAt(0.0, QColor(self._gradient[0]))
            grad.setColorAt(0.5, QColor(self._gradient[1]))
            grad.setColorAt(1.0, QColor(self._gradient[2]))
            p.setBrush(grad)
        else:
            p.setBrush(QColor('#171625'))
        p.setPen(QPen(QColor('#363452' if self._hovered else '#28273e'), 1.0))
        p.drawRoundedRect(track, 3.0, 3.0)

        nx = self._pos_for(self.neutral)
        vx = self._pos_for(self._value)
        if self._gradient is None and abs(vx - nx) > 1.0:
            fill = QRectF(min(nx, vx), track.top() + 0.5, abs(vx - nx), track.height() - 1.0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(self._accent))
            p.drawRoundedRect(fill, 2.5, 2.5)

        # Neutral reference tick
        p.setPen(QPen(QColor(255, 255, 255, 115), 1.2))
        p.drawLine(QPointF(nx, track.top() - 2.5), QPointF(nx, track.bottom() + 2.5))

        # Thumb handle
        cy = track.center().y()
        r = 5.5 if (self._hovered or self._dragging) else 4.6
        p.setPen(QPen(QColor('#ffffff' if self._dragging else self._accent), 1.7))
        p.setBrush(QColor('#f4f0ff' if (self._hovered or self._dragging) else '#d8d2f0'))
        p.drawEllipse(QPointF(vx, cy), r, r)

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if not self.isEnabled():
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._before = self._value
            self._value = self._val_for(event.position().x())
            self.previewed.emit(self._value)
            self.update()

    def mouseMoveEvent(self, event):
        if self._dragging and self.isEnabled():
            self._value = self._val_for(event.position().x())
            self.previewed.emit(self._value)
            self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._value = self._val_for(event.position().x())
            self._dragging = False
            self.update()
            if abs(self._value - self._before) > 1e-9:
                self.committed.emit(self._value)

    def mouseDoubleClickEvent(self, event):
        if not self.isEnabled():
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            if abs(self._value - self.neutral) > 1e-9:
                self._value = self.neutral
                self.previewed.emit(self._value)
                self.update()
                self.committed.emit(self._value)

    def keyPressEvent(self, event):
        if not self.isEnabled():
            return
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            nv = max(self.low, round(self._value - self.step, 4))
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            nv = min(self.high, round(self._value + self.step, 4))
        elif event.key() == Qt.Key.Key_Backspace:
            nv = self.neutral
        else:
            # Never swallow Spacebar — let Space trigger global Play/Pause!
            event.ignore()
            return
        if abs(nv - self._value) > 1e-9:
            self._value = nv
            self.previewed.emit(nv)
            self.update()
            self.committed.emit(nv)

    def focusOutEvent(self, event):
        if self._dragging:
            self._dragging = False
            self.update()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        if self._dragging:
            self._dragging = False
        super().hideEvent(event)


class ResolveMasterWheel(QWidget):
    """DaVinci Resolve horizontal notched master-luminance wheel beneath each Primary Wheel."""

    shifted = Signal(float)
    committed = Signal(float)
    resetRequested = Signal()

    def __init__(self, low: float, high: float, neutral: float, parent=None):
        super().__init__(parent)
        self.low = float(low)
        self.high = float(high)
        self.neutral = float(neutral)
        self._level = float(neutral)
        self._dragging = False
        self._hovered = False
        self._press_x = 0.0
        self._accum = 0.0
        self._scroll_phase = 0.0
        self.setMinimumWidth(52)
        self.setMinimumHeight(15)
        self.setMaximumHeight(15)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip(tr('Master luminance ring: drag left/right to adjust overall level; double-click to reset this wheel.'))

    def set_level(self, mean_val: float) -> None:
        self._level = max(self.low, min(self.high, float(mean_val)))
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            p.setOpacity(0.4)
        rect = QRectF(self.rect()).adjusted(1.0, 1.5, -1.0, -1.5)
        grad = QLinearGradient(rect.left(), 0, rect.right(), 0)
        grad.setColorAt(0.0, QColor('#12121d'))
        grad.setColorAt(0.5, QColor('#26243b' if self._hovered or self._dragging else '#1d1c2e'))
        grad.setColorAt(1.0, QColor('#12121d'))
        p.setBrush(grad)
        p.setPen(QPen(QColor('#7f65d9' if (self._hovered or self._dragging) else '#302e48'), 1.0))
        p.drawRoundedRect(rect, 4.0, 4.0)

        # Brushed knurled notches simulating DaVinci physical master wheel
        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(rect.adjusted(1, 1, -1, -1), 3.0, 3.0)
        p.setClipPath(clip)
        step = 6.0
        offset = self._scroll_phase % step
        x = rect.left() + offset
        while x < rect.right():
            dist = abs(x - rect.center().x()) / max(1.0, rect.width() / 2.0)
            alpha = int(max(35, 145 * (1.0 - 0.65 * dist)))
            p.setPen(QPen(QColor(190, 184, 224, alpha), 1.0))
            p.drawLine(QPointF(x, rect.top() + 2.5), QPointF(x, rect.bottom() - 2.5))
            x += step

        # Active deviation indicator pip from center
        span = max(1e-6, self.high - self.low)
        delta_frac = max(-0.46, min(0.46, (self._level - self.neutral) / (span * 0.55)))
        ix = rect.center().x() + delta_frac * rect.width()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#b99eff' if abs(self._level - self.neutral) > 1e-3 else '#7f7b9e'))
        p.drawRoundedRect(QRectF(ix - 2.0, rect.top() + 1.5, 4.0, rect.height() - 3.0), 1.5, 1.5)
        p.restore()

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if not self.isEnabled():
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._press_x = event.position().x()
            self._accum = 0.0
            self.update()

    def mouseMoveEvent(self, event):
        if self._dragging and self.isEnabled():
            dx = event.position().x() - self._press_x
            self._scroll_phase = dx * 0.85
            sensitivity = 0.004 if self.low < 0 else 0.006
            self._accum = dx * sensitivity
            self.shifted.emit(self._accum)
            self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            delta = self._accum
            self._accum = 0.0
            self.update()
            if abs(delta) > 1e-6:
                self.committed.emit(delta)

    def mouseDoubleClickEvent(self, event):
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.resetRequested.emit()


class ColorWheel(QWidget):
    committed = Signal(object)
    previewed = Signal(object)

    def __init__(self, low=-1., high=1., parent=None, *, compact=False, neutral=None):
        super().__init__(parent)
        self.low, self.high = float(low), float(high)
        self.neutral = (0.0 if low < 0 else 1.0) if neutral is None else float(neutral)
        self.values = [self.neutral, self.neutral, self.neutral]
        self.dragging = False
        self._fine_mode = False
        self._press_pos = QPointF()
        self._press_xy = (0.0, 0.0)
        self._compact = bool(compact)
        if compact:
            self.setMinimumSize(100, 100)
            self.setMaximumSize(172, 172)
            self.resize(148, 148)
        else:
            self.setMinimumSize(188, 188)
            self.setMaximumSize(236, 236)
            self.resize(210, 210)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(tr('Drag RGB color bias (hold Shift for 0.2× precision fine-tune); scroll for luminance; double-click to reset.'))
        size = 240
        half = (size - 1) / 2.0
        rad_max = half - 1.5
        self.disc = QImage(size, size, QImage.Format.Format_ARGB32)
        self.disc.fill(Qt.GlobalColor.transparent)
        for y in range(size):
            for x in range(size):
                dx, dy = (x - half) / rad_max, (half - y) / rad_max
                radius = math.hypot(dx, dy)
                if 0.80 <= radius <= 1.0:
                    edge_alpha = min(1.0, (1.0 - radius) * 42.0, (radius - 0.80) * 42.0)
                    col = QColor.fromHsvF((math.atan2(dy, dx) / (2 * math.pi)) % 1.0, 0.88, 0.96)
                    col.setAlphaF(max(0.0, min(1.0, edge_alpha)))
                    self.disc.setPixelColor(x, y, col)
                elif radius < 0.80:
                    self.disc.setPixelColor(x, y, QColor('#13131e'))

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(148, 148) if self._compact else QSize(210, 210)

    def set_values(self, values):
        self.values = list(values)
        self.update()

    def geometry_values(self):
        return QPointF(self.width() / 2, self.height() / 2), min(self.width(), self.height()) / 2 - 5

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if not self.isEnabled():
            p.setOpacity(0.45)
        center, radius = self.geometry_values()
        p.drawImage(QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2), self.disc)

        # DaVinci Resolve precision inner reticle & 25% / 50% / 75% chroma guide rings
        inner_r = radius * 0.78
        p.setPen(QPen(QColor('#32304c'), 1.1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(center, inner_r, inner_r)
        p.setPen(QPen(QColor('#24233a'), 1.0, Qt.PenStyle.DotLine))
        p.drawEllipse(center, inner_r * 0.5, inner_r * 0.5)
        p.drawEllipse(center, inner_r * 0.25, inner_r * 0.25)
        p.setPen(QPen(QColor('#3e3c5c'), 1.0))
        p.drawLine(center - QPointF(inner_r * 0.82, 0), center + QPointF(inner_r * 0.82, 0))
        p.drawLine(center - QPointF(0, inner_r * 0.82), center + QPointF(0, inner_r * 0.82))

        r, g, b = self.values
        x, y = (2 * r - g - b) / 3.0, (g - b) / math.sqrt(3.0)
        length = max(1.0, math.hypot(x, y) / 0.5)
        marker = center + QPointF(x / 0.5 / length * inner_r, -y / 0.5 / length * inner_r)

        if math.hypot(marker.x() - center.x(), marker.y() - center.y()) > 2.0:
            tint = QColor.fromHsvF((math.atan2(y, x) / (2 * math.pi)) % 1.0, 0.78, 0.96, 0.26)
            rg = QRadialGradient(marker, inner_r * 0.78)
            rg.setColorAt(0.0, tint)
            rg.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(rg)
            p.drawEllipse(center, inner_r - 1.0, inner_r - 1.0)
            p.setPen(QPen(QColor(216, 200, 255, 180), 1.4))
            p.drawLine(center, marker)

        # Precision crosshair handle
        p.setPen(QPen(QColor('#63e6ff' if self._fine_mode else '#ffffff'), 2.0))
        p.setBrush(QColor('#46b8d9' if self._fine_mode else '#9274f7'))
        p.drawEllipse(marker, 5.4, 5.4)

        if self._fine_mode and self.dragging:
            f = p.font()
            f.setPixelSize(9)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor('#7ceeff'))
            p.drawText(QRectF(center.x() - 26, center.y() + inner_r - 16, 52, 13), Qt.AlignmentFlag.AlignCenter, 'FINE')

    def _xy_from_values(self, vals):
        r, g, b = vals
        return (2 * r - g - b) / 3.0 / 0.5, (g - b) / math.sqrt(3.0) / 0.5

    def _stage(self, position, *, fine: bool = False):
        center, radius = self.geometry_values()
        inner_r = max(1.0, radius * 0.78)
        self._fine_mode = bool(fine)
        if fine:
            dx = (position.x() - self._press_pos.x()) / inner_r * 0.22
            dy = (self._press_pos.y() - position.y()) / inner_r * 0.22
            x = self._press_xy[0] + dx
            y = self._press_xy[1] + dy
        else:
            x = (position.x() - center.x()) / inner_r
            y = (center.y() - position.y()) / inner_r
        length = max(1.0, math.hypot(x, y))
        x /= length
        y /= length
        self.values = [
            max(self.low, min(self.high, round(self.mean + 0.5 * v, 4)))
            for v in (x, -0.5 * x + math.sqrt(3) / 2 * y, -0.5 * x - math.sqrt(3) / 2 * y)
        ]
        self.previewed.emit(self.values[:])
        self.update()

    def mousePressEvent(self, event):
        if not self.isEnabled():
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.before = self.values[:]
            self.mean = sum(self.values) / 3.0
            self._press_pos = event.position()
            self._press_xy = self._xy_from_values(self.values)
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._stage(event.position(), fine=fine)

    def mouseMoveEvent(self, event):
        if self.dragging:
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._stage(event.position(), fine=fine)

    def mouseReleaseEvent(self, event):
        if self.dragging:
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._stage(event.position(), fine=fine)
            self.dragging = False
            self._fine_mode = False
            self.update()
            if self.values != self.before:
                self.committed.emit(self.values[:])

    def wheelEvent(self, event):
        if not self.isEnabled():
            return
        delta_y = event.angleDelta().y()
        if not delta_y:
            return
        fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        step = (0.004 if fine else 0.018) * (1 if delta_y > 0 else -1)
        before = self.values[:]
        updated = [max(self.low, min(self.high, round(v + step, 4))) for v in self.values]
        if updated != before:
            self.values = updated
            self.previewed.emit(updated[:])
            self.update()
            self.committed.emit(updated[:])
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.dragging = False
            self._fine_mode = False
            reset = [self.neutral, self.neutral, self.neutral]
            if self.values != reset:
                self.values = reset
                self.previewed.emit(reset[:])
                self.update()
                self.committed.emit(reset[:])


class WheelControl(QWidget):
    committed = Signal(object)

    def __init__(self, name, low, high, parent=None, *, compact=False, neutral=None):
        super().__init__(parent)
        self.low, self.high = float(low), float(high)
        self.neutral = (0.0 if low < 0 else 1.0) if neutral is None else float(neutral)
        self._base_values = [self.neutral, self.neutral, self.neutral]
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)
        self.wheel = ColorWheel(low, high, compact=compact, neutral=self.neutral)
        self.master_wheel = ResolveMasterWheel(low, high, self.neutral)
        self.reset_button = QPushButton('↺')
        self.reset_button.setProperty('compactTopBar', True)
        self.reset_button.setFixedSize(18, 18)
        self.reset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_button.setStyleSheet(
            'QPushButton { background: transparent; border: 1px solid #353352; border-radius: 9px; '
            'padding: 0px; margin: 0px; color: #a7a2c8; font-size: 9pt; font-weight: 600; }'
            'QPushButton:hover { background: #2c2548; border-color: #9073f7; color: #ffffff; }'
            'QPushButton:disabled { color: #56546b; border-color: #252438; }'
        )
        self.reset_button.setToolTip(tr('Reset this wheel'))
        self.reset_button.clicked.connect(self.reset_wheel)
        self.fields_widget = QWidget()
        fields = QVBoxLayout(self.fields_widget)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setSpacing(3)
        self.spins = []
        for ch, color in zip('RGB', ('#ef7979', '#79d5a1', '#7aa9ed')):
            line = QHBoxLayout()
            line.setSpacing(6)
            label = QLabel(ch)
            label.setStyleSheet('color:' + color + '; font-weight: 600;')
            line.addWidget(label)
            spin = QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(3)
            spin.setSingleStep(0.025)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._numeric)
            line.addWidget(spin, 1)
            fields.addLayout(line)
            self.spins.append(spin)
        if compact:
            header = QHBoxLayout()
            header.setContentsMargins(2, 0, 2, 0)
            header.setSpacing(2)
            title = QLabel(name)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setStyleSheet('color: #cfcbe8; font-size: 8.5pt; font-weight: 600;')
            header.addStretch(1)
            header.addWidget(title)
            header.addWidget(self.reset_button)
            header.addStretch(1)
            outer.addLayout(header)
            outer.addWidget(self.wheel, 0, Qt.AlignmentFlag.AlignHCenter)
            outer.addWidget(self.master_wheel)
        else:
            outer.addWidget(QLabel(name))
            row = QHBoxLayout()
            row.addWidget(self.wheel)
            row.addWidget(self.fields_widget)
            outer.addLayout(row)
            outer.addWidget(self.master_wheel)
        self.wheel.previewed.connect(self._wheel_preview)
        self.wheel.committed.connect(self._wheel)
        self.master_wheel.shifted.connect(self._master_shift)
        self.master_wheel.committed.connect(self._master_commit)
        self.master_wheel.resetRequested.connect(self.reset_wheel)

    def _wheel_preview(self, values):
        for spin, value in zip(self.spins, values):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.master_wheel.set_level(sum(values) / 3.0)

    def set_values(self, values):
        vals = [float(v) for v in values]
        self._base_values = vals[:]
        self.wheel.set_values(vals)
        self.master_wheel.set_level(sum(vals) / 3.0)
        for spin, value in zip(self.spins, vals):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def reset_wheel(self):
        reset = [self.neutral, self.neutral, self.neutral]
        if [s.value() for s in self.spins] != reset:
            self.set_values(reset)
            self.committed.emit(reset)

    def _master_shift(self, delta: float):
        preview = [max(self.low, min(self.high, round(v + delta, 3))) for v in self._base_values]
        self.wheel.set_values(preview)
        self.master_wheel.set_level(sum(preview) / 3.0)
        for spin, value in zip(self.spins, preview):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _master_commit(self, delta: float):
        final = [max(self.low, min(self.high, round(v + delta, 3))) for v in self._base_values]
        before = self._base_values[:]
        self.set_values(final)
        if final != before:
            self.committed.emit(final)

    def _numeric(self):
        values = [s.value() for s in self.spins]
        self._base_values = values[:]
        self.wheel.set_values(values)
        self.master_wheel.set_level(sum(values) / 3.0)
        self.committed.emit(values)

    def _wheel(self, values):
        self.set_values(values)
        self.committed.emit(values)


class CurveEditor(QWidget):
    committed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = [[0., 0.], [1., 1.]]
        self.selected = None
        self.dragging = False
        self._hover_idx = None
        self._channel_color = '#ebe6ff'
        locale_events.changed.connect(self.update)
        self.setMinimumSize(200, 220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(tr('Drag points. Double-click adds; right-click or Delete removes interior points. Endpoints stay at x=0/1. The 0–1 tonal range is enlarged for precision; out-of-range points expand the view.'))

    def set_channel_color(self, color_hex: str) -> None:
        if color_hex and color_hex != self._channel_color:
            self._channel_color = color_hex
            self.update()

    def set_points(self, points):
        self.dragging = False
        self.points = copy.deepcopy(points)
        self.selected = None
        self.update()

    def cancel_gesture(self):
        if self.dragging:
            self.points = copy.deepcopy(self.before)
            self.dragging = False
            self.update()

    def plot_rect(self):
        return QRectF(30, 12, self.width() - 45, self.height() - 40)

    def display_y_bounds(self):
        """Keep the useful 0–1 tonal range large while retaining creative headroom."""
        values = [float(point[1]) for point in self.points]
        lo = min(-0.25, min(values, default=0.0) - 0.08)
        hi = max(1.25, max(values, default=1.0) + 0.08)
        return max(-1.0, lo), min(2.0, hi)

    def to_screen(self, point):
        r = self.plot_rect()
        lo, hi = self.display_y_bounds()
        return QPointF(r.left() + point[0] * r.width(), r.bottom() - (point[1] - lo) / (hi - lo) * r.height())

    def from_screen(self, p):
        r = self.plot_rect()
        lo, hi = self.display_y_bounds()
        return [
            max(0., min(1., (p.x() - r.left()) / r.width())),
            max(-1., min(2., lo + (r.bottom() - p.y()) / r.height() * (hi - lo))),
        ]

    def nearest(self, pos):
        distances = [math.hypot((self.to_screen(p) - pos).x(), (self.to_screen(p) - pos).y()) for p in self.points]
        index = min(range(len(distances)), key=distances.__getitem__)
        return index if distances[index] <= 12 else None

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.plot_rect()
        p.fillRect(r, QColor('#10101a'))
        p.setPen(QPen(QColor('#2c2b42'), 1))
        p.drawRect(r)

        # DaVinci-style grid with highlighted 0 / 1 unit bounds. The view
        # expands only when a curve actually uses values outside the normal
        # tonal range, so everyday adjustments get more vertical precision.
        lo, hi = self.display_y_bounds()
        grid_values = sorted(set([round(lo, 2), 0.0, .5, 1.0, round(hi, 2)]))
        for y in grid_values:
            sy = self.to_screen([0, y]).y()
            pen_col = '#383654' if y in (0, 1) else '#212034'
            p.setPen(QPen(QColor(pen_col), 1))
            p.drawLine(QPointF(r.left(), sy), QPointF(r.right(), sy))
            p.setPen(QColor('#7f7c9c'))
            p.drawText(2, int(sy + 4), str(y))
        for x in (0, .25, .5, .75, 1):
            sx = self.to_screen([x, 0]).x()
            p.setPen(QPen(QColor('#212034'), 1))
            p.drawLine(QPointF(sx, r.top()), QPointF(sx, r.bottom()))

        # Subtle reference diagonal
        p.setPen(QPen(QColor('#4d496b'), 1, Qt.PenStyle.DashLine))
        p.drawLine(self.to_screen([0, 0]), self.to_screen([1, 1]))

        # Active channel curve + soft translucent fill
        curve_col = QColor(self._channel_color)
        path = QPainterPath(self.to_screen(self.points[0]))
        for point in self.points[1:]:
            path.lineTo(self.to_screen(point))

        fill_path = QPainterPath(path)
        fill_path.lineTo(QPointF(self.to_screen(self.points[-1]).x(), self.to_screen([0, 0]).y()))
        fill_path.lineTo(QPointF(self.to_screen(self.points[0]).x(), self.to_screen([0, 0]).y()))
        fill_path.closeSubpath()
        tint = QColor(curve_col)
        tint.setAlpha(28)
        p.save()
        p.setClipRect(r)
        p.fillPath(fill_path, tint)
        p.setPen(QPen(curve_col, 2.2))
        p.drawPath(path)
        p.restore()

        for i, point in enumerate(self.points):
            active = i == self.selected or i == self._hover_idx
            p.setPen(QPen(QColor('#ffffff' if active else self._channel_color), 1.8 if active else 1.5))
            p.setBrush(QColor(self._channel_color if active else '#1a182b'))
            p.drawEllipse(self.to_screen(point), 5.2 if active else 4.2, 5.2 if active else 4.2)

        # Live coordinate pill when hovering or dragging a point
        focus_i = self.selected if self.dragging else self._hover_idx
        if focus_i is not None and 0 <= focus_i < len(self.points):
            px, py = self.points[focus_i]
            badge = QRectF(r.left() + 6, r.top() + 5, 114, 18)
            p.setPen(QPen(QColor('#413c66'), 1))
            p.setBrush(QColor(18, 17, 30, 220))
            p.drawRoundedRect(badge, 4, 4)
            p.setPen(QColor('#ece8ff'))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, f'In {px:.2f} · Out {py:.2f}')

        p.setPen(QColor('#8f8ca6'))
        p.drawText(30, self.height() - 5, tr('Input 0 → 1  ·  tonal output 0 → 1 enlarged · range −1 → 2'))

    def add_point(self, x, y):
        if len(self.points) >= 32 or not 0 < x < 1 or any(abs(x - p[0]) < 1e-5 for p in self.points):
            return False
        self.points.append([float(x), max(-1., min(2., float(y)))])
        self.points.sort(key=lambda p: p[0])
        self.update()
        self.committed.emit(copy.deepcopy(self.points))
        return True

    def remove_point(self, index):
        if index is None or index <= 0 or index >= len(self.points) - 1:
            return False
        self.points.pop(index)
        self.selected = None
        self.update()
        self.committed.emit(copy.deepcopy(self.points))
        return True

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.nearest(event.position()) is None:
            self.add_point(*self.from_screen(event.position()))

    def mousePressEvent(self, event):
        self.setFocus()
        self.selected = self.nearest(event.position())
        self.update()
        if event.button() == Qt.MouseButton.RightButton:
            self.remove_point(self.selected)
        elif event.button() == Qt.MouseButton.LeftButton and self.selected is not None:
            self.dragging = True
            self.before = copy.deepcopy(self.points)
            self.press_position = event.position()
            self.moved = False

    def mouseMoveEvent(self, event):
        if self.dragging and self.selected is not None:
            if not self.moved and (event.position() - self.press_position).manhattanLength() < 2:
                return
            self.moved = True
            x, y = self.from_screen(event.position())
            i = self.selected
            if i == 0:
                x = 0.
            elif i == len(self.points) - 1:
                x = 1.
            else:
                x = max(self.points[i - 1][0] + 1e-6, min(self.points[i + 1][0] - 1e-6, x))
            self.points[i] = [x, y]
            self.update()
        else:
            hit = self.nearest(event.position())
            if hit != self._hover_idx:
                self._hover_idx = hit
                self.update()

    def leaveEvent(self, event):
        if self._hover_idx is not None:
            self._hover_idx = None
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.dragging:
            self.mouseMoveEvent(event)
            self.dragging = False
            if self.points != self.before:
                selected = self.selected
                self.committed.emit(copy.deepcopy(self.points))
                self.selected = selected
                self.update()

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace, Qt.Key.Key_Escape):
            event.accept()
            return True
        if event.type() in (QEvent.Type.FocusOut, QEvent.Type.WindowDeactivate, QEvent.Type.Hide):
            self.cancel_gesture()
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.cancel_gesture()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove_point(self.selected)
        else:
            super().keyPressEvent(event)
