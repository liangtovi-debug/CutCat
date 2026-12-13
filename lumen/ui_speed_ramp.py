"""Interactive Speed Ramp Curve editor dialog (Obsidian-Lavender theme)."""
from __future__ import annotations

import math
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
)

from .i18n import tr, tr_error
from .i18n_widgets import QDialog, QLabel, QPushButton, QSpinBox, QWidget
from .speed_ramp import (
    DEFAULT_RAMP_SEGMENTS,
    MAX_RAMP_SEGMENTS,
    MIN_RAMP_SEGMENTS,
    PRESETS_BY_KEY,
    SPEED_RAMP_PRESETS,
    normalize_curve_points,
    plan_speed_ramp,
    sample_curve_polyline,
)


_LOG_MIN = math.log2(0.25)  # -2.0
_LOG_MAX = math.log2(4.0)   # +2.0
_SPEED_TICKS = (4.0, 2.0, 1.0, 0.5, 0.25)


class SpeedCurveCanvas(QWidget):
    """Interactive 5-node logarithmic speed curve editor with segment preview."""

    curve_changed = Signal()

    def __init__(self, points, segments: int = DEFAULT_RAMP_SEGMENTS, parent=None):
        super().__init__(parent)
        self._points: list[tuple[float, float]] = list(normalize_curve_points(points))
        self._segments: int = segments
        self._drag_index: int | None = None
        self._hover_index: int | None = None
        self._reset_points = list(self._points)
        self.setMinimumSize(460, 210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    @property
    def points(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._points)

    def set_points(self, points, *, reset_anchor: bool = False):
        self._points = list(normalize_curve_points(points))
        if reset_anchor:
            self._reset_points = list(self._points)
        self.update()
        self.curve_changed.emit()

    def set_segments(self, segments: int):
        self._segments = max(MIN_RAMP_SEGMENTS, min(MAX_RAMP_SEGMENTS, int(segments)))
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(48, 18, max(80, self.width() - 66), max(80, self.height() - 44))

    def _to_pos(self, u: float, speed: float) -> QPointF:
        r = self._plot_rect()
        x = r.left() + max(0.0, min(1.0, u)) * r.width()
        log_s = math.log2(max(0.25, min(4.0, speed)))
        frac = (log_s - _LOG_MIN) / (_LOG_MAX - _LOG_MIN)
        y = r.bottom() - frac * r.height()
        return QPointF(x, y)

    def _from_pos(self, pos: QPointF) -> tuple[float, float]:
        r = self._plot_rect()
        u = (pos.x() - r.left()) / max(1.0, r.width())
        u = max(0.0, min(1.0, u))
        frac = (r.bottom() - pos.y()) / max(1.0, r.height())
        frac = max(0.0, min(1.0, frac))
        log_s = _LOG_MIN + frac * (_LOG_MAX - _LOG_MIN)
        speed = max(0.25, min(4.0, 2.0 ** log_s))
        # Snap gently near 1.0x for effortless return to normal speed.
        if abs(speed - 1.0) < 0.06:
            speed = 1.0
        return u, speed

    def _hit_node(self, pos: QPointF) -> int | None:
        best_i, best_d = None, 13.0
        for i, (u, s) in enumerate(self._points):
            p = self._to_pos(u, s)
            d = math.hypot(pos.x() - p.x(), pos.y() - p.y())
            if d <= best_d:
                best_i, best_d = i, d
        return best_i

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_node(event.position())
            if hit is not None:
                self._drag_index = hit
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_index is not None:
            idx = self._drag_index
            u, speed = self._from_pos(event.position())
            if idx == 0:
                u = 0.0
            elif idx == len(self._points) - 1:
                u = 1.0
            else:
                lo = self._points[idx - 1][0] + 0.05
                hi = self._points[idx + 1][0] - 0.05
                u = max(lo, min(hi, u))
            self._points[idx] = (u, speed)
            self.update()
            self.curve_changed.emit()
            event.accept()
            return
        hit = self._hit_node(event.position())
        if hit != self._hover_index:
            self._hover_index = hit
            if hit is not None:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_index is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag_index = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._hover_index is not None else Qt.CursorShape.ArrowCursor)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_points(self._reset_points)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # Card backdrop
        bg_rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setBrush(QColor('#0e0e18'))
        painter.setPen(QPen(QColor('#2c2b45'), 1))
        painter.drawRoundedRect(bg_rect, 10, 10)

        r = self._plot_rect()
        # Horizontal log-speed gridlines & labels
        font = painter.font()
        font.setPointSizeF(8.5)
        painter.setFont(font)
        for tick in _SPEED_TICKS:
            y = self._to_pos(0.0, tick).y()
            if tick == 1.0:
                pen = QPen(QColor(255, 178, 102, 170), 1.2, Qt.PenStyle.DashLine)
            else:
                pen = QPen(QColor('#222238'), 1)
            painter.setPen(pen)
            painter.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            painter.setPen(QColor('#ffb266') if tick == 1.0 else QColor('#8c88a8'))
            lbl = f'{tick:g}×'
            painter.drawText(QRectF(4, y - 9, 38, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lbl)

        # Vertical segment boundary dividers
        if self._segments > 1:
            seg_pen = QPen(QColor(138, 114, 245, 55), 1, Qt.PenStyle.DotLine)
            painter.setPen(seg_pen)
            for k in range(1, self._segments):
                x = r.left() + (k / self._segments) * r.width()
                painter.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))

        # Smooth curve path + gradient fill
        samples = sample_curve_polyline(self._points, samples=96)
        curve_path = QPainterPath()
        fill_path = QPainterPath()
        first_pt = self._to_pos(*samples[0])
        curve_path.moveTo(first_pt)
        fill_path.moveTo(QPointF(first_pt.x(), r.bottom()))
        fill_path.lineTo(first_pt)
        for u, spd in samples[1:]:
            pt = self._to_pos(u, spd)
            curve_path.lineTo(pt)
            fill_path.lineTo(pt)
        last_pt = self._to_pos(*samples[-1])
        fill_path.lineTo(QPointF(last_pt.x(), r.bottom()))
        fill_path.closeSubpath()

        grad = QLinearGradient(0, r.top(), 0, r.bottom())
        grad.setColorAt(0.0, QColor(154, 120, 255, 95))
        grad.setColorAt(1.0, QColor(124, 92, 255, 10))
        painter.fillPath(fill_path, grad)
        painter.setPen(QPen(QColor('#b496ff'), 2.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(curve_path)

        # Draggable control nodes
        for i, (u, spd) in enumerate(self._points):
            pt = self._to_pos(u, spd)
            active = i == self._drag_index
            hovered = i == self._hover_index
            radius = 6.5 if active else (5.8 if hovered else 4.8)
            if active or hovered:
                painter.setBrush(QColor(164, 134, 255, 80))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(pt, radius + 4.5, radius + 4.5)
            painter.setBrush(QColor('#ffffff'))
            painter.setPen(QPen(QColor('#ffb266') if active else QColor('#9b7bff'), 2.2))
            painter.drawEllipse(pt, radius, radius)

            if active or hovered:
                badge = f'{spd:.2f}×'
                bw = painter.fontMetrics().horizontalAdvance(badge) + 12
                bh = 19
                bx = max(r.left(), min(r.right() - bw, pt.x() - bw / 2))
                by = max(4.0, pt.y() - bh - 9)
                pill = QRectF(bx, by, bw, bh)
                painter.setBrush(QColor(22, 20, 38, 235))
                painter.setPen(QPen(QColor('#a486ff'), 1))
                painter.drawRoundedRect(pill, 6, 6)
                painter.setPen(QColor('#f4f2ff'))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, badge)

        # Bottom time axis hint
        painter.setPen(QColor('#7f7b9a'))
        painter.drawText(QRectF(r.left(), r.bottom() + 4, 40, 16), Qt.AlignmentFlag.AlignLeft, '0%')
        painter.drawText(QRectF(r.center().x() - 20, r.bottom() + 4, 40, 16), Qt.AlignmentFlag.AlignCenter, '50%')
        painter.drawText(QRectF(r.right() - 40, r.bottom() + 4, 40, 16), Qt.AlignmentFlag.AlignRight, '100%')


class SpeedRampDialog(QDialog):
    """Modal editor for applying a smooth piecewise speed ramp curve to a clip."""

    def __init__(self, window, clip):
        super().__init__(window)
        self.window = window
        self.clip = clip
        self._active_preset = 'hero_moment'
        self.setWindowTitle(tr('Speed Ramp Curve'))
        self.resize(580, 440)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        media = next((m for m in window.project.media if m.id == clip.media_id), None)
        clip_name = media.name if media else clip.id
        header = QLabel(tr('Clip: {name} · {duration} frames ({seconds:.2f}s)',
                           name=clip_name, duration=clip.duration,
                           seconds=clip.duration / float(window.project.fps)))
        header.setStyleSheet('font-weight: 600; color: #ece9fb;')
        root.addWidget(header)

        # Preset pills row
        preset_row = QHBoxLayout()
        preset_row.setSpacing(5)
        self.preset_buttons: dict[str, QPushButton] = {}
        for preset in SPEED_RAMP_PRESETS:
            btn = QPushButton(tr(preset.title))
            btn.setCheckable(True)
            btn.setAutoDefault(False)
            btn.setToolTip(tr(preset.description))
            btn.clicked.connect(lambda _=False, key=preset.key: self.select_preset(key))
            preset_row.addWidget(btn)
            self.preset_buttons[preset.key] = btn
        root.addLayout(preset_row)

        self.preset_desc = QLabel()
        self.preset_desc.setWordWrap(True)
        self.preset_desc.setProperty('secondaryText', True)
        root.addWidget(self.preset_desc)

        default_preset = PRESETS_BY_KEY[self._active_preset]
        self.canvas = SpeedCurveCanvas(default_preset.points, default_preset.default_segments)
        self.canvas.setToolTip(tr('Drag control points to customize speed (0.25×–4×). Double-click to reset curve.'))
        self.canvas.curve_changed.connect(self.refresh_summary)
        root.addWidget(self.canvas, 1)

        # Segments + ripple controls row
        opts = QHBoxLayout()
        opts.setSpacing(12)
        opts.addWidget(QLabel(tr('Smooth segments')))
        self.segments_spin = QSpinBox()
        self.segments_spin.setRange(MIN_RAMP_SEGMENTS, MAX_RAMP_SEGMENTS)
        self.segments_spin.setValue(default_preset.default_segments)
        self.segments_spin.valueChanged.connect(self._on_segments_changed)
        opts.addWidget(self.segments_spin)
        self.ripple_check = QCheckBox(tr('Ripple following clips'))
        self.ripple_check.setChecked(True)
        opts.addWidget(self.ripple_check)
        opts.addStretch()
        root.addLayout(opts)

        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton(tr('Cancel'))
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button = QPushButton(tr('Apply speed ramp'))
        self.apply_button.setObjectName('primaryAction')
        self.apply_button.setAutoDefault(False)
        self.apply_button.clicked.connect(self.apply_ramp)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.apply_button)
        root.addLayout(buttons)

        self.select_preset(self._active_preset)

    def select_preset(self, key: str):
        preset = PRESETS_BY_KEY[key]
        self._active_preset = key
        for k, btn in self.preset_buttons.items():
            btn.setChecked(k == key)
        self.preset_desc.setText(tr(preset.description))
        self.segments_spin.blockSignals(True)
        self.segments_spin.setValue(preset.default_segments)
        self.segments_spin.blockSignals(False)
        self.canvas.set_segments(preset.default_segments)
        self.canvas.set_points(preset.points, reset_anchor=True)

    def _on_segments_changed(self, value: int):
        self.canvas.set_segments(value)
        self.refresh_summary()

    def refresh_summary(self):
        fps = float(self.window.project.fps)
        try:
            plan = plan_speed_ramp(self.clip, self.canvas.points, segments=self.segments_spin.value())
        except ValueError as exc:
            self.summary_label.setText(tr_error(exc))
            self.apply_button.setEnabled(False)
            return
        old_s = plan.original_duration / fps
        new_s = plan.new_duration / fps
        self.summary_label.setText(tr(
            'Duration: {old_f}f ({old_s:.2f}s) → {new_f}f ({new_s:.2f}s) · {count} synced segments · Single Undo',
            old_f=plan.original_duration, old_s=old_s,
            new_f=plan.new_duration, new_s=new_s,
            count=len(plan.segments),
        ))
        self.apply_button.setEnabled(True)

    def apply_ramp(self):
        try:
            created = self.window.edit(
                lambda: self.window.editor.apply_speed_ramp(
                    self.clip.id,
                    self.canvas.points,
                    segments=self.segments_spin.value(),
                    ripple=self.ripple_check.isChecked(),
                )
            )
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot make this edit'), tr_error(exc))
            return
        if created:
            self.accept()
