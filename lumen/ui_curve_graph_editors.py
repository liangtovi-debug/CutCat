"""Inline Visual Speed-Ramp Curve Editor & Cubic-Bezier Keyframe Graph Editor (Rust-Powered).

Zero popups — mounts seamlessly inside the Right Property Inspector with direct mouse
node/handle dragging, real-time Rust mathematical evaluation (`rust_curve_speed_duration`,
`rust_eval_bezier`), and 1-Undo atomic commits.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .i18n import get_locale, tr
from .rust_core import rust_curve_speed_duration, rust_eval_bezier
from .ui_inline_creative_panels import _chip_button
from .ui_studio_widgets import CollapsibleDrawer

SPEED_RAMP_PRESETS: tuple[tuple[str, str, list[tuple[float, float]]], ...] = (
    ('Normal 1×', '正常 1×', [(0.0, 1.0), (1.0, 1.0)]),
    ('Hero Moment', '英雄时刻', [(0.0, 2.2), (0.35, 0.35), (0.65, 0.35), (1.0, 2.2)]),
    ('Bullet Time', '子弹时间', [(0.0, 3.5), (0.25, 0.25), (0.75, 0.25), (1.0, 3.5)]),
    ('Montage', '蒙太奇', [(0.0, 2.8), (0.22, 0.65), (0.55, 2.4), (0.82, 0.65), (1.0, 2.6)]),
    ('Jump Cut', '跳切冲击', [(0.0, 0.5), (0.30, 4.0), (0.70, 4.0), (1.0, 0.5)]),
    ('Flash Out', '闪出加速', [(0.0, 1.0), (0.55, 1.0), (0.82, 3.5), (1.0, 5.0)]),
)

BEZIER_PRESETS: tuple[tuple[str, str, tuple[float, float, float, float]], ...] = (
    ('Linear', '线性', (0.25, 0.25, 0.75, 0.75)),
    ('Ease In-Out', '缓入缓出', (0.42, 0.0, 0.58, 1.0)),
    ('Cinema Out', '电影缓出', (0.16, 1.0, 0.30, 1.0)),
    ('Spring Pop', '弹性回弹', (0.34, 1.45, 0.64, 1.0)),
    ('Snap Cut', '冲击快切', (0.75, 0.0, 0.15, 1.0)),
)


def _is_zh() -> bool:
    return str(get_locale() or '').lower().startswith('zh')


class SpeedRampCurveCanvas(QWidget):
    """Interactive draggable speed-ramp curve widget (`x: 0..1`, `y: 0.25..6.0x`)."""

    points_previewed = Signal(list)
    points_committed = Signal(list)

    MIN_SPD = 0.25
    MAX_SPD = 6.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._points: list[list[float]] = [[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]
        self._drag_idx: int = -1
        self._hover_idx: int = -1
        self.setMinimumHeight(112)
        self.setMaximumHeight(136)
        self.setMouseTracking(True)

    def points(self) -> list[tuple[float, float]]:
        return [(round(p[0], 4), round(p[1], 3)) for p in self._points]

    def set_points(self, pts: list[tuple[float, float]] | None) -> None:
        if not pts or len(pts) < 2:
            self._points = [[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]
        else:
            cleaned = sorted([[max(0.0, min(1.0, float(x))), max(self.MIN_SPD, min(self.MAX_SPD, float(y)))] for x, y in pts], key=lambda p: p[0])
            cleaned[0][0] = 0.0
            cleaned[-1][0] = 1.0
            self._points = cleaned
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(28.0, 12.0, max(20.0, self.width() - 38.0), max(20.0, self.height() - 24.0))

    def _pt_to_screen(self, x: float, y: float) -> QPointF:
        r = self._plot_rect()
        # Log-like visual mapping so 0.25..1.0 gets comfortable drag space alongside 1.0..6.0
        import math
        ny = (math.log2(max(self.MIN_SPD, min(self.MAX_SPD, y))) - math.log2(self.MIN_SPD)) / (
            math.log2(self.MAX_SPD) - math.log2(self.MIN_SPD)
        )
        return QPointF(r.left() + x * r.width(), r.bottom() - ny * r.height())

    def _screen_to_pt(self, pos: QPointF) -> tuple[float, float]:
        import math
        r = self._plot_rect()
        nx = max(0.0, min(1.0, (pos.x() - r.left()) / max(1.0, r.width())))
        ny = max(0.0, min(1.0, (r.bottom() - pos.y()) / max(1.0, r.height())))
        log_min, log_max = math.log2(self.MIN_SPD), math.log2(self.MAX_SPD)
        spd = 2.0 ** (log_min + ny * (log_max - log_min))
        return nx, max(self.MIN_SPD, min(self.MAX_SPD, spd))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            for idx, (x, y) in enumerate(self._points):
                sp = self._pt_to_screen(x, y)
                if (sp - pos).manhattanLength() <= 14.0:
                    self._drag_idx = idx
                    event.accept()
                    return
            # Double-click or click near line adds a node (up to 7 nodes)
            if len(self._points) < 7 and self._plot_rect().contains(pos):
                nx, ny = self._screen_to_pt(pos)
                if 0.04 < nx < 0.96:
                    self._points.append([nx, ny])
                    self._points.sort(key=lambda p: p[0])
                    self._drag_idx = next(i for i, p in enumerate(self._points) if abs(p[0] - nx) < 1e-6)
                    self.points_previewed.emit(self.points())
                    self.update()
                    event.accept()
                    return
        elif event.button() == Qt.MouseButton.RightButton:
            pos = event.position()
            for idx in range(1, len(self._points) - 1):
                sp = self._pt_to_screen(*self._points[idx])
                if (sp - pos).manhattanLength() <= 14.0:
                    self._points.pop(idx)
                    self.points_committed.emit(self.points())
                    self.update()
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag_idx >= 0:
            nx, ny = self._screen_to_pt(pos)
            if self._drag_idx == 0:
                nx = 0.0
            elif self._drag_idx == len(self._points) - 1:
                nx = 1.0
            else:
                lo = self._points[self._drag_idx - 1][0] + 0.03
                hi = self._points[self._drag_idx + 1][0] - 0.03
                nx = max(lo, min(hi, nx))
            # Soft snap near 1.0x normal speed
            if abs(ny - 1.0) < 0.08:
                ny = 1.0
            self._points[self._drag_idx] = [nx, ny]
            self.points_previewed.emit(self.points())
            self.update()
            event.accept()
            return
        hov = -1
        for idx, (x, y) in enumerate(self._points):
            if (self._pt_to_screen(x, y) - pos).manhattanLength() <= 13.0:
                hov = idx
                break
        if hov != self._hover_idx:
            self._hover_idx = hov
            self.setCursor(Qt.CursorShape.OpenHandCursor if hov >= 0 else Qt.CursorShape.CrossCursor)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_idx >= 0 and event.button() == Qt.MouseButton.LeftButton:
            self._drag_idx = -1
            self.points_committed.emit(self.points())
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self._plot_rect()

        # Dark studio backdrop
        p.fillRect(self.rect(), QColor('#12111D'))
        p.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
        p.drawRoundedRect(r, 6.0, 6.0)

        # Reference speed guide lines (4x, 2x, 1x, 0.5x)
        font = p.font()
        font.setPointSize(7)
        p.setFont(font)
        for spd in (4.0, 2.0, 1.0, 0.5):
            y_px = self._pt_to_screen(0.0, spd).y()
            pen = QPen(QColor('#8B7CFF' if spd == 1.0 else '#36324F'), 1.0, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(r.left(), y_px), QPointF(r.right(), y_px))
            p.setPen(QColor('#A79FD0' if spd == 1.0 else '#6E688F'))
            p.drawText(QRectF(2, y_px - 6, 24, 12), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f'{spd:g}x')

        if len(self._points) >= 2:
            screen_pts = [self._pt_to_screen(x, y) for x, y in self._points]
            fill_path = QPainterPath()
            fill_path.moveTo(screen_pts[0].x(), r.bottom())
            for sp in screen_pts:
                fill_path.lineTo(sp)
            fill_path.lineTo(screen_pts[-1].x(), r.bottom())
            fill_path.closeSubpath()
            grad = QLinearGradient(r.topLeft(), r.bottomLeft())
            grad.setColorAt(0.0, QColor(245, 158, 11, 88))
            grad.setColorAt(1.0, QColor(139, 124, 255, 12))
            p.fillPath(fill_path, grad)

            stroke = QPainterPath()
            stroke.moveTo(screen_pts[0])
            for sp in screen_pts[1:]:
                stroke.lineTo(sp)
            p.setPen(QPen(QColor('#FBBF24'), 2.2))
            p.drawPath(stroke)

            for idx, sp in enumerate(screen_pts):
                active = idx in (self._drag_idx, self._hover_idx)
                rad = 5.5 if active else 4.2
                p.setBrush(QColor('#FEF08A' if active else '#F59E0B'))
                p.setPen(QPen(QColor('#1A1526'), 1.5))
                p.drawEllipse(sp, rad, rad)
                if active:
                    lbl = f'{self._points[idx][1]:.2f}×'
                    p.setPen(QColor('#FFFBEB'))
                    p.drawText(QPointF(min(r.right() - 32, sp.x() + 7), max(r.top() + 10, sp.y() - 6)), lbl)
        p.end()


class InlineSpeedRampCurveCard(CollapsibleDrawer):
    """Inline Visual Speed-Ramp Curve Editor mounted in the Picture Inspector."""

    def __init__(self, window, parent=None):
        super().__init__(
            '可视化曲线变速（Rust 解析引擎）' if _is_zh() else tr('Visual Curve Speed Ramp (Rust)'),
            expanded=False,
            parent=parent,
        )
        self._window = window
        self._syncing = False
        self._clip_src_sec = 3.0

        self._info = QLabel('拖动黄点调变速 · 左键空白加点 · 右键删点' if _is_zh() else tr('Drag nodes · Click to add · Right-click to remove'))
        self._info.setStyleSheet('color: #A79FD0; font-size: 8.5pt;')
        self.body_layout.addWidget(self._info)

        self.canvas = SpeedRampCurveCanvas(self)
        self.canvas.points_previewed.connect(self._on_preview)
        self.canvas.points_committed.connect(self._on_commit)
        self.body_layout.addWidget(self.canvas)

        # 2 rows of 3 presets
        for row_idx in range(2):
            row = QHBoxLayout()
            row.setContentsMargins(0, 2, 0, 0)
            row.setSpacing(3)
            for en, zh, pts in SPEED_RAMP_PRESETS[row_idx * 3:(row_idx + 1) * 3]:
                btn = _chip_button(zh if _is_zh() else tr(en))
                btn.clicked.connect(lambda _=False, p=pts: self._apply_preset(p))
                row.addWidget(btn, 1)
            self.body_layout.addLayout(row)

    def sync_clip(self, clip) -> None:
        self._syncing = True
        try:
            enabled = clip is not None
            self.setEnabled(enabled)
            if clip is None:
                self.canvas.set_points(None)
                return
            fps = max(1.0, float(self._window.project.fps))
            self._clip_src_sec = max(0.1, float(getattr(clip, 'source_span_frames', clip.duration)) / fps)
            pts = list(getattr(clip, 'curve_speed_points', None) or ())
            self.canvas.set_points(pts if len(pts) >= 2 else None)
            self._update_readout(self.canvas.points())
        finally:
            self._syncing = False

    def _update_readout(self, pts: list[tuple[float, float]]) -> None:
        dur = rust_curve_speed_duration(pts, self._clip_src_sec)
        txt = (
            f'原长 {self._clip_src_sec:.2f}s → 变速后 {dur:.2f}s（{len(pts)} 节点）'
            if _is_zh()
            else f'Source {self._clip_src_sec:.2f}s -> {dur:.2f}s ({len(pts)} pts)'
        )
        self._info.setText(txt)

    def _on_preview(self, pts: list[tuple[float, float]]) -> None:
        self._update_readout(pts)

    def _apply_preset(self, pts: list[tuple[float, float]]) -> None:
        self.canvas.set_points(pts)
        self._on_commit(self.canvas.points())

    def _on_commit(self, pts: list[tuple[float, float]]) -> None:
        if self._syncing:
            return
        clip = self._window.selected_parameter_clip()
        if clip is None:
            return
        is_flat = all(abs(y - 1.0) < 0.02 for _, y in pts)
        final_pts = [] if is_flat else pts
        self._window.edit(lambda: self._window.editor.set_clip_curve_speed(clip.id, final_pts, ripple=False))
        if hasattr(self._window, 'quick_monitor'):
            self._window.quick_monitor.refresh_live_frame()
        self._update_readout(pts)


class BezierGraphCanvas(QWidget):
    """Interactive Cubic-Bezier Easing Curve Editor (`P1(x1,y1)`, `P2(x2,y2)`) evaluated by Rust."""

    bezier_changed = Signal(float, float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._p1 = [0.42, 0.0]
        self._p2 = [0.58, 1.0]
        self._drag: int = 0  # 1 or 2
        self.setMinimumHeight(104)
        self.setMaximumHeight(124)
        self.setMouseTracking(True)

    def values(self) -> tuple[float, float, float, float]:
        return (round(self._p1[0], 3), round(self._p1[1], 3), round(self._p2[0], 3), round(self._p2[1], 3))

    def set_values(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self._p1 = [max(0.0, min(1.0, float(x1))), max(-0.5, min(1.6, float(y1)))]
        self._p2 = [max(0.0, min(1.0, float(x2))), max(-0.5, min(1.6, float(y2)))]
        self.update()

    def _box(self) -> QRectF:
        return QRectF(18.0, 20.0, max(20.0, self.width() - 36.0), max(20.0, self.height() - 36.0))

    def _to_px(self, x: float, y: float) -> QPointF:
        b = self._box()
        return QPointF(b.left() + x * b.width(), b.bottom() - y * b.height())

    def _from_px(self, pos: QPointF) -> tuple[float, float]:
        b = self._box()
        nx = max(0.0, min(1.0, (pos.x() - b.left()) / max(1.0, b.width())))
        ny = max(-0.45, min(1.55, (b.bottom() - pos.y()) / max(1.0, b.height())))
        return nx, ny

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if (self._to_px(*self._p1) - pos).manhattanLength() <= 14.0:
                self._drag = 1
                event.accept()
                return
            if (self._to_px(*self._p2) - pos).manhattanLength() <= 14.0:
                self._drag = 2
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag in (1, 2):
            nx, ny = self._from_px(event.position())
            if self._drag == 1:
                self._p1 = [nx, ny]
            else:
                self._p2 = [nx, ny]
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag in (1, 2) and event.button() == Qt.MouseButton.LeftButton:
            self._drag = 0
            self.bezier_changed.emit(*self.values())
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        b = self._box()
        p.fillRect(self.rect(), QColor('#12111D'))
        p.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        p.drawRoundedRect(b, 5.0, 5.0)

        # Diagonal linear reference
        p.setPen(QPen(QColor('#312D48'), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(self._to_px(0.0, 0.0), self._to_px(1.0, 1.0))

        # Tangent lines
        p0 = self._to_px(0.0, 0.0)
        p1 = self._to_px(*self._p1)
        p2 = self._to_px(*self._p2)
        p3 = self._to_px(1.0, 1.0)
        p.setPen(QPen(QColor('#38BDF8'), 1.2))
        p.drawLine(p0, p1)
        p.setPen(QPen(QColor('#C084FC'), 1.2))
        p.drawLine(p3, p2)

        # Sample exact Rust cubic Bezier curve
        path = QPainterPath()
        x1, y1, x2, y2 = self.values()
        for i in range(49):
            u = i / 48.0
            v = rust_eval_bezier(u, x1, y1, x2, y2)
            pt = self._to_px(u, v)
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        p.setPen(QPen(QColor('#A78BFA'), 2.3))
        p.drawPath(path)

        # Handles
        for pt, col in ((p1, '#38BDF8'), (p2, '#E879F9')):
            p.setBrush(QColor(col))
            p.setPen(QPen(QColor('#0F0E18'), 1.5))
            p.drawEllipse(pt, 5.0, 5.0)
        p.end()


class InlineBezierGraphCard(CollapsibleDrawer):
    """Inline Keyframe Bezier Curve Graph Editor mounted in the Picture Inspector."""

    def __init__(self, window, parent=None):
        super().__init__(
            '关键帧贝塞尔曲线图（Rust 求解）' if _is_zh() else tr('Keyframe Bezier Graph (Rust)'),
            expanded=False,
            parent=parent,
        )
        self._window = window
        self.label = QLabel('cubic-bezier(0.42, 0.00, 0.58, 1.00)')
        self.label.setStyleSheet('color: #A79FD0; font-size: 8.5pt;')
        self.body_layout.addWidget(self.label)

        self.graph = BezierGraphCanvas(self)
        self.graph.bezier_changed.connect(self._on_bezier_changed)
        self.body_layout.addWidget(self.graph)

        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(3)
        for en, zh, vals in BEZIER_PRESETS:
            btn = _chip_button(zh if _is_zh() else tr(en))
            btn.clicked.connect(lambda _=False, v=vals: self._apply_preset(v))
            row.addWidget(btn, 1)
        self.body_layout.addLayout(row)

    def _apply_preset(self, vals: tuple[float, float, float, float]) -> None:
        self.graph.set_values(*vals)
        self._on_bezier_changed(*vals)

    def _on_bezier_changed(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.label.setText(f'cubic-bezier({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})')
        clip = self._window.selected_parameter_clip()
        if clip is None:
            return
        local_f = max(0, min(clip.duration - 1, int(self._window.timeline.playhead - clip.start)))
        # Classify easing mode smoothly for backward-compatible keyframe storage
        easing_name = 'overshoot' if (y1 > 1.05 or y2 > 1.05 or y1 < -0.05) else (
            'linear' if abs(x1 - y1) < 0.08 and abs(x2 - y2) < 0.08 else (
                'ease_out' if x1 <= 0.25 and y1 >= 0.7 else 'ease_in_out'
            )
        )
        self._window.edit(
            lambda: self._window.editor.upsert_motion_keyframe_at(
                clip.id, local_f, easing=easing_name,
            )
        )
        if hasattr(self._window, 'statusBar'):
            msg = f'已更新关键帧贝塞尔缓动曲线 ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})' if _is_zh() else f'Updated Bezier curve ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})'
            self._window.statusBar().showMessage(msg, 3000)
