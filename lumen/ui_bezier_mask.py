"""Interactive Freeform Bezier Pen Mask & Rotoscope Keyframe Editor Dialog."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .bezier_mask import (
    BezierMaskKeyframe, BezierMaskPoint, evaluate_bezier_points_at,
    sample_bezier_polygon,
)
from .clip_mask import ClipMask
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


class _BezierPenCanvas(QWidget):
    """Interactive spline drawing surface over the clip's decoded RGB frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(560, 340)
        self._pixmap: QPixmap | None = None
        self.points: list[BezierMaskPoint] = []
        self._drag_kind: tuple[int, str] | None = None
        self._img_rect = QRectF()

    def set_frame_rgb(self, rgb) -> None:
        if rgb is None:
            self._pixmap = None
        else:
            h, w, ch = rgb.shape
            img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(img)
        self.update()

    def _compute_img_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(self.rect()).adjusted(12, 12, -12, -12)
        pw, ph = self._pixmap.width(), self._pixmap.height()
        aw, ah = max(1, self.width() - 16), max(1, self.height() - 16)
        sc = min(aw / max(1, pw), ah / max(1, ph))
        dw, dh = pw * sc, ph * sc
        return QRectF((self.width() - dw) * 0.5, (self.height() - dh) * 0.5, dw, dh)

    def _to_canvas(self, nx: float, ny: float) -> QPointF:
        r = self._img_rect
        return QPointF(r.left() + nx * r.width(), r.top() + ny * r.height())

    def _to_norm(self, pos: QPointF) -> tuple[float, float]:
        r = self._img_rect
        nx = (pos.x() - r.left()) / max(1.0, r.width())
        ny = (pos.y() - r.top()) / max(1.0, r.height())
        return max(-0.1, min(1.1, nx)), max(-0.1, min(1.1, ny))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#090B10'))
        self._img_rect = self._compute_img_rect()
        if self._pixmap is not None:
            p.drawPixmap(self._img_rect.toRect(), self._pixmap)
        else:
            p.setPen(QColor('#2E3448'))
            p.drawRect(self._img_rect)
        if len(self.points) >= 3:
            poly = sample_bezier_polygon(self.points, int(max(10, self._img_rect.width())),
                                         int(max(10, self._img_rect.height())), subdivisions=14)
            path = QPainterPath()
            for idx, (vx, vy) in enumerate(poly):
                pt = QPointF(self._img_rect.left() + float(vx), self._img_rect.top() + float(vy))
                if idx == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            path.closeSubpath()
            p.setBrush(QColor(138, 107, 255, 62))
            p.setPen(QPen(QColor('#A78BFA'), 2.0))
            p.drawPath(path)
        elif len(self.points) == 2:
            p.setPen(QPen(QColor('#A78BFA'), 1.8, Qt.PenStyle.DashLine))
            p.drawLine(self._to_canvas(self.points[0].x, self.points[0].y),
                       self._to_canvas(self.points[1].x, self.points[1].y))
        for idx, pt in enumerate(self.points):
            x, y, ix, iy, ox, oy = pt.resolved()
            c = self._to_canvas(x, y)
            ci = self._to_canvas(ix, iy)
            co = self._to_canvas(ox, oy)
            p.setPen(QPen(QColor('#38BDF8'), 1.1))
            if (ci - c).manhattanLength() > 2:
                p.drawLine(c, ci)
                p.setBrush(QColor('#38BDF8'))
                p.drawEllipse(ci, 3.5, 3.5)
            if (co - c).manhattanLength() > 2:
                p.drawLine(c, co)
                p.setBrush(QColor('#38BDF8'))
                p.drawEllipse(co, 3.5, 3.5)
            p.setPen(QPen(QColor('#0D0F18'), 1.4))
            p.setBrush(QColor('#FDE047') if idx == 0 else QColor('#FFFFFF'))
            p.drawEllipse(c, 5.0, 5.0)

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() == Qt.MouseButton.RightButton:
            if self.points:
                self.points.pop()
                self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        # Hit test existing handles/vertices first
        for idx, pt in enumerate(self.points):
            x, y, ix, iy, ox, oy = pt.resolved()
            for kind, (tx, ty) in (('out', (ox, oy)), ('in', (ix, iy)), ('pt', (x, y))):
                if (self._to_canvas(tx, ty) - pos).manhattanLength() <= 10.0:
                    self._drag_kind = (idx, kind)
                    return
        nx, ny = self._to_norm(pos)
        self.points.append(BezierMaskPoint(x=nx, y=ny, in_x=nx, in_y=ny, out_x=nx, out_y=ny))
        self._drag_kind = (len(self.points) - 1, 'out')
        self.update()

    def mouseMoveEvent(self, event):
        if self._drag_kind is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        idx, kind = self._drag_kind
        if not 0 <= idx < len(self.points):
            return
        nx, ny = self._to_norm(event.position())
        x, y, ix, iy, ox, oy = self.points[idx].resolved()
        if kind == 'pt':
            dx, dy = nx - x, ny - y
            self.points[idx] = BezierMaskPoint(nx, ny, ix + dx, iy + dy, ox + dx, oy + dy)
        elif kind == 'out':
            # Symmetric mirror for smooth Bezier tangent while dragging
            dx, dy = nx - x, ny - y
            self.points[idx] = BezierMaskPoint(x, y, x - dx, y - dy, nx, ny)
        elif kind == 'in':
            dx, dy = nx - x, ny - y
            self.points[idx] = BezierMaskPoint(x, y, nx, ny, x - dx, y - dy)
        self.update()

    def mouseReleaseEvent(self, event):
        self._drag_kind = None


class BezierPenMaskDialog(QDialog):
    """Draw & rotoscope-keyframe a freeform Bezier Pen Mask directly over a clip frame."""

    def __init__(self, window, clip_id: str):
        super().__init__(window)
        self._window = window
        self._clip_id = clip_id
        clip = next((c for c in window.project.clips if c.id == clip_id), None)
        if clip is None:
            raise ValueError('Unknown clip')
        self._clip = clip
        self._media = next((m for m in window.project.media if m.id == clip.media_id), None)
        self._keyframes: dict[int, tuple[BezierMaskPoint, ...]] = {
            k.frame: k.points for k in getattr(clip.mask, 'bezier_keys', ())
        }
        self._local_frame = max(0, min(clip.duration - 1, window.timeline.playhead - clip.start))

        self.setWindowTitle(tr('Freeform Bezier Pen Mask & Rotoscoping'))
        self.resize(700, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        hint = QLabel(tr('Left-click to add vertices (drag while placing to pull smooth Bezier handles). Drag points to reshape; right-click removes the last point.'))
        hint.setWordWrap(True)
        hint.setProperty('secondaryText', True)
        layout.addWidget(hint)

        self.canvas = _BezierPenCanvas(self)
        existing = evaluate_bezier_points_at(
            getattr(clip.mask, 'bezier_points', ()),
            getattr(clip.mask, 'bezier_keys', ()),
            self._local_frame,
        )
        self.canvas.points = list(existing)
        layout.addWidget(self.canvas, 1)

        scrub_row = QHBoxLayout()
        self.frame_label = QLabel(f'f{self._local_frame}')
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, max(0, clip.duration - 1))
        self.frame_slider.setValue(self._local_frame)
        self.frame_slider.valueChanged.connect(self._on_frame_changed)
        self.kf_btn = QPushButton(tr('◆ Keyframe Shape'))
        self.kf_btn.clicked.connect(self._save_keyframe)
        self.clear_btn = QPushButton(tr('Clear Path'))
        self.clear_btn.clicked.connect(self._clear_points)
        scrub_row.addWidget(QLabel(tr('Frame')))
        scrub_row.addWidget(self.frame_slider, 1)
        scrub_row.addWidget(self.frame_label)
        scrub_row.addWidget(self.kf_btn)
        scrub_row.addWidget(self.clear_btn)
        layout.addLayout(scrub_row)

        opts = QHBoxLayout()
        opts.addWidget(QLabel(tr('Feather')))
        self.feather_spin = QDoubleSpinBox()
        self.feather_spin.setRange(0.0, 1.0)
        self.feather_spin.setSingleStep(0.02)
        self.feather_spin.setValue(float(clip.mask.feather))
        opts.addWidget(self.feather_spin)
        self.invert_check = QCheckBox(tr('Invert mask'))
        self.invert_check.setChecked(bool(clip.mask.invert))
        opts.addWidget(self.invert_check)
        self.kf_count_label = QLabel()
        opts.addStretch(1)
        opts.addWidget(self.kf_count_label)
        layout.addLayout(opts)

        buttons = QDialogButtonBox()
        apply_btn = QPushButton(tr('Apply Bezier Mask'))
        apply_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(apply_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        apply_btn.clicked.connect(self._apply)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._load_frame(self._local_frame)
        self._update_kf_label()
        apply_ui_layout_tokens(self)

    def _update_kf_label(self):
        self.kf_count_label.setText(tr('Rotoscope keyframes: {count}', count=len(self._keyframes)))

    def _load_frame(self, lf: int):
        self._local_frame = int(lf)
        self.frame_label.setText(f'f{lf}')
        if self._media is not None and self._media.has_video and Path(self._media.path).is_file():
            try:
                import cv2
                cap = cv2.VideoCapture(str(self._media.path))
                if cap.isOpened():
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or float(self._window.project.fps) or 30.0)
                    proj_fps = float(self._window.project.fps) or 30.0
                    t = (float(self._clip.source_in) + lf * float(self._clip.speed)) / proj_fps
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t * src_fps))))
                    ok, bgr = cap.read()
                    cap.release()
                    if ok and bgr is not None:
                        self.canvas.set_frame_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            except Exception:
                pass
        if self._keyframes:
            sorted_k = [BezierMaskKeyframe(f, pts) for f, pts in sorted(self._keyframes.items())]
            self.canvas.points = list(evaluate_bezier_points_at(self.canvas.points, sorted_k, lf))
            self.canvas.update()

    def _on_frame_changed(self, lf: int):
        self._load_frame(lf)

    def _save_keyframe(self):
        if len(self.canvas.points) < 3:
            QMessageBox.information(self, tr('Need at least 3 points'), tr('Place at least 3 points to create a closed Bezier mask shape.'))
            return
        self._keyframes[self._local_frame] = tuple(self.canvas.points)
        self._update_kf_label()

    def _clear_points(self):
        self.canvas.points.clear()
        self._keyframes.clear()
        self.canvas.update()
        self._update_kf_label()

    def _apply(self):
        if len(self.canvas.points) < 3 and not self._keyframes:
            QMessageBox.information(self, tr('Need at least 3 points'), tr('Place at least 3 points to create a closed Bezier mask shape.'))
            return
        mask = deepcopy(self._clip.mask)
        mask.shape = 'bezier'
        mask.feather = float(self.feather_spin.value())
        mask.invert = bool(self.invert_check.isChecked())
        mask.bezier_points = list(self.canvas.points) if len(self.canvas.points) >= 3 else list(next(iter(self._keyframes.values())))
        mask.bezier_keys = [BezierMaskKeyframe(f, pts) for f, pts in sorted(self._keyframes.items())]
        self._window.edit(lambda: self._window.editor.update_clip(self._clip_id, mask=mask))
        self._window.statusBar().showMessage(tr('Applied freeform Bezier pen mask (single Undo).'), 4000)
        self.accept()


def open_bezier_pen_mask_dialog(window):
    clip = window.selected_clip()
    if clip is None or not window.project.is_video_track(clip.track):
        QMessageBox.information(window, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
        return
    dlg = BezierPenMaskDialog(window, clip.id)
    dlg.exec()
    dlg.deleteLater()
