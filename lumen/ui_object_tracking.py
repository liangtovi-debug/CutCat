"""Interactive General Object Tracker dialog: draw box on any object -> bind Mask / Sticker / Caption."""
from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from .i18n import tr, tr_error
from .object_tracking import (
    bind_track_to_caption, bind_track_to_mask, bind_track_to_overlay, track_clip_object,
)


class _TrackBoxCanvas(QWidget):
    """Interactive preview frame where the user drags a cyan rectangle onto any object."""

    def __init__(self, image: QImage, parent=None):
        super().__init__(parent)
        self._image = image
        self._box = (0.5, 0.5, 0.22, 0.22)  # normalized (cx, cy, w, h)
        self._drag_origin: QPointF | None = None
        self.setMinimumSize(420, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)

    @property
    def box_norm(self) -> tuple[float, float, float, float]:
        return self._box

    def _image_rect(self) -> QRectF:
        if self._image.isNull():
            return QRectF(self.rect()).adjusted(8, 8, -8, -8)
        iw, ih = self._image.width(), self._image.height()
        rw, rh = max(1, self.width() - 16), max(1, self.height() - 16)
        scale = min(rw / max(1, iw), rh / max(1, ih))
        w, h = iw * scale, ih * scale
        return QRectF((self.width() - w) * 0.5, (self.height() - h) * 0.5, w, h)

    def _to_norm(self, pt: QPointF) -> tuple[float, float]:
        ir = self._image_rect()
        nx = (pt.x() - ir.left()) / max(1.0, ir.width())
        ny = (pt.y() - ir.top()) / max(1.0, ir.height())
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position()

    def mouseMoveEvent(self, event):
        if self._drag_origin is not None:
            x0, y0 = self._to_norm(self._drag_origin)
            x1, y1 = self._to_norm(event.position())
            w = max(0.04, abs(x1 - x0))
            h = max(0.04, abs(y1 - y0))
            self._box = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, w, h)
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = None

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#0B0D14'))
        ir = self._image_rect()
        if not self._image.isNull():
            p.drawImage(ir, self._image)
        else:
            p.setPen(QColor('#5C647E'))
            p.drawRect(ir)
            p.drawText(ir, Qt.AlignmentFlag.AlignCenter, tr('Drag a box over the target region'))
        cx, cy, bw, bh = self._box
        bx = ir.left() + (cx - bw * 0.5) * ir.width()
        by = ir.top() + (cy - bh * 0.5) * ir.height()
        br = QRectF(bx, by, bw * ir.width(), bh * ir.height())
        p.setPen(QPen(QColor('#2DD4BF'), 2.0))
        p.setBrush(QColor(45, 212, 191, 36))
        p.drawRect(br)
        # Corner reticles
        p.setPen(QPen(QColor('#7C5CFF'), 2.5))
        p.drawPoint(br.center())
        p.end()


class ObjectTrackerDialog(QDialog):
    """Draw a target box on any object and track its path to Mask, Sticker, or Caption."""

    def __init__(self, window, clip):
        super().__init__(window)
        self.owner = window
        self.clip = clip
        self.setWindowTitle(tr('General Object Tracker'))
        self.resize(620, 440)
        root = QVBoxLayout(self)
        note = QLabel(tr('Drag a box around any object (car, logo, sign, hand) and track it through the clip.'))
        note.setWordWrap(True)
        root.addWidget(note)

        img = QImage()
        if hasattr(window, 'video'):
            if not window.video.image.isNull():
                img = window.video.image.copy()
            elif not window.video.proxy_image.isNull():
                img = window.video.proxy_image.copy()
        self.canvas = _TrackBoxCanvas(img, self)
        root.addWidget(self.canvas, 1)

        row = QHBoxLayout()
        row.addWidget(QLabel(tr('Bind tracked path to')))
        self.target_combo = QComboBox()
        self.target_combo.addItem(tr('Video Mask (censor / local grade)'), 'mask')
        if window.selected_caption() is not None:
            self.target_combo.addItem(tr('Selected Caption'), 'caption')
        if window.selected_overlay() is not None:
            self.target_combo.addItem(tr('Selected Sticker'), 'overlay')
        row.addWidget(self.target_combo, 1)
        self.track_btn = QPushButton(tr('Start Tracking'))
        self.track_btn.setObjectName('primary')
        self.close_btn = QPushButton(tr('Close'))
        row.addWidget(self.track_btn)
        row.addWidget(self.close_btn)
        root.addLayout(row)

        self.status_lbl = QLabel('')
        self.status_lbl.setStyleSheet('color: #9CA3BC; font-size: 8.5pt;')
        root.addWidget(self.status_lbl)

        self.track_btn.clicked.connect(self.start_tracking)
        self.close_btn.clicked.connect(self.reject)

    def start_tracking(self):
        w = self.owner
        if w.jobs or w.closing:
            return
        editor = w.editor
        clip_id = self.clip.id
        target = str(self.target_combo.currentData() or 'mask')
        box = self.canvas.box_norm
        start_f = max(self.clip.start, min(self.clip.end - 1, int(w.timeline.playhead)))
        snapshot = deepcopy(w.project)
        cap = deepcopy(w.selected_caption()) if target == 'caption' else None
        ov = deepcopy(w.selected_overlay()) if target == 'overlay' else None

        def operation(cancel, progress):
            return track_clip_object(snapshot, clip_id, start_f, box, cancel=cancel, progress=progress)

        def accept(result):
            if w.closing or w.editor is not editor:
                return
            try:
                cur_clip = next((c for c in w.project.clips if c.id == clip_id), None)
                if cur_clip is None:
                    return
                if target == 'mask':
                    updated_mask = bind_track_to_mask(cur_clip, result)
                    w.edit(lambda: w.editor.update_clip(clip_id, mask=updated_mask))
                elif target == 'caption' and cap is not None:
                    updated_cap = bind_track_to_caption(cap, cur_clip, result)
                    w.edit(lambda: w.editor.update_caption(
                        updated_cap.id, pos_x=updated_cap.pos_x, pos_y=updated_cap.pos_y,
                        tracking_keyframes=updated_cap.tracking_keyframes,
                    ))
                elif target == 'overlay' and ov is not None:
                    updated_ov = bind_track_to_overlay(ov, cur_clip, result)
                    w.edit(lambda: w.editor.update_overlay(
                        updated_ov.id, keyframes=updated_ov.keyframes,
                    ))
                w.statusBar().showMessage(
                    tr('Tracked object across {count} frames (single Undo).', count=len(result.points)), 6000
                )
            except Exception as exc:
                self.status_lbl.setText(tr_error(exc))

        self.accept()
        w.start_job(tr('Tracking object…'), operation, accept, 'object_tracking')


def open_object_tracker(window):
    clip = window.selected_parameter_clip()
    if clip is None or not window.project.is_video_track(clip.track):
        window.statusBar().showMessage(tr('Select a video clip on the timeline first.'), 5000)
        return None
    if window.project.is_track_edit_locked(clip.track):
        window.explain_track_edit_lock()
        return None
    dlg = ObjectTrackerDialog(window, clip)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
