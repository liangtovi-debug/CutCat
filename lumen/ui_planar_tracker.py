"""Interactive 4-Corner-Pin Planar Tracker & Screen Replacement Dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from .i18n import tr
from .media import probe
from .planar_tracker import render_planar_corner_pin_composite, track_planar_quad
from .ui_style import apply_ui_layout_tokens


class _QuadPinCanvas(QWidget):
    """Draggable 4-corner perspective quad overlay (TL / TR / BR / BL)."""

    _LABELS = ('TL', 'TR', 'BR', 'BL')

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(540, 320)
        self._pixmap: QPixmap | None = None
        self.corners: list[list[float]] = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
        self._drag_idx: int | None = None
        self._img_rect = QRectF()

    def set_frame_rgb(self, rgb):
        if rgb is not None:
            h, w, ch = rgb.shape
            img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(img)
            self.update()

    def _compute_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(self.rect()).adjusted(12, 12, -12, -12)
        pw, ph = self._pixmap.width(), self._pixmap.height()
        aw, ah = max(1, self.width() - 16), max(1, self.height() - 16)
        sc = min(aw / max(1, pw), ah / max(1, ph))
        dw, dh = pw * sc, ph * sc
        return QRectF((self.width() - dw) * 0.5, (self.height() - dh) * 0.5, dw, dh)

    def _pt(self, c) -> QPointF:
        r = self._img_rect
        return QPointF(r.left() + c[0] * r.width(), r.top() + c[1] * r.height())

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#090B10'))
        self._img_rect = self._compute_rect()
        if self._pixmap is not None:
            p.drawPixmap(self._img_rect.toRect(), self._pixmap)
        pts = [self._pt(c) for c in self.corners]
        p.setPen(QPen(QColor('#38BDF8'), 2.0))
        for i in range(4):
            p.drawLine(pts[i], pts[(i + 1) % 4])
        for idx, pt in enumerate(pts):
            p.setBrush(QColor('#F59E0B'))
            p.setPen(QPen(QColor('#0B0D14'), 1.5))
            p.drawEllipse(pt, 7.0, 7.0)
            p.setPen(QColor('#FFFFFF'))
            p.drawText(QRectF(pt.x() - 14, pt.y() - 22, 28, 16), Qt.AlignmentFlag.AlignCenter, self._LABELS[idx])

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        for idx, c in enumerate(self.corners):
            if (self._pt(c) - event.position()).manhattanLength() <= 14.0:
                self._drag_idx = idx
                return

    def mouseMoveEvent(self, event):
        if self._drag_idx is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        r = self._img_rect
        nx = max(0.0, min(1.0, (event.position().x() - r.left()) / max(1.0, r.width())))
        ny = max(0.0, min(1.0, (event.position().y() - r.top()) / max(1.0, r.height())))
        self.corners[self._drag_idx] = [nx, ny]
        self.update()

    def mouseReleaseEvent(self, _event):
        self._drag_idx = None


class PlanarTrackerDialog(QDialog):
    """Place 4 corner pins on any flat surface, track perspective, and composite an insert image."""

    def __init__(self, window, clip_id: str):
        super().__init__(window)
        self._window = window
        self._clip_id = clip_id
        self._clip = next(c for c in window.project.clips if c.id == clip_id)
        self._media = next(m for m in window.project.media if m.id == self._clip.media_id)

        self.setWindowTitle(tr('Planar 4-Corner-Pin Tracker & Screen Replacement'))
        self.resize(680, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        hint = QLabel(tr('Drag the 4 pins (TL / TR / BR / BL) onto a flat surface (screen, sign, frame), choose a replacement image, then track & composite.'))
        hint.setWordWrap(True)
        hint.setProperty('secondaryText', True)
        layout.addWidget(hint)

        self.canvas = _QuadPinCanvas(self)
        layout.addWidget(self.canvas, 1)

        img_row = QHBoxLayout()
        self.insert_edit = QLineEdit()
        self.insert_edit.setPlaceholderText(tr('Choose PNG / JPG image to corner-pin onto the tracked surface…'))
        browse_btn = QPushButton(tr('Browse…'))
        browse_btn.clicked.connect(self._browse_image)
        img_row.addWidget(QLabel(tr('Insert image')))
        img_row.addWidget(self.insert_edit, 1)
        img_row.addWidget(browse_btn)
        layout.addLayout(img_row)

        buttons = QDialogButtonBox()
        go_btn = QPushButton(tr('Track & Composite'))
        go_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(go_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        go_btn.clicked.connect(self._run)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._load_initial_frame()
        apply_ui_layout_tokens(self)

    def _load_initial_frame(self):
        if Path(self._media.path).is_file():
            try:
                import cv2
                cap = cv2.VideoCapture(str(self._media.path))
                if cap.isOpened():
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or float(self._window.project.fps) or 30.0)
                    proj_fps = float(self._window.project.fps) or 30.0
                    idx = max(0, int(round(float(self._clip.source_in) / proj_fps * src_fps)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, bgr = cap.read()
                    cap.release()
                    if ok and bgr is not None:
                        self.canvas.set_frame_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            except Exception:
                pass

    def _browse_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr('Choose replacement image'), str(Path.home()), tr('Images (*.png *.jpg *.jpeg *.webp)')
        )
        if path:
            self.insert_edit.setText(path)

    def _run(self):
        ins = self.insert_edit.text().strip()
        if not ins or not Path(ins).is_file():
            QMessageBox.information(self, tr('Choose replacement image'), tr('Select an existing PNG or JPG image to pin onto the surface.'))
            return
        corners = tuple((float(c[0]), float(c[1])) for c in self.canvas.corners)
        win = self._window
        src_path = self._media.path
        src_fps = (float(self._media.fps_num) / float(self._media.fps_den)) if self._media.fps_den else 30.0
        proj_fps = float(win.project.fps) or 30.0
        start_src = max(0, int(round(float(self._clip.source_in) / proj_fps * src_fps)))
        max_f = max(2, int(self._clip.duration))
        out_dir = (win.project_path.parent / 'planar_composites') if win.project_path else (Path.home() / '.cutcat' / 'planar')
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_dir / f'planar_{self._clip.id[:8]}_{start_src}.mp4'
        idx = 1
        while out_mp4.exists():
            out_mp4 = out_dir / f'planar_{self._clip.id[:8]}_{start_src}_{idx}.mp4'
            idx += 1
        self.accept()

        def operation(cancel, progress):
            tracked = track_planar_quad(
                src_path, corners, start_frame=start_src, max_frames=max_f,
                cancel=cancel, progress=(lambda v: progress(v * 0.5)) if progress else None,
            )
            return render_planar_corner_pin_composite(
                src_path, ins, tracked, out_mp4, start_frame=start_src,
                cancel=cancel, progress=(lambda v: progress(0.5 + v * 0.5)) if progress else None,
            )

        def success(result_path):
            media = probe(result_path)
            def _commit():
                added = win.editor.add_media(media)
                track = win.project.video_tracks[min(1, len(win.project.video_tracks) - 1)]
                return win.editor.add_clip(added.id, track, self._clip.start)
            win.edit(_commit)
            win.statusBar().showMessage(tr('Planar corner-pin composite added: {name}', name=result_path.name), 5000)

        win.start_job(tr('Tracking 4-corner planar surface…'), operation, success, 'preview')


def open_planar_tracker_dialog(window):
    clip = window.selected_clip()
    if clip is None or not window.project.is_video_track(clip.track):
        QMessageBox.information(window, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
        return
    dlg = PlanarTrackerDialog(window, clip.id)
    dlg.exec()
    dlg.deleteLater()
