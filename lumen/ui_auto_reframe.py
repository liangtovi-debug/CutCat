"""Smart Auto-Reframe (16:9 ↔ 9:16 / 1:1 / 4:5) interactive dialog."""
from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from .auto_reframe import AUTO_REFRAME_TARGETS, analyze_clip_reframe
from .color_picker_source import _source_identity
from .i18n import tr, tr_error
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_media_bins import local_import_path
from .ui_style import apply_ui_layout_tokens


class ReframeCropPreviewWidget(QWidget):
    """Interactive crop preview with eye/face safe-zone overlay & draggable hero tracking anchor."""
    anchorChanged = Signal(float, float)

    def __init__(self, rgb, target_w: int = 1080, target_h: int = 1920, parent=None):
        super().__init__(parent)
        self._pixmap = _rgb_to_pixmap(rgb)
        self._target_w = max(2, int(target_w))
        self._target_h = max(2, int(target_h))
        self.anchor_x: float = 0.5
        self.anchor_y: float = 0.42
        self.custom_anchor_active: bool = False
        self._dragging: bool = False
        self.setMinimumSize(380, 175)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_target_aspect(self, w: int, h: int):
        self._target_w = max(2, int(w))
        self._target_h = max(2, int(h))
        self.update()

    def reset_anchor(self):
        self.anchor_x, self.anchor_y = 0.5, 0.42
        self.custom_anchor_active = False
        self.update()

    def _img_rect(self) -> QRectF:
        bw, bh = max(1, self.width() - 8), max(1, self.height() - 8)
        iw, ih = max(1, self._pixmap.width()), max(1, self._pixmap.height())
        sc = min(bw / iw, bh / ih)
        rw, rh = iw * sc, ih * sc
        return QRectF((self.width() - rw) * 0.5, (self.height() - rh) * 0.5, rw, rh)

    def _update_from_pos(self, pos: QPointF):
        r = self._img_rect()
        self.anchor_x = max(0.05, min(0.95, (pos.x() - r.left()) / max(1.0, r.width())))
        self.anchor_y = max(0.05, min(0.95, (pos.y() - r.top()) / max(1.0, r.height())))
        self.custom_anchor_active = True
        self.anchorChanged.emit(self.anchor_x, self.anchor_y)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._update_from_pos(event.position())
            event.accept()

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._update_from_pos(event.position())
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#07080D'))
        r = self._img_rect()
        p.drawPixmap(r.toRect(), self._pixmap)

        # Compute target aspect crop rectangle centered on anchor_x / anchor_y clamped within frame
        dst_ar = self._target_w / float(max(1, self._target_h))
        src_ar = r.width() / float(max(1.0, r.height()))
        if dst_ar < src_ar:
            ch = r.height()
            cw = ch * dst_ar
        else:
            cw = r.width()
            ch = cw / max(0.1, dst_ar)
        cx = max(r.left() + cw * 0.5, min(r.right() - cw * 0.5, r.left() + self.anchor_x * r.width()))
        cy = max(r.top() + ch * 0.5, min(r.bottom() - ch * 0.5, r.top() + self.anchor_y * r.height()))
        crop = QRectF(cx - cw * 0.5, cy - ch * 0.5, cw, ch)

        # Dim cropped outer areas
        dim = QColor(0, 0, 0, 140)
        p.fillRect(QRectF(r.left(), r.top(), max(0.0, crop.left() - r.left()), r.height()), dim)
        p.fillRect(QRectF(crop.right(), r.top(), max(0.0, r.right() - crop.right()), r.height()), dim)
        p.fillRect(QRectF(crop.left(), r.top(), crop.width(), max(0.0, crop.top() - r.top())), dim)
        p.fillRect(QRectF(crop.left(), crop.bottom(), crop.width(), max(0.0, r.bottom() - crop.bottom())), dim)

        # Active crop border + eye/face safe-zone inner box
        p.setPen(QPen(QColor('#A78BFA'), 2.0))
        p.drawRect(crop)
        safe = crop.adjusted(crop.width() * 0.12, crop.height() * 0.10, -crop.width() * 0.12, -crop.height() * 0.15)
        p.setPen(QPen(QColor('#34D399'), 1.2, Qt.PenStyle.DashLine))
        p.drawRect(safe)

        # Draggable hero anchor reticle
        ax = r.left() + self.anchor_x * r.width()
        ay = r.top() + self.anchor_y * r.height()
        p.setPen(QPen(QColor('#F59E0B') if self.custom_anchor_active else QColor('#38BDF8'), 1.8))
        p.drawEllipse(QPointF(ax, ay), 9.0, 9.0)
        p.drawLine(QPointF(ax - 13, ay), QPointF(ax + 13, ay))
        p.drawLine(QPointF(ax, ay - 13), QPointF(ax, ay + 13))


class AutoReframeDialog(QDialog):
    """Run subject-tracking Auto-Reframe on the selected clip (and optionally switch canvas)."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Smart Auto-Reframe (Subject Tracking Crop)'))
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(tr(
            'Track one selected clip. Review the crop after applying. Areas without a clear subject use a centred crop or nearby detections. Changing the canvas affects the entire project.'))
        intro.setWordWrap(True)
        intro.setProperty('secondaryText', True)
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(8)
        self.aspect_choice = QComboBox()
        for key, label, w, h in AUTO_REFRAME_TARGETS:
            self.aspect_choice.addItem(tr(label), (key, w, h))
        self.aspect_choice.addItem(tr('Custom Ratio (W × H)'), ('custom', 0, 0))
        form.addRow(tr('Target aspect ratio'), self.aspect_choice)

        custom_row = QHBoxLayout()
        self.custom_w = QSpinBox(); self.custom_w.setRange(240, 3840); self.custom_w.setSingleStep(16); self.custom_w.setValue(1080)
        self.custom_h = QSpinBox(); self.custom_h.setRange(240, 3840); self.custom_h.setSingleStep(16); self.custom_h.setValue(1440)
        custom_row.addWidget(QLabel(tr('Width'))); custom_row.addWidget(self.custom_w)
        custom_row.addWidget(QLabel(tr('Height'))); custom_row.addWidget(self.custom_h)
        self._custom_label = QLabel(tr('Custom pixels'))
        self._custom_label.hide()
        self._custom_wrap = QWidget(); self._custom_wrap.setLayout(custom_row); self._custom_wrap.hide()
        form.addRow(self._custom_label, self._custom_wrap)

        self.hero_choice = QComboBox()
        self.hero_choice.addItem(tr('Auto Primary Subject (Hero #1)'), 0)
        self.hero_choice.addItem(tr('Secondary Subject (Hero #2)'), 1)
        self.hero_choice.addItem(tr('Third Subject (Hero #3)'), 2)
        form.addRow(tr('Multi-person focus'), self.hero_choice)

        self.smooth_choice = QComboBox()
        self.smooth_choice.addItem(tr('Cinematic smooth (slow gentle pan)'), (0.55, 10))
        self.smooth_choice.addItem(tr('Balanced follow (default)'), (0.35, 8))
        self.smooth_choice.addItem(tr('Fast action tracking'), (0.18, 5))
        self.smooth_choice.setCurrentIndex(1)
        form.addRow(tr('Tracking motion feel'), self.smooth_choice)
        layout.addLayout(form)

        # Interactive live crop preview & draggable hero anchor tracking box
        sample_rgb = _sample_window_preview_rgb(window, 384, 216)
        self.crop_preview = ReframeCropPreviewWidget(sample_rgb, 1080, 1920)
        layout.addWidget(self.crop_preview)
        self.aspect_choice.currentIndexChanged.connect(self._sync_crop_preview)
        self.custom_w.valueChanged.connect(self._sync_crop_preview)
        self.custom_h.valueChanged.connect(self._sync_crop_preview)

        self.safe_headroom_check = QCheckBox(tr('Protect eye & head safe zone (prevent top-of-head crop)'))
        self.safe_headroom_check.setChecked(True)
        layout.addWidget(self.safe_headroom_check)

        self.resize_canvas_check = QCheckBox(tr('Also switch project canvas to target aspect ratio'))
        self.resize_canvas_check.setChecked(True)
        layout.addWidget(self.resize_canvas_check)
        note = QLabel(tr('Keep the current canvas only when its aspect ratio matches the target. Existing motion and picture-in-picture framing are protected.'))
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox()
        run_btn = QPushButton(tr('Analyze & Auto-Reframe'))
        run_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(run_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        run_btn.clicked.connect(self._run)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)
        apply_ui_layout_tokens(self)

    def _run(self):
        win = self._window
        if win.jobs or win.closing or not win._preview_tab_is_current():
            QMessageBox.information(self, self.windowTitle(), tr('Select a video clip and finish any current task first.'))
            return
        clip = win.selected_parameter_clip()
        if win.active_selection_type != 'clip' or clip is None or not win.project.is_video_track(clip.track):
            QMessageBox.information(self, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
            return

        key, tw, th = self.aspect_choice.currentData()
        if key == 'custom':
            tw = int(self.custom_w.value()) - (int(self.custom_w.value()) % 2)
            th = int(self.custom_h.value()) - (int(self.custom_h.value()) % 2)
            key = f'{tw}x{th}'
        smoothing, step = self.smooth_choice.currentData()
        hero_idx = int(self.hero_choice.currentData() or 0)
        hero_anchor = (self.crop_preview.anchor_x, self.crop_preview.anchor_y) if self.crop_preview.custom_anchor_active else None
        safe_headroom = self.safe_headroom_check.isChecked()
        project, editor = win.project, win.editor
        if not self.resize_canvas_check.isChecked():
            if project.width * th != project.height * tw:
                QMessageBox.warning(self, self.windowTitle(), tr('Choose the current canvas ratio or enable canvas resizing.'))
                return
            tw, th = project.width, project.height
        try:
            editor.check_auto_reframe(clip.id, tw, th)
            media = next(m for m in project.media if m.id == clip.media_id)
            path = local_import_path(media.path)
            identity = _source_identity(path)
        except (OSError, ValueError) as exc:
            message = tr('Video source is missing.') if isinstance(exc, OSError) else tr_error(exc)
            QMessageBox.warning(self, self.windowTitle(), message)
            return

        # A modal dialog is destroyed immediately after submission. The worker
        # reads only the original values and never touches the dialog or editor.
        context = win._tracking_context(), win.selection_generation
        original, source = deepcopy(clip), deepcopy(media)
        fps, canvas = project.fps, (project.width, project.height)

        def current():
            return (not win.closing and win._preview_tab_is_current()
                    and context == (win._tracking_context(), win.selection_generation)
                    and win.project is project and win.active_selection_type == 'clip'
                    and win.selected_parameter_clip() == original
                    and (project.width, project.height) == canvas and project.fps == fps
                    and next((m for m in project.media if m.id == source.id), None) == source)

        def operation(cancel, progress):
            return analyze_clip_reframe(
                path, src_w=source.width, src_h=source.height, target_w=tw, target_h=th,
                source_in_frame=original.timing.source_in, source_out_frame=original.timing.source_out,
                duration_frames=original.duration, project_fps=fps, speed=original.speed,
                transform=original.transform, opacity=original.composite.opacity,
                sample_step=step, smoothing=smoothing, expected_identity=identity,
                cancel=cancel, progress=progress,
                hero_index=hero_idx, hero_anchor=hero_anchor, safe_headroom=safe_headroom,
            )

        delivered = False

        def success(keys):
            nonlocal delivered
            delivered = True
            try:
                valid = current() and _source_identity(path) == identity
            except (OSError, ValueError):
                valid = False
            if not valid:
                win.statusBar().showMessage(tr('Auto-Reframe discarded. The source or selection changed.'), 6000)
                return
            revision, dirty = win.revision, win.dirty
            try:
                if not editor.apply_auto_reframe(original.id, keys, tw, th, on_changed=win.changed):
                    return
            except Exception as exc:
                # The editor has already restored the full project and history.
                if win.revision != revision or win.dirty != dirty:
                    win.revision, win.dirty = revision, dirty
                    win.invalidate_preview_frame()
                    win.refresh()
                QMessageBox.warning(win, tr('Cannot make this edit'), tr_error(exc))
                return
            win.statusBar().showMessage(
                tr('Auto-Reframe applied ({aspect}, {count} keyframes, single Undo).', aspect=key, count=len(keys)),
                5000,
            )

        def finished():
            if not delivered and not win.closing and not win.jobs and not current():
                win.progress_label.setText(tr('Ready · local files only'))
                win.progress_bar.setValue(0)
                win._set_progress_active(False)
                win.statusBar().showMessage(tr('Auto-Reframe discarded. The source or selection changed.'), 6000)

        self.accept()
        win.start_job(tr('Analyzing subject for Auto-Reframe…'), operation, success, 'auto_reframe',
                      is_current=lambda: delivered or current(),
                      before_start=lambda job: job.finished.connect(finished))

    def _sync_crop_preview(self):
        key, tw, th = self.aspect_choice.currentData()
        is_custom = (key == 'custom')
        self._custom_label.setVisible(is_custom)
        self._custom_wrap.setVisible(is_custom)
        if is_custom:
            tw, th = int(self.custom_w.value()), int(self.custom_h.value())
        self.crop_preview.set_target_aspect(tw, th)


def open_auto_reframe_dialog(window):
    dlg = AutoReframeDialog(window)
    dlg.exec()
    dlg.deleteLater()
