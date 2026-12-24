"""Smart Auto-Reframe (16:9 ↔ 9:16 / 1:1 / 4:5) interactive dialog."""
from __future__ import annotations

from copy import deepcopy

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .auto_reframe import AUTO_REFRAME_TARGETS, analyze_clip_reframe
from .color_picker_source import _source_identity
from .i18n import tr, tr_error
from .ui_media_bins import local_import_path
from .ui_style import apply_ui_layout_tokens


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
        form.addRow(tr('Target aspect ratio'), self.aspect_choice)

        self.smooth_choice = QComboBox()
        self.smooth_choice.addItem(tr('Cinematic smooth (slow gentle pan)'), (0.55, 10))
        self.smooth_choice.addItem(tr('Balanced follow (default)'), (0.35, 8))
        self.smooth_choice.addItem(tr('Fast action tracking'), (0.18, 5))
        self.smooth_choice.setCurrentIndex(1)
        form.addRow(tr('Tracking motion feel'), self.smooth_choice)
        layout.addLayout(form)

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
        smoothing, step = self.smooth_choice.currentData()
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


def open_auto_reframe_dialog(window):
    dlg = AutoReframeDialog(window)
    dlg.exec()
    dlg.deleteLater()
