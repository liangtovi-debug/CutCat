"""Smart Auto-Reframe (16:9 ↔ 9:16 / 1:1 / 4:5) interactive dialog."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .auto_reframe import AUTO_REFRAME_TARGETS, analyze_clip_reframe
from .i18n import tr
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

        intro = QLabel(tr('Automatically track the main subject (face or focal motion) and generate smooth pan/scale keyframes to fill the target aspect ratio with zero black bars.'))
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
        clip = win.selected_clip()
        if clip is None or not win.project.is_video_track(clip.track):
            QMessageBox.information(self, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
            return
        media = next((m for m in win.project.media if m.id == clip.media_id), None)
        if media is None or not media.has_video:
            QMessageBox.information(self, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
            return
        key, tw, th = self.aspect_choice.currentData()
        smoothing, step = self.smooth_choice.currentData()
        resize_canvas = bool(self.resize_canvas_check.isChecked())
        src_w = media.width or win.project.width
        src_h = media.height or win.project.height
        clip_id = clip.id
        media_path = media.path
        source_in = float(clip.source_in)
        duration = int(clip.duration)
        fps = win.project.fps
        speed = float(clip.speed)
        self.accept()

        def operation(cancel, progress):
            return analyze_clip_reframe(
                media_path,
                src_w=src_w, src_h=src_h, target_w=tw, target_h=th,
                source_in_frame=source_in, duration_frames=duration,
                project_fps=fps, speed=speed,
                sample_step=step, smoothing=smoothing,
                cancel=cancel, progress=progress,
            )

        def success(keys):
            def apply_edit():
                if resize_canvas:
                    win.editor.set_canvas(tw, th)
                win.editor.update_clip(clip_id, motion_keyframes=keys)
            win.edit(apply_edit)
            if resize_canvas and th > tw and hasattr(win, 'apply_layout_mode'):
                win.apply_layout_mode('portrait', persist=False)
            win.statusBar().showMessage(
                tr('Auto-Reframe applied ({aspect}, {count} keyframes, single Undo).', aspect=key, count=len(keys)),
                5000,
            )

        win.start_job(tr('Analyzing subject for Auto-Reframe…'), operation, success, 'preview')


def open_auto_reframe_dialog(window):
    dlg = AutoReframeDialog(window)
    dlg.exec()
    dlg.deleteLater()
