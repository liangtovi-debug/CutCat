"""Dialog for Animated GIF (2-pass palette) and Lossless PNG Image Sequence export."""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from .export_extra import export_animated_gif, export_png_sequence
from .i18n import tr, tr_error
from .ui_preview_selection import export_selection
from .ui_style import apply_ui_layout_tokens


class ExtraExportDialog(QDialog):
    """Export Animated GIF or PNG Image Sequence with optional I/O range support."""

    def __init__(self, window, *, marked_range: tuple[int, int] | None = None):
        super().__init__(window)
        self._window = window
        self._marked_range = marked_range if (
            isinstance(marked_range, tuple) and len(marked_range) == 2
            and marked_range[0] is not None and marked_range[1] is not None
            and marked_range[0] < marked_range[1]
        ) else None
        self.setWindowTitle(tr('Export Animated GIF / PNG Sequence'))
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(tr('Export your timeline (or marked I/O range) as an optimized 2-pass Animated GIF or lossless PNG frame sequence.'))
        intro.setWordWrap(True)
        intro.setProperty('secondaryText', True)
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(8)
        self.mode_choice = QComboBox()
        self.mode_choice.addItem(tr('Animated GIF (2-pass adaptive palette)'), 'gif')
        self.mode_choice.addItem(tr('PNG Image Sequence (lossless frames)'), 'png')
        form.addRow(tr('Export type'), self.mode_choice)

        self.fps_choice = QComboBox()
        for fps in (10, 12, 15, 20, 24):
            self.fps_choice.addItem(f'{fps} fps', fps)
        self.fps_choice.setCurrentIndex(2)
        form.addRow(tr('GIF frame rate'), self.fps_choice)

        self.width_choice = QComboBox()
        self.width_choice.addItem(tr('480 px (compact)'), 480)
        self.width_choice.addItem(tr('640 px (balanced)'), 640)
        self.width_choice.addItem(tr('720 px (sharp)'), 720)
        self.width_choice.addItem(tr('Original width'), None)
        self.width_choice.setCurrentIndex(1)
        form.addRow(tr('GIF width'), self.width_choice)

        self.prefix_edit = QLineEdit('frame_')
        form.addRow(tr('PNG filename prefix'), self.prefix_edit)
        layout.addLayout(form)

        self.range_check = None
        if self._marked_range is not None:
            r0, r1 = self._marked_range
            self.range_check = QCheckBox(
                tr('Export marked range only (I → O: f{start}–f{end}, {count} frames)',
                   start=r0, end=r1 - 1, count=r1 - r0)
            )
            self.range_check.setChecked(True)
            layout.addWidget(self.range_check)

        buttons = QDialogButtonBox()
        self.export_btn = QPushButton(tr('Choose destination & Export…'))
        self.export_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(self.export_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        self.export_btn.clicked.connect(self._run_export)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self.mode_choice.currentIndexChanged.connect(self._sync_mode)
        self._sync_mode()
        apply_ui_layout_tokens(self)

    def _sync_mode(self):
        is_gif = self.mode_choice.currentData() == 'gif'
        self.fps_choice.setEnabled(is_gif)
        self.width_choice.setEnabled(is_gif)
        self.prefix_edit.setEnabled(not is_gif)

    def _run_export(self):
        win = self._window
        if not win.project.clips:
            QMessageBox.information(self, tr('Timeline is empty'), tr('Add at least one clip to the timeline before exporting.'))
            return
        if win.export_job or win.preview_job:
            QMessageBox.information(self, tr('Work in progress'), tr('Wait for the current preview or export job to finish.'))
            return
        fw = self._marked_range if (self.range_check is not None and self.range_check.isChecked()) else None
        snapshot = copy.deepcopy(win.project)
        mode = self.mode_choice.currentData()
        if mode == 'gif':
            path, _ = QFileDialog.getSaveFileName(
                self, tr('Export Animated GIF'), str(Path.home() / 'cutcat_clip.gif'), tr('Animated GIF (*.gif)')
            )
            if not path:
                return
            if not path.lower().endswith('.gif'):
                path += '.gif'
            if Path(path).exists():
                QMessageBox.warning(self, tr('Choose a new filename'), tr('This editor does not overwrite exports or source files. Choose a new filename.'))
                return
            fps = int(self.fps_choice.currentData())
            width = self.width_choice.currentData()
            self.accept()
            win.start_job(
                tr('Exporting Animated GIF…'),
                lambda cancel, progress: export_animated_gif(
                    snapshot, path, fps=fps, width=width, frame_window=fw, cancel=cancel, progress=progress
                ),
                lambda result: QMessageBox.information(win, tr('Export complete'), tr('Animated GIF saved:\n{path}', path=result)),
                'export',
            )
        else:
            folder = QFileDialog.getExistingDirectory(self, tr('Choose empty folder for PNG sequence'), str(Path.home()))
            if not folder:
                return
            prefix = self.prefix_edit.text().strip() or 'frame_'
            self.accept()
            win.start_job(
                tr('Exporting PNG image sequence…'),
                lambda cancel, progress: export_png_sequence(
                    snapshot, folder, prefix=prefix, frame_window=fw, cancel=cancel, progress=progress
                ),
                lambda result: QMessageBox.information(
                    win, tr('Export complete'),
                    tr('Exported {count} PNG frames to:\n{path}', count=result[1], path=result[0]),
                ),
                'export',
            )


def open_extra_export_dialog(window):
    try:
        marked = export_selection(window)
    except ValueError as exc:
        window.statusBar().showMessage(tr_error(exc), 8000)
        return
    dlg = ExtraExportDialog(window, marked_range=marked)
    dlg.exec()
    dlg.deleteLater()
