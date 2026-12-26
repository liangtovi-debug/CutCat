"""Dialog for Animated GIF (2-pass palette) and Lossless PNG Image Sequence export."""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QGridLayout, QMessageBox, QVBoxLayout

from .export_extra import export_animated_gif, export_png_sequence
from .i18n import tr, tr_error
from .i18n_widgets import QCheckBox, QComboBox, QDialog, QLabel, QLineEdit, QPushButton
from .png_publish import png_prefix
from .ui_preview_selection import export_selection
from .ui_style import apply_ui_layout_tokens


class _FormatNotice(QLabel):
    """Keep every line readable when the form grows for larger fonts."""

    def minimumSizeHint(self):
        # A word-wrapped label normally reserves a single line, but Qt
        # allocates the full wrapped height by stealing space from the form.
        size = super().minimumSizeHint()
        size.setHeight(max(size.height(), self.heightForWidth(self.minimumWidth())))
        return size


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
        self.resize(570, 372)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        # Keep these short labels and fields on one row even at large
        # fonts. A wrapping QFormLayout can place a field over its label
        # when the rows change visibility as the export type changes.
        form = QGridLayout()
        form.setSpacing(8)
        form.setColumnStretch(1, 1)
        self.labels = {}

        def add_row(text, field):
            label = QLabel(text)
            label.setProperty('formLabel', True)
            label.setBuddy(field)
            row = len(self.labels)
            self.labels[field] = label
            form.addWidget(label, row, 0)
            form.addWidget(field, row, 1)

        self.mode_choice = QComboBox()
        self.mode_choice.addItem(tr('Animated GIF'), 'gif')
        self.mode_choice.addItem(tr('PNG image sequence'), 'png')
        add_row(tr('Export type'), self.mode_choice)

        self.fps_choice = QComboBox()
        for fps in (10, 12, 15, 20, 24):
            self.fps_choice.addItem(f'{fps} fps', fps)
        self.fps_choice.setCurrentIndex(2)
        add_row(tr('GIF frame rate'), self.fps_choice)

        self.width_choice = QComboBox()
        self.width_choice.addItem(tr('480 px (compact)'), 480)
        self.width_choice.addItem(tr('640 px (balanced)'), 640)
        self.width_choice.addItem(tr('720 px (sharp)'), 720)
        self.width_choice.addItem(tr('Original width'), None)
        self.width_choice.setCurrentIndex(1)
        add_row(tr('GIF width'), self.width_choice)

        self.depth_choice = QComboBox()
        self.depth_choice.addItem(tr('8-bit'), 8)
        self.depth_choice.addItem(tr('16-bit'), 16)
        self.depth_choice.setAccessibleName(tr('Bits per channel'))
        add_row(tr('Bits per channel'), self.depth_choice)

        self.prefix_edit = QLineEdit('frame_')
        add_row(tr('Filename prefix'), self.prefix_edit)
        self.first_file = QLineEdit()
        self.first_file.setReadOnly(True)
        add_row(tr('First file'), self.first_file)
        self.prefix_edit.textChanged.connect(self._update_filename)
        self._update_filename()
        layout.addLayout(form)

        self.notice = _FormatNotice()
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        # Let the layout expand for long In/Out labels at large font sizes.
        # An explicit dialog minimum would override Qt's computed minimum.
        self.notice.setMinimumWidth(448)
        layout.addWidget(self.notice)
        layout.addStretch()

        self.range_check = None
        if self._marked_range is not None:
            r0, r1 = self._marked_range
            text = (tr('Export marked frame only (I → O: f{frame})', frame=r0) if r1 == r0 + 1 else
                    tr('Export marked range only (I → O: f{start}–f{end}, {count} frames)',
                       start=r0, end=r1 - 1, count=r1 - r0))
            self.range_check = QCheckBox(text)
            self.range_check.setChecked(True)
            layout.addWidget(self.range_check)
            self.range_check.toggled.connect(self._update_summary)

        self.summary = QLabel()
        self.summary.setProperty('sectionHeading', True)
        layout.addWidget(self.summary)

        buttons = QDialogButtonBox()
        self.export_btn = QPushButton(tr('Choose destination and export…'))
        self.export_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(self.export_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        self.export_btn.clicked.connect(self._run_export)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self.mode_choice.currentIndexChanged.connect(self._sync_mode)
        self.depth_choice.currentIndexChanged.connect(self._update_summary)
        self._sync_mode()
        apply_ui_layout_tokens(self)

    def _sync_mode(self):
        is_gif = self.mode_choice.currentData() == 'gif'
        for field in (self.fps_choice, self.width_choice):
            field.setVisible(is_gif)
            self.labels[field].setVisible(is_gif)
        for field in (self.depth_choice, self.prefix_edit, self.first_file):
            field.setVisible(not is_gif)
            self.labels[field].setVisible(not is_gif)
        if is_gif:
            self.notice.setText(tr(
                'GIF uses an H.264 intermediate and a two-pass palette. '
                'Compression and the limited palette can change colors and fine detail.'
            ))
        else:
            self.notice.setText(tr(
                'PNG saves each composited frame with lossless RGB compression. '
                'Color conversion and edits can change source pixels. '
                'Rec.709 SDR only, without audio, alpha, HDR or Log. '
                'Unsupported effects stop the export.'
            ))
        self._update_summary()

    def _update_filename(self):
        self.first_file.setText(f'{png_prefix(self.prefix_edit.text())}000001.png')

    def _frame_window(self):
        return self._marked_range if self.range_check is not None and self.range_check.isChecked() else None

    def _update_summary(self):
        png = self.mode_choice.currentData() == 'png'
        self.summary.setVisible(png)
        if png:
            project = self._window.project
            start, stop = self._frame_window() or (0, project.duration_frames)
            files = tr('1 PNG file') if stop - start == 1 else tr('{count} PNG files', count=stop - start)
            self.summary.setText(tr('{width} × {height} · RGB {depth} · {files}',
                                    width=project.width, height=project.height,
                                    depth=tr('{bits}-bit', bits=self.depth_choice.currentData()), files=files))

    def _run_export(self):
        win = self._window
        if win.project.duration_frames <= 0 or (self.mode_choice.currentData() == 'gif' and not win.project.clips):
            QMessageBox.information(self, tr('Timeline is empty'), tr('Add at least one clip to the timeline before exporting.'))
            return
        if win.export_job or win.preview_job:
            QMessageBox.information(self, tr('Work in progress'), tr('Wait for the current preview or export job to finish.'))
            return
        fw = self._frame_window()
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
            folder = QFileDialog.getExistingDirectory(
                self, tr('Choose empty folder for PNG sequence'), str(Path.home()),
                QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks,
            )
            if not folder:
                return
            from .render_work import in_workspace
            from .ui_work_cache import selected_workspace, workspace_error, WorkCacheError
            try:
                root = selected_workspace(win)
            except WorkCacheError as exc:
                QMessageBox.warning(self, tr('Export'), workspace_error(exc))
                return
            prefix = png_prefix(self.prefix_edit.text())
            depth = self.depth_choice.currentData()
            self.accept()

            def done(result):
                path, count = result
                message = (tr('Saved one {bits}-bit RGB PNG file to\n{path}', bits=depth, path=path)
                           if count == 1 else
                           tr('Saved {count} PNG files in {bits}-bit RGB to\n{path}',
                              count=count, bits=depth, path=path))
                QMessageBox.information(win, tr('Export complete'), message)

            win.start_job(
                tr('Exporting PNG image sequence…'),
                lambda cancel, progress: in_workspace(root, export_png_sequence,
                    snapshot, folder, prefix=prefix, bit_depth=depth, frame_window=fw,
                    cancel=cancel, progress=progress
                ),
                done,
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
