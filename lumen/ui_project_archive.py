"""UI dialogs for Project Collect & Archive, Unused Media Cleanup & Batch Relink."""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QLabel, QMessageBox,
    QPushButton, QVBoxLayout,
)

from .i18n import tr
from .project_archive import (
    batch_relink_offline_media, collect_and_archive_project, find_unused_media,
    remove_unused_media,
)
from .ui_style import apply_ui_layout_tokens


class ProjectArchiveDialog(QDialog):
    """Package active project + all referenced media & assets into a portable folder or ZIP."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Collect & Archive Project'))
        self.setMinimumWidth(450)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        unused_count = len(find_unused_media(window.project))
        used_count = len(window.project.media) - unused_count
        info = QLabel(tr(
            'Copy all referenced media, 3D LUTs, stickers, project file (.lumen) and a SHA-256 manifest into a self-contained portable archive.\n\n'
            'Referenced media: {used} · Unused media in bin: {unused}',
            used=used_count, unused=unused_count,
        ))
        info.setText(info.text() + '\n\n' + tr(
            'Check redistribution rights for local fonts. System fonts must be available on the destination computer.'))
        info.setWordWrap(True)
        info.setProperty('secondaryText', True)
        layout.addWidget(info)

        self.zip_check = QCheckBox(tr('Compress into a single portable .zip file'))
        self.zip_check.setChecked(True)
        layout.addWidget(self.zip_check)

        self.include_unused_check = QCheckBox(tr('Include unused media from the Media Bin'))
        self.include_unused_check.setChecked(False)
        layout.addWidget(self.include_unused_check)

        buttons = QDialogButtonBox()
        go_btn = QPushButton(tr('Choose Destination & Archive…'))
        go_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(go_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        go_btn.clicked.connect(self._run)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)
        apply_ui_layout_tokens(self)

    def _run(self):
        win = self._window
        as_zip = bool(self.zip_check.isChecked())
        include_unused = bool(self.include_unused_check.isChecked())
        if as_zip:
            path, _ = QFileDialog.getSaveFileName(
                self, tr('Save Portable Project Archive'),
                str(Path.home() / f'{win.project.name or "cutcat_project"}_archive.zip'),
                tr('ZIP archive (*.zip)'),
            )
            if not path:
                return
        else:
            path = QFileDialog.getExistingDirectory(self, tr('Choose Empty Folder for Project Archive'), str(Path.home()))
            if not path:
                return
        snapshot = copy.deepcopy(win.project)
        self.accept()

        def operation(cancel, progress):
            return collect_and_archive_project(
                snapshot, path, as_zip=as_zip, include_unused=include_unused,
                cancel=cancel, progress=progress,
            )

        def success(res):
            mb = res.total_bytes / (1024 * 1024)
            msg = tr(
                'Project archived successfully:\n{path}\n\nBundled files: {count} ({mb:.2f} MB)',
                path=res.output_path, count=res.copied_files, mb=mb,
            )
            if as_zip:
                msg += '\n\n' + tr('Extract the ZIP before opening the .lumen file in its top folder.')
            QMessageBox.information(win, tr('Project Archive Complete'), msg)

        win.start_job(tr('Collecting & archiving project files…'), operation, success, 'archive')


def open_project_archive_dialog(window):
    dlg = ProjectArchiveDialog(window)
    dlg.exec()
    dlg.deleteLater()


def run_remove_unused_media(window):
    unused = find_unused_media(window.project)
    if not unused:
        QMessageBox.information(window, tr('No unused media'), tr('All imported media items are currently used on the timeline.'))
        return
    ans = QMessageBox.question(
        window,
        tr('Remove unused media'),
        tr('Remove {count} unused media item(s) from the Media Bin? (Source files on disk are never deleted; single Undo.)', count=len(unused)),
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
    )
    if ans != QMessageBox.StandardButton.Yes:
        return
    removed = window.edit(lambda: remove_unused_media(window.editor))
    if removed:
        window.statusBar().showMessage(tr('Removed {count} unused media item(s) from Media Bin.', count=removed), 4000)


def run_batch_relink_offline_media(window):
    folder = QFileDialog.getExistingDirectory(window, tr('Choose Folder to Search for Offline Media'), str(Path.home()))
    if not folder:
        return
    try:
        count, still_missing = window.edit(lambda: batch_relink_offline_media(window.editor, folder)) or (0, [])
    except Exception as exc:
        QMessageBox.warning(window, tr('Relink failed'), str(exc))
        return
    if count == 0 and not still_missing:
        QMessageBox.information(window, tr('All media online'), tr('All project media files are already online and accessible.'))
        return
    QMessageBox.information(
        window,
        tr('Batch relink finished'),
        tr('Relinked {ok} offline media file(s). Still missing: {miss}.', ok=count, miss=len(still_missing)),
    )
