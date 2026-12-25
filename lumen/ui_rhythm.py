"""Optional beat analysis for the current Mac editor. No saved preference."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout

from .i18n import tr, tr_error
from .i18n_widgets import QDialog, QLabel, QLineEdit, QPushButton
from .movie_assembly import STALE

TITLE = 'One-click movie beat detection…'
BUILTIN = 'Using built-in beat detection.'
ENHANCED = 'Enhanced beat detection selected for this window.'
INVALID = 'Cannot verify this folder. Select the licensed release folder containing controllers.'
REVIEW = ('The local image server will also receive calculated beat, section and sampled image '
          'difference values. No audio or filenames are sent.')


def rhythm_error(error):
    from .i18n_catalog_rhythm import ERRORS
    return tr(str(error)) if str(error) in ERRORS else tr_error(error)


def selected_rhythm(window) -> str | None:
    return getattr(window, '_rhythm_root', None)


def rhythm_context(window):
    return selected_rhythm(window), getattr(window, '_rhythm_revision', 0)


def refresh_rhythm_hint(window):
    if sys.platform != 'darwin':
        return
    hint = (tr('Enhanced beats for Quick assembly and Local vision. Right-click to change detection.')
            if selected_rhythm(window) else tr('Right-click to choose beat detection.'))
    button = window.quick_movie_button
    button.setAccessibleDescription(hint)
    button.setToolTip(str(tr('Use selected videos (or all imported videos) to build an editable movie draft; AI models decide optimal duration automatically.'))
                      + '\n' + str(hint))


def set_rhythm(window, root: str | None):
    """Called on the GUI thread. Verify only the source identity, never run it here."""
    if root is not None:
        if sys.platform != 'darwin' or not isinstance(root, str) or not root:
            raise ValueError(INVALID)
        from .rhythm_worker import verify_root
        verify_root(root)
    window._rhythm_root = root
    window._rhythm_revision = rhythm_context(window)[1] + 1
    refresh_rhythm_hint(window)


def checked_operation(operation, files, cancel, progress):
    # Compare with the click-time snapshot before taking the worker's own snapshot.
    from .movie_rhythm import check_sources
    check_sources(files)
    return operation(cancel, progress)


def draft_ready(window, draft, files=()):
    from .movie_rhythm import check_draft_sources, check_sources
    try:
        check_sources(files)
        check_draft_sources(draft)
    except (OSError, ValueError, RuntimeError) as exc:
        window.statusBar().showMessage(rhythm_error(exc), 12000)
        return False
    return True


class RhythmDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.opened = window._dialog_state(), rhythm_context(window)
        self.setObjectName('movieRhythmDialog')
        self.setWindowTitle(tr(TITLE))
        self.setMinimumWidth(430)
        self.resize(530, 340)
        layout = QVBoxLayout(self)
        for text in (
            'Choose the licensed local Kadian V9 folder containing controllers. Enabling it allows CutCat to run the verified beat modules locally.',
            'Quick assembly and Local vision use the first audio stream of one selected audio file. The video sound is muted. This analyzes rhythm, not emotions.',
            'The audio file must be at most 512 MiB. Only the first 120 seconds are analyzed.',
            'If analysis fails or confidence is low, no draft is created. You can switch back to built-in detection.',
            'This window only. API, text model, standard Agent and MCP keep their existing behavior.',
        ):
            label = QLabel(tr(text))
            label.setWordWrap(True)
            layout.addWidget(label)
        self.folder = QLineEdit(selected_rhythm(window) or '')
        self.folder.setObjectName('rhythmFolder')
        self.folder.setReadOnly(True)
        self.folder.setAccessibleName(tr('Licensed beat module folder'))
        layout.addWidget(self.folder)
        self.status = QLabel(tr(ENHANCED if selected_rhythm(window) else BUILTIN))
        self.status.setObjectName('rhythmStatus')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.choose = QPushButton(tr('Choose folder…'))
        self.choose.setObjectName('chooseRhythmFolder')
        self.restore = QPushButton(tr('Use built-in detection'))
        self.restore.setObjectName('restoreBuiltinRhythm')
        self.enable = QPushButton(tr('Enable enhanced beats'))
        self.enable.setObjectName('enableRhythm')
        self.cancel = QPushButton(tr('Cancel'))
        self.cancel.setObjectName('cancelRhythm')
        for a, b in ((self.choose, self.restore), (self.cancel, self.enable)):
            row = QHBoxLayout()
            for button in (a, b):
                button.setAutoDefault(False)
                row.addWidget(button)
            layout.addLayout(row)
        self.choose.clicked.connect(self._choose)
        self.restore.clicked.connect(lambda: self._set(None))
        self.enable.clicked.connect(lambda: self._set(self.folder.text()))
        self.enable.setEnabled(False)
        self.cancel.clicked.connect(self.reject)
        self.cancel.setDefault(True)
        self.cancel.setFocus()

    def _choose(self):
        path = QFileDialog.getExistingDirectory(
            self, tr('Licensed beat module folder'), '',
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks)
        if path:
            self.folder.setText(path)
            self.enable.setEnabled(True)
            self.status.setText(tr('Enable to verify the folder. Your current setting has not changed.'))

    def _set(self, root):
        w = self.owner
        if (w.closing or not w._preview_tab_is_current()
                or (w._dialog_state(), rhythm_context(w)) != self.opened):
            self.status.setText(tr(STALE))
            return
        try:
            set_rhythm(w, root)
        except (ValueError, OSError):
            self.status.setText(tr(INVALID))
            self.enable.setEnabled(False)
            return
        self.accept()


def open_rhythm(window):
    if window.closing or not window._preview_tab_is_current():
        return
    dialog = RhythmDialog(window)
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            window.statusBar().showMessage(tr(ENHANCED if selected_rhythm(window) else BUILTIN), 8000)
    finally:
        dialog.deleteLater()
