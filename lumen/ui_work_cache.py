"""Mac preview/render workspace selection. All settings reads happen on the GUI thread."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout

from .i18n import tr
from .i18n_widgets import QDialog, QLabel, QLineEdit, QPushButton
from .render_work import identity
from .work_cache import WorkCacheError, WorkspaceRoot

SETTING = 'mac/preview_render_workspace_v1'
TITLE = 'Preview and render cache location…'


def workspace_error(exc):
    if exc.code == 'space':
        return tr('Not enough space in the cache folder. Free space or choose another folder in View & Settings.')
    if exc.code == 'cleanup':
        return tr('Some temporary files could not be safely removed.')
    if exc.code == 'unsafe':
        return tr('Choose a writable local folder outside temporary sessions. Links and volume roots are not supported.')
    if exc.code == 'changed':
        return tr('The cache folder changed. Reconnect the drive or choose a cache location in View & Settings.')
    return tr('Cache unavailable. Choose another folder or restore automatic storage in View & Settings.')


def _read(settings):
    if settings.status() != QSettings.Status.NoError:
        raise WorkCacheError('unavailable')
    raw = settings.value(SETTING) if settings.contains(SETTING) else None
    if settings.status() != QSettings.Status.NoError:
        raise WorkCacheError('unavailable')
    return raw


def selected_workspace(window):
    """Only an absent selection means automatic. An unreadable pin must fail closed."""
    settings = getattr(window, 'workspace_settings', None)
    if sys.platform != 'darwin' or not isinstance(settings, QSettings):
        return None
    raw = _read(settings)
    if raw is None and not settings.contains(SETTING):
        return None
    if not isinstance(raw, str) or not raw:
        raise WorkCacheError('unsafe')
    return WorkspaceRoot.load(raw)


def _write(settings, value):
    if value is None:
        settings.remove(SETTING)
    else:
        settings.setValue(SETTING, value)
    settings.sync()


class WorkCacheDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.settings = window.workspace_settings
        self.setWindowTitle(tr(TITLE))
        self.setMinimumWidth(420)
        self.resize(500, 260)
        layout = QVBoxLayout(self)
        self.description = QLabel(tr(
            'For new full, range and still previews, video render intermediates and PNG render cache. '
            'Output staging, GIF, managed proxies, audio analysis and existing files stay in place.'))
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        note = QLabel(tr('If the selected drive is unavailable, reconnect it or change this setting to start new jobs.'))
        note.setWordWrap(True)
        layout.addWidget(note)
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.path.setAccessibleName(tr('Preview and render cache folder'))
        layout.addWidget(self.path)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.choose = QPushButton(tr('Choose cache folder…'))
        self.automatic = QPushButton(tr('Restore automatic storage'))
        self.apply = QPushButton(tr('Apply'))
        self.cancel = QPushButton(tr('Cancel'))
        for left, right in ((self.choose, self.automatic), (self.cancel, self.apply)):
            row = QHBoxLayout()
            row.addWidget(left)
            row.addWidget(right)
            layout.addLayout(row)
        self.choose.clicked.connect(self._choose)
        self.automatic.clicked.connect(lambda: self._stage(None))
        self.apply.clicked.connect(self._save)
        self.cancel.clicked.connect(self.reject)
        self.apply.setDefault(True)
        self.opening = self.settings.value(SETTING)
        self.had_selection = self.settings.contains(SETTING)
        self.apply.setEnabled(False)
        try:
            self._stage(selected_workspace(window))
        except WorkCacheError as exc:
            try:
                self.path.setText(str(WorkspaceRoot.display_path(self.opening)))
            except WorkCacheError:
                self.path.setText(tr('Invalid saved cache location'))
            self.status.setText(workspace_error(exc))

    def _stage(self, root):
        if root is None:
            self.path.setText(tr('Automatic · system temporary folder'))
            self.status.setText(tr('Uses the system temporary folder for new tasks.'))
        else:
            free = root.check()
            self.path.setText(str(root.path))
            self.status.setText(tr('Available space: {gib} GiB', gib=f'{free / 2**30:.2f}'))
        self.pending = root
        self.apply.setEnabled(True)

    def _choose(self):
        path = QFileDialog.getExistingDirectory(
            self, tr('Choose cache folder…'), '',
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks)
        if not path or self.owner.closing:
            return
        try:
            root = WorkspaceRoot.capture(path)
            if root.path.is_relative_to(self.owner.cache.resolve()) or any(
                    root.path.is_relative_to(file.parent) for file in self.owner._workspace_previews):
                raise WorkCacheError('unsafe')
            self._stage(root)
        except WorkCacheError as exc:
            self.status.setText(workspace_error(exc))
            self.apply.setEnabled(False)
        except OSError:
            self.status.setText(workspace_error(WorkCacheError('unavailable')))
            self.apply.setEnabled(False)

    def _save(self):
        if self.owner.closing or not self.apply.isEnabled():
            return
        try:
            if self.pending is not None:
                self.pending.check()
            raw = self.pending.dump() if self.pending is not None else None
            self.settings.sync()
            if (_read(self.settings) != self.opening
                    or self.settings.contains(SETTING) != self.had_selection):
                self.status.setText(tr('The cache setting changed. Reopen this dialog to review it.'))
                self.apply.setEnabled(False)
                return
            try:
                _write(self.settings, raw)
                if (_read(self.settings) != raw
                        or self.settings.contains(SETTING) != (raw is not None)):
                    raise WorkCacheError('unavailable')
            except OSError:
                if self.had_selection:
                    self.settings.setValue(SETTING, self.opening)
                else:
                    self.settings.remove(SETTING)
                self.settings.sync()
                self.status.setText(tr('Could not save the cache location. Check workspace settings permissions.'))
                return
        except WorkCacheError as exc:
            self.status.setText(workspace_error(exc))
            self.apply.setEnabled(False)
            return
        self.accept()


def open_work_cache(window):
    if window.closing:
        return
    dialog = WorkCacheDialog(window)
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            window.statusBar().showMessage(tr('Cache location saved for new tasks.'), 7000)
    finally:
        dialog.deleteLater()


def _identity(path):
    try:
        info = path.lstat()
    except OSError as exc:
        raise WorkCacheError('changed') from exc
    if not info.st_size:
        raise WorkCacheError('changed')
    return identity(info)


@dataclass
class PreviewLease:
    root: WorkspaceRoot
    session: object
    path: Path
    stamp: tuple | None = None
    retained: bool = False

    def record(self, path, published):
        # Called by the owning worker, without reading any widget or setting.
        if self.path != Path(path):
            raise WorkCacheError('changed')
        self.session.check(contents=True)
        if published != _identity(self.path):
            raise WorkCacheError('changed')
        self.stamp = published

    def check(self):
        self.session.check(contents=True)
        if self.stamp != _identity(self.path):
            raise WorkCacheError('changed')

    def cleanup(self):
        try:
            if self.stamp is not None:
                self.check()
            else:
                # No publication was observed. Do not remove an unexpected file.
                self.session.check()
                try:
                    self.path.lstat()
                except FileNotFoundError:
                    pass
                else:
                    raise WorkCacheError('cleanup')
            self.session.cleanup()
        except OSError:
            # Missing drive, replaced session or unrecognized contents.
            try:
                self.session.abandon()
            except OSError:
                pass


def preview_target(window, root, filename):
    """Pin one independent directory per preview until playback and jobs have stopped."""
    if root is None:
        return window.cache / filename, None
    session = root.temporary(prefix='cutcat-preview-', allowed=lambda rel: rel == filename)
    path = Path(session.name) / filename
    lease = PreviewLease(root, session, path)
    window._workspace_previews[path] = lease
    return path, lease


def cache_matches(window, path):
    """An old location is not a cache hit for a different selection."""
    root = selected_workspace(window)
    lease = window._workspace_previews.get(Path(path))
    if lease is None:
        return root is None
    if root is None or root.dump() != lease.root.dump():
        return False
    lease.check()
    return True


def release_previews(window):
    for lease in window._workspace_previews.values():
        lease.cleanup()
    window._workspace_previews.clear()
