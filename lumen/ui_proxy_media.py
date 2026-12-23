"""Project media proxy management. Original paths are never rewritten."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QFileDialog, QHBoxLayout,
                               QListWidget, QMessageBox, QPushButton, QVBoxLayout)
from .i18n import tr, tr_error
from .media import probe
from .proxy_media import ProxyMediaStore, proxy_root

ROLE = Qt.ItemDataRole.UserRole


class ProxyMediaDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle(tr('Proxy media manager'))
        self.resize(680, 420)
        self.store = ProxyMediaStore(proxy_root(window.workspace_settings))
        layout = QVBoxLayout(self)
        self.enabled = QCheckBox(tr('Use available proxies for quick preview · export from originals'))
        self.enabled.setChecked(str(window.workspace_settings.value('proxy/enabled', True)).lower()
                                not in ('false', '0', 'off'))
        self.enabled.toggled.connect(self.switch)
        layout.addWidget(self.enabled)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.generate = QPushButton(tr('Generate proxy…'))
        self.attach = QPushButton(tr('Attach proxy…'))
        self.remove = QPushButton(tr('Detach proxy'))
        self.close_button = QPushButton(tr('Close'))
        for button in (self.generate, self.attach, self.remove, self.close_button):
            row.addWidget(button)
        layout.addLayout(row)
        self.generate.clicked.connect(self.generate_proxy)
        self.attach.clicked.connect(self.attach_proxy)
        self.remove.clicked.connect(self.detach_proxy)
        self.close_button.clicked.connect(self.accept)
        self.list.itemSelectionChanged.connect(self.update_actions)
        self.refresh()

    def switch(self, enabled):
        self.window.workspace_settings.setValue('proxy/enabled', enabled)
        self.invalidate()

    def invalidate(self):
        self.window.quick_monitor.stop()
        self.window.quick_monitor.seek(self.window.timeline.playhead, moved=True)

    def update_actions(self):
        count = len(self.list.selectedItems())
        idle = not getattr(self.window, 'proxy_job', None)
        self.attach.setEnabled(count == 1 and idle)
        self.remove.setEnabled(count > 0 and idle)
        self.generate.setEnabled(count > 0 and idle)

    def refresh(self):
        picked = {item.data(ROLE) for item in self.list.selectedItems()} or set(self.window.selected_media_ids())
        self.store = ProxyMediaStore(proxy_root(self.window.workspace_settings))
        known = {item.source for item in self.store.records()}
        self.list.clear()
        for m in self.window.project.media:
            if not m.has_video or m.compound_id or m.input_encoding != 'rec709':
                continue
            proxy = self.store.resolve(m.path)
            suffix = f'  →  {proxy.name}' if proxy else tr('  · no valid proxy')
            self.list.addItem(f'{m.name}{suffix}')
            item = self.list.item(self.list.count() - 1)
            item.setData(ROLE, m.id)
            item.setSelected(m.id in picked)
            item.setToolTip(m.path)
            if proxy is None and str(Path(m.path).resolve()) in known:
                item.setToolTip(tr('Proxy is stale because the source changed.'))
        self.update_actions()

    def _selection(self):
        ids = {item.data(ROLE) for item in self.list.selectedItems()}
        return [m for m in self.window.project.media if m.id in ids]

    def attach_proxy(self):
        selection = self._selection()
        if len(selection) != 1:
            return
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose proxy media'), '', tr('Video files (*.mp4 *.mov *.mkv)'))
        if path:
            self._start(selection, path)

    def generate_proxy(self):
        self._start(self._selection(), None)

    def _start(self, selection, attached):
        w = self.window
        if not selection or getattr(w, 'proxy_job', None):
            return
        editor, session = w.editor, w.editor.session_id
        paths = [media.path for media in selection]
        store = self.store
        def operation(cancel, progress):
            for i, path in enumerate(paths):
                if cancel.is_set():
                    return
                if attached:
                    original, proxy = probe(path), probe(attached)
                    if (not proxy.has_video or original.has_audio != proxy.has_audio
                            or abs(original.duration - proxy.duration) > max(0.05, original.fps_den / original.fps_num)
                            or abs(original.width * proxy.height / (proxy.width * original.height) - 1) > .02
                            or abs(original.fps_num / original.fps_den - proxy.fps_num / proxy.fps_den) > .05):
                        raise ValueError(tr('Proxy does not match the original duration, aspect, audio or frame rate.'))
                    if not cancel.is_set():
                        store.register(path, attached, width=proxy.width, height=proxy.height)
                else:
                    origin = probe(path)
                    width, height = (720,1280) if origin.height > origin.width else (1280,720)
                    store.generate(path, width=width, height=height, cancel=cancel)
                progress((i + 1) / len(paths))
        def current():
            return w.editor is editor and editor.session_id == session and not w.closing
        def finish():
            if current():
                self.refresh()
                self.invalidate()
        job = w.start_job(tr('Preparing proxy media…'), operation, lambda _: None,
                          'proxy', is_current=current)
        job.finished.connect(finish)
        self.update_actions()

    def detach_proxy(self):
        for media in self._selection():
            self.store.forget(media.path)
        self.invalidate()
        self.refresh()


def open_proxy_media(window):
    dialog = getattr(window, 'proxy_media_dialog', None)
    try:
        if dialog is None:
            dialog = ProxyMediaDialog(window)
            window.proxy_media_dialog = dialog
        else:
            dialog.refresh()
    except (OSError, ValueError) as exc:
        QMessageBox.warning(window, tr('Proxy media manager'), tr_error(exc))
        return
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
