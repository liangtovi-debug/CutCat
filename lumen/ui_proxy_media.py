"""Small explicit proxy attach/detach manager for imported media."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QListWidget, QMessageBox, QPushButton, QVBoxLayout

from .i18n import tr
from .proxy_media import ProxyMediaStore


class ProxyMediaDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle(tr('Proxy media manager'))
        self.resize(620, 420)
        root = Path(window.workspace_settings.value('proxy/root', '') or '')
        if not root:
            root = Path.home() / 'CutCat' / 'proxies'
        self.store = ProxyMediaStore(root)
        layout = QVBoxLayout(self)
        self.list = QListWidget(); layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.generate = QPushButton(tr('Generate proxy…')); self.attach = QPushButton(tr('Attach proxy…')); self.remove = QPushButton(tr('Detach proxy')); self.close_button = QPushButton(tr('Close'))
        row.addWidget(self.generate); row.addWidget(self.attach); row.addWidget(self.remove); row.addStretch(); row.addWidget(self.close_button)
        self.generate.clicked.connect(self.generate_proxy)
        layout.addLayout(row)
        self.attach.clicked.connect(self.attach_proxy)
        self.remove.clicked.connect(self.detach_proxy)
        self.close_button.clicked.connect(self.accept)
        self.refresh()

    def refresh(self):
        self.list.clear()
        for media in self.window.project.media:
            record = next((item for item in self.store.records() if item.source == str(Path(media.path).expanduser().resolve())), None)
            proxy = self.store.resolve(media.path)
            suffix = f'  →  {proxy.name}' if proxy is not None else tr('  · no valid proxy')
            self.list.addItem(f'{media.name}{suffix}')
            self.list.item(self.list.count() - 1).setData(32, media.id)
            if record is not None and proxy is None:
                self.list.item(self.list.count() - 1).setToolTip(tr('Proxy is stale because the source changed.'))

    def _selected_media(self):
        item = self.list.currentItem()
        if item is None:
            return None
        return next((m for m in self.window.project.media if m.id == item.data(32)), None)

    def attach_proxy(self):
        media = self._selected_media()
        if media is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose proxy media'), '', tr('Video files (*.mp4 *.mov *.mkv)'))
        if not path:
            return
        try:
            self.store.register(media.path, path, width=media.width or 0, height=media.height or 0)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr('Proxy media manager'), tr(str(exc)))
        self.refresh()

    def generate_proxy(self):
        media = self._selected_media()
        if media is None:
            return
        try:
            self.store.generate(media.path, width=1280, height=720)
        except Exception as exc:
            QMessageBox.warning(self, tr('Proxy media manager'), tr(str(exc)))
        self.refresh()

    def detach_proxy(self):
        media = self._selected_media()
        if media is not None:
            self.store.forget(media.path)
            self.refresh()


def open_proxy_media(window):
    dialog = getattr(window, 'proxy_media_dialog', None)
    if dialog is not None and dialog.isVisible():
        dialog.raise_(); dialog.activateWindow(); return dialog
    dialog = ProxyMediaDialog(window)
    window.proxy_media_dialog = dialog
    dialog.show()
    return dialog

