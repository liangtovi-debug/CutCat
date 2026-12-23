"""Open-Source Local Model Hub Dialog (explicit user import, SHA-256 verification, zero silent downloads)."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from .i18n import get_locale, tr, tr_error
from .model_hub import MODEL_REGISTRY, import_local_model, installed_model_file


class ModelHubDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.setWindowTitle(tr('Open-Source Model Manager'))
        self.resize(780, 460)
        root = QVBoxLayout(self)
        note = QLabel(tr('Manage optional open-source local AI models. CutCat never downloads models silently — import verified local files or open the official project page.'))
        note.setWordWrap(True)
        root.addWidget(note)

        self.table = QTableWidget(len(MODEL_REGISTRY), 5)
        self.table.setHorizontalHeaderLabels([
            tr('Model'), tr('License'), tr('Size'), tr('Status'), tr('Purpose'),
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        root.addWidget(self.table, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setStyleSheet('color: #9DA4BC; font-size: 8.5pt;')
        root.addWidget(self.status_lbl)

        row = QHBoxLayout()
        self.import_btn = QPushButton(tr('Import local model file…'))
        self.import_btn.setObjectName('primary')
        self.page_btn = QPushButton(tr('Open official page…'))
        self.diag_btn = QPushButton(tr('Component Diagnostics…'))
        self.close_btn = QPushButton(tr('Close'))
        for b in (self.import_btn, self.page_btn, self.diag_btn, self.close_btn):
            row.addWidget(b)
        root.addLayout(row)

        self.import_btn.clicked.connect(self._import_selected)
        self.page_btn.clicked.connect(self._open_homepage)
        self.diag_btn.clicked.connect(self._open_diagnostics)
        self.close_btn.clicked.connect(self.accept)
        self.refresh()

    def refresh(self):
        is_zh = get_locale() == 'zh-CN'
        for r, spec in enumerate(MODEL_REGISTRY):
            inst = installed_model_file(spec)
            name = spec.name_zh if is_zh else spec.name_en
            purpose = spec.purpose_zh if is_zh else spec.purpose_en
            status = tr('Installed ({name})', name=inst.name) if inst else tr('Not installed')
            for col, text in enumerate((name, spec.license, spec.size_hint, status, purpose)):
                item = QTableWidgetItem(str(text))
                item.setToolTip(str(inst) if (col == 3 and inst) else str(text))
                self.table.setItem(r, col, item)
        if self.table.currentRow() < 0 and self.table.rowCount():
            self.table.selectRow(0)

    def _selected_spec(self):
        row = self.table.currentRow()
        return MODEL_REGISTRY[row] if 0 <= row < len(MODEL_REGISTRY) else None

    def _import_selected(self):
        spec = self._selected_spec()
        if spec is None:
            return
        flt = ' '.join(f'*{ext}' for ext in spec.expected_ext)
        path, _ = QFileDialog.getOpenFileName(self, tr('Import local model file'), '', f'Model ({flt});;All files (*)')
        if not path:
            return
        try:
            dest, sha = import_local_model(spec, Path(path))
            self.status_lbl.setText(f'✓ {dest.name}  ·  SHA-256: {sha[:16]}…')
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, tr('Open-Source Model Manager'), tr_error(exc))

    def _open_homepage(self):
        spec = self._selected_spec()
        if spec is not None:
            QDesktopServices.openUrl(QUrl(spec.homepage_url))

    def _open_diagnostics(self):
        from .ui_component_setup import open_component_setup
        open_component_setup(self.owner)


def open_model_hub(window):
    dlg = ModelHubDialog(window)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
