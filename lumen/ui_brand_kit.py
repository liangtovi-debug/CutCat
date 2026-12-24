"""Offline Brand Kit manager dialog: save, import, export & 1-click apply .ccbrand.json kits."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout,
)

from .brand_kit import (
    apply_brand_kit_to_editor, capture_brand_kit_from_project,
    list_brand_kits, load_brand_kit, save_brand_kit,
)
from .i18n import tr, tr_error


class BrandKitDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self._kits: list[tuple[Path, object]] = []
        self.setWindowTitle(tr('Offline Brand Kit & Templates'))
        self.resize(560, 400)
        root = QVBoxLayout(self)
        note = QLabel(tr('Save your font, subtitle style, bubble/karaoke theme, canvas spec and LUT as reusable offline .ccbrand.json kits.'))
        note.setWordWrap(True)
        root.addWidget(note)

        self.list_widget = QListWidget()
        root.addWidget(self.list_widget, 1)

        self.apply_canvas_chk = QCheckBox(tr('Also apply Brand Kit canvas resolution'))
        root.addWidget(self.apply_canvas_chk)

        row1 = QHBoxLayout()
        self.save_btn = QPushButton(tr('Save current project as Brand Kit…'))
        self.import_btn = QPushButton(tr('Import .ccbrand.json…'))
        self.export_btn = QPushButton(tr('Export…'))
        row1.addWidget(self.save_btn)
        row1.addWidget(self.import_btn)
        row1.addWidget(self.export_btn)
        root.addLayout(row1)

        row2 = QHBoxLayout()
        self.apply_btn = QPushButton(tr('Apply Brand Kit'))
        self.apply_btn.setObjectName('primary')
        self.delete_btn = QPushButton(tr('Delete'))
        self.close_btn = QPushButton(tr('Close'))
        row2.addWidget(self.apply_btn, 1)
        row2.addWidget(self.delete_btn)
        row2.addWidget(self.close_btn)
        root.addLayout(row2)

        self.save_btn.clicked.connect(self._save_current)
        self.import_btn.clicked.connect(self._import_kit)
        self.export_btn.clicked.connect(self._export_kit)
        self.apply_btn.clicked.connect(self._apply_selected)
        self.delete_btn.clicked.connect(self._delete_selected)
        self.close_btn.clicked.connect(self.accept)
        self.refresh()

    def refresh(self):
        self._kits = list_brand_kits()
        self.list_widget.clear()
        for path, kit in self._kits:
            summary = f'{kit.name}  ·  {kit.font_family} {kit.font_size}px  ·  {kit.canvas_width}×{kit.canvas_height}'
            item = QListWidgetItem(summary)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self.list_widget.addItem(item)
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)

    def _selected(self):
        row = self.list_widget.currentRow()
        return self._kits[row] if 0 <= row < len(self._kits) else (None, None)

    def _save_current(self):
        name, ok = QInputDialog.getText(self, tr('Save Brand Kit'), tr('Brand Kit name:'), text=self.owner.project.name)
        if not ok or not name.strip():
            return
        try:
            kit = capture_brand_kit_from_project(self.owner.project, name.strip())
            save_brand_kit(kit)
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, tr('Save Brand Kit'), tr_error(exc))

    def _import_kit(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Import Brand Kit'), '', 'Brand Kit (*.ccbrand.json)')
        if not path:
            return
        try:
            kit = load_brand_kit(Path(path))
            save_brand_kit(kit)
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, tr('Import Brand Kit'), tr_error(exc))

    def _export_kit(self):
        _p, kit = self._selected()
        if kit is None:
            return
        dest, _ = QFileDialog.getSaveFileName(self, tr('Export Brand Kit'), f'{kit.name}.ccbrand.json', 'Brand Kit (*.ccbrand.json)')
        if dest:
            Path(dest).write_text(__import__('json').dumps(kit.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')

    def _apply_selected(self):
        _p, kit = self._selected()
        if kit is None:
            return
        apply_canvas = self.apply_canvas_chk.isChecked()
        if kit.lut_path:
            cube = self.owner._check_look_lut(kit.lut_path)
            if cube is None:
                return
        revision = self.owner.editor.revision
        self.owner.edit(lambda: apply_brand_kit_to_editor(self.owner.editor, kit, apply_canvas=apply_canvas))
        if self.owner.editor.revision == revision:
            return
        if kit.lut_path and cube.look_domain == 'unknown':
            from .lut_contract import LOOK_NOTICE
            self.owner.statusBar().showMessage(tr(LOOK_NOTICE), 15000)
            return
        self.owner.statusBar().showMessage(tr('Applied Brand Kit "{name}".', name=kit.name), 5000)

    def _delete_selected(self):
        path, _kit = self._selected()
        if path is not None and path.is_file():
            path.unlink(missing_ok=True)
            self.refresh()


def open_brand_kit_dialog(window):
    dlg = BrandKitDialog(window)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
