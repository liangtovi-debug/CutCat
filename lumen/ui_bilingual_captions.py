"""Bilingual Dual-Language Subtitles Dialog (Stacked / Dual-Layer Import, Split & Export)."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .bilingual_captions import (
    export_bilingual_srt, merge_bilingual_srt_into_editor,
    split_stacked_bilingual_to_dual_layers,
)
from .i18n import tr, tr_error


class BilingualCaptionsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Bilingual Dual-Language Subtitles'))
        self.resize(470, 260)

        root = QVBoxLayout(self)
        root.setSpacing(8)
        root.addWidget(QLabel(tr('Pair a second-language SRT with your timeline subtitles (stacked two-line or independent Layer 2), split existing stacked bilingual subtitles into dual layers, or export a clean bilingual SRT.')))

        form = QFormLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(tr('Stacked two-line subtitles (Primary + Secondary)'), 'stacked')
        self.mode_combo.addItem(tr('Independent Subtitle Layer 2'), 'layer2')
        form.addRow(tr('Import pairing mode'), self.mode_combo)
        root.addLayout(form)

        row = QHBoxLayout()
        btn_imp = QPushButton(tr('Pair Secondary SRT…'))
        btn_imp.clicked.connect(self._import_secondary)
        btn_split = QPushButton(tr('Split Stacked → 2 Layers'))
        btn_split.clicked.connect(self._split_layers)
        btn_exp = QPushButton(tr('Export Bilingual SRT…'))
        btn_exp.clicked.connect(self._export_srt)
        for b in (btn_imp, btn_split, btn_exp):
            row.addWidget(b, 1)
        root.addLayout(row)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

    def _import_secondary(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Select Secondary Language SRT'), '', tr('SubRip Subtitles (*.srt)'))
        if not p:
            return
        mode = str(self.mode_combo.currentData() or 'stacked')
        try:
            before = self._window.editor.revision
            count = merge_bilingual_srt_into_editor(self._window.editor, p, mode=mode)
            if self._window.editor.revision != before:
                self._window.changed()
            self._window.statusBar().showMessage(tr('Paired {count} secondary-language subtitle cues (single Undo).', count=count), 5000)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _split_layers(self):
        try:
            before = self._window.editor.revision
            count = split_stacked_bilingual_to_dual_layers(self._window.editor)
            if self._window.editor.revision != before:
                self._window.changed()
            self._window.statusBar().showMessage(tr('Split {count} stacked bilingual captions into Layer 0 & Layer 1.', count=count), 5000)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _export_srt(self):
        dest, _ = QFileDialog.getSaveFileName(self, tr('Export Bilingual SRT'), 'bilingual_subtitles.srt', tr('SubRip Subtitles (*.srt)'))
        if not dest:
            return
        try:
            out, count = export_bilingual_srt(self._window.project, dest)
            QMessageBox.information(self, self.windowTitle(), tr('Exported {count} bilingual subtitle blocks to:\n{path}', count=count, path=str(out)))
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))


def open_bilingual_captions_dialog(window):
    dlg = BilingualCaptionsDialog(window)
    dlg.exec()
