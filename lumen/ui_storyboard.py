"""Storyboard Contact Sheet & Shot List Export Dialog."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSpinBox, QVBoxLayout,
)

from .i18n import tr, tr_error
from .storyboard_export import (
    export_shot_list_csv, export_storyboard_html, export_storyboard_png,
)


class StoryboardExportDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Storyboard Contact Sheet & Shot List'))
        self.resize(460, 230)

        root = QVBoxLayout(self)
        root.setSpacing(8)
        info = QLabel(tr('Generate a visual Storyboard Contact Sheet (PNG image or printable HTML) or structured Shot List CSV from all active video clips, timecodes & timeline markers.'))
        info.setWordWrap(True)
        info.setStyleSheet('color: #A4ACC4; font-size: 8.8pt;')
        root.addWidget(info)

        form = QFormLayout()
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 6)
        self.cols_spin.setValue(4)
        form.addRow(tr('PNG columns per row'), self.cols_spin)
        root.addLayout(form)

        row = QHBoxLayout()
        btn_png = QPushButton(tr('Export PNG Sheet…'))
        btn_png.clicked.connect(self._export_png)
        btn_html = QPushButton(tr('Export Printable HTML…'))
        btn_html.clicked.connect(self._export_html)
        btn_csv = QPushButton(tr('Export Shot List CSV…'))
        btn_csv.clicked.connect(self._export_csv)
        for b in (btn_png, btn_html, btn_csv):
            row.addWidget(b, 1)
        root.addLayout(row)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.reject)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

    def _export_png(self):
        dest, _ = QFileDialog.getSaveFileName(self, tr('Save Storyboard PNG'), 'storyboard.png', 'PNG (*.png)')
        if not dest:
            return
        try:
            out, n = export_storyboard_png(self._window.project, dest, columns=int(self.cols_spin.value()))
            QMessageBox.information(self, self.windowTitle(), tr('Exported {count} shots to:\n{path}', count=n, path=str(out)))
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _export_html(self):
        dest, _ = QFileDialog.getSaveFileName(self, tr('Save Printable Storyboard HTML'), 'storyboard.html', 'HTML (*.html)')
        if not dest:
            return
        try:
            out, n = export_storyboard_html(self._window.project, dest)
            QMessageBox.information(self, self.windowTitle(), tr('Exported {count} shots to:\n{path}', count=n, path=str(out)))
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _export_csv(self):
        dest, _ = QFileDialog.getSaveFileName(self, tr('Save Shot List CSV'), 'shot_list.csv', 'CSV (*.csv)')
        if not dest:
            return
        try:
            out, n = export_shot_list_csv(self._window.project, dest)
            QMessageBox.information(self, self.windowTitle(), tr('Exported {count} shots to:\n{path}', count=n, path=str(out)))
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))


def open_storyboard_dialog(window):
    dlg = StoryboardExportDialog(window)
    dlg.exec()
