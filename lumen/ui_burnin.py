"""Review Delivery Burn-In Dialog (Timecode, Watermark Text & Logo PNG)."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

from .burnin import BurnInSettings, export_review_with_burnin
from .i18n import tr


class BurnInExportDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Review Export with Timecode & Watermark Burn-In'))
        self.resize(500, 340)

        root = QVBoxLayout(self)
        root.setSpacing(8)
        intro = QLabel(tr('Export a review MP4 with frame-accurate HH:MM:SS:FF timecode burn-in, project label, semi-transparent text watermark or transparent PNG logo.'))
        intro.setWordWrap(True)
        intro.setStyleSheet('color: #A4ACC4; font-size: 8.8pt;')
        root.addWidget(intro)

        form = QFormLayout()
        self.tc_check = QCheckBox(tr('Burn in frame-accurate timecode'))
        self.tc_check.setChecked(True)
        form.addRow(self.tc_check)

        self.tc_pos = QComboBox()
        for key, label in (
            ('bottom_right', tr('Bottom Right')),
            ('bottom_left', tr('Bottom Left')),
            ('top_right', tr('Top Right')),
            ('top_left', tr('Top Left')),
            ('top_center', tr('Top Center')),
        ):
            self.tc_pos.addItem(label, key)
        form.addRow(tr('Timecode position'), self.tc_pos)

        self.proj_check = QCheckBox(tr('Burn in project title badge'))
        self.proj_check.setChecked(True)
        form.addRow(self.proj_check)

        self.wm_edit = QLineEdit()
        self.wm_edit.setPlaceholderText(tr('Optional reviewer watermark (e.g. CONFIDENTIAL · DRAFT v1)'))
        form.addRow(tr('Watermark text'), self.wm_edit)

        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(0.45)
        form.addRow(tr('Watermark / logo opacity'), self.opacity_spin)

        logo_row = QHBoxLayout()
        self.logo_edit = QLineEdit()
        self.logo_edit.setPlaceholderText(tr('Optional transparent PNG logo…'))
        browse_logo = QPushButton(tr('Browse…'))
        browse_logo.clicked.connect(self._browse_logo)
        logo_row.addWidget(self.logo_edit, 1)
        logo_row.addWidget(browse_logo)
        form.addRow(tr('Overlay PNG logo'), logo_row)

        root.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.export_btn = QPushButton(tr('Export Review MP4…'))
        self.export_btn.clicked.connect(self._export)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.reject)
        btns.addWidget(self.export_btn)
        btns.addWidget(close_btn)
        root.addLayout(btns)

    def _browse_logo(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Select PNG Logo'), '', tr('PNG Images (*.png)'))
        if p:
            self.logo_edit.setText(p)

    def _export(self):
        if not self._window.project.clips:
            QMessageBox.information(self, self.windowTitle(), tr('Add at least one clip to the timeline first.'))
            return
        dest, _ = QFileDialog.getSaveFileName(self, tr('Save Review MP4'), 'review_burnin.mp4', 'MP4 (*.mp4)')
        if not dest:
            return
        settings = BurnInSettings(
            show_timecode=self.tc_check.isChecked(),
            timecode_position=str(self.tc_pos.currentData() or 'bottom_right'),
            watermark_text=self.wm_edit.text(),
            watermark_opacity=float(self.opacity_spin.value()),
            logo_png_path=self.logo_edit.text().strip(),
            show_project_name=self.proj_check.isChecked(),
        )
        snap = deepcopy(self._window.project)
        self.accept()

        def work(progress, cancel):
            return export_review_with_burnin(snap, dest, settings, cancel=cancel, progress=progress)

        def done(path):
            QMessageBox.information(self._window, tr('Review export complete'), tr('Review MP4 with burn-in saved:\n{path}', path=str(path)))

        self._window.run_job(tr('Exporting review MP4 with burn-in…'), work, done)


def open_burnin_export_dialog(window):
    dlg = BurnInExportDialog(window)
    dlg.exec()
