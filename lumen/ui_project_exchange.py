"""P1 Cross-Platform Project Exchange Dialog (File -> Export -> Project Exchange Package)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QTextEdit, QVBoxLayout,
)

from .i18n import tr
from .project_exchange import ExchangeOptions, ExchangeResult, export_project_exchange_package
from .ui_style import apply_ui_layout_tokens


class ProjectExchangeDialog(QDialog):
    """One-click cross-platform project exchange package exporter with compatibility report."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.last_result: ExchangeResult | None = None

        self.setWindowTitle(tr('Export Project Exchange Package'))
        self.resize(740, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        intro = QLabel(tr(
            'Export a versioned cross-software project exchange folder in one click: public FCPXML 1.10, '
            'standard interchange XML (xmeml v5), CMX 3600 EDL, OpenTimelineIO (.otio), open media handoff bundle, '
            'and a per-clip/effect compatibility report. Original media and prior exports are never overwritten.'
        ))
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(tr('Lightweight Reference Package (link original media)'), 'reference')
        self.mode_combo.addItem(tr('Portable Media Bundle (copy media + SHA-256 manifest)'), 'portable_bundle')
        form.addRow(tr('Package Mode'), self.mode_combo)

        fmt_row1 = QHBoxLayout()
        self.chk_fcpxml = QCheckBox(tr('FCPXML 1.10')); self.chk_fcpxml.setChecked(True)
        self.chk_xmeml = QCheckBox(tr('Standard XML (xmeml v5)')); self.chk_xmeml.setChecked(True)
        self.chk_edl = QCheckBox(tr('CMX 3600 EDL')); self.chk_edl.setChecked(True)
        fmt_row1.addWidget(self.chk_fcpxml); fmt_row1.addWidget(self.chk_xmeml); fmt_row1.addWidget(self.chk_edl)
        form.addRow(tr('Timeline Formats'), fmt_row1)

        fmt_row2 = QHBoxLayout()
        self.chk_otio = QCheckBox(tr('OpenTimelineIO (.otio)')); self.chk_otio.setChecked(True)
        self.chk_handoff = QCheckBox(tr('Media Handoff Bundle (SRT + JSON + CSV)')); self.chk_handoff.setChecked(True)
        fmt_row2.addWidget(self.chk_otio); fmt_row2.addWidget(self.chk_handoff)
        form.addRow(tr('Open Handoff'), fmt_row2)

        self.chk_prerender = QCheckBox(tr('Pre-render unmappable Live FX / Beauty / Mask clips as standalone plates'))
        self.chk_prerender.setChecked(False)
        form.addRow(tr('Complex Effects'), self.chk_prerender)
        root.addLayout(form)

        act = QHBoxLayout()
        self.btn_export = QPushButton(tr('Choose Folder & Export Project Exchange Package…'))
        self.btn_export.setObjectName('primary')
        self.btn_export.clicked.connect(self._run_export)
        self.btn_open_dir = QPushButton(tr('Open Export Folder'))
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_export_folder)
        act.addWidget(self.btn_export, 2)
        act.addWidget(self.btn_open_dir, 1)
        root.addLayout(act)

        self.report_view = QTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setPlaceholderText(tr('Export summary & compatibility report will appear here (generated files, editable items, pre-rendered plates, unsupported effects, missing media).'))
        root.addWidget(self.report_view, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        apply_ui_layout_tokens(self)

    def _collect_options(self) -> ExchangeOptions:
        return ExchangeOptions(
            mode=str(self.mode_combo.currentData() or 'reference'),
            include_fcpxml=self.chk_fcpxml.isChecked(),
            include_xmeml=self.chk_xmeml.isChecked(),
            include_edl=self.chk_edl.isChecked(),
            include_otio=self.chk_otio.isChecked(),
            include_handoff_bundle=self.chk_handoff.isChecked(),
            prerender_complex_clips=self.chk_prerender.isChecked(),
        )

    def export_to_folder(self, folder: str | Path) -> ExchangeResult | None:
        try:
            res = export_project_exchange_package(self._window.project, folder, self._collect_options())
        except Exception as exc:
            QMessageBox.warning(self, tr('Export Project Exchange Package'), str(exc))
            return None
        self.last_result = res
        self.btn_open_dir.setEnabled(True)
        self.report_view.setPlainText(res.report_md.read_text(encoding='utf-8'))
        self.status_lbl.setText(tr(
            'Exported exchange package v{ver:03d} ({files} files, {unsup} degraded, {miss} missing media) -> {path}',
            ver=res.version,
            files=len(res.generated_files),
            unsup=len(res.unsupported_items),
            miss=len(res.missing_media),
            path=str(res.package_dir),
        ))
        return res

    def _run_export(self):
        start_dir = str(Path(self._window.project_path).parent) if getattr(self._window, 'project_path', None) else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, tr('Choose Folder for Project Exchange Package'), start_dir)
        if not folder:
            return
        self.export_to_folder(folder)

    def _open_export_folder(self):
        if self.last_result is not None and self.last_result.package_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_result.package_dir)))


def open_project_exchange_dialog(window) -> None:
    dlg = ProjectExchangeDialog(window)
    dlg.exec()
