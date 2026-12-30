"""One-Click Multi-Platform Publish Kit Dialog (Video + 16:9 & 9:16 Covers + SRT + Chapters + Summary)."""
from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

from .i18n import tr
from .publish_kit_exporter import (
    PublishKitOptions, compose_cover_thumbnail, export_multiplatform_publish_kit,
)
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens


class PublishKitDialog(QDialog):
    """Export Master MP4 + 16:9/9:16 Hero Covers + SRT + Chapters + Publish Info in one click."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._hero_rgb = _sample_window_preview_rgb(window, 640, 360)

        self.setWindowTitle(tr('One-Click Multi-Platform Publish Kit'))
        self.resize(760, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(10)

        hint = QLabel(tr(
            'Export a complete ready-to-publish delivery bundle in one click: Master MP4, sharpest 16:9 & 9:16 titled Hero Covers, SRT Subtitles, Video Chapters & Publish Metadata.'
        ))
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.cover_preview = QLabel()
        self.cover_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cover_preview.setMinimumHeight(230)
        self.cover_preview.setStyleSheet('background: #07080D; border: 1px solid #262C3C; border-radius: 7px;')
        root.addWidget(self.cover_preview)

        form = QFormLayout()
        default_title = Path(window.project_path).stem if getattr(window, 'project_path', None) else tr('CutCat Studio Video')
        self.title_edit = QLineEdit(default_title)
        self.title_edit.textChanged.connect(self._refresh_cover_preview)
        self.tagline_edit = QLineEdit(tr('4K Master · CutCat Studio'))
        self.tagline_edit.textChanged.connect(self._refresh_cover_preview)
        form.addRow(tr('Cover Title'), self.title_edit)
        form.addRow(tr('Cover Tagline'), self.tagline_edit)
        root.addLayout(form)

        opts_row1 = QHBoxLayout()
        self.chk_mp4 = QCheckBox(tr('Master MP4 Video'))
        self.chk_mp4.setChecked(True)
        self.chk_cov16 = QCheckBox(tr('16:9 Cover PNG'))
        self.chk_cov16.setChecked(True)
        self.chk_cov9 = QCheckBox(tr('9:16 Vertical Cover PNG'))
        self.chk_cov9.setChecked(True)
        opts_row1.addWidget(self.chk_mp4)
        opts_row1.addWidget(self.chk_cov16)
        opts_row1.addWidget(self.chk_cov9)
        opts_row1.addStretch(1)
        root.addLayout(opts_row1)

        opts_row2 = QHBoxLayout()
        self.chk_srt = QCheckBox(tr('SRT Subtitles'))
        self.chk_srt.setChecked(True)
        self.chk_chap = QCheckBox(tr('Chapters Timestamps (.txt)'))
        self.chk_chap.setChecked(True)
        self.chk_md = QCheckBox(tr('Publish Summary (.md)'))
        self.chk_md.setChecked(True)
        opts_row2.addWidget(self.chk_srt)
        opts_row2.addWidget(self.chk_chap)
        opts_row2.addWidget(self.chk_md)
        opts_row2.addStretch(1)
        root.addLayout(opts_row2)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        action_row = QHBoxLayout()
        self.btn_export = QPushButton(tr('Choose Folder & Export Publish Kit…'))
        self.btn_export.clicked.connect(self._run_export)
        action_row.addWidget(self.btn_export, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        action_row.addWidget(btns)
        root.addLayout(action_row)

        self._refresh_cover_preview()
        apply_ui_layout_tokens(self)

    def _refresh_cover_preview(self):
        comp = compose_cover_thumbnail(
            self._hero_rgb, width=640, height=360,
            title=self.title_edit.text().strip() or 'CutCat Studio',
            tagline=self.tagline_edit.text().strip(),
        )
        self.cover_preview.setPixmap(
            _rgb_to_pixmap(comp).scaled(520, 224, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )

    def _run_export(self):
        if self.chk_mp4.isChecked() and self._window.project.duration_frames <= 0:
            QMessageBox.information(self, tr('Timeline is empty'), tr('Add at least one clip to the timeline before exporting.'))
            return
        folder = QFileDialog.getExistingDirectory(self, tr('Choose Folder for Publish Kit'), str(Path.home()))
        if not folder:
            return
        opts = PublishKitOptions(
            title=self.title_edit.text().strip() or 'CutCat_Studio',
            tagline=self.tagline_edit.text().strip(),
            export_video=self.chk_mp4.isChecked(),
            export_cover_16x9=self.chk_cov16.isChecked(),
            export_cover_9x16=self.chk_cov9.isChecked(),
            export_srt=self.chk_srt.isChecked(),
            export_chapters=self.chk_chap.isChecked(),
            export_summary_md=self.chk_md.isChecked(),
        )
        try:
            res = export_multiplatform_publish_kit(
                self._window.project, folder, opts, hero_rgb_override=self._hero_rgb,
            )
            self.status_lbl.setText(tr('Publish kit exported cleanly to: {path}', path=str(res.output_dir)))
        except Exception as exc:
            QMessageBox.warning(self, tr('One-Click Multi-Platform Publish Kit'), str(exc))


def open_publish_kit_dialog(window) -> None:
    dlg = PublishKitDialog(window)
    dlg.exec()
