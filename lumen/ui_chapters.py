"""Video Chapters Export dialog (timestamp list copy, TXT/SRT export & lossless MP4 chapter embedding)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QLabel, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from .chapters import (
    build_chapters_from_markers, chapters_to_plain_text, chapters_to_srt,
    embed_chapters_into_mp4,
)
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


class ChaptersDialog(QDialog):
    """Inspect, copy, export (.txt/.srt), or losslessly embed timeline markers as video chapters."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Export Video Chapters (Timestamps & MP4 Metadata)'))
        self.setMinimumSize(500, 380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(tr('Convert timeline markers into standard 00:00 chapter timestamps for video platforms, SRT chapter tracks, or lossless embedded MP4 chapters.'))
        intro.setWordWrap(True)
        intro.setProperty('secondaryText', True)
        layout.addWidget(intro)

        self.intro_zero_check = QCheckBox(tr('Auto-insert "00:00 Intro" if first marker starts after 00:00'))
        self.intro_zero_check.setChecked(True)
        self.intro_zero_check.toggled.connect(self._refresh)
        layout.addWidget(self.intro_zero_check)

        self.preview_box = QPlainTextEdit()
        self.preview_box.setReadOnly(True)
        self.preview_box.setPlaceholderText(tr('No timeline markers yet. Press M on the timeline to add chapter markers.'))
        layout.addWidget(self.preview_box, 1)

        action_row = QHBoxLayout()
        self.copy_btn = QPushButton(tr('Copy Timestamps'))
        self.copy_btn.setObjectName('primary')
        self.copy_btn.clicked.connect(self._copy)
        self.txt_btn = QPushButton(tr('Export .txt…'))
        self.txt_btn.clicked.connect(self._export_txt)
        self.srt_btn = QPushButton(tr('Export .srt…'))
        self.srt_btn.clicked.connect(self._export_srt)
        self.mp4_btn = QPushButton(tr('Embed into MP4…'))
        self.mp4_btn.clicked.connect(self._embed_mp4)
        for btn in (self.copy_btn, self.txt_btn, self.srt_btn, self.mp4_btn):
            action_row.addWidget(btn)
        layout.addLayout(action_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._chapters = []
        self._refresh()
        apply_ui_layout_tokens(self)

    def _refresh(self):
        self._chapters = build_chapters_from_markers(
            self._window.project,
            include_intro_at_zero=bool(self.intro_zero_check.isChecked()),
        )
        self.preview_box.setPlainText(chapters_to_plain_text(self._chapters))
        has_any = bool(self._chapters)
        for btn in (self.copy_btn, self.txt_btn, self.srt_btn, self.mp4_btn):
            btn.setEnabled(has_any)

    def _copy(self):
        text = self.preview_box.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self._window.statusBar().showMessage(tr('Copied {count} chapters to clipboard.', count=len(self._chapters)), 3500)

    def _export_txt(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Export Chapters TXT'), str(Path.home() / 'chapters.txt'), tr('Text files (*.txt)'))
        if not path:
            return
        Path(path).write_text(self.preview_box.toPlainText() + '\n', encoding='utf-8')
        self._window.statusBar().showMessage(tr('Chapters exported to {path}', path=path), 4000)

    def _export_srt(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Export Chapters SRT'), str(Path.home() / 'chapters.srt'), tr('SubRip subtitles (*.srt)'))
        if not path:
            return
        total_sec = float(self._window.project.duration_frames) / max(1.0, float(self._window.project.fps))
        Path(path).write_text(chapters_to_srt(self._chapters, total_sec), encoding='utf-8')
        self._window.statusBar().showMessage(tr('Chapters exported to {path}', path=path), 4000)

    def _embed_mp4(self):
        src, _ = QFileDialog.getOpenFileName(self, tr('Select exported MP4 video'), str(Path.home()), tr('MP4 video (*.mp4)'))
        if not src:
            return
        dst, _ = QFileDialog.getSaveFileName(self, tr('Save MP4 with embedded chapters'), str(Path(src).with_stem(Path(src).stem + '_chapters')), tr('MP4 video (*.mp4)'))
        if not dst:
            return
        total_sec = float(self._window.project.duration_frames) / max(1.0, float(self._window.project.fps))
        try:
            out = embed_chapters_into_mp4(src, dst, self._chapters, total_sec)
            QMessageBox.information(self, tr('Chapters embedded'), tr('Embedded {count} chapters into:\n{path}', count=len(self._chapters), path=out))
        except Exception as exc:
            QMessageBox.warning(self, tr('Chapter embedding failed'), str(exc))


def open_chapters_dialog(window):
    dlg = ChaptersDialog(window)
    dlg.exec()
    dlg.deleteLater()
