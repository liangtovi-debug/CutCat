"""Guided FFmpeg Environment Check & Setup Dialog (zero-friction onboarding)."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .ffmpeg_setup import (
    _MACOS, inspect_ffmpeg_environment, install_ffmpeg_via_winget,
    save_custom_ffmpeg_paths, winget_available,
)
from .i18n import tr, tr_error


class FFmpegSetupDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.setWindowTitle(tr('FFmpeg Environment & Guided Setup'))
        self.resize(620, 340)
        root = QVBoxLayout(self)

        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet('padding: 8px 10px; border-radius: 7px; font-weight: 600;')
        root.addWidget(self.banner)

        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setStyleSheet('color: #9DA4BC; font-size: 8.5pt;')
        root.addWidget(self.details)

        form = QFormLayout()
        self.ffmpeg_edit = QLineEdit()
        self.ffprobe_edit = QLineEdit()
        r1 = QHBoxLayout()
        r1.addWidget(self.ffmpeg_edit, 1)
        b1 = QPushButton(tr('Browse…'))
        b1.clicked.connect(lambda: self._browse(self.ffmpeg_edit, 'ffmpeg'))
        r1.addWidget(b1)
        r2 = QHBoxLayout()
        r2.addWidget(self.ffprobe_edit, 1)
        b2 = QPushButton(tr('Browse…'))
        b2.clicked.connect(lambda: self._browse(self.ffprobe_edit, 'ffprobe'))
        r2.addWidget(b2)
        form.addRow('ffmpeg', r1)
        form.addRow('ffprobe', r2)
        root.addLayout(form)

        row = QHBoxLayout()
        self.save_btn = QPushButton(tr('Save custom paths'))
        self.winget_btn = QPushButton(tr('Install FFmpeg via Winget…'))
        self.winget_btn.setEnabled(winget_available())
        self.winget_btn.setHidden(_MACOS)
        self.recheck_btn = QPushButton(tr('Re-check'))
        self.close_btn = QPushButton(tr('Close'))
        for b in (self.save_btn, self.winget_btn, self.recheck_btn, self.close_btn):
            row.addWidget(b)
        root.addLayout(row)

        self.save_btn.clicked.connect(self._save_paths)
        self.winget_btn.clicked.connect(self._run_winget)
        self.recheck_btn.clicked.connect(self.refresh)
        self.close_btn.clicked.connect(self.accept)
        self.refresh()

    def refresh(self):
        st = inspect_ffmpeg_environment()
        self.ffmpeg_edit.setText(st.ffmpeg_path)
        self.ffprobe_edit.setText(st.ffprobe_path)
        if st.available:
            self.banner.setText(tr('✓ FFmpeg Ready · {version}', version=st.version_line or 'OK'))
            self.banner.setStyleSheet('background: #102B24; color: #5EEAD4; border: 1px solid #1E5A4C; padding: 8px 10px; border-radius: 7px; font-weight: 600;')
            caps = [
                f'H.264: {"✓" if st.has_x264 else "—"}',
                f'HEVC: {"✓" if st.has_x265 else "—"}',
                f'ProRes 10-bit: {"✓" if st.has_prores else "—"}',
                f'Rubberband: {"✓" if st.has_rubberband else "—"}',
                f'VidStab: {"✓" if st.has_vidstab else "—"}',
            ]
            self.details.setText('  ·  '.join(caps))
        else:
            self.banner.setText(tr('FFmpeg or ffprobe is unavailable') if _MACOS else
                                tr('⚠ FFmpeg / ffprobe not detected on PATH'))
            self.banner.setStyleSheet('background: #2C1D12; color: #FBBF24; border: 1px solid #6B451B; padding: 8px 10px; border-radius: 7px; font-weight: 600;')
            if _MACOS:
                self.details.setText(tr('Choose the ffmpeg and ffprobe executables below, or install ffmpeg@7 with Homebrew and click Re-check.'))
                return
            self.details.setText(tr('Locate existing ffmpeg.exe & ffprobe.exe below, or click "Install FFmpeg via Winget…" to install automatically on Windows.'))

    def _browse(self, edit: QLineEdit, name: str):
        file_filter = tr('All files (*)') if _MACOS else 'Executable (*.exe);;All files (*)'
        path, _ = QFileDialog.getOpenFileName(self, tr('Locate {name}', name=name), edit.text(), file_filter)
        if path:
            edit.setText(path)
            sibling = Path(path).with_name(('ffprobe' if name == 'ffmpeg' else 'ffmpeg') + Path(path).suffix)
            other = self.ffprobe_edit if name == 'ffmpeg' else self.ffmpeg_edit
            if sibling.is_file() and not other.text().strip():
                other.setText(str(sibling))

    def _save_paths(self):
        try:
            save_custom_ffmpeg_paths(self.ffmpeg_edit.text().strip(), self.ffprobe_edit.text().strip())
            self.refresh()
            self.owner.statusBar().showMessage(tr('Saved custom FFmpeg paths.'), 4000)
        except Exception as exc:
            QMessageBox.warning(self, tr('FFmpeg Environment & Guided Setup'), tr_error(exc))

    def _run_winget(self):
        if self.owner.jobs or self.owner.closing:
            return
        if QMessageBox.question(
            self,
            tr('Install FFmpeg via Winget'),
            tr('Run Windows Package Manager (winget install Gyan.FFmpeg) to install FFmpeg and ffprobe?'),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        self.owner.start_job(
            tr('Installing FFmpeg via Winget…'),
            lambda cancel, _progress: install_ffmpeg_via_winget(cancel=cancel),
            lambda _res: self.refresh(),
            'ffmpeg_setup',
        )


def open_ffmpeg_setup(window):
    dlg = FFmpegSetupDialog(window)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
