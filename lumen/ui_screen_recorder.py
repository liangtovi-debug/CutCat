"""Built-in Offline Desktop Screen & Microphone Recorder Dialog."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSpinBox, QVBoxLayout,
)

from .i18n import tr, tr_error
from .media import probe
from .screen_recorder import (
    ScreenCaptureConfig, ScreenRecorderSession, list_capture_audio_devices,
)


class ScreenRecorderDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._session: ScreenRecorderSession | None = None
        self._elapsed = 0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        self.setWindowTitle(tr('Built-in Screen & Microphone Recorder'))
        self.resize(450, 250)

        root = QVBoxLayout(self)
        root.setSpacing(8)
        root.addWidget(QLabel(tr('Record your desktop screen + optional microphone offline via FFmpeg and automatically import the captured MP4 into your Media Bin & timeline.')))

        form = QFormLayout()
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(10, 60)
        self.fps_spin.setValue(30)
        self.fps_spin.setSuffix(' fps')
        form.addRow(tr('Capture frame rate'), self.fps_spin)

        self.mic_combo = QComboBox()
        self.mic_combo.addItem(tr('No microphone (screen only)'), '')
        try:
            for dev in list_capture_audio_devices():
                self.mic_combo.addItem(dev, dev)
        except Exception:
            pass
        form.addRow(tr('Microphone input'), self.mic_combo)
        root.addLayout(form)

        self.status_label = QLabel(tr('Ready to record.'))
        self.status_label.setStyleSheet('color: #8CF5DC; font-weight: 600;')
        root.addWidget(self.status_label)

        row = QHBoxLayout()
        self.start_btn = QPushButton(tr('● Start Recording'))
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton(tr('■ Stop & Import'))
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.reject)
        row.addWidget(self.start_btn, 1)
        row.addWidget(self.stop_btn, 1)
        row.addWidget(close_btn)
        root.addLayout(row)

    def _tick(self):
        self._elapsed += 1
        m, s = divmod(self._elapsed, 60)
        self.status_label.setText(tr('Recording… {mm:02d}:{ss:02d}', mm=m, ss=s))

    def _start(self):
        out_dir = Path(tempfile.gettempdir()) / 'cutcat_recordings'
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_mp4 = out_dir / f'screen_{stamp}.mp4'
        cfg = ScreenCaptureConfig(
            output_mp4=out_mp4,
            fps=int(self.fps_spin.value()),
            audio_device=str(self.mic_combo.currentData() or ''),
        )
        try:
            self._session = ScreenRecorderSession(cfg)
            self._session.start()
            self._elapsed = 0
            self._timer.start()
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText(tr('Recording… 00:00'))
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _stop(self):
        self._timer.stop()
        if self._session is None:
            return
        try:
            out_path = self._session.stop()
            self._session = None
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            if out_path.is_file() and out_path.stat().st_size > 1000:
                m_new = probe(out_path)
                def _commit():
                    added = self._window.editor.add_media(m_new)
                    return self._window.editor.add_clip(added.id, self._window.project.video_tracks[0], int(self._window.timeline.playhead))
                self._window.edit(_commit)
                self._window.statusBar().showMessage(tr('Screen recording imported onto timeline: {name}', name=out_path.name), 5000)
                self.accept()
            else:
                self.status_label.setText(tr('Recording stopped (no video captured).'))
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def closeEvent(self, event):
        self._timer.stop()
        if self._session is not None and self._session.is_recording:
            self._session.stop()
        super().closeEvent(event)


def open_screen_recorder_dialog(window):
    dlg = ScreenRecorderDialog(window)
    dlg.exec()
