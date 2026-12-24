"""Timeline Voiceover Recorder dialog: countdown, live dB meter, direct track insertion."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QProgressBar, QPushButton, QVBoxLayout,
)

from .i18n import tr
from .media import probe
from .ui_style import apply_ui_layout_tokens
from .voiceover import (
    TimelineVoiceoverRecorder, default_voiceover_path, list_audio_input_devices,
)


class VoiceoverDialog(QDialog):
    """Record microphone voiceover directly onto an audio track at the current playhead."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._recorder = TimelineVoiceoverRecorder(self)
        self._countdown = 0
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(1000)
        self._countdown_timer.timeout.connect(self._tick_countdown)

        self.setWindowTitle(tr('Timeline Voiceover Recorder'))
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(tr('Record 48 kHz WAV narration directly from your microphone and insert it onto an audio track at the current playhead (single Undo).'))
        intro.setWordWrap(True)
        intro.setProperty('secondaryText', True)
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(8)
        self.device_choice = QComboBox()
        self._devices = list_audio_input_devices()
        if self._devices:
            for name, dev in self._devices:
                self.device_choice.addItem(name, dev)
        else:
            self.device_choice.addItem(tr('No microphone detected'), None)
        form.addRow(tr('Microphone input'), self.device_choice)

        self.track_choice = QComboBox()
        for idx, tid in enumerate(window.project.audio_tracks, 1):
            self.track_choice.addItem(f'{tr("Audio")} A{idx}', tid)
        form.addRow(tr('Target audio track'), self.track_choice)

        self.countdown_check = QCheckBox(tr('3-second countdown before recording'))
        self.countdown_check.setChecked(True)
        form.addRow('', self.countdown_check)
        layout.addLayout(form)

        self.status_label = QLabel(tr('Ready at frame f{frame}.', frame=window.timeline.playhead))
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet('font-size: 11pt; font-weight: 600; color: #ECEEF5; padding: 4px;')
        layout.addWidget(self.status_label)

        self.meter_bar = QProgressBar()
        self.meter_bar.setRange(0, 100)
        self.meter_bar.setValue(0)
        self.meter_bar.setFormat(tr('Input level: -60 dB'))
        layout.addWidget(self.meter_bar)

        ctrl_row = QHBoxLayout()
        self.rec_btn = QPushButton(tr('Start Recording'))
        self.rec_btn.setObjectName('primary')
        self.rec_btn.setEnabled(bool(self._devices))
        self.rec_btn.clicked.connect(self._start_clicked)
        self.pause_btn = QPushButton(tr('Pause'))
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.stop_btn = QPushButton(tr('Stop & Insert on Timeline'))
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_and_insert)
        ctrl_row.addWidget(self.rec_btn)
        ctrl_row.addWidget(self.pause_btn)
        ctrl_row.addWidget(self.stop_btn)
        layout.addLayout(ctrl_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._recorder.level_changed.connect(self._on_level)
        self._recorder.elapsed_changed.connect(self._on_elapsed)
        self._recorder.error_occurred.connect(self._on_error)
        apply_ui_layout_tokens(self)

    def _on_level(self, db: float):
        pct = max(0, min(100, int(round((db + 60.0) / 60.0 * 100.0))))
        self.meter_bar.setValue(pct)
        self.meter_bar.setFormat(tr('Input level: {db:.1f} dB', db=db))

    def _on_elapsed(self, sec: float):
        state = tr('Paused') if self._recorder.is_paused else tr('Recording')
        self.status_label.setText(f'● {state} · {sec:05.1f}s')

    def _on_error(self, message: str):
        QMessageBox.warning(self, tr('Voiceover recording error'), message)
        self.rec_btn.setEnabled(bool(self._devices))
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

    def _start_clicked(self):
        self.rec_btn.setEnabled(False)
        if self.countdown_check.isChecked():
            self._countdown = 3
            self.status_label.setText(tr('Starting in {sec}…', sec=self._countdown))
            self._countdown_timer.start()
        else:
            self._begin_capture()

    def _tick_countdown(self):
        self._countdown -= 1
        if self._countdown > 0:
            self.status_label.setText(tr('Starting in {sec}…', sec=self._countdown))
        else:
            self._countdown_timer.stop()
            self._begin_capture()

    def _begin_capture(self):
        dev = self.device_choice.currentData()
        if self._recorder.start(dev):
            self.pause_btn.setEnabled(True)
            self.stop_btn.setEnabled(True)
            self.status_label.setText(f'● {tr("Recording")} · 00.0s')
        else:
            self.rec_btn.setEnabled(bool(self._devices))

    def _toggle_pause(self):
        if self._recorder.is_paused:
            self._recorder.resume()
            self.pause_btn.setText(tr('Pause'))
        else:
            self._recorder.pause()
            self.pause_btn.setText(tr('Resume'))

    def _stop_and_insert(self):
        win = self._window
        base_dir = (win.project_path.parent / 'voiceovers') if win.project_path else (Path.home() / '.cutcat' / 'voiceovers')
        out_path = default_voiceover_path(base_dir)
        saved = self._recorder.stop_and_save(out_path)
        if saved is None:
            QMessageBox.information(self, tr('Recording too short'), tr('No audio was captured. Record at least 0.2 seconds and try again.'))
            self.rec_btn.setEnabled(bool(self._devices))
            self.pause_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)
            return
        try:
            media = probe(saved)
        except Exception as exc:
            QMessageBox.warning(self, tr('Import voiceover failed'), str(exc))
            return
        target_track = self.track_choice.currentData()
        start_frame = int(win.timeline.playhead)
        def _insert():
            added = win.editor.add_media(media)
            dur = max(1, win.project.media_frames(added))
            track = target_track if target_track in win.project.audio_tracks else win.project.audio_tracks[0]
            # Avoid colliding with existing clips on target track by picking a free audio track or shifting end
            occupied = any(c.track == track and c.start < start_frame + dur and start_frame < c.end for c in win.project.clips)
            if occupied:
                free = next((t for t in win.project.audio_tracks
                             if not any(c.track == t and c.start < start_frame + dur and start_frame < c.end for c in win.project.clips)), None)
                track = free if free is not None else win.editor.add_audio_track()
            return win.editor.add_clip(added.id, track, start_frame)
        win.edit(_insert)
        win.statusBar().showMessage(tr('Voiceover recorded and inserted: {name}', name=saved.name), 5000)
        self.accept()

    def reject(self):
        self._countdown_timer.stop()
        self._recorder.abort()
        super().reject()


def open_voiceover_dialog(window):
    dlg = VoiceoverDialog(window)
    dlg.exec()
    dlg.deleteLater()
