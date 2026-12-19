"""Track mixer dialog built on the project's existing gain transaction model."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget

from .i18n import tr


class AudioMixerDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle(tr('Mixer'))
        self.setModal(False)
        self.resize(480, 560)
        self._closed = False
        self._initial_tracks = {}
        self._draft_tracks = {}
        self._track_sliders = {}
        self._build()
        self._refresh()

    def _build(self):
        layout = QVBoxLayout(self)
        self.scope = QLabel(tr('Track mixer · base gain before the final stereo mix. Preview and export use the same audio graph.'))
        self.scope.setWordWrap(True)
        layout.addWidget(self.scope)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        content = QWidget(); self.body = QVBoxLayout(content)
        self.master = QDoubleSpinBox(); self.master.setRange(-96, 24); self.master.setDecimals(1); self.master.setSuffix(' dB'); self.master.setSingleStep(.5)
        self.master.setAccessibleName(tr('Master output gain'))
        form = QFormLayout(); form.addRow(tr('Master output gain'), self.master)
        self.body.addLayout(form)
        self.track_hint = QLabel(tr('Each audio-track fader applies one atomic base-gain change to every clip on that track. Clip fades and automation remain intact.'))
        self.track_hint.setWordWrap(True); self.body.addWidget(self.track_hint)
        self.body.addStretch()
        scroll.setWidget(content); layout.addWidget(scroll, 1)
        row = QHBoxLayout()
        self.apply_button = QPushButton(tr('Apply')); self.cancel_button = QPushButton(tr('Cancel'))
        row.addWidget(self.apply_button); row.addWidget(self.cancel_button); layout.addLayout(row)
        self.apply_button.clicked.connect(self.apply_settings)
        self.cancel_button.clicked.connect(self.reject)
        self.timer = QTimer(self); self.timer.setInterval(200); self.timer.timeout.connect(self._refresh); self.timer.start()
        self.finished.connect(self._finish)

    def _refresh(self):
        if self._closed or self.window.closing:
            return
        project = self.window.project
        if not self._track_sliders:
            self.master.setValue(project.master_gain_db)
            for track in project.audio_tracks:
                clips = [c for c in project.clips if c.track == track]
                initial = (sum(c.gain_db for c in clips) / len(clips)) if clips else 0.0
                self._initial_tracks[track] = initial
                self._draft_tracks[track] = initial
                label = QLabel(tr('Audio track {track}', track=track + 1))
                slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(-960, 240); slider.setValue(round(initial * 10)); slider.setObjectName(f'mixerTrack{track}')
                slider.setToolTip(tr('Track gain · dB'))
                slider.valueChanged.connect(lambda value, tid=track: self._track_changed(tid, value / 10.0))
                value_label = QLabel(f'{initial:.1f} dB'); value_label.setMinimumWidth(58)
                row = QHBoxLayout(); row.addWidget(slider, 1); row.addWidget(value_label)
                self.body.insertLayout(self.body.count() - 1, row)
                self.body.insertWidget(self.body.count() - 1, label)
                self._track_sliders[track] = (slider, value_label)
        else:
            self.master.blockSignals(True); self.master.setValue(project.master_gain_db); self.master.blockSignals(False)
        self.apply_button.setEnabled(not bool(self.window.jobs))

    def _track_changed(self, track, value):
        self._draft_tracks[track] = float(value)
        self._track_sliders[track][1].setText(f'{value:.1f} dB')

    def apply_settings(self):
        if self.window.jobs:
            return
        updates = {}
        for track, initial in self._initial_tracks.items():
            delta = self._draft_tracks[track] - initial
            if abs(delta) < 1e-9:
                continue
            for clip in self.window.project.clips:
                if clip.track == track:
                    updates[clip.id] = {'gain_db': max(-96.0, min(24.0, clip.gain_db + delta))}
        if updates:
            self.window.edit(lambda: self.window.editor.update_clips_batch(updates))
        if abs(self.master.value() - self.window.project.master_gain_db) > 1e-9:
            self.window.edit(lambda: self.window.editor.set_master_gain(self.master.value()))
        self.accept()

    def _finish(self, *_):
        self._closed = True
        self.timer.stop()


def open_mixer(window):
    dialog = getattr(window, 'mixer_dialog', None)
    if dialog is not None and not dialog._closed:
        dialog.show(); dialog.raise_(); dialog.activateWindow(); dialog._refresh(); return dialog
    dialog = AudioMixerDialog(window)
    window.mixer_dialog = dialog
    dialog.show()
    return dialog

