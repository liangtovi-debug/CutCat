"""Track mixer dialog built on the project's existing gain transaction model."""
from __future__ import annotations

from dataclasses import replace
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout
from .i18n_widgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
                           QLabel, QPushButton, QScrollArea, QSlider, QWidget)

from .audio_bus import DEFAULT_STRIP, TARGETS, track_key
from .i18n import tr


class AudioMixerDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle(tr('Mixer'))
        self.setModal(False)
        self.resize(500, 720)
        self._closed = False
        self._stale = False
        self._initial_tracks = {}
        self._draft_tracks = {}
        self._track_sliders = {}
        self._strips = dict(window.project.audio_strips)
        self._original = self._mix_context()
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
        self._build_strips()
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

    def _build_strips(self):
        project = self.window.project
        self.channel = QComboBox()
        self.channel.setAccessibleName(tr('Mixer channel'))
        self._tracks = {}
        for tracks, title in ((project.audio_tracks, 'Audio track {track}'),
                              (project.video_tracks, 'Video {track} · embedded audio')):
            for i, tid in enumerate(tracks, 1):
                key = track_key(tid)
                self._tracks[key] = tid
                self.channel.addItem(tr(title, track=i), key)
        self.routing = QComboBox()
        for target, label in zip(TARGETS, ('Master bus', 'Dialogue bus', 'Music bus', 'Effects bus')):
            self.channel.addItem(tr(label), target)
            self.routing.addItem(tr(label), target)
        self.body.addWidget(self.channel)
        self.strip_panel = QWidget()
        controls = QFormLayout(self.strip_panel)
        controls.addRow(tr('Output bus'), self.routing)
        self.parameters = {}
        for field, title, low, high, suffix in (
            ('gain_db', 'Input trim', -96, 24, ' dB'),
            ('denoise_db', 'Speech denoise', 0, 30, ' dB'),
            ('pan', 'Stereo pan · L / R', -100, 100, ' %'),
            ('bass_db', 'Bass · 100 Hz', -18, 18, ' dB'),
            ('mid_db', 'Mid · 1 kHz', -18, 18, ' dB'),
            ('treble_db', 'Treble · 8 kHz', -18, 18, ' dB'),
            ('threshold_db', 'Compressor threshold', -48, 0, ' dB'),
            ('ratio', 'Ratio · 1 bypasses', 1, 20, '∶1'),
            ('ceiling_db', 'Peak ceiling', -24, 0, ' dB'),
        ):
            if field == 'ceiling_db':
                self.limiter = QCheckBox(tr('Enable peak limiter'))
                controls.addRow(self.limiter)
            spin = QDoubleSpinBox()
            spin.setDecimals(0 if field == 'pan' else 1)
            spin.setRange(low, high)
            spin.setSingleStep(1 if field == 'pan' else .5)
            spin.setSuffix(suffix)
            spin.setAccessibleName(tr(title))
            spin.valueChanged.connect(lambda v, name=field: self._stage(name, v / 100 if name == 'pan' else v))
            controls.addRow(tr(title), spin)
            self.parameters[field] = spin
        self.body.addWidget(self.strip_panel)
        reset = QPushButton(tr('Reset this channel'))
        reset.clicked.connect(self._reset_strip)
        controls.addRow(reset)
        self.channel.currentIndexChanged.connect(self._load_strip)
        self.routing.currentIndexChanged.connect(lambda: self._stage('output', self.routing.currentData()))
        self.limiter.toggled.connect(lambda enabled: self._stage('limiter', enabled))
        self.limiter.toggled.connect(self.parameters['ceiling_db'].setEnabled)
        self._load_strip()

    def _stage(self, name, value):
        if self._loading:
            return
        key = self.channel.currentData()
        strip = replace(self._strips.get(key, DEFAULT_STRIP), **{name: value})
        if strip == DEFAULT_STRIP:
            self._strips.pop(key, None)
        else:
            self._strips[key] = strip

    def _reset_strip(self):
        self._strips.pop(self.channel.currentData(), None)
        self._load_strip()

    def _load_strip(self, *_):
        self._loading = True
        try:
            key = self.channel.currentData()
            strip = self._strips.get(key, DEFAULT_STRIP)
            track = self._tracks.get(key)
            self.strip_panel.setEnabled(track is None or not self.window.project.is_track_edit_locked(track))
            self.routing.setEnabled(key not in TARGETS)
            self.routing.setCurrentIndex(self.routing.findData(strip.output))
            self.limiter.setChecked(strip.limiter)
            self.parameters['ceiling_db'].setEnabled(strip.limiter)
            for name, spin in self.parameters.items():
                value = getattr(strip, name)
                spin.setValue(value * 100 if name == 'pan' else value)
        finally:
            self._loading = False

    def _mix_context(self):
        p = self.window.project
        return (getattr(self.window, 'editor', None), id(p), p.master_gain_db, tuple(p.all_tracks), dict(p.audio_strips),
                tuple(p.track_edit_locks),
                tuple((c.id, c.track, c.gain_db) for c in p.clips if p.is_audio_track(c.track)))

    def _refresh(self):
        if self._closed or self.window.closing:
            return
        project = self.window.project
        if not self._track_sliders:
            self.master.setValue(project.master_gain_db)
            self._initial_master = self.master.value()
            for number, track in enumerate(project.audio_tracks, 1):
                clips = [c for c in project.clips if c.track == track]
                initial = round(sum(c.gain_db for c in clips) / len(clips), 1) if clips else 0.0
                self._initial_tracks[track] = initial
                self._draft_tracks[track] = initial
                label = QLabel(tr('Audio track {track}', track=number))
                slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(-960, 240); slider.setValue(round(initial * 10)); slider.setObjectName(f'mixerTrack{track}')
                slider.setEnabled(bool(clips) and not project.is_track_edit_locked(track))
                slider.setToolTip(tr('Track gain · dB'))
                slider.valueChanged.connect(lambda value, tid=track: self._track_changed(tid, value / 10.0))
                value_label = QLabel(f'{initial:.1f} dB'); value_label.setMinimumWidth(58)
                row = QHBoxLayout(); row.addWidget(slider, 1); row.addWidget(value_label)
                self.body.insertWidget(self.body.count() - 1, label)
                self.body.insertLayout(self.body.count() - 1, row)
                self._track_sliders[track] = (slider, value_label)
        # Poll for changes in the backing project without ever resetting a draft.
        if self._stale or self._original != self._mix_context():
            self.scope.setText(tr('The mix changed. Reopen the mixer to edit the current tracks.'))
            self.apply_button.setEnabled(False)
            self._stale = True
            return
        self.apply_button.setEnabled(not bool(self.window.jobs))

    def _track_changed(self, track, value):
        self._draft_tracks[track] = float(value)
        self._track_sliders[track][1].setText(f'{value:.1f} dB')

    def apply_settings(self):
        if (self._closed or self._stale or self.window.closing or self.window.jobs
                or self._original != self._mix_context()):
            return
        deltas = {track: self._draft_tracks[track] - initial
                  for track, initial in self._initial_tracks.items()
                  if self._draft_tracks[track] != initial}
        original = self.window.project.master_gain_db
        # Do not round a precise gain when the user only adjusted the tracks.
        master = self.master.value() if self.master.value() != self._initial_master else original
        if deltas or master != original or self._strips != self.window.project.audio_strips:
            self.window.edit(lambda: self.window.editor.set_mixer_gains(master, deltas, strips=self._strips))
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

