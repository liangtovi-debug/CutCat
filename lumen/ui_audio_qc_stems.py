"""Audio QC & Sound Design Studio: Stereo Goniometer, Offline Vocal/Instrumental Stems & Ambience Generator."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QTabWidget, QVBoxLayout,
    QWidget,
)

from .audio_goniometer import analyze_media_goniometer, render_goniometer_rgb
from .audio_stems_ambience import (
    AMBIENCE_PRESETS, generate_ambience_bed_wav, split_vocal_instrumental_offline,
)
from .i18n import tr
from .media import probe
from .ui_color_advanced import _rgb_to_pixmap
from .ui_style import apply_ui_layout_tokens


def _audio_studio_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_audio_stems') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_audio_stems')
    base.mkdir(parents=True, exist_ok=True)
    return base


class AudioQcStemsDialog(QDialog):
    """3-Tab Audio QC & Sound Design Suite: Stereo Goniometer, Vocal/Accompaniment Stems & Ambience Bed Gen."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._audio_media = [m for m in window.project.media if m.has_audio and Path(m.path).is_file()]

        self.setWindowTitle(tr('Audio QC & Sound Design · Stereo Goniometer, Stem Splitter & Ambience Generator'))
        self.resize(740, 580)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_goniometer_tab(), tr('Stereo Phase Goniometer'))
        self.tabs.addTab(self._build_stems_tab(), tr('Vocal / Karaoke Stem Splitter'))
        self.tabs.addTab(self._build_ambience_tab(), tr('Procedural Ambience & Room Tone'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._run_goniometer()
        apply_ui_layout_tokens(self)

    def _import_wav(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Stereo Phase Correlation & Lissajous Goniometer ---
    def _build_goniometer_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        top = QHBoxLayout()
        self.gon_media = QComboBox()
        for m in self._audio_media:
            self.gon_media.addItem(m.name, m.id)
        run_btn = QPushButton(tr('Analyze Stereo Phase'))
        run_btn.setObjectName('primary')
        run_btn.clicked.connect(self._run_goniometer)
        top.addWidget(QLabel(tr('Source Audio / Video')))
        top.addWidget(self.gon_media, 1)
        top.addWidget(run_btn)
        layout.addLayout(top)

        self.gon_label = QLabel()
        self.gon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gon_label.setMinimumHeight(360)
        self.gon_label.setStyleSheet('background:#0A0D14; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.gon_label, 1)

        self.gon_metrics = QLabel('')
        self.gon_metrics.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.gon_metrics)
        return tab

    def _run_goniometer(self):
        mid = self.gon_media.currentData()
        media = next((m for m in self._audio_media if m.id == mid), None)
        if media is not None:
            img, m = analyze_media_goniometer(media.path, width=360, height=360)
        else:
            import numpy as np
            t = np.linspace(0, 0.25, 12000, dtype=np.float32)
            l = np.sin(2 * np.pi * 440 * t) * 0.6 + np.sin(2 * np.pi * 880 * t) * 0.2
            r = np.sin(2 * np.pi * 440 * t + 0.35) * 0.6 + np.sin(2 * np.pi * 660 * t) * 0.2
            img, m = render_goniometer_rgb(l, r, width=360, height=360)
        self.gon_label.setPixmap(_rgb_to_pixmap(img))
        status_map = {
            'MONO_SAFE': tr('Mono-Safe In-Phase'),
            'WIDE_STEREO': tr('Wide Stereo Soundstage'),
            'PHASE_WARNING': tr('Phase Cancellation Warning!'),
        }
        self.gon_metrics.setText(tr(
            'Phase r = {corr:+.3f} ({status}) · L {l:.1f} dBFS / R {r:.1f} dBFS · Width {w:.0f}%',
            corr=m.correlation, status=status_map.get(m.phase_status, m.phase_status),
            l=m.rms_left_dbfs, r=m.rms_right_dbfs, w=m.stereo_width_pct,
        ))

    # --- Tab 2: Offline Vocal / Instrumental Stem Splitter ---
    def _build_stems_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Separate stereo music tracks offline into a Karaoke Instrumental WAV and an Isolated Center Vocal WAV via Mid/Side spectral isolation — zero cloud uploads.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.stem_media = QComboBox()
        for m in self._audio_media:
            self.stem_media.addItem(m.name, m.id)
        form.addRow(tr('Source Song / Video'), self.stem_media)
        layout.addLayout(form)

        btn = QPushButton(tr('Split Instrumental & Vocal WAV Stems (Import Both)'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_stem_split)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_stem_split(self):
        mid = self.stem_media.currentData()
        media = next((m for m in self._audio_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Audible Media'), tr('Import a video or audio file with an audio track first.'))
            return
        res = split_vocal_instrumental_offline(media.path, _audio_studio_dir(self._window), stem_name=Path(media.name).stem)
        self._import_wav(res.instrumental_wav, 'Instrumental')
        self._import_wav(res.vocals_wav, 'Vocals')
        self.status_lbl.setText(tr('Split stems imported: {inst} & {vox}', inst=res.instrumental_wav.name, vox=res.vocals_wav.name))

    # --- Tab 3: Procedural Foley & Ambience Room-Tone Generator ---
    def _build_ambience_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Synthesize clean 48 kHz stereo ambience beds, lo-fi vinyl texture or broadcast dialogue room tone completely offline with zero copyright risk.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.amb_preset = QComboBox()
        for key, lbl in AMBIENCE_PRESETS:
            self.amb_preset.addItem(tr(lbl), key)
        form.addRow(tr('Ambience / Foley Preset'), self.amb_preset)

        self.amb_dur = QDoubleSpinBox(); self.amb_dur.setRange(2.0, 180.0); self.amb_dur.setValue(15.0); self.amb_dur.setSuffix(' s')
        form.addRow(tr('Bed Duration'), self.amb_dur)

        self.amb_level = QDoubleSpinBox(); self.amb_level.setRange(-42.0, -3.0); self.amb_level.setValue(-18.0); self.amb_level.setSuffix(' dBFS')
        form.addRow(tr('Output Level'), self.amb_level)
        layout.addLayout(form)

        btn = QPushButton(tr('Generate 48 kHz Stereo WAV Bed & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_ambience_gen)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_ambience_gen(self):
        preset = str(self.amb_preset.currentData() or 'rain_window')
        out = _audio_studio_dir(self._window) / f'ambience_{preset}_{uuid4().hex[:6]}.wav'
        res = generate_ambience_bed_wav(preset, out, duration_sec=float(self.amb_dur.value()), level_db=float(self.amb_level.value()))
        self._import_wav(res, 'Ambience')
        self.status_lbl.setText(tr('Generated stereo ambience WAV -> {name}', name=res.name))


def open_audio_qc_stems_dialog(window, initial_tab: int = 0):
    dlg = AudioQcStemsDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
