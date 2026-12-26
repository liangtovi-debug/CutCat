"""Creative Audio Transitions, Podcast Auto-Mix, Target-MB 2-Pass Shrink & Watch-Folder Automation Dialog."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .audio_creative_fx import render_binaural_autopan_wav, render_vinyl_tape_stop_wav
from .batch_transcode import TRANSCODE_PRESETS
from .i18n import tr
from .media import probe
from .podcast_automix import render_podcast_automix_wav
from .target_size_export import compress_video_to_target_mb, compute_target_bitrate_plan
from .ui_style import apply_ui_layout_tokens
from .watch_folder_ingest import process_watch_folder_once


def _audio_deliv_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_automation') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_automation')
    base.mkdir(parents=True, exist_ok=True)
    return base


class AudioFxDeliveryDialog(QDialog):
    """4-Tab Audio FX & Delivery Automation: Vinyl/Auto-Pan, Podcast Auto-Mix, Target-MB Shrink & Watch-Folder."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._all_media = [m for m in window.project.media if Path(m.path).is_file()]
        self._video_media = [m for m in self._all_media if m.has_video]
        self._audio_media = [m for m in self._all_media if m.has_audio]
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(10_000)
        self._watch_timer.timeout.connect(self._scan_watch_folder)

        self.setWindowTitle(tr('Audio FX & Smart Delivery · Vinyl Stop, Podcast Master, Target-MB & Watch-Folder'))
        self.resize(760, 560)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_vinyl_tab(), tr('Vinyl Brake & 3D Auto-Pan'))
        self.tabs.addTab(self._build_podcast_tab(), tr('Podcast Auto-Mix Master'))
        self.tabs.addTab(self._build_target_mb_tab(), tr('Target-MB 2-Pass Compressor'))
        self.tabs.addTab(self._build_watch_tab(), tr('Watch-Folder Auto-Ingest'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._update_bitrate_preview()
        apply_ui_layout_tokens(self)

    def closeEvent(self, event):
        self._watch_timer.stop()
        super().closeEvent(event)

    def _import_media(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Vinyl Brake / Spin-Up / 3D Auto-Pan ---
    def _build_vinyl_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.vn_media = QComboBox()
        for m in self._audio_media:
            self.vn_media.addItem(m.name, m.id)
        form.addRow(tr('Source Audio / Music'), self.vn_media)

        self.vn_mode = QComboBox()
        self.vn_mode.addItem(tr('Vinyl Turntable Tape-Stop Brake'), 'brake')
        self.vn_mode.addItem(tr('Reverse Vinyl Spin-Up Rise'), 'spin_up')
        self.vn_mode.addItem(tr('3D Binaural Auto-Pan Orbit'), 'autopan')
        form.addRow(tr('Audio Transition FX'), self.vn_mode)

        self.vn_dur = QDoubleSpinBox(); self.vn_dur.setRange(0.3, 5.0); self.vn_dur.setSingleStep(0.2); self.vn_dur.setValue(1.2); self.vn_dur.setSuffix(' s')
        self.vn_hz = QDoubleSpinBox(); self.vn_hz.setRange(0.05, 5.0); self.vn_hz.setSingleStep(0.1); self.vn_hz.setValue(0.35); self.vn_hz.setSuffix(' Hz')
        form.addRow(tr('Tape-Stop Brake Duration'), self.vn_dur)
        form.addRow(tr('3D Orbit Pan Frequency'), self.vn_hz)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Creative Audio FX WAV & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_vinyl_fx)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_vinyl_fx(self):
        mid = self.vn_media.currentData()
        media = next((m for m in self._audio_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Audible Media'), tr('Import a video or audio file with an audio track first.'))
            return
        mode = str(self.vn_mode.currentData() or 'brake')
        out = _audio_deliv_dir(self._window) / f'{Path(media.name).stem}_{mode}_{uuid4().hex[:6]}.wav'
        if mode == 'autopan':
            res = render_binaural_autopan_wav(media.path, out, orbit_hz=float(self.vn_hz.value()))
        else:
            res = render_vinyl_tape_stop_wav(media.path, out, brake_sec=float(self.vn_dur.value()), mode=mode)
        self._import_media(res, mode)
        self.status_lbl.setText(tr('Creative audio FX WAV rendered -> {name}', name=res.name))

    # --- Tab 2: Podcast Auto-Mix Master ---
    def _build_podcast_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('One-click broadcast podcast mastering: vocal clarity EQ, dynamic speech leveler, automatic music sidechain ducking and -16 LUFS loudness normalization.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.pod_vox = QComboBox()
        self.pod_bgm = QComboBox()
        self.pod_bgm.addItem(tr('No Background Music (Voice Only)'), '')
        for m in self._audio_media:
            self.pod_vox.addItem(m.name, m.id)
            self.pod_bgm.addItem(m.name, m.id)
        form.addRow(tr('Voice Narration Track'), self.pod_vox)
        form.addRow(tr('Optional BGM Music Track'), self.pod_bgm)

        self.pod_bgm_db = QDoubleSpinBox(); self.pod_bgm_db.setRange(-34.0, -6.0); self.pod_bgm_db.setValue(-16.0); self.pod_bgm_db.setSuffix(' dB')
        self.pod_lufs = QDoubleSpinBox(); self.pod_lufs.setRange(-23.0, -12.0); self.pod_lufs.setValue(-16.0); self.pod_lufs.setSuffix(' LUFS')
        self.pod_warm = QCheckBox(tr('Broadcast Vocal Warmth Boost (+2.2 dB @ 200 Hz)')); self.pod_warm.setChecked(True)
        form.addRow(tr('BGM Bed Level'), self.pod_bgm_db)
        form.addRow(tr('Target Loudness'), self.pod_lufs)
        form.addRow('', self.pod_warm)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Broadcast Podcast Master WAV & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_podcast_master)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_podcast_master(self):
        vid = self.pod_vox.currentData()
        vox = next((m for m in self._audio_media if m.id == vid), None)
        if vox is None:
            QMessageBox.information(self, tr('No Audible Media'), tr('Import a video or audio file with an audio track first.'))
            return
        bid = self.pod_bgm.currentData()
        bgm = next((m for m in self._audio_media if m.id == bid), None) if bid else None
        out = _audio_deliv_dir(self._window) / f'{Path(vox.name).stem}_podcast_{uuid4().hex[:6]}.wav'
        res = render_podcast_automix_wav(
            vox.path, out, bgm_path=bgm.path if bgm else None,
            bgm_level_db=float(self.pod_bgm_db.value()), target_lufs=float(self.pod_lufs.value()),
            warmth_boost=bool(self.pod_warm.isChecked()),
        )
        self._import_media(res, 'PodcastMaster')
        self.status_lbl.setText(tr('Podcast master WAV rendered -> {name}', name=res.name))

    # --- Tab 3: Smart Target File-Size 2-Pass Video Compressor ---
    def _build_target_mb_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.sz_media = QComboBox()
        for m in self._video_media:
            self.sz_media.addItem(m.name, m.id)
        self.sz_media.currentIndexChanged.connect(self._update_bitrate_preview)
        form.addRow(tr('Source Video'), self.sz_media)

        mb_row = QHBoxLayout()
        self.sz_mb = QDoubleSpinBox(); self.sz_mb.setRange(1.0, 2000.0); self.sz_mb.setValue(25.0); self.sz_mb.setSuffix(' MB')
        self.sz_mb.valueChanged.connect(self._update_bitrate_preview)
        mb_row.addWidget(self.sz_mb)
        for quick_mb in (8, 25, 50, 100):
            qb = QPushButton(f'{quick_mb} MB')
            qb.clicked.connect(lambda _=False, v=quick_mb: self.sz_mb.setValue(float(v)))
            mb_row.addWidget(qb)
        form.addRow(tr('Target File Size'), mb_row)

        self.sz_width = QSpinBox(); self.sz_width.setRange(360, 3840); self.sz_width.setSingleStep(160); self.sz_width.setValue(1280); self.sz_width.setSuffix(' px')
        self.sz_audio = QSpinBox(); self.sz_audio.setRange(64, 256); self.sz_audio.setSingleStep(32); self.sz_audio.setValue(128); self.sz_audio.setSuffix(' kbps')
        self.sz_audio.valueChanged.connect(self._update_bitrate_preview)
        form.addRow(tr('Max Output Width'), self.sz_width)
        form.addRow(tr('Audio Bitrate'), self.sz_audio)
        layout.addLayout(form)

        self.sz_plan_lbl = QLabel('')
        layout.addWidget(self.sz_plan_lbl)

        btn = QPushButton(tr('Compress Video to Target MB (2-Pass VBR)…'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_target_compress)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _update_bitrate_preview(self):
        mid = self.sz_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        dur = float(media.duration) if media else 30.0
        plan = compute_target_bitrate_plan(dur, float(self.sz_mb.value()), audio_kbps=int(self.sz_audio.value()))
        self.sz_plan_lbl.setText(tr(
            '2-Pass Budget ({dur:.1f}s -> {mb:.1f} MB): Video {vk} kbps + Audio {ak} kbps',
            dur=plan.duration_sec, mb=plan.target_mb, vk=plan.video_kbps, ak=plan.audio_kbps,
        ))

    def _run_target_compress(self):
        mid = self.sz_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        path, _ = QFileDialog.getSaveFileName(self, tr('Save Compressed Target-Size MP4'), f'{Path(media.name).stem}_{int(self.sz_mb.value())}MB.mp4', 'MP4 Video (*.mp4)')
        if not path:
            return
        out, _plan = compress_video_to_target_mb(
            media.path, path, target_mb=float(self.sz_mb.value()),
            max_width=int(self.sz_width.value()), audio_kbps=int(self.sz_audio.value()),
        )
        actual_mb = out.stat().st_size / (1024 * 1024)
        self.status_lbl.setText(tr('2-Pass compressed cleanly -> {name} ({mb:.2f} MB)', name=out.name, mb=actual_mb))

    # --- Tab 4: Watch-Folder Auto-Ingest & Transcode ---
    def _build_watch_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Monitor a local camera drop folder: every new media file is automatically transcoded once (tracked via persistent manifest) and optionally imported straight into your Media Bin.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        w_row = QHBoxLayout()
        self.wf_in = QLineEdit(str(Path(tempfile.gettempdir()) / 'cutcat_watch_in'))
        wb = QPushButton(tr('Browse…')); wb.clicked.connect(lambda: self._pick_dir(self.wf_in))
        w_row.addWidget(self.wf_in, 1); w_row.addWidget(wb)
        form.addRow(tr('Watched Drop Folder'), w_row)

        o_row = QHBoxLayout()
        self.wf_out = QLineEdit(str(_audio_deliv_dir(self._window) / 'watch_out'))
        ob = QPushButton(tr('Browse…')); ob.clicked.connect(lambda: self._pick_dir(self.wf_out))
        o_row.addWidget(self.wf_out, 1); o_row.addWidget(ob)
        form.addRow(tr('Output Folder'), o_row)

        self.wf_preset = QComboBox()
        for preset in TRANSCODE_PRESETS:
            self.wf_preset.addItem(tr(preset.label), preset.key)
        self.wf_preset.setCurrentIndex(3)  # proxy_720p default
        form.addRow(tr('Auto-Transcode Preset'), self.wf_preset)

        self.wf_auto_import = QCheckBox(tr('Auto-import processed clips into Media Bin')); self.wf_auto_import.setChecked(True)
        self.wf_live_poll = QCheckBox(tr('Enable Live Auto-Watch Polling (every 10s)'))
        self.wf_live_poll.toggled.connect(lambda on: self._watch_timer.start() if on else self._watch_timer.stop())
        form.addRow('', self.wf_auto_import)
        form.addRow('', self.wf_live_poll)
        layout.addLayout(form)

        btn = QPushButton(tr('Scan Watch Folder & Process New Files Now'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._scan_watch_folder)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _pick_dir(self, edit: QLineEdit):
        chosen = QFileDialog.getExistingDirectory(self, tr('Select Folder'), edit.text())
        if chosen:
            edit.setText(chosen)

    def _scan_watch_folder(self):
        in_dir = Path(self.wf_in.text().strip())
        if not in_dir.is_dir():
            self.status_lbl.setText(tr('Watch folder does not exist yet: {path}', path=str(in_dir)))
            return
        summary = process_watch_folder_once(
            in_dir, self.wf_out.text().strip() or str(_audio_deliv_dir(self._window)),
            preset_key=str(self.wf_preset.currentData() or 'proxy_720p'),
        )
        if self.wf_auto_import.isChecked():
            for out_file in summary.outputs:
                self._import_media(out_file, 'AutoIngest')
        self.status_lbl.setText(tr(
            'Watch-folder scan complete: {new} newly processed, {skip} skipped.',
            new=summary.newly_processed, skip=summary.skipped_existing,
        ))


def open_audio_fx_delivery_dialog(window, initial_tab: int = 0):
    dlg = AudioFxDeliveryDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
