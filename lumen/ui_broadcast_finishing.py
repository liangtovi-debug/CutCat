"""Broadcast Finishing Dialog: Video Restoration/Grain, Audio Repair/Mastering Bus & Boomerang/Loop Time-VFX."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox,
    QTabWidget, QVBoxLayout, QWidget,
)

from .audio_mastering_repair import (
    AudioRepairMasterSpec, LOUDNESS_TARGETS, PHASE_MODES,
    render_audio_repair_master,
)
from .boomerang_loop import (
    render_boomerang_video, render_seamless_loop_video, render_strobe_cadence_video,
)
from .i18n import tr
from .media import probe
from .ui_style import apply_ui_layout_tokens
from .video_restoration_pro import (
    GRAIN_PRESETS, VideoRestorationProSpec, render_video_restoration_pro,
)


def _finishing_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_finishing') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_finishing')
    base.mkdir(parents=True, exist_ok=True)
    return base


class BroadcastFinishingDialog(QDialog):
    """3-Tab Broadcast Mastering Suite: Video Restoration & Grain, Audio Mastering/Repair & Time-VFX."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._all_media = [m for m in window.project.media if Path(m.path).is_file()]
        self._video_media = [m for m in self._all_media if m.has_video]
        self._audio_media = [m for m in self._all_media if m.has_audio]

        self.setWindowTitle(tr('Broadcast Finishing Suite · Restoration, Audio Mastering & Time-VFX'))
        self.resize(740, 560)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_video_restore_tab(), tr('Video Deinterlace, Denoise & Grain'))
        self.tabs.addTab(self._build_audio_master_tab(), tr('Audio Repair & Mastering Bus'))
        self.tabs.addTab(self._build_time_vfx_tab(), tr('Boomerang, Loop & Strobe'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        apply_ui_layout_tokens(self)

    def _import_media_file(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Broadcast Video Restoration & Organic Film Grain ---
    def _build_video_restore_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.vr_media = QComboBox()
        for m in self._video_media:
            self.vr_media.addItem(m.name, m.id)
        form.addRow(tr('Source Video'), self.vr_media)

        d_row = QHBoxLayout()
        self.vr_deint = QCheckBox(tr('Enable BWDIF Motion-Adaptive Deinterlacer (1080i / 576i)'))
        self.vr_deint_mode = QComboBox()
        self.vr_deint_mode.addItem(tr('Same Rate (Frame)'), 'send_frame')
        self.vr_deint_mode.addItem(tr('Double Rate (Field)'), 'send_field')
        d_row.addWidget(self.vr_deint); d_row.addWidget(self.vr_deint_mode)
        form.addRow(tr('Broadcast Deinterlace'), d_row)

        dn_row = QHBoxLayout()
        self.vr_denoise = QDoubleSpinBox(); self.vr_denoise.setRange(0.0, 1.0); self.vr_denoise.setSingleStep(0.1); self.vr_denoise.setValue(0.35)
        self.vr_denoise_mode = QComboBox()
        self.vr_denoise_mode.addItem(tr('HQDN3D Fast Temporal Denoise'), 'hqdn3d')
        self.vr_denoise_mode.addItem(tr('NLMeans Archival Denoise'), 'nlmeans')
        dn_row.addWidget(self.vr_denoise); dn_row.addWidget(self.vr_denoise_mode, 1)
        form.addRow(tr('Video Denoise Strength'), dn_row)

        g_row = QHBoxLayout()
        self.vr_grain = QComboBox()
        for key, label, _amp in GRAIN_PRESETS:
            self.vr_grain.addItem(tr(label), key)
        self.vr_grain_str = QDoubleSpinBox(); self.vr_grain_str.setRange(0.0, 1.0); self.vr_grain_str.setSingleStep(0.1); self.vr_grain_str.setValue(0.50)
        g_row.addWidget(self.vr_grain, 1); g_row.addWidget(self.vr_grain_str)
        form.addRow(tr('Organic Film Grain'), g_row)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Restored / Grained Video & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_video_restore)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_video_restore(self):
        mid = self.vr_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        spec = VideoRestorationProSpec(
            deinterlace=bool(self.vr_deint.isChecked()),
            deinterlace_mode=str(self.vr_deint_mode.currentData() or 'send_frame'),
            denoise_strength=float(self.vr_denoise.value()),
            denoise_mode=str(self.vr_denoise_mode.currentData() or 'hqdn3d'),
            grain_preset=str(self.vr_grain.currentData() or 'none'),
            grain_strength=float(self.vr_grain_str.value()),
        )
        out = _finishing_out_dir(self._window) / f'{Path(media.name).stem}_restored_{uuid4().hex[:6]}.mp4'
        res = render_video_restoration_pro(media.path, out, spec)
        self._import_media_file(res, 'Restored')
        self.status_lbl.setText(tr('Broadcast restoration rendered cleanly -> {name}', name=res.name))

    # --- Tab 2: Broadcast Audio Repair & Mastering Bus ---
    def _build_audio_master_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.am_media = QComboBox()
        for m in self._audio_media:
            self.am_media.addItem(m.name, m.id)
        form.addRow(tr('Source Audio / Video'), self.am_media)

        hum_row = QHBoxLayout()
        self.am_dehum = QComboBox()
        self.am_dehum.addItem(tr('Off'), 0)
        self.am_dehum.addItem(tr('50 Hz Mains Hum + Harmonics'), 50)
        self.am_dehum.addItem(tr('60 Hz Mains Hum + Harmonics'), 60)
        self.am_dehum_str = QDoubleSpinBox(); self.am_dehum_str.setRange(0.1, 1.0); self.am_dehum_str.setSingleStep(0.1); self.am_dehum_str.setValue(0.75)
        hum_row.addWidget(self.am_dehum, 1); hum_row.addWidget(self.am_dehum_str)
        form.addRow(tr('De-Hum Notch Filter'), hum_row)

        rep_row = QHBoxLayout()
        self.am_declick = QCheckBox(tr('De-Click / Impulse Pop Repair'))
        self.am_dereverb = QDoubleSpinBox(); self.am_dereverb.setRange(0.0, 1.0); self.am_dereverb.setSingleStep(0.1); self.am_dereverb.setValue(0.0)
        rep_row.addWidget(self.am_declick); rep_row.addWidget(QLabel(tr('De-Reverb'))); rep_row.addWidget(self.am_dereverb)
        form.addRow(tr('Audio Repair Tools'), rep_row)

        ph_row = QHBoxLayout()
        self.am_phase = QComboBox()
        for k, lbl in PHASE_MODES:
            self.am_phase.addItem(tr(lbl), k)
        self.am_mono = QCheckBox(tr('Mono Compatibility Sum'))
        ph_row.addWidget(self.am_phase, 1); ph_row.addWidget(self.am_mono)
        form.addRow(tr('Phase & Polarity'), ph_row)

        dyn_row = QHBoxLayout()
        self.am_mcomp = QCheckBox(tr('3-Band Multiband Compressor'))
        self.am_mcomp.setChecked(True)
        self.am_lim = QCheckBox(tr('Brickwall True-Peak Limiter'))
        self.am_lim.setChecked(True)
        self.am_ceil = QDoubleSpinBox(); self.am_ceil.setRange(-6.0, -0.1); self.am_ceil.setSingleStep(0.5); self.am_ceil.setValue(-1.0); self.am_ceil.setSuffix(' dBTP')
        dyn_row.addWidget(self.am_mcomp); dyn_row.addWidget(self.am_lim); dyn_row.addWidget(self.am_ceil)
        form.addRow(tr('Broadcast Mastering Bus'), dyn_row)

        self.am_lufs = QComboBox()
        for val, lbl in LOUDNESS_TARGETS:
            self.am_lufs.addItem(tr(lbl), val)
        self.am_lufs.setCurrentIndex(1)
        form.addRow(tr('EBU R128 / LUFS Target'), self.am_lufs)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Mastered Audio / Video & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_audio_master)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_audio_master(self):
        mid = self.am_media.currentData()
        media = next((m for m in self._audio_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Audible Media'), tr('Import a video or audio file with an audio track first.'))
            return
        spec = AudioRepairMasterSpec(
            dehum_hz=int(self.am_dehum.currentData() or 0),
            dehum_strength=float(self.am_dehum_str.value()),
            declick=bool(self.am_declick.isChecked()),
            dereverb_amount=float(self.am_dereverb.value()),
            phase_invert=str(self.am_phase.currentData() or 'none'),
            mono_sum=bool(self.am_mono.isChecked()),
            multiband_comp=bool(self.am_mcomp.isChecked()),
            enable_limiter=bool(self.am_lim.isChecked()),
            limiter_ceiling_db=float(self.am_ceil.value()),
            target_lufs=float(self.am_lufs.currentData() or 0.0),
        )
        ext = '.mp4' if media.has_video else '.wav'
        out = _finishing_out_dir(self._window) / f'{Path(media.name).stem}_mastered_{uuid4().hex[:6]}{ext}'
        res = render_audio_repair_master(media.path, out, spec)
        self._import_media_file(res, 'Mastered')
        self.status_lbl.setText(tr('Broadcast audio mastered cleanly -> {name}', name=res.name))

    # --- Tab 3: Boomerang / Seamless Loop / Strobe Time-VFX ---
    def _build_time_vfx_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.tv_media = QComboBox()
        for m in self._video_media:
            self.tv_media.addItem(m.name, m.id)
        form.addRow(tr('Source Video'), self.tv_media)

        self.tv_mode = QComboBox()
        self.tv_mode.addItem(tr('Boomerang / Ping-Pong Loop (Forward + Reverse)'), 'boomerang')
        self.tv_mode.addItem(tr('Seamless Crossfade Background Loop'), 'seamless')
        self.tv_mode.addItem(tr('Retro Stop-Motion Strobe Cadence'), 'strobe')
        form.addRow(tr('Time-VFX Mode'), self.tv_mode)

        b_row = QHBoxLayout()
        self.tv_start = QDoubleSpinBox(); self.tv_start.setRange(0.0, 3600.0); self.tv_start.setValue(0.0); self.tv_start.setSuffix(' s')
        self.tv_dur = QDoubleSpinBox(); self.tv_dur.setRange(0.3, 8.0); self.tv_dur.setValue(1.5); self.tv_dur.setSuffix(' s')
        self.tv_cycles = QSpinBox(); self.tv_cycles.setRange(1, 6); self.tv_cycles.setValue(2)
        self.tv_speed = QDoubleSpinBox(); self.tv_speed.setRange(0.5, 2.5); self.tv_speed.setSingleStep(0.1); self.tv_speed.setValue(1.25); self.tv_speed.setSuffix('×')
        b_row.addWidget(QLabel(tr('Start'))); b_row.addWidget(self.tv_start)
        b_row.addWidget(QLabel(tr('Span'))); b_row.addWidget(self.tv_dur)
        b_row.addWidget(QLabel(tr('Cycles'))); b_row.addWidget(self.tv_cycles)
        b_row.addWidget(QLabel(tr('Speed'))); b_row.addWidget(self.tv_speed)
        form.addRow(tr('Boomerang / Loop Range'), b_row)

        s_row = QHBoxLayout()
        self.tv_xf = QDoubleSpinBox(); self.tv_xf.setRange(0.15, 2.5); self.tv_xf.setSingleStep(0.1); self.tv_xf.setValue(0.45); self.tv_xf.setSuffix(' s')
        self.tv_fps = QDoubleSpinBox(); self.tv_fps.setRange(2.0, 24.0); self.tv_fps.setSingleStep(2.0); self.tv_fps.setValue(8.0); self.tv_fps.setSuffix(' fps')
        s_row.addWidget(QLabel(tr('Loop Crossfade'))); s_row.addWidget(self.tv_xf)
        s_row.addWidget(QLabel(tr('Strobe Rate'))); s_row.addWidget(self.tv_fps)
        form.addRow(tr('Loop & Strobe Parameters'), s_row)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Time-VFX Clip & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_time_vfx)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_time_vfx(self):
        mid = self.tv_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        mode = str(self.tv_mode.currentData() or 'boomerang')
        out = _finishing_out_dir(self._window) / f'{Path(media.name).stem}_{mode}_{uuid4().hex[:6]}.mp4'
        if mode == 'boomerang':
            res = render_boomerang_video(media.path, out, start_sec=self.tv_start.value(), duration_sec=self.tv_dur.value(), cycles=self.tv_cycles.value(), speed=self.tv_speed.value())
        elif mode == 'seamless':
            res = render_seamless_loop_video(media.path, out, crossfade_sec=self.tv_xf.value(), repeats=max(2, self.tv_cycles.value()))
        else:
            res = render_strobe_cadence_video(media.path, out, target_fps=self.tv_fps.value())
        self._import_media_file(res, mode.capitalize())
        self.status_lbl.setText(tr('Time-VFX clip rendered cleanly -> {name}', name=res.name))


def open_broadcast_finishing_dialog(window, initial_tab: int = 0):
    dlg = BroadcastFinishingDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
