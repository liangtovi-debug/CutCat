"""Wave 14 Pro Studio Lab: Object/Watermark Remover, Beat-Reactive VFX, CinemaDNG RAW, Optical-Flow Slow-Mo, Dialogue Patch & Template Hub."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .beat_reactive_vfx import (
    BEAT_VFX_STYLES, BeatVfxConfig, apply_beat_vfx_frame_rgb, render_beat_reactive_video,
)
from .i18n import tr
from .media import probe
from .project_templates_hub import (
    CURATED_PROJECT_TEMPLATES, ProjectTemplateBlueprint, apply_template_to_project, get_template_by_id,
)
from .raw_cinema_dng import (
    BAYER_PATTERNS, CinemaRawDevelopConfig, RAW_COLOR_SCIENCES,
    decode_raw_frame_linear, develop_linear_raw_to_rgb8, render_raw_sequence_to_mp4,
)
from .super_slowmo_engine import SLOWMO_FACTORS, render_super_slowmo_video
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens
from .video_object_remover import (
    INPAINT_METHODS, ObjectRemoveConfig, REMOVE_MODES, remove_object_frame_rgb, render_object_removed_video,
)
from .voice_patch_replace import render_dialogue_word_patch


def _w14_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_wave14_lab') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_wave14_lab')
    base.mkdir(parents=True, exist_ok=True)
    return base


class Wave14ProLabDialog(QDialog):
    """5-Tab Hardcore Studio: Object Remover, Beat VFX, CinemaDNG RAW, Slow-Mo/Voice Patch & Template Hub."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._media_items = [m for m in window.project.media if Path(m.path).is_file()]
        self._video_media = [m for m in self._media_items if m.has_video]
        self._audio_media = [m for m in self._media_items if m.has_audio]
        self._sample_rgb = _sample_window_preview_rgb(window, 420, 236)
        self._raw_linear_preview = self._sample_rgb.astype(np.float32) * np.float32(1.0 / 255.0)

        self.setWindowTitle(tr('Wave 14 Pro Lab · Object Remover, Beat VFX, CinemaDNG RAW, Slow-Mo & Templates'))
        self.resize(860, 675)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_remover_tab(), tr('Object & Watermark Remover'))
        self.tabs.addTab(self._build_beat_vfx_tab(), tr('Beat-Reactive Music VFX'))
        self.tabs.addTab(self._build_raw_tab(), tr('CinemaDNG RAW Develop'))
        self.tabs.addTab(self._build_slowmo_patch_tab(), tr('Super Slow-Mo & Voice Patch'))
        self.tabs.addTab(self._build_templates_tab(), tr('Project Template Hub (12)'))
        self.tabs.setCurrentIndex(max(0, min(4, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_remover_preview()
        self._refresh_beat_preview()
        self._refresh_raw_preview()
        apply_ui_layout_tokens(self)

    def _import_media(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Tracked Object & Watermark Remover ---
    def _build_remover_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.rm_preview = QLabel()
        self.rm_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rm_preview.setMinimumHeight(200)
        self.rm_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.rm_preview)

        form = QFormLayout()
        self.rm_src = QComboBox()
        for m in self._video_media:
            self.rm_src.addItem(m.name, m.path)
        form.addRow(tr('Source Video Clip'), self.rm_src)

        r_mode = QHBoxLayout()
        self.rm_mode = QComboBox()
        for k, lbl in REMOVE_MODES:
            self.rm_mode.addItem(tr(lbl), k)
        self.rm_method = QComboBox()
        for k, lbl in INPAINT_METHODS:
            self.rm_method.addItem(tr(lbl), k)
        r_mode.addWidget(self.rm_mode, 1)
        r_mode.addWidget(self.rm_method, 1)
        form.addRow(tr('Tracking & Repair Mode'), r_mode)

        r_box = QHBoxLayout()
        self.rm_x = QDoubleSpinBox(); self.rm_x.setRange(0.0, 0.94); self.rm_x.setSingleStep(0.05); self.rm_x.setValue(0.76)
        self.rm_y = QDoubleSpinBox(); self.rm_y.setRange(0.0, 0.94); self.rm_y.setSingleStep(0.05); self.rm_y.setValue(0.80)
        self.rm_w = QDoubleSpinBox(); self.rm_w.setRange(0.02, 0.60); self.rm_w.setSingleStep(0.04); self.rm_w.setValue(0.20)
        self.rm_h = QDoubleSpinBox(); self.rm_h.setRange(0.02, 0.60); self.rm_h.setSingleStep(0.04); self.rm_h.setValue(0.12)
        for sp in (self.rm_x, self.rm_y, self.rm_w, self.rm_h):
            sp.valueChanged.connect(self._refresh_remover_preview)
        r_box.addWidget(QLabel('X')); r_box.addWidget(self.rm_x)
        r_box.addWidget(QLabel('Y')); r_box.addWidget(self.rm_y)
        r_box.addWidget(QLabel('W')); r_box.addWidget(self.rm_w)
        r_box.addWidget(QLabel('H')); r_box.addWidget(self.rm_h)
        form.addRow(tr('Mask Box (X / Y / W / H)'), r_box)
        layout.addLayout(form)

        self.rm_method.currentIndexChanged.connect(self._refresh_remover_preview)
        btn = QPushButton(tr('Remove Tracked Object / Watermark & Import MP4'))
        btn.clicked.connect(self._render_remove)
        layout.addWidget(btn)
        return tab

    def _rm_cfg(self) -> ObjectRemoveConfig:
        return ObjectRemoveConfig(
            mode=str(self.rm_mode.currentData() or 'static_watermark'),
            method=str(self.rm_method.currentData() or 'temporal_hybrid'),
            box_x=self.rm_x.value(), box_y=self.rm_y.value(),
            box_w=self.rm_w.value(), box_h=self.rm_h.value(),
        )

    def _refresh_remover_preview(self):
        cfg = self._rm_cfg()
        out = remove_object_frame_rgb(self._sample_rgb, cfg)
        h, w = out.shape[:2]
        x0, y0 = int(cfg.box_x * w), int(cfg.box_y * h)
        x1, y1 = min(w - 1, int((cfg.box_x + cfg.box_w) * w)), min(h - 1, int((cfg.box_y + cfg.box_h) * h))
        cv2.rectangle(out, (x0, y0), (x1, y1), (251, 113, 133), 2)
        self.rm_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 195, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_remove(self):
        src = str(self.rm_src.currentData() or '')
        if not src or not Path(src).is_file():
            QMessageBox.information(self, tr('Object & Watermark Remover'), tr('Please import a video clip first.'))
            return
        out = _w14_out_dir(self._window) / f'{Path(src).stem}_clean_{uuid4().hex[:5]}.mp4'
        try:
            render_object_removed_video(src, out, self._rm_cfg())
            self._import_media(out, 'ObjectRemoved')
            self.status_lbl.setText(tr('Object/watermark removed & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Object & Watermark Remover'), str(exc))

    # --- Tab 2: Beat-Reactive Music VFX ---
    def _build_beat_vfx_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.beat_preview = QLabel()
        self.beat_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.beat_preview.setMinimumHeight(200)
        self.beat_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.beat_preview)

        form = QFormLayout()
        self.beat_src = QComboBox()
        for m in self._video_media:
            self.beat_src.addItem(m.name, m.path)
        form.addRow(tr('Target Video Clip'), self.beat_src)

        self.beat_style = QComboBox()
        for k, lbl in BEAT_VFX_STYLES:
            self.beat_style.addItem(tr(lbl), k)
        self.beat_style.currentIndexChanged.connect(self._refresh_beat_preview)
        form.addRow(tr('Beat Impulse VFX Style'), self.beat_style)

        r_b = QHBoxLayout()
        self.beat_amp = QDoubleSpinBox(); self.beat_amp.setRange(0.1, 1.5); self.beat_amp.setSingleStep(0.1); self.beat_amp.setValue(0.75)
        self.beat_sens = QDoubleSpinBox(); self.beat_sens.setRange(0.2, 0.95); self.beat_sens.setSingleStep(0.05); self.beat_sens.setValue(0.65)
        self.beat_dec = QDoubleSpinBox(); self.beat_dec.setRange(0.08, 0.50); self.beat_dec.setSingleStep(0.04); self.beat_dec.setValue(0.22); self.beat_dec.setSuffix(' s')
        self.beat_amp.valueChanged.connect(self._refresh_beat_preview)
        r_b.addWidget(QLabel(tr('Intensity'))); r_b.addWidget(self.beat_amp)
        r_b.addWidget(QLabel(tr('Beat Sensitivity'))); r_b.addWidget(self.beat_sens)
        r_b.addWidget(QLabel(tr('Decay'))); r_b.addWidget(self.beat_dec)
        form.addRow(tr('Beat Dynamics'), r_b)
        layout.addLayout(form)

        btn = QPushButton(tr('Auto-Detect Beats & Render Beat-Reactive VFX MP4'))
        btn.clicked.connect(self._render_beat_vfx)
        layout.addWidget(btn)
        return tab

    def _beat_cfg(self) -> BeatVfxConfig:
        return BeatVfxConfig(
            style=str(self.beat_style.currentData() or 'combo_amv'),
            intensity=self.beat_amp.value(),
            sensitivity=self.beat_sens.value(),
            decay_sec=self.beat_dec.value(),
        )

    def _refresh_beat_preview(self):
        out = apply_beat_vfx_frame_rgb(self._sample_rgb, impulse=0.85, cfg=self._beat_cfg(), frame_idx=5)
        self.beat_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 195, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_beat_vfx(self):
        src = str(self.beat_src.currentData() or '')
        if not src or not Path(src).is_file():
            QMessageBox.information(self, tr('Beat-Reactive Music VFX'), tr('Please import a video clip first.'))
            return
        out = _w14_out_dir(self._window) / f'{Path(src).stem}_beatvfx_{uuid4().hex[:5]}.mp4'
        try:
            saved, beats = render_beat_reactive_video(src, out, self._beat_cfg())
            self._import_media(saved, 'BeatVFX')
            self.status_lbl.setText(tr('Beat-reactive VFX rendered ({n} beats synced) -> {name}', n=len(beats), name=saved.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Beat-Reactive Music VFX'), str(exc))

    # --- Tab 3: CinemaDNG & 16-bit RAW Develop Lab ---
    def _build_raw_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.raw_preview = QLabel()
        self.raw_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.raw_preview.setMinimumHeight(195)
        self.raw_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.raw_preview)

        form = QFormLayout()
        r_dir = QHBoxLayout()
        self.raw_path = QLineEdit()
        self.raw_path.setPlaceholderText(tr('Select CinemaDNG (.dng) / 16-bit TIFF RAW sequence folder…'))
        btn_dir = QPushButton(tr('Browse…'))
        btn_dir.clicked.connect(self._pick_raw_folder)
        r_dir.addWidget(self.raw_path, 1); r_dir.addWidget(btn_dir)
        form.addRow(tr('CinemaDNG / RAW Folder'), r_dir)

        r_cs = QHBoxLayout()
        self.raw_bayer = QComboBox()
        for k, lbl in BAYER_PATTERNS:
            self.raw_bayer.addItem(tr(lbl), k)
        self.raw_cs = QComboBox()
        for k, lbl in RAW_COLOR_SCIENCES:
            self.raw_cs.addItem(tr(lbl), k)
        r_cs.addWidget(self.raw_bayer, 1); r_cs.addWidget(self.raw_cs, 1)
        form.addRow(tr('Debayer & Color Science'), r_cs)

        r_p = QHBoxLayout()
        self.raw_ev = QDoubleSpinBox(); self.raw_ev.setRange(-4.0, 4.0); self.raw_ev.setSingleStep(0.2); self.raw_ev.setSuffix(' EV')
        self.raw_k = QDoubleSpinBox(); self.raw_k.setRange(2500.0, 10000.0); self.raw_k.setSingleStep(200.0); self.raw_k.setValue(5600.0); self.raw_k.setSuffix(' K')
        self.raw_hi = QDoubleSpinBox(); self.raw_hi.setRange(0.0, 1.0); self.raw_hi.setSingleStep(0.1); self.raw_hi.setValue(0.35)
        self.raw_sat = QDoubleSpinBox(); self.raw_sat.setRange(0.0, 1.8); self.raw_sat.setSingleStep(0.05); self.raw_sat.setValue(1.05)
        r_p.addWidget(QLabel('ISO EV')); r_p.addWidget(self.raw_ev)
        r_p.addWidget(QLabel(tr('Kelvin'))); r_p.addWidget(self.raw_k)
        r_p.addWidget(QLabel(tr('Highlight Rec'))); r_p.addWidget(self.raw_hi)
        r_p.addWidget(QLabel(tr('Saturation'))); r_p.addWidget(self.raw_sat)
        form.addRow(tr('RAW Metadata Develop'), r_p)
        layout.addLayout(form)

        for w in (self.raw_ev, self.raw_k, self.raw_hi, self.raw_sat):
            w.valueChanged.connect(self._refresh_raw_preview)
        self.raw_cs.currentIndexChanged.connect(self._refresh_raw_preview)

        btn = QPushButton(tr('Develop CinemaDNG RAW Sequence to MP4 & Import'))
        btn.clicked.connect(self._render_raw)
        layout.addWidget(btn)
        return tab

    def _pick_raw_folder(self):
        d = QFileDialog.getExistingDirectory(self, tr('Select CinemaDNG / RAW Folder'))
        if d:
            self.raw_path.setText(d)
            try:
                from .raw_cinema_dng import collect_raw_sequence
                files = collect_raw_sequence(d)
                lin = decode_raw_frame_linear(files[0], str(self.raw_bayer.currentData() or 'auto_rgb'))
                self._raw_linear_preview = cv2.resize(lin, (420, 236), interpolation=cv2.INTER_AREA)
                self._refresh_raw_preview()
            except Exception:
                pass

    def _raw_cfg(self) -> CinemaRawDevelopConfig:
        return CinemaRawDevelopConfig(
            exposure_ev=self.raw_ev.value(), kelvin=self.raw_k.value(),
            highlight_recovery=self.raw_hi.value(), saturation=self.raw_sat.value(),
            bayer_pattern=str(self.raw_bayer.currentData() or 'auto_rgb'),
            color_science=str(self.raw_cs.currentData() or 'filmic_709'),
        )

    def _refresh_raw_preview(self):
        out = develop_linear_raw_to_rgb8(self._raw_linear_preview, self._raw_cfg())
        self.raw_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 190, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_raw(self):
        folder = self.raw_path.text().strip()
        if not folder or not Path(folder).exists():
            QMessageBox.information(self, tr('CinemaDNG RAW Develop'), tr('Please choose a CinemaDNG / RAW folder first.'))
            return
        out = _w14_out_dir(self._window) / f'cinema_raw_{uuid4().hex[:5]}.mp4'
        try:
            saved, n_fr = render_raw_sequence_to_mp4(folder, out, self._raw_cfg())
            self._import_media(saved, 'CinemaRAW')
            self.status_lbl.setText(tr('Developed {n} RAW frames -> {name}', n=n_fr, name=saved.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('CinemaDNG RAW Develop'), str(exc))

    # --- Tab 4: Optical-Flow Super Slow-Motion & Dialogue Word-Patch Replacer ---
    def _build_slowmo_patch_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.sm_src = QComboBox()
        for m in self._video_media:
            self.sm_src.addItem(m.name, m.path)
        form.addRow(tr('Slow-Motion Source Clip'), self.sm_src)

        r_sm = QHBoxLayout()
        self.sm_factor = QComboBox()
        for f, lbl in SLOWMO_FACTORS:
            self.sm_factor.addItem(tr(lbl), f)
        self.sm_audio = QCheckBox(tr('Keep Pitch-Preserved Slowed Audio'))
        r_sm.addWidget(self.sm_factor, 2); r_sm.addWidget(self.sm_audio, 1)
        form.addRow(tr('Optical-Flow Interpolation'), r_sm)

        btn_sm = QPushButton(tr('Render Bidirectional Optical-Flow Slow-Motion MP4 & Import'))
        btn_sm.clicked.connect(self._render_slowmo)
        form.addRow('', btn_sm)

        # Dialogue Word-Patch Seamless Replacer
        self.vp_base = QComboBox(); self.vp_patch = QComboBox()
        for m in self._audio_media:
            self.vp_base.addItem(m.name, m.path)
            self.vp_patch.addItem(m.name, m.path)
        if self.vp_patch.count() > 1:
            self.vp_patch.setCurrentIndex(1)
        form.addRow(tr('Original Dialogue Clip'), self.vp_base)
        form.addRow(tr('Correction Re-Record / Patch Clip'), self.vp_patch)

        r_vp = QHBoxLayout()
        self.vp_start = QDoubleSpinBox(); self.vp_start.setRange(0.0, 3600.0); self.vp_start.setValue(1.0); self.vp_start.setSuffix(' s')
        self.vp_end = QDoubleSpinBox(); self.vp_end.setRange(0.1, 3600.0); self.vp_end.setValue(2.0); self.vp_end.setSuffix(' s')
        self.vp_xf = QSpinBox(); self.vp_xf.setRange(10, 200); self.vp_xf.setValue(45); self.vp_xf.setSuffix(' ms')
        r_vp.addWidget(QLabel(tr('Start'))); r_vp.addWidget(self.vp_start)
        r_vp.addWidget(QLabel(tr('End'))); r_vp.addWidget(self.vp_end)
        r_vp.addWidget(QLabel(tr('Crossfade'))); r_vp.addWidget(self.vp_xf)
        form.addRow(tr('Mistake Window & Seam'), r_vp)
        layout.addLayout(form)

        btn_vp = QPushButton(tr('Splice Dialogue Word Patch (Match Loudness & Room Tone)'))
        btn_vp.clicked.connect(self._render_voice_patch)
        layout.addWidget(btn_vp)
        layout.addStretch(1)
        return tab

    def _render_slowmo(self):
        src = str(self.sm_src.currentData() or '')
        if not src or not Path(src).is_file():
            QMessageBox.information(self, tr('Super Slow-Mo & Voice Patch'), tr('Please import a video clip first.'))
            return
        factor = int(self.sm_factor.currentData() or 2)
        out = _w14_out_dir(self._window) / f'{Path(src).stem}_slowmo{factor}x_{uuid4().hex[:5]}.mp4'
        try:
            res = render_super_slowmo_video(src, out, slow_factor=factor, preserve_audio=self.sm_audio.isChecked())
            self._import_media(res.output_mp4, f'SlowMo{factor}x')
            self.status_lbl.setText(tr('Optical-flow {f}x slow-mo rendered ({n} frames) -> {name}', f=factor, n=res.output_frames, name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Super Slow-Mo & Voice Patch'), str(exc))

    def _render_voice_patch(self):
        base = str(self.vp_base.currentData() or '')
        patch = str(self.vp_patch.currentData() or '')
        if not base or not patch or not Path(base).is_file() or not Path(patch).is_file():
            QMessageBox.information(self, tr('Super Slow-Mo & Voice Patch'), tr('Please import original and patch audio/video clips first.'))
            return
        ext = '.wav' if Path(base).suffix.lower() in {'.wav', '.mp3', '.flac', '.m4a'} else '.mp4'
        out = _w14_out_dir(self._window) / f'{Path(base).stem}_patched_{uuid4().hex[:5]}{ext}'
        try:
            res = render_dialogue_word_patch(base, patch, out, start_sec=self.vp_start.value(), end_sec=self.vp_end.value(), crossfade_ms=float(self.vp_xf.value()))
            self._import_media(res.output_path, 'WordPatched')
            self.status_lbl.setText(tr('Dialogue patched seamlessly (gain {g:+.1f} dB, room {r:.1f} dB) -> {name}', g=res.matched_gain_db, r=res.room_tone_level_db, name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Super Slow-Mo & Voice Patch'), str(exc))

    # --- Tab 5: Offline Curated Project Template Hub (12 Blueprints) ---
    def _build_templates_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('One-click production blueprints: configure canvas resolution, frame rate, look grade and Live FX presets instantaneously (1 Undo), or share custom .cctpl.json templates.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        self.tpl_list = QListWidget()
        for tpl in CURATED_PROJECT_TEMPLATES:
            fps = tpl.fps_num / max(1, tpl.fps_den)
            item = QListWidgetItem(f'[{tpl.category}] {tr(tpl.name)}  —  {tpl.width}×{tpl.height} @ {fps:g}fps ({tpl.target_lufs:.0f} LUFS)\n    {tr(tpl.description)}')
            item.setData(Qt.ItemDataRole.UserRole, tpl.id)
            self.tpl_list.addItem(item)
        if self.tpl_list.count() > 0:
            self.tpl_list.setCurrentRow(0)
        layout.addWidget(self.tpl_list, 1)

        act = QHBoxLayout()
        btn_apply = QPushButton(tr('Apply Selected Template to Project (1 Undo)'))
        btn_apply.clicked.connect(self._apply_template)
        btn_exp = QPushButton(tr('Export Custom .cctpl.json…'))
        btn_exp.clicked.connect(self._export_template_json)
        btn_imp = QPushButton(tr('Import & Apply .cctpl.json…'))
        btn_imp.clicked.connect(self._import_template_json)
        act.addWidget(btn_apply, 2)
        act.addWidget(btn_exp, 1)
        act.addWidget(btn_imp, 1)
        layout.addLayout(act)
        return tab

    def _selected_template(self) -> ProjectTemplateBlueprint:
        it = self.tpl_list.currentItem()
        tid = str(it.data(Qt.ItemDataRole.UserRole)) if it is not None else 'vlog_travel_4k'
        return get_template_by_id(tid)

    def _apply_template(self):
        tpl = self._selected_template()
        cnt = [0]
        self._window.edit(lambda: cnt.__setitem__(0, apply_template_to_project(self._window.editor, tpl)))
        self.status_lbl.setText(tr('Applied template "{name}" ({w}x{h}) across {n} clip(s) (1 Undo).', name=tr(tpl.name), w=tpl.width, h=tpl.height, n=cnt[0]))

    def _export_template_json(self):
        tpl = self._selected_template()
        p, _ = QFileDialog.getSaveFileName(self, tr('Export CutCat Project Template'), str(_w14_out_dir(self._window) / f'{tpl.id}.cctpl.json'), 'CutCat Template (*.cctpl.json)')
        if p:
            Path(p).write_text(tpl.to_json(), encoding='utf-8')
            self.status_lbl.setText(tr('Exported project template -> {name}', name=Path(p).name))

    def _import_template_json(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Import CutCat Project Template'), str(_w14_out_dir(self._window)), 'CutCat Template (*.cctpl.json *.json)')
        if not p:
            return
        try:
            tpl = ProjectTemplateBlueprint.from_json(Path(p).read_text(encoding='utf-8'))
            cnt = [0]
            self._window.edit(lambda: cnt.__setitem__(0, apply_template_to_project(self._window.editor, tpl)))
            self.status_lbl.setText(tr('Imported & applied template "{name}" across {n} clip(s).', name=tpl.name, n=cnt[0]))
        except Exception as exc:
            QMessageBox.warning(self, tr('Project Template Hub (12)'), str(exc))


def open_wave14_pro_lab_dialog(window, initial_tab: int = 0) -> None:
    dlg = Wave14ProLabDialog(window, initial_tab=initial_tab)
    dlg.exec()
