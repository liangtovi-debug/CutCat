"""Pro VFX Studio Dialog: Auto Face Privacy Blur/Mosaic, Depth Bokeh / Tilt-Shift & Motion Trail, Sky Replacement."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .face_privacy_blur import PRIVACY_STYLES, render_auto_face_privacy_video
from .i18n import tr
from .media import probe
from .model import Media
from .sky_bg_replace import (
    SKY_PRESETS, composite_sky_replacement_rgb, generate_procedural_sky,
    render_sky_replacement_video,
)
from .ui_style import apply_ui_layout_tokens
from .vfx_bokeh_trail import (
    BokehTiltShiftSettings, apply_bokeh_tilt_shift_rgb,
    render_bokeh_video, render_motion_trail_video,
)


def _vfx_output_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_vfx') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_vfx')
    base.mkdir(parents=True, exist_ok=True)
    return base


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    return QPixmap.fromImage(QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy())


class VfxStudioDialog(QDialog):
    """3-Tab Pro VFX Studio: Face Privacy Redaction, Depth Bokeh / Trail & Sky Replacement."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._custom_sky_path: str = ''
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._sample_rgb = self._load_sample_frame()

        self.setWindowTitle(tr('Pro VFX Studio · Face Privacy, Depth Bokeh, Motion Trail & Sky Replacement'))
        self.resize(740, 580)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel(tr('Source Video Clip')))
        self.source_combo = QComboBox()
        for m in self._video_media:
            self.source_combo.addItem(m.name, m.id)
        clip = window.selected_clip() if hasattr(window, 'selected_clip') else None
        if clip is not None:
            idx = self.source_combo.findData(clip.media_id)
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        src_row.addWidget(self.source_combo, 1)
        self.add_to_timeline_chk = QCheckBox(tr('Import result into Media Bin'))
        self.add_to_timeline_chk.setChecked(True)
        src_row.addWidget(self.add_to_timeline_chk)
        root.addLayout(src_row)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_privacy_tab(), tr('Auto Face Privacy Blur'))
        self.tabs.addTab(self._build_bokeh_trail_tab(), tr('Depth Bokeh & Motion Trail'))
        self.tabs.addTab(self._build_sky_tab(), tr('Sky Replacement'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_bokeh_preview()
        self._refresh_sky_preview()
        apply_ui_layout_tokens(self)

    def _current_media(self):
        mid = self.source_combo.currentData()
        return next((m for m in self._video_media if m.id == mid), None)

    def _load_sample_frame(self, media=None) -> np.ndarray:
        target = media or (self._video_media[0] if self._video_media else None)
        if target is not None and Path(target.path).is_file():
            cap = cv2.VideoCapture(str(target.path))
            if cap.isOpened():
                ok, bgr = cap.read()
                cap.release()
                if ok and bgr is not None:
                    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (384, 216), interpolation=cv2.INTER_AREA)
        # Studio sky-and-foreground fallback sample
        img = np.zeros((216, 384, 3), dtype=np.uint8)
        img[:110, :] = (165, 205, 245)
        img[110:, :] = (54, 72, 62)
        return img

    def _on_source_changed(self):
        self._sample_rgb = self._load_sample_frame(self._current_media())
        self._refresh_bokeh_preview()
        self._refresh_sky_preview()

    def _build_privacy_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Automatically detect and track human faces across every frame, applying temporally smoothed mosaic pixelation, Gaussian blur or a solid censor bar offline.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.privacy_style = QComboBox()
        labels = {'mosaic': tr('Mosaic Pixelation'), 'gaussian': tr('Gaussian Soft Blur'), 'black_bar': tr('Censor Black Bar')}
        for k in PRIVACY_STYLES:
            self.privacy_style.addItem(labels.get(k, k), k)
        form.addRow(tr('Redaction Style'), self.privacy_style)

        self.privacy_strength = QDoubleSpinBox()
        self.privacy_strength.setRange(0.1, 1.0); self.privacy_strength.setSingleStep(0.1); self.privacy_strength.setValue(0.75)
        form.addRow(tr('Blur / Mosaic Strength'), self.privacy_strength)

        self.privacy_frames = QSpinBox()
        self.privacy_frames.setRange(30, 3600); self.privacy_frames.setSingleStep(60); self.privacy_frames.setValue(600)
        form.addRow(tr('Max Frames to Process'), self.privacy_frames)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Auto Face Privacy Video'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_face_privacy)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _build_bokeh_trail_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.bokeh_preview = QLabel()
        self.bokeh_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bokeh_preview.setMinimumHeight(196)
        self.bokeh_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.bokeh_preview)

        form = QFormLayout()
        self.vfx_mode = QComboBox()
        self.vfx_mode.addItem(tr('Radial Portrait Bokeh'), 'radial')
        self.vfx_mode.addItem(tr('Linear Tilt-Shift Miniature'), 'tilt_shift')
        self.vfx_mode.addItem(tr('Temporal Motion Trail / Ghost Echo'), 'motion_trail')
        self.vfx_mode.currentIndexChanged.connect(self._refresh_bokeh_preview)
        form.addRow(tr('VFX Effect Mode'), self.vfx_mode)

        f_row = QHBoxLayout()
        self.focus_x = QDoubleSpinBox(); self.focus_x.setRange(0.0, 1.0); self.focus_x.setSingleStep(0.05); self.focus_x.setValue(0.50)
        self.focus_y = QDoubleSpinBox(); self.focus_y.setRange(0.0, 1.0); self.focus_y.setSingleStep(0.05); self.focus_y.setValue(0.50)
        self.focus_rad = QDoubleSpinBox(); self.focus_rad.setRange(0.08, 0.75); self.focus_rad.setSingleStep(0.04); self.focus_rad.setValue(0.28)
        for sp in (self.focus_x, self.focus_y, self.focus_rad):
            sp.valueChanged.connect(self._refresh_bokeh_preview)
        f_row.addWidget(QLabel('X')); f_row.addWidget(self.focus_x)
        f_row.addWidget(QLabel('Y')); f_row.addWidget(self.focus_y)
        f_row.addWidget(QLabel(tr('Zone'))); f_row.addWidget(self.focus_rad)
        form.addRow(tr('Focus Center & Zone'), f_row)

        b_row = QHBoxLayout()
        self.blur_px = QDoubleSpinBox(); self.blur_px.setRange(2.0, 44.0); self.blur_px.setSingleStep(2.0); self.blur_px.setValue(16.0)
        self.bokeh_boost = QDoubleSpinBox(); self.bokeh_boost.setRange(0.0, 1.0); self.bokeh_boost.setSingleStep(0.05); self.bokeh_boost.setValue(0.35)
        self.blur_px.valueChanged.connect(self._refresh_bokeh_preview)
        self.bokeh_boost.valueChanged.connect(self._refresh_bokeh_preview)
        b_row.addWidget(self.blur_px); b_row.addWidget(QLabel(tr('Bokeh Specular'))); b_row.addWidget(self.bokeh_boost)
        form.addRow(tr('Lens Blur Radius (px)'), b_row)

        t_row = QHBoxLayout()
        self.trail_decay = QDoubleSpinBox(); self.trail_decay.setRange(0.55, 0.96); self.trail_decay.setSingleStep(0.04); self.trail_decay.setValue(0.88)
        self.trail_mix = QDoubleSpinBox(); self.trail_mix.setRange(0.20, 0.95); self.trail_mix.setSingleStep(0.05); self.trail_mix.setValue(0.55)
        t_row.addWidget(QLabel(tr('Decay'))); t_row.addWidget(self.trail_decay)
        t_row.addWidget(QLabel(tr('Echo Mix'))); t_row.addWidget(self.trail_mix)
        form.addRow(tr('Motion Trail Settings'), t_row)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Bokeh / Motion Trail Video'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_bokeh_or_trail)
        layout.addWidget(btn)
        return tab

    def _build_sky_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.sky_preview = QLabel()
        self.sky_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sky_preview.setMinimumHeight(196)
        self.sky_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.sky_preview)

        form = QFormLayout()
        sky_row = QHBoxLayout()
        self.sky_preset = QComboBox()
        for key, label, _tc, _bc in SKY_PRESETS:
            self.sky_preset.addItem(tr(label), key)
        self.sky_preset.currentIndexChanged.connect(self._refresh_sky_preview)
        pick_sky = QPushButton(tr('Custom Sky Image…'))
        pick_sky.clicked.connect(self._pick_custom_sky)
        sky_row.addWidget(self.sky_preset, 1)
        sky_row.addWidget(pick_sky)
        form.addRow(tr('Sky Backdrop'), sky_row)

        self.sky_horizon = QDoubleSpinBox(); self.sky_horizon.setRange(0.25, 0.92); self.sky_horizon.setSingleStep(0.04); self.sky_horizon.setValue(0.62)
        self.sky_sens = QDoubleSpinBox(); self.sky_sens.setRange(0.10, 1.0); self.sky_sens.setSingleStep(0.05); self.sky_sens.setValue(0.55)
        self.sky_harm = QDoubleSpinBox(); self.sky_harm.setRange(0.0, 1.0); self.sky_harm.setSingleStep(0.05); self.sky_harm.setValue(0.25)
        for sp in (self.sky_horizon, self.sky_sens, self.sky_harm):
            sp.valueChanged.connect(self._refresh_sky_preview)
        form.addRow(tr('Horizon Line Ratio'), self.sky_horizon)
        form.addRow(tr('Sky Detection Sensitivity'), self.sky_sens)
        form.addRow(tr('Foreground Color Harmonization'), self.sky_harm)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Sky Replacement Video'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_sky_replace)
        layout.addWidget(btn)
        return tab

    def _pick_custom_sky(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose Custom Sky Image'), '', 'Images (*.png *.jpg *.jpeg *.webp)')
        if path:
            self._custom_sky_path = path
            self._refresh_sky_preview()

    def _refresh_bokeh_preview(self):
        mode = str(self.vfx_mode.currentData() or 'radial')
        if mode == 'motion_trail':
            # Illustrate ghost echo offset preview
            base = self._sample_rgb.astype(np.float32)
            shifted = np.roll(base, 14, axis=1)
            prev = np.clip(base * 0.6 + shifted * 0.4, 0, 255).astype(np.uint8)
        else:
            cfg = BokehTiltShiftSettings(
                mode=mode, focus_x=self.focus_x.value(), focus_y=self.focus_y.value(),
                focus_radius=self.focus_rad.value(), blur_radius=self.blur_px.value(),
                bokeh_boost=self.bokeh_boost.value(),
            )
            prev = apply_bokeh_tilt_shift_rgb(self._sample_rgb, cfg)
        self.bokeh_preview.setPixmap(_rgb_to_pixmap(prev))

    def _refresh_sky_preview(self):
        h, w = self._sample_rgb.shape[:2]
        if self._custom_sky_path and Path(self._custom_sky_path).is_file():
            bgr = cv2.imread(self._custom_sky_path)
            sky = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else generate_procedural_sky(str(self.sky_preset.currentData()), w, h)
        else:
            sky = generate_procedural_sky(str(self.sky_preset.currentData() or 'golden_sunset'), w, h)
        out = composite_sky_replacement_rgb(
            self._sample_rgb, sky,
            horizon_ratio=self.sky_horizon.value(),
            sensitivity=self.sky_sens.value(),
            harmonize=self.sky_harm.value(),
        )
        self.sky_preview.setPixmap(_rgb_to_pixmap(out))

    def _import_result(self, path: Path, suffix_label: str):
        if not self.add_to_timeline_chk.isChecked():
            return
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{suffix_label}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    def _run_face_privacy(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        out = _vfx_output_dir(self._window) / f'{Path(media.name).stem}_privacy_{uuid4().hex[:6]}.mp4'
        summary = render_auto_face_privacy_video(
            media.path, out,
            style=str(self.privacy_style.currentData() or 'mosaic'),
            strength=float(self.privacy_strength.value()),
            max_frames=int(self.privacy_frames.value()),
        )
        self._import_result(summary.output_path, 'Privacy')
        self.status_lbl.setText(tr('Face privacy video rendered: {frames} frames ({faces} frames blurred) -> {path}', frames=summary.frames_processed, faces=summary.faces_blurred_frames, path=summary.output_path.name))

    def _run_bokeh_or_trail(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        mode = str(self.vfx_mode.currentData() or 'radial')
        out = _vfx_output_dir(self._window) / f'{Path(media.name).stem}_{mode}_{uuid4().hex[:6]}.mp4'
        if mode == 'motion_trail':
            res = render_motion_trail_video(media.path, out, decay=self.trail_decay.value(), echo_mix=self.trail_mix.value())
            self._import_result(res, 'Trail')
        else:
            cfg = BokehTiltShiftSettings(
                mode=mode, focus_x=self.focus_x.value(), focus_y=self.focus_y.value(),
                focus_radius=self.focus_rad.value(), blur_radius=self.blur_px.value(),
                bokeh_boost=self.bokeh_boost.value(),
            )
            res = render_bokeh_video(media.path, out, cfg)
            self._import_result(res, 'Bokeh')
        self.status_lbl.setText(tr('VFX video rendered cleanly -> {path}', path=res.name))

    def _run_sky_replace(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        out = _vfx_output_dir(self._window) / f'{Path(media.name).stem}_sky_{uuid4().hex[:6]}.mp4'
        res = render_sky_replacement_video(
            media.path, out,
            preset_key=str(self.sky_preset.currentData() or 'golden_sunset'),
            custom_sky_image=self._custom_sky_path or None,
            horizon_ratio=self.sky_horizon.value(),
            sensitivity=self.sky_sens.value(),
            harmonize=self.sky_harm.value(),
        )
        self._import_result(res, 'Sky')
        self.status_lbl.setText(tr('Sky replacement rendered cleanly -> {path}', path=res.name))


def open_vfx_studio_dialog(window, initial_tab: int = 0):
    dlg = VfxStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
