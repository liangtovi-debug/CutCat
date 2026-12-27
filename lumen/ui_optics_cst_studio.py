"""Optics, CST & Time-Lapse Studio: Lens Undistort/Anamorphic, Offline CST/3D LUT & Hyperlapse."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .color_space_cst import (
    COLOR_GAMUTS, CSTConfig, INPUT_GAMMAS, OUTPUT_GAMMAS, OUTPUT_GAMUTS,
    apply_cst_rgb, bake_cst_to_cube, render_cst_video,
)
from .i18n import tr
from .lens_distortion import (
    LENS_PRESETS, LensDistortionConfig, apply_lens_distortion_rgb,
    lens_preset_config, render_lens_distortion_video,
)
from .media import probe
from .timelapse_hyperlapse import render_photo_timelapse, render_video_hyperlapse
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens


def _optics_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_optics_cst') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_optics_cst')
    base.mkdir(parents=True, exist_ok=True)
    return base


class OpticsCstStudioDialog(QDialog):
    """3-Tab Studio: Lens Distortion/Anamorphic Desqueeze, Offline CST & 3D LUT Bake, Hyperlapse/Time-Lapse."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._sample_rgb = _sample_window_preview_rgb(window, 420, 236)

        self.setWindowTitle(tr('Optics, CST & Time-Lapse Studio · Lens Undistort, Color Space Transform & Hyperlapse'))
        self.resize(800, 650)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel(tr('Source Video Clip')))
        self.src_combo = QComboBox()
        for m in self._video_media:
            self.src_combo.addItem(m.name, m.id)
        src_row.addWidget(self.src_combo, 1)
        root.addLayout(src_row)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_lens_tab(), tr('Lens Undistort & Anamorphic'))
        self.tabs.addTab(self._build_cst_tab(), tr('Color Space Transform (CST)'))
        self.tabs.addTab(self._build_timelapse_tab(), tr('Hyperlapse & Photo Time-Lapse'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_lens_preview()
        self._refresh_cst_preview()
        apply_ui_layout_tokens(self)

    def _current_media(self):
        mid = self.src_combo.currentData()
        return next((m for m in self._video_media if m.id == mid), None)

    def _import_mp4(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Lens Distortion & Anamorphic Desqueeze ---
    def _build_lens_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lens_preview = QLabel()
        self.lens_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lens_preview.setMinimumHeight(215)
        self.lens_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.lens_preview)

        form = QFormLayout()
        self.lens_preset = QComboBox()
        for k, lbl, *_ in LENS_PRESETS:
            self.lens_preset.addItem(tr(lbl), k)
        self.lens_preset.setCurrentIndex(1)
        self.lens_preset.currentIndexChanged.connect(self._apply_lens_preset)
        form.addRow(tr('Lens Profile Preset'), self.lens_preset)

        row1 = QHBoxLayout()
        self.lens_k1 = QDoubleSpinBox(); self.lens_k1.setRange(-0.80, 0.60); self.lens_k1.setSingleStep(0.04); self.lens_k1.setValue(-0.28)
        self.lens_k2 = QDoubleSpinBox(); self.lens_k2.setRange(-0.40, 0.40); self.lens_k2.setSingleStep(0.02); self.lens_k2.setValue(0.07)
        self.lens_desq = QDoubleSpinBox(); self.lens_desq.setRange(1.0, 2.0); self.lens_desq.setSingleStep(0.05); self.lens_desq.setValue(1.0); self.lens_desq.setSuffix('x')
        self.lens_zoom = QDoubleSpinBox(); self.lens_zoom.setRange(0.80, 1.60); self.lens_zoom.setSingleStep(0.05); self.lens_zoom.setValue(1.0); self.lens_zoom.setSuffix('x')
        for sp in (self.lens_k1, self.lens_k2, self.lens_desq, self.lens_zoom):
            sp.valueChanged.connect(self._refresh_lens_preview)
        row1.addWidget(QLabel('k1')); row1.addWidget(self.lens_k1)
        row1.addWidget(QLabel('k2')); row1.addWidget(self.lens_k2)
        row1.addWidget(QLabel(tr('Anamorphic'))); row1.addWidget(self.lens_desq)
        row1.addWidget(QLabel(tr('Zoom'))); row1.addWidget(self.lens_zoom)
        form.addRow(tr('Radial & Squeeze Parameters'), row1)

        self.lens_autocrop = QCheckBox(tr('Auto-Crop Black Corners (Edge-Safe Framing)'))
        self.lens_autocrop.setChecked(True)
        self.lens_autocrop.toggled.connect(self._refresh_lens_preview)
        form.addRow('', self.lens_autocrop)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Lens-Corrected MP4 & Import'))
        btn.clicked.connect(self._render_lens)
        layout.addWidget(btn)
        return tab

    def _apply_lens_preset(self):
        cfg = lens_preset_config(str(self.lens_preset.currentData() or 'custom'))
        for sp, val in ((self.lens_k1, cfg.k1), (self.lens_k2, cfg.k2), (self.lens_desq, cfg.desqueeze)):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self._refresh_lens_preview()

    def _lens_cfg(self) -> LensDistortionConfig:
        return LensDistortionConfig(
            k1=self.lens_k1.value(),
            k2=self.lens_k2.value(),
            desqueeze=self.lens_desq.value(),
            auto_crop_zoom=self.lens_autocrop.isChecked(),
            zoom_override=self.lens_zoom.value(),
        )

    def _refresh_lens_preview(self):
        out = apply_lens_distortion_rgb(self._sample_rgb, self._lens_cfg())
        self.lens_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 210, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_lens(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('Lens Undistort & Anamorphic'), tr('Please import a video clip first.'))
            return
        out = _optics_out_dir(self._window) / f'{Path(m.path).stem}_lens_{uuid4().hex[:6]}.mp4'
        try:
            render_lens_distortion_video(m.path, out, self._lens_cfg())
            self._import_mp4(out, 'LensFix')
            self.status_lbl.setText(tr('Lens-corrected clip rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Lens Undistort & Anamorphic'), str(exc))

    # --- Tab 2: Offline Color Space Transform (CST) ---
    def _build_cst_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.cst_preview = QLabel()
        self.cst_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cst_preview.setMinimumHeight(215)
        self.cst_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.cst_preview)

        form = QFormLayout()
        r_in = QHBoxLayout()
        self.cst_in_gamma = QComboBox()
        for k, lbl in INPUT_GAMMAS:
            self.cst_in_gamma.addItem(tr(lbl), k)
        self.cst_in_gamut = QComboBox()
        for k, lbl in COLOR_GAMUTS:
            self.cst_in_gamut.addItem(tr(lbl), k)
        r_in.addWidget(self.cst_in_gamma, 1)
        r_in.addWidget(self.cst_in_gamut, 1)
        form.addRow(tr('Input Camera Log / Gamut'), r_in)

        r_out = QHBoxLayout()
        self.cst_out_gamma = QComboBox()
        for k, lbl in OUTPUT_GAMMAS:
            self.cst_out_gamma.addItem(tr(lbl), k)
        self.cst_out_gamut = QComboBox()
        for k, lbl in OUTPUT_GAMUTS:
            self.cst_out_gamut.addItem(tr(lbl), k)
        r_out.addWidget(self.cst_out_gamma, 1)
        r_out.addWidget(self.cst_out_gamut, 1)
        form.addRow(tr('Output Display Gamma / Gamut'), r_out)

        r_trim = QHBoxLayout()
        self.cst_ev = QDoubleSpinBox(); self.cst_ev.setRange(-3.0, 3.0); self.cst_ev.setSingleStep(0.15); self.cst_ev.setSuffix(' EV')
        self.cst_sat = QDoubleSpinBox(); self.cst_sat.setRange(0.0, 1.8); self.cst_sat.setSingleStep(0.05); self.cst_sat.setValue(1.0)
        self.cst_rolloff = QCheckBox(tr('Filmic Highlight Roll-Off'))
        self.cst_rolloff.setChecked(True)
        r_trim.addWidget(QLabel(tr('Exposure Trim'))); r_trim.addWidget(self.cst_ev)
        r_trim.addWidget(QLabel(tr('Saturation'))); r_trim.addWidget(self.cst_sat)
        r_trim.addWidget(self.cst_rolloff)
        form.addRow(tr('Tone Mapping & Trim'), r_trim)
        layout.addLayout(form)

        for w in (self.cst_in_gamma, self.cst_in_gamut, self.cst_out_gamma, self.cst_out_gamut):
            w.currentIndexChanged.connect(self._refresh_cst_preview)
        self.cst_ev.valueChanged.connect(self._refresh_cst_preview)
        self.cst_sat.valueChanged.connect(self._refresh_cst_preview)
        self.cst_rolloff.toggled.connect(self._refresh_cst_preview)

        act = QHBoxLayout()
        btn_cube = QPushButton(tr('Bake 33³ .cube 3D LUT…'))
        btn_cube.clicked.connect(self._bake_cst_cube)
        btn_vid = QPushButton(tr('Render CST Transformed MP4 & Import'))
        btn_vid.clicked.connect(self._render_cst_video)
        act.addWidget(btn_cube)
        act.addWidget(btn_vid)
        layout.addLayout(act)
        return tab

    def _cst_cfg(self) -> CSTConfig:
        return CSTConfig(
            input_gamma=str(self.cst_in_gamma.currentData() or 'slog3'),
            input_gamut=str(self.cst_in_gamut.currentData() or 'sgamut3_cine'),
            output_gamma=str(self.cst_out_gamma.currentData() or 'rec709'),
            output_gamut=str(self.cst_out_gamut.currentData() or 'rec709'),
            exposure_ev=self.cst_ev.value(),
            saturation=self.cst_sat.value(),
            highlight_rolloff=self.cst_rolloff.isChecked(),
        )

    def _refresh_cst_preview(self):
        out = apply_cst_rgb(self._sample_rgb, self._cst_cfg())
        self.cst_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 210, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _bake_cst_cube(self):
        cfg = self._cst_cfg()
        default_name = f'CutCat_CST_{cfg.input_gamma}_to_{cfg.output_gamma}.cube'
        out, _ = QFileDialog.getSaveFileName(self, tr('Save CST 3D .cube LUT'), str(_optics_out_dir(self._window) / default_name), '3D LUT (*.cube)')
        if not out:
            return
        try:
            p = bake_cst_to_cube(cfg, out, size=33)
            self.status_lbl.setText(tr('Baked 33³ CST 3D LUT -> {name}', name=p.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Color Space Transform (CST)'), str(exc))

    def _render_cst_video(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('Color Space Transform (CST)'), tr('Please import a video clip first.'))
            return
        out = _optics_out_dir(self._window) / f'{Path(m.path).stem}_cst_{uuid4().hex[:6]}.mp4'
        try:
            render_cst_video(m.path, out, self._cst_cfg())
            self._import_mp4(out, 'CST')
            self.status_lbl.setText(tr('CST converted video rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Color Space Transform (CST)'), str(exc))

    # --- Tab 3: Hyperlapse & Photo Time-Lapse Compiler ---
    def _build_timelapse_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('Compile long clips into silky motion-blurred hyperlapses (2x–60x) with automatic exposure deflicker, or assemble sequential photo folders into smooth time-lapse video.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        r_hyp = QHBoxLayout()
        self.hyp_speed = QDoubleSpinBox(); self.hyp_speed.setRange(2.0, 60.0); self.hyp_speed.setValue(8.0); self.hyp_speed.setSuffix('x')
        self.hyp_blur = QSpinBox(); self.hyp_blur.setRange(1, 16); self.hyp_blur.setValue(4)
        self.hyp_deflicker = QDoubleSpinBox(); self.hyp_deflicker.setRange(0.0, 1.0); self.hyp_deflicker.setSingleStep(0.1); self.hyp_deflicker.setValue(0.50)
        r_hyp.addWidget(QLabel(tr('Speed'))); r_hyp.addWidget(self.hyp_speed)
        r_hyp.addWidget(QLabel(tr('Trail Frames'))); r_hyp.addWidget(self.hyp_blur)
        r_hyp.addWidget(QLabel(tr('Deflicker'))); r_hyp.addWidget(self.hyp_deflicker)
        form.addRow(tr('Video Hyperlapse Settings'), r_hyp)

        btn_hyp = QPushButton(tr('Render Video Motion-Blur Hyperlapse MP4 & Import'))
        btn_hyp.clicked.connect(self._render_hyperlapse)
        form.addRow('', btn_hyp)

        dir_row = QHBoxLayout()
        self.tl_dir = QLineEdit()
        self.tl_dir.setPlaceholderText(tr('Select folder of sequential JPG/PNG photos…'))
        btn_browse = QPushButton(tr('Browse…'))
        btn_browse.clicked.connect(self._pick_photo_dir)
        dir_row.addWidget(self.tl_dir, 1)
        dir_row.addWidget(btn_browse)
        form.addRow(tr('Photo Sequence Folder'), dir_row)

        r_photo = QHBoxLayout()
        self.tl_fps = QDoubleSpinBox(); self.tl_fps.setRange(12.0, 60.0); self.tl_fps.setValue(30.0); self.tl_fps.setSuffix(' fps')
        self.tl_drift = QDoubleSpinBox(); self.tl_drift.setRange(0.0, 0.25); self.tl_drift.setSingleStep(0.02); self.tl_drift.setValue(0.06)
        r_photo.addWidget(QLabel(tr('Output FPS'))); r_photo.addWidget(self.tl_fps)
        r_photo.addWidget(QLabel(tr('Zoom Drift'))); r_photo.addWidget(self.tl_drift)
        form.addRow(tr('Photo Time-Lapse Options'), r_photo)
        layout.addLayout(form)

        btn_tl = QPushButton(tr('Compile Photo Folder Time-Lapse MP4 & Import'))
        btn_tl.clicked.connect(self._render_photo_tl)
        layout.addWidget(btn_tl)
        layout.addStretch(1)
        return tab

    def _pick_photo_dir(self):
        d = QFileDialog.getExistingDirectory(self, tr('Select Photo Sequence Folder'))
        if d:
            self.tl_dir.setText(d)

    def _render_hyperlapse(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('Hyperlapse & Photo Time-Lapse'), tr('Please import a video clip first.'))
            return
        out = _optics_out_dir(self._window) / f'{Path(m.path).stem}_hyperlapse_{uuid4().hex[:6]}.mp4'
        try:
            res = render_video_hyperlapse(
                m.path, out,
                speed_factor=self.hyp_speed.value(),
                motion_blur_frames=self.hyp_blur.value(),
                deflicker=self.hyp_deflicker.value(),
            )
            self._import_mp4(res.output_mp4, 'Hyperlapse')
            self.status_lbl.setText(tr('Hyperlapse rendered ({n} frames, {spd}x) -> {name}', n=res.output_frames_written, spd=res.effective_speed, name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Hyperlapse & Photo Time-Lapse'), str(exc))

    def _render_photo_tl(self):
        folder = self.tl_dir.text().strip()
        if not folder or not Path(folder).is_dir():
            QMessageBox.information(self, tr('Hyperlapse & Photo Time-Lapse'), tr('Please choose a valid photo folder first.'))
            return
        out = _optics_out_dir(self._window) / f'photo_timelapse_{uuid4().hex[:6]}.mp4'
        try:
            res = render_photo_timelapse(
                folder, out,
                fps=self.tl_fps.value(),
                deflicker=self.hyp_deflicker.value(),
                pan_zoom_amount=self.tl_drift.value(),
            )
            self._import_mp4(res.output_mp4, 'TimeLapse')
            self.status_lbl.setText(tr('Photo time-lapse compiled ({n} photos) -> {name}', n=res.output_frames_written, name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Hyperlapse & Photo Time-Lapse'), str(exc))


def open_optics_cst_studio_dialog(window, initial_tab: int = 0) -> None:
    dlg = OpticsCstStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()
