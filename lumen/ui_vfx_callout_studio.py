"""Motion VFX, Callouts & Watermark Studio: Camera Shake, RGB Glitch/VHS/CRT, Magnifier Loupe & Watermark."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QTabWidget, QVBoxLayout, QWidget,
)

from .callout_loupe_vfx import (
    CALLOUT_STYLES, CalloutLoupeConfig, apply_callout_loupe_rgb, render_callout_loupe_video,
)
from .camera_shake_vfx import (
    SHAKE_PRESETS, CameraShakeConfig, apply_camera_shake_rgb, render_camera_shake_video,
)
from .i18n import tr
from .media import probe
from .retro_glitch_vfx import (
    RETRO_GLITCH_MODES, RetroGlitchConfig, apply_retro_glitch_rgb, render_retro_glitch_video,
)
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens
from .watermark_studio import (
    WATERMARK_ANCHORS, WATERMARK_MODES, WatermarkConfig, apply_watermark_rgb, render_watermark_video,
)


def _vfx_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_vfx_callout') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_vfx_callout')
    base.mkdir(parents=True, exist_ok=True)
    return base


class VfxCalloutStudioDialog(QDialog):
    """4-Tab Motion VFX & Packaging Suite: Camera Shake, Glitch/VHS/CRT, Magnifier Loupe & Watermark."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._sample_rgb = _sample_window_preview_rgb(window, 420, 236)

        self.setWindowTitle(tr('Motion VFX, Callouts & Watermark Studio'))
        self.resize(820, 660)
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
        self.tabs.addTab(self._build_shake_tab(), tr('Camera Shake Synthesizer'))
        self.tabs.addTab(self._build_glitch_tab(), tr('RGB Glitch & VHS / CRT'))
        self.tabs.addTab(self._build_loupe_tab(), tr('Magnifier Loupe & Callout'))
        self.tabs.addTab(self._build_watermark_tab(), tr('Watermark & Anti-Leak Proof'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_shake_preview()
        self._refresh_glitch_preview()
        self._refresh_loupe_preview()
        self._refresh_watermark_preview()
        apply_ui_layout_tokens(self)

    def _current_media(self):
        mid = self.src_combo.currentData()
        return next((m for m in self._video_media if m.id == mid), None)

    def _import_mp4(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Camera Shake ---
    def _build_shake_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.shake_preview = QLabel()
        self.shake_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.shake_preview.setMinimumHeight(210)
        self.shake_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.shake_preview)

        form = QFormLayout()
        self.shake_preset = QComboBox()
        for k, lbl in SHAKE_PRESETS:
            self.shake_preset.addItem(tr(lbl), k)
        self.shake_preset.currentIndexChanged.connect(self._refresh_shake_preview)
        form.addRow(tr('Motion Shake Preset'), self.shake_preset)

        r1 = QHBoxLayout()
        self.shake_amp = QDoubleSpinBox(); self.shake_amp.setRange(0.0, 1.5); self.shake_amp.setSingleStep(0.1); self.shake_amp.setValue(0.60)
        self.shake_speed = QDoubleSpinBox(); self.shake_speed.setRange(0.25, 3.0); self.shake_speed.setSingleStep(0.25); self.shake_speed.setValue(1.0); self.shake_speed.setSuffix('x')
        self.shake_rot = QDoubleSpinBox(); self.shake_rot.setRange(0.0, 12.0); self.shake_rot.setSingleStep(0.5); self.shake_rot.setValue(2.5); self.shake_rot.setSuffix('°')
        self.shake_blur = QDoubleSpinBox(); self.shake_blur.setRange(0.0, 1.0); self.shake_blur.setSingleStep(0.1); self.shake_blur.setValue(0.35)
        for sp in (self.shake_amp, self.shake_speed, self.shake_rot, self.shake_blur):
            sp.valueChanged.connect(self._refresh_shake_preview)
        r1.addWidget(QLabel(tr('Intensity'))); r1.addWidget(self.shake_amp)
        r1.addWidget(QLabel(tr('Speed'))); r1.addWidget(self.shake_speed)
        r1.addWidget(QLabel(tr('Roll'))); r1.addWidget(self.shake_rot)
        r1.addWidget(QLabel(tr('Motion Blur'))); r1.addWidget(self.shake_blur)
        form.addRow(tr('Shake Dynamics'), r1)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Camera-Shake MP4 & Import'))
        btn.clicked.connect(self._render_shake)
        layout.addWidget(btn)
        return tab

    def _shake_cfg(self) -> CameraShakeConfig:
        return CameraShakeConfig(
            preset=str(self.shake_preset.currentData() or 'handheld_docu'),
            intensity=self.shake_amp.value(),
            speed=self.shake_speed.value(),
            rotation_deg=self.shake_rot.value(),
            motion_blur=self.shake_blur.value(),
        )

    def _refresh_shake_preview(self):
        out = apply_camera_shake_rgb(self._sample_rgb, frame_idx=8, fps=30.0, cfg=self._shake_cfg())
        self.shake_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 205, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_shake(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('Camera Shake Synthesizer'), tr('Please import a video clip first.'))
            return
        out = _vfx_out_dir(self._window) / f'{Path(m.path).stem}_shake_{uuid4().hex[:6]}.mp4'
        try:
            render_camera_shake_video(m.path, out, self._shake_cfg())
            self._import_mp4(out, 'CamShake')
            self.status_lbl.setText(tr('Camera shake VFX rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Camera Shake Synthesizer'), str(exc))

    # --- Tab 2: RGB Glitch, VHS & CRT ---
    def _build_glitch_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.glitch_preview = QLabel()
        self.glitch_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.glitch_preview.setMinimumHeight(210)
        self.glitch_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.glitch_preview)

        form = QFormLayout()
        self.glitch_mode = QComboBox()
        for k, lbl in RETRO_GLITCH_MODES:
            self.glitch_mode.addItem(tr(lbl), k)
        self.glitch_mode.currentIndexChanged.connect(self._refresh_glitch_preview)
        form.addRow(tr('Retro / Glitch Style'), self.glitch_mode)

        r1 = QHBoxLayout()
        self.glitch_amp = QDoubleSpinBox(); self.glitch_amp.setRange(0.0, 1.0); self.glitch_amp.setSingleStep(0.1); self.glitch_amp.setValue(0.65)
        self.glitch_rgb = QDoubleSpinBox(); self.glitch_rgb.setRange(0.0, 36.0); self.glitch_rgb.setSingleStep(2.0); self.glitch_rgb.setValue(10.0); self.glitch_rgb.setSuffix(' px')
        self.glitch_scan = QDoubleSpinBox(); self.glitch_scan.setRange(0.0, 0.8); self.glitch_scan.setSingleStep(0.05); self.glitch_scan.setValue(0.25)
        self.glitch_osd = QCheckBox(tr('Retro VHS Timestamp'))
        for w in (self.glitch_amp, self.glitch_rgb, self.glitch_scan):
            w.valueChanged.connect(self._refresh_glitch_preview)
        self.glitch_osd.toggled.connect(self._refresh_glitch_preview)
        r1.addWidget(QLabel(tr('Intensity'))); r1.addWidget(self.glitch_amp)
        r1.addWidget(QLabel(tr('RGB Shift'))); r1.addWidget(self.glitch_rgb)
        r1.addWidget(QLabel(tr('Scanlines'))); r1.addWidget(self.glitch_scan)
        r1.addWidget(self.glitch_osd)
        form.addRow(tr('Signal Parameters'), r1)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Glitch / Retro VHS MP4 & Import'))
        btn.clicked.connect(self._render_glitch)
        layout.addWidget(btn)
        return tab

    def _glitch_cfg(self) -> RetroGlitchConfig:
        return RetroGlitchConfig(
            mode=str(self.glitch_mode.currentData() or 'rgb_glitch'),
            intensity=self.glitch_amp.value(),
            chromatic_shift=self.glitch_rgb.value(),
            scanline_alpha=self.glitch_scan.value(),
            show_vhs_timestamp=self.glitch_osd.isChecked(),
        )

    def _refresh_glitch_preview(self):
        out = apply_retro_glitch_rgb(self._sample_rgb, frame_idx=12, fps=30.0, cfg=self._glitch_cfg())
        self.glitch_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 205, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_glitch(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('RGB Glitch & VHS / CRT'), tr('Please import a video clip first.'))
            return
        out = _vfx_out_dir(self._window) / f'{Path(m.path).stem}_retro_{uuid4().hex[:6]}.mp4'
        try:
            render_retro_glitch_video(m.path, out, self._glitch_cfg())
            self._import_mp4(out, 'RetroFX')
            self.status_lbl.setText(tr('Retro/Glitch VFX rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('RGB Glitch & VHS / CRT'), str(exc))

    # --- Tab 3: Magnifier Loupe & Callout ---
    def _build_loupe_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.loupe_preview = QLabel()
        self.loupe_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loupe_preview.setMinimumHeight(210)
        self.loupe_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.loupe_preview)

        form = QFormLayout()
        self.loupe_style = QComboBox()
        for k, lbl in CALLOUT_STYLES:
            self.loupe_style.addItem(tr(lbl), k)
        self.loupe_style.currentIndexChanged.connect(self._refresh_loupe_preview)
        form.addRow(tr('Annotation Style'), self.loupe_style)

        self.loupe_text = QLineEdit(tr('Key Detail'))
        self.loupe_text.textChanged.connect(self._refresh_loupe_preview)
        form.addRow(tr('Callout Label'), self.loupe_text)

        r1 = QHBoxLayout()
        self.loupe_x = QDoubleSpinBox(); self.loupe_x.setRange(0.10, 0.90); self.loupe_x.setSingleStep(0.05); self.loupe_x.setValue(0.55)
        self.loupe_y = QDoubleSpinBox(); self.loupe_y.setRange(0.10, 0.90); self.loupe_y.setSingleStep(0.05); self.loupe_y.setValue(0.45)
        self.loupe_zoom = QDoubleSpinBox(); self.loupe_zoom.setRange(1.5, 4.5); self.loupe_zoom.setSingleStep(0.25); self.loupe_zoom.setValue(2.5); self.loupe_zoom.setSuffix('x')
        self.loupe_dur = QDoubleSpinBox(); self.loupe_dur.setRange(0.5, 20.0); self.loupe_dur.setValue(3.5); self.loupe_dur.setSuffix(' s')
        for sp in (self.loupe_x, self.loupe_y, self.loupe_zoom, self.loupe_dur):
            sp.valueChanged.connect(self._refresh_loupe_preview)
        r1.addWidget(QLabel('X')); r1.addWidget(self.loupe_x)
        r1.addWidget(QLabel('Y')); r1.addWidget(self.loupe_y)
        r1.addWidget(QLabel(tr('Zoom'))); r1.addWidget(self.loupe_zoom)
        r1.addWidget(QLabel(tr('Duration'))); r1.addWidget(self.loupe_dur)
        form.addRow(tr('Target & Magnification'), r1)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Magnifier / Callout MP4 & Import'))
        btn.clicked.connect(self._render_loupe)
        layout.addWidget(btn)
        return tab

    def _loupe_cfg(self) -> CalloutLoupeConfig:
        return CalloutLoupeConfig(
            style=str(self.loupe_style.currentData() or 'magnifier_loupe'),
            target_x=self.loupe_x.value(),
            target_y=self.loupe_y.value(),
            zoom_factor=self.loupe_zoom.value(),
            label_text=self.loupe_text.text().strip(),
            start_sec=0.0,
            duration_sec=self.loupe_dur.value(),
        )

    def _refresh_loupe_preview(self):
        out = apply_callout_loupe_rgb(self._sample_rgb, frame_idx=30, fps=30.0, cfg=self._loupe_cfg())
        self.loupe_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 205, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_loupe(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('Magnifier Loupe & Callout'), tr('Please import a video clip first.'))
            return
        out = _vfx_out_dir(self._window) / f'{Path(m.path).stem}_callout_{uuid4().hex[:6]}.mp4'
        try:
            render_callout_loupe_video(m.path, out, self._loupe_cfg())
            self._import_mp4(out, 'Callout')
            self.status_lbl.setText(tr('Callout/Loupe video rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Magnifier Loupe & Callout'), str(exc))

    # --- Tab 4: Visual Watermark & Anti-Leak Proof ---
    def _build_watermark_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.wm_preview = QLabel()
        self.wm_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.wm_preview.setMinimumHeight(210)
        self.wm_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.wm_preview)

        form = QFormLayout()
        r_m = QHBoxLayout()
        self.wm_mode = QComboBox()
        for k, lbl in WATERMARK_MODES:
            self.wm_mode.addItem(tr(lbl), k)
        self.wm_anchor = QComboBox()
        for k, lbl in WATERMARK_ANCHORS:
            self.wm_anchor.addItem(tr(lbl), k)
        self.wm_anchor.setCurrentIndex(3)
        r_m.addWidget(self.wm_mode, 2)
        r_m.addWidget(self.wm_anchor, 1)
        form.addRow(tr('Watermark Mode & Anchor'), r_m)

        self.wm_text = QLineEdit('CUTCAT STUDIO · DRAFT')
        form.addRow(tr('Watermark Text'), self.wm_text)

        logo_row = QHBoxLayout()
        self.wm_logo = QLineEdit()
        self.wm_logo.setPlaceholderText(tr('Optional transparent PNG logo…'))
        btn_logo = QPushButton(tr('Choose Logo…'))
        btn_logo.clicked.connect(self._pick_logo)
        logo_row.addWidget(self.wm_logo, 1)
        logo_row.addWidget(btn_logo)
        form.addRow(tr('Custom PNG Logo'), logo_row)

        r_p = QHBoxLayout()
        self.wm_opacity = QDoubleSpinBox(); self.wm_opacity.setRange(0.08, 1.0); self.wm_opacity.setSingleStep(0.05); self.wm_opacity.setValue(0.55)
        self.wm_scale = QDoubleSpinBox(); self.wm_scale.setRange(0.4, 2.2); self.wm_scale.setSingleStep(0.1); self.wm_scale.setValue(1.0); self.wm_scale.setSuffix('x')
        r_p.addWidget(QLabel(tr('Opacity'))); r_p.addWidget(self.wm_opacity)
        r_p.addWidget(QLabel(tr('Scale'))); r_p.addWidget(self.wm_scale)
        form.addRow(tr('Appearance'), r_p)
        layout.addLayout(form)

        for w in (self.wm_mode, self.wm_anchor):
            w.currentIndexChanged.connect(self._refresh_watermark_preview)
        self.wm_text.textChanged.connect(self._refresh_watermark_preview)
        self.wm_logo.textChanged.connect(self._refresh_watermark_preview)
        self.wm_opacity.valueChanged.connect(self._refresh_watermark_preview)
        self.wm_scale.valueChanged.connect(self._refresh_watermark_preview)

        btn = QPushButton(tr('Render Watermarked MP4 & Import'))
        btn.clicked.connect(self._render_watermark)
        layout.addWidget(btn)
        return tab

    def _pick_logo(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Select Transparent PNG Logo'), '', 'Images (*.png *.webp)')
        if p:
            self.wm_logo.setText(p)

    def _wm_cfg(self) -> WatermarkConfig:
        return WatermarkConfig(
            mode=str(self.wm_mode.currentData() or 'corner_bug'),
            text=self.wm_text.text().strip() or 'CUTCAT STUDIO',
            logo_path=self.wm_logo.text().strip(),
            anchor=str(self.wm_anchor.currentData() or 'bottom_right'),
            opacity=self.wm_opacity.value(),
            scale=self.wm_scale.value(),
        )

    def _refresh_watermark_preview(self):
        out = apply_watermark_rgb(self._sample_rgb, frame_idx=24, fps=30.0, cfg=self._wm_cfg())
        self.wm_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 205, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_watermark(self):
        m = self._current_media()
        if m is None:
            QMessageBox.information(self, tr('Watermark & Anti-Leak Proof'), tr('Please import a video clip first.'))
            return
        out = _vfx_out_dir(self._window) / f'{Path(m.path).stem}_watermark_{uuid4().hex[:6]}.mp4'
        try:
            render_watermark_video(m.path, out, self._wm_cfg())
            self._import_mp4(out, 'Watermark')
            self.status_lbl.setText(tr('Watermarked clip rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Watermark & Anti-Leak Proof'), str(exc))


def open_vfx_callout_studio_dialog(window, initial_tab: int = 0) -> None:
    dlg = VfxCalloutStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()
