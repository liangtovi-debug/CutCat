"""Creative Motion & Stylize Lab: Skin-Tone I-Line Align, Weather/Anime/Color-Splash VFX, Lower-Thirds & Progress Timer."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
    QTabWidget, QVBoxLayout, QWidget,
)

from .color_skin_align import analyze_and_align_skin_tone
from .i18n import tr
from .lut_lab import eval_cube_lut_trilinear, load_cube_lut
from .media import probe
from .motion_lower_thirds import (
    LOWER_THIRD_STYLES, render_lower_third_frame_rgb,
    render_lower_third_overlay_video,
)
from .progress_timer_overlay import apply_progress_timer_frame_rgb, render_progress_timer_video
from .ui_color_advanced import _lut_output_dir, _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens
from .vfx_particles import PARTICLE_STYLES, apply_particles_frame_rgb, render_particles_video
from .vfx_stylize_pro import (
    STYLIZE_MODES, apply_anime_cel_shade_rgb, apply_color_splash_rgb,
    apply_manga_halftone_rgb, render_stylize_pro_video,
)


def _creative_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_creative_vfx') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_creative_vfx')
    base.mkdir(parents=True, exist_ok=True)
    return base


class CreativeMotionLabDialog(QDialog):
    """4-Tab Creative VFX & Motion Lab: Skin-Tone Align, Weather/Stylize VFX, Lower-Thirds & Progress Timer."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._sample_rgb = _sample_window_preview_rgb(window, 400, 225)

        self.setWindowTitle(tr('Creative VFX & Motion Lab · Skin-Tone Align, Particles/Anime, Lower-Thirds & Timer'))
        self.resize(780, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel(tr('Target Video Clip')))
        self.src_combo = QComboBox()
        for m in self._video_media:
            self.src_combo.addItem(m.name, m.id)
        src_row.addWidget(self.src_combo, 1)
        root.addLayout(src_row)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_skin_tab(), tr('Auto Skin-Tone I-Line Align'))
        self.tabs.addTab(self._build_vfx_tab(), tr('Weather, Anime & Color Splash'))
        self.tabs.addTab(self._build_lower_third_tab(), tr('Animated Lower-Thirds'))
        self.tabs.addTab(self._build_timer_tab(), tr('Progress Bar & Countdown'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_skin_preview()
        self._refresh_vfx_preview()
        self._refresh_lt_preview()
        self._refresh_timer_preview()
        apply_ui_layout_tokens(self)

    def _current_media(self):
        mid = self.src_combo.currentData()
        return next((m for m in self._video_media if m.id == mid), None)

    def _import_mp4(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Auto Skin-Tone I-Line Aligner & Gray-World Auto WB ---
    def _build_skin_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Detects human facial skin automatically via YuNet and rotates its Rec.709 hue cleanly onto the canonical 123° Skin-Tone I-Line (falls back to Gray-World Auto WB on scenery shots).'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        self.skin_preview = QLabel()
        self.skin_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.skin_preview.setMinimumHeight(210)
        self.skin_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.skin_preview)

        form = QFormLayout()
        self.skin_str = QDoubleSpinBox(); self.skin_str.setRange(0.1, 1.0); self.skin_str.setSingleStep(0.1); self.skin_str.setValue(0.75)
        self.skin_str.valueChanged.connect(self._refresh_skin_preview)
        form.addRow(tr('Correction Strength'), self.skin_str)
        layout.addLayout(form)

        self.skin_readout = QLabel('')
        layout.addWidget(self.skin_readout)

        btn = QPushButton(tr('Auto-Align Skin Tone / WB & Apply 3D LUT (1 Undo)'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._apply_skin_lut)
        layout.addWidget(btn)
        return tab

    def _refresh_skin_preview(self):
        tmp_cube = Path(tempfile.gettempdir()) / 'cutcat_skin_preview.cube'
        res = analyze_and_align_skin_tone(self._sample_rgb, tmp_cube, strength=float(self.skin_str.value()))
        if res.cube_path and res.cube_path.is_file():
            lut = load_cube_lut(res.cube_path)
            f = self._sample_rgb.astype(np.float32) / 255.0
            graded = np.clip(np.round(eval_cube_lut_trilinear(lut, f) * 255.0), 0, 255).astype(np.uint8)
        else:
            graded = self._sample_rgb.copy()
        w = graded.shape[1]
        comp = graded.copy()
        comp[:, :w // 2] = self._sample_rgb[:, :w // 2]
        comp[:, max(0, w // 2 - 1):min(w, w // 2 + 1)] = (167, 139, 250)
        self.skin_preview.setPixmap(_rgb_to_pixmap(comp))
        if res.mode == 'skin_iline':
            self.skin_readout.setText(tr(
                'Detected {faces} face(s) · Skin hue {ang:.1f}° -> 123.0° (rotate {rot:+.1f}°)',
                faces=res.detected_faces, ang=res.measured_angle_deg, rot=res.rotation_deg,
            ))
        else:
            self.skin_readout.setText(tr(
                'No face in frame · Gray-World Auto WB gains R={r:.2f} G={g:.2f} B={b:.2f}',
                r=res.wb_gains[0], g=res.wb_gains[1], b=res.wb_gains[2],
            ))

    def _apply_skin_lut(self):
        out_cube = _lut_output_dir(self._window) / f'skin_align_{uuid4().hex[:8]}.cube'
        res = analyze_and_align_skin_tone(self._sample_rgb, out_cube, strength=float(self.skin_str.value()))
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is not None and res.cube_path:
            g = deepcopy(clip.grade)
            g.enabled = True
            g.lut_path = str(res.cube_path.resolve())
            g.lut_strength = 1.0
            self._window.edit(lambda: self._window.editor.update_clip(clip.id, grade=g))
            self.status_lbl.setText(tr('Applied Auto Skin-Tone / WB 3D LUT onto clip (1 Undo).'))
        else:
            self.status_lbl.setText(tr('Saved Auto Skin-Tone / WB LUT -> {name}', name=out_cube.name))

    # --- Tab 2: Atmospheric Particles, Speed-Lines, Color Splash & Anime/Manga Stylize ---
    def _build_vfx_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.vfx_preview = QLabel()
        self.vfx_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vfx_preview.setMinimumHeight(200)
        self.vfx_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.vfx_preview)

        form = QFormLayout()
        self.fx_combo = QComboBox()
        for key, lbl in PARTICLE_STYLES:
            self.fx_combo.addItem(tr(lbl), f'part:{key}')
        for key, lbl in STYLIZE_MODES:
            self.fx_combo.addItem(tr(lbl), f'sty:{key}')
        self.fx_combo.currentIndexChanged.connect(self._refresh_vfx_preview)
        form.addRow(tr('Creative Effect'), self.fx_combo)

        p_row = QHBoxLayout()
        self.fx_dens = QDoubleSpinBox(); self.fx_dens.setRange(0.1, 1.0); self.fx_dens.setSingleStep(0.1); self.fx_dens.setValue(0.65)
        self.fx_int = QDoubleSpinBox(); self.fx_int.setRange(0.1, 1.0); self.fx_int.setSingleStep(0.1); self.fx_int.setValue(0.80)
        self.fx_hue = QDoubleSpinBox(); self.fx_hue.setRange(0.0, 360.0); self.fx_hue.setSingleStep(15.0); self.fx_hue.setValue(0.0); self.fx_hue.setSuffix('°')
        for sp in (self.fx_dens, self.fx_int, self.fx_hue):
            sp.valueChanged.connect(self._refresh_vfx_preview)
        p_row.addWidget(QLabel(tr('Density'))); p_row.addWidget(self.fx_dens)
        p_row.addWidget(QLabel(tr('Strength'))); p_row.addWidget(self.fx_int)
        p_row.addWidget(QLabel(tr('Splash Hue'))); p_row.addWidget(self.fx_hue)
        form.addRow(tr('Effect Controls'), p_row)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Creative VFX Video & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_creative_vfx)
        layout.addWidget(btn)
        return tab

    def _refresh_vfx_preview(self):
        code = str(self.fx_combo.currentData() or 'part:snow')
        kind, mode = code.split(':', 1)
        if kind == 'part':
            prev = apply_particles_frame_rgb(self._sample_rgb, 15, style=mode, density=self.fx_dens.value(), intensity=self.fx_int.value())
        elif mode == 'anime_cel':
            prev = apply_anime_cel_shade_rgb(self._sample_rgb)
        elif mode == 'manga_halftone':
            prev = apply_manga_halftone_rgb(self._sample_rgb)
        else:
            prev = apply_color_splash_rgb(self._sample_rgb, target_hue_deg=self.fx_hue.value())
        self.vfx_preview.setPixmap(_rgb_to_pixmap(prev))

    def _run_creative_vfx(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        code = str(self.fx_combo.currentData() or 'part:snow')
        kind, mode = code.split(':', 1)
        out = _creative_out_dir(self._window) / f'{Path(media.name).stem}_{mode}_{uuid4().hex[:6]}.mp4'
        if kind == 'part':
            res = render_particles_video(media.path, out, style=mode, density=self.fx_dens.value(), intensity=self.fx_int.value())
        else:
            res = render_stylize_pro_video(media.path, out, mode=mode, target_hue_deg=self.fx_hue.value())
        self._import_mp4(res, mode)
        self.status_lbl.setText(tr('Creative VFX rendered cleanly -> {name}', name=res.name))

    # --- Tab 3: Animated Lower-Third Title Cards ---
    def _build_lower_third_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.lt_preview = QLabel()
        self.lt_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lt_preview.setMinimumHeight(200)
        self.lt_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.lt_preview)

        form = QFormLayout()
        self.lt_title = QLineEdit(tr('Alex Lin · Director'))
        self.lt_sub = QLineEdit(tr('Behind the Scenes · 4K Master'))
        self.lt_style = QComboBox()
        for key, lbl in LOWER_THIRD_STYLES:
            self.lt_style.addItem(tr(lbl), key)
        self.lt_pos = QComboBox()
        for key, lbl in (('bottom_left', tr('Bottom Left')), ('bottom_right', tr('Bottom Right')), ('top_left', tr('Top Left'))):
            self.lt_pos.addItem(lbl, key)
        self.lt_accent = QComboBox()
        for lbl, hx in ((tr('Studio Violet'), '#7C5CFF'), (tr('Sunset Amber'), '#F59E0B'), (tr('Cinema Crimson'), '#EF4444'), (tr('Neon Cyan'), '#06B6D4')):
            self.lt_accent.addItem(lbl, hx)

        for w in (self.lt_title, self.lt_sub):
            w.textChanged.connect(self._refresh_lt_preview)
        for c in (self.lt_style, self.lt_pos, self.lt_accent):
            c.currentIndexChanged.connect(self._refresh_lt_preview)

        form.addRow(tr('Title Line'), self.lt_title)
        form.addRow(tr('Subtitle / Role'), self.lt_sub)
        form.addRow(tr('Lower-Third Style'), self.lt_style)
        r_pa = QHBoxLayout(); r_pa.addWidget(self.lt_pos, 1); r_pa.addWidget(self.lt_accent, 1)
        form.addRow(tr('Position & Accent'), r_pa)
        layout.addLayout(form)

        btn = QPushButton(tr('Burn Animated Lower-Third & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_lower_third)
        layout.addWidget(btn)
        return tab

    def _refresh_lt_preview(self):
        prev = render_lower_third_frame_rgb(
            self._sample_rgb, 0.5,
            title=self.lt_title.text(), subtitle=self.lt_sub.text(),
            style=str(self.lt_style.currentData() or 'accent_bar'),
            accent_hex=str(self.lt_accent.currentData() or '#7C5CFF'),
            position=str(self.lt_pos.currentData() or 'bottom_left'),
        )
        self.lt_preview.setPixmap(_rgb_to_pixmap(prev))

    def _run_lower_third(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        out = _creative_out_dir(self._window) / f'{Path(media.name).stem}_lower3rd_{uuid4().hex[:6]}.mp4'
        res = render_lower_third_overlay_video(
            media.path, out, title=self.lt_title.text(), subtitle=self.lt_sub.text(),
            style=str(self.lt_style.currentData() or 'accent_bar'),
            accent_hex=str(self.lt_accent.currentData() or '#7C5CFF'),
            position=str(self.lt_pos.currentData() or 'bottom_left'),
        )
        self._import_mp4(res, 'LowerThird')
        self.status_lbl.setText(tr('Animated lower-third burned cleanly -> {name}', name=res.name))

    # --- Tab 4: Video Progress Bar & Countdown Timer Overlay ---
    def _build_timer_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.tm_preview = QLabel()
        self.tm_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tm_preview.setMinimumHeight(200)
        self.tm_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.tm_preview)

        form = QFormLayout()
        self.tm_pos = QComboBox()
        self.tm_pos.addItem(tr('Bottom Edge Bar'), 'bottom')
        self.tm_pos.addItem(tr('Top Edge Bar'), 'top')
        self.tm_pos.addItem(tr('Timer Only (No Bar)'), 'none')
        self.tm_height = QSpinBox(); self.tm_height.setRange(4, 32); self.tm_height.setValue(10); self.tm_height.setSuffix(' px')
        self.tm_mode = QComboBox()
        self.tm_mode.addItem(tr('Elapsed Timer (MM:SS)'), 'elapsed')
        self.tm_mode.addItem(tr('Countdown Timer (-MM:SS)'), 'countdown')
        self.tm_mode.addItem(tr('Progress Bar Only (No Timer)'), 'none')
        self.tm_accent = QComboBox()
        for lbl, hx in ((tr('Studio Violet'), '#7C5CFF'), (tr('Sunset Amber'), '#F59E0B'), (tr('Emerald Mint'), '#10B981'), (tr('Cinema Crimson'), '#EF4444')):
            self.tm_accent.addItem(lbl, hx)

        for w in (self.tm_pos, self.tm_mode, self.tm_accent):
            w.currentIndexChanged.connect(self._refresh_timer_preview)
        self.tm_height.valueChanged.connect(self._refresh_timer_preview)

        form.addRow(tr('Progress Bar Position'), self.tm_pos)
        form.addRow(tr('Bar Thickness'), self.tm_height)
        form.addRow(tr('Timer Display Mode'), self.tm_mode)
        form.addRow(tr('Accent Theme Color'), self.tm_accent)
        layout.addLayout(form)

        btn = QPushButton(tr('Burn Progress Bar / Timer & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_progress_timer)
        layout.addWidget(btn)
        return tab

    def _refresh_timer_preview(self):
        prev = apply_progress_timer_frame_rgb(
            self._sample_rgb, 0.62, 18.0, 30.0,
            bar_position=str(self.tm_pos.currentData() or 'bottom'),
            bar_height_px=int(self.tm_height.value()),
            accent_hex=str(self.tm_accent.currentData() or '#7C5CFF'),
            timer_mode=str(self.tm_mode.currentData() or 'elapsed'),
        )
        self.tm_preview.setPixmap(_rgb_to_pixmap(prev))

    def _run_progress_timer(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        out = _creative_out_dir(self._window) / f'{Path(media.name).stem}_timer_{uuid4().hex[:6]}.mp4'
        res = render_progress_timer_video(
            media.path, out,
            bar_position=str(self.tm_pos.currentData() or 'bottom'),
            bar_height_px=int(self.tm_height.value()),
            accent_hex=str(self.tm_accent.currentData() or '#7C5CFF'),
            timer_mode=str(self.tm_mode.currentData() or 'elapsed'),
        )
        self._import_mp4(res, 'Timer')
        self.status_lbl.setText(tr('Progress bar / timer burned cleanly -> {name}', name=res.name))


def open_creative_motion_lab_dialog(window, initial_tab: int = 0):
    dlg = CreativeMotionLabDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
