"""VR 360 Reframe, 4-Point Screen Replacement & Action Ghost Clone Trail Dialog."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .ghost_clone_vfx import render_ghost_clone_trail_video
from .i18n import tr
from .media import probe
from .screen_replace_vfx import composite_screen_replace_rgb, render_screen_replace_video
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens
from .vr360_reframe import VR360_PROJECTIONS, preview_vr360_reframe_rgb, render_vr360_reframe_video


def _vr_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_compositor') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_compositor')
    base.mkdir(parents=True, exist_ok=True)
    return base


class VrCompositorDialog(QDialog):
    """3-Tab Compositing & Spatial VFX Suite: 360° VR Reframe, 4-Point Screen Replace & Ghost Clone Trail."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._sample_rgb = _sample_window_preview_rgb(window, 400, 225)
        self._insert_rgb = self._make_demo_screen_rgb()

        self.setWindowTitle(tr('VR & VFX Compositor · 360° Reframe, 4-Point Screen Replace & Ghost Clones'))
        self.resize(780, 620)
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
        self.tabs.addTab(self._build_vr_tab(), tr('360° VR Reframe & Tiny Planet'))
        self.tabs.addTab(self._build_screen_tab(), tr('4-Point Screen Replacement'))
        self.tabs.addTab(self._build_clone_tab(), tr('Action Ghost Clone Trail'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_vr_preview()
        self._refresh_screen_preview()
        apply_ui_layout_tokens(self)

    @staticmethod
    def _make_demo_screen_rgb() -> np.ndarray:
        img = np.zeros((180, 320, 3), dtype=np.uint8)
        img[:, :] = (28, 36, 68)
        cv2.rectangle(img, (16, 16), (304, 164), (124, 92, 255), 3)
        cv2.putText(img, 'SCREEN INSERT', (44, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 245, 255), 2, cv2.LINE_AA)
        return img

    def _current_media(self):
        mid = self.src_combo.currentData()
        return next((m for m in self._video_media if m.id == mid), None)

    def _import_mp4(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: 360° VR Reframe ---
    def _build_vr_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.vr_preview = QLabel()
        self.vr_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vr_preview.setMinimumHeight(210)
        self.vr_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.vr_preview)

        form = QFormLayout()
        self.vr_proj = QComboBox()
        for k, lbl in VR360_PROJECTIONS:
            self.vr_proj.addItem(tr(lbl), k)
        self.vr_proj.currentIndexChanged.connect(self._refresh_vr_preview)
        form.addRow(tr('Spherical Projection'), self.vr_proj)

        r1 = QHBoxLayout()
        self.vr_yaw = QDoubleSpinBox(); self.vr_yaw.setRange(-180.0, 180.0); self.vr_yaw.setSingleStep(10.0); self.vr_yaw.setSuffix('°')
        self.vr_pitch = QDoubleSpinBox(); self.vr_pitch.setRange(-90.0, 90.0); self.vr_pitch.setSingleStep(10.0); self.vr_pitch.setSuffix('°')
        self.vr_roll = QDoubleSpinBox(); self.vr_roll.setRange(-180.0, 180.0); self.vr_roll.setSingleStep(10.0); self.vr_roll.setSuffix('°')
        self.vr_fov = QDoubleSpinBox(); self.vr_fov.setRange(40.0, 150.0); self.vr_fov.setSingleStep(5.0); self.vr_fov.setValue(95.0); self.vr_fov.setSuffix('°')
        for sp in (self.vr_yaw, self.vr_pitch, self.vr_roll, self.vr_fov):
            sp.valueChanged.connect(self._refresh_vr_preview)
        r1.addWidget(QLabel(tr('Yaw'))); r1.addWidget(self.vr_yaw)
        r1.addWidget(QLabel(tr('Pitch'))); r1.addWidget(self.vr_pitch)
        r1.addWidget(QLabel(tr('Roll'))); r1.addWidget(self.vr_roll)
        r1.addWidget(QLabel('FOV')); r1.addWidget(self.vr_fov)
        form.addRow(tr('Virtual Camera Angles'), r1)
        layout.addLayout(form)

        btn = QPushButton(tr('Render 360° Reframed Video & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_vr)
        layout.addWidget(btn)
        return tab

    def _refresh_vr_preview(self):
        prev = preview_vr360_reframe_rgb(
            self._sample_rgb,
            projection=str(self.vr_proj.currentData() or 'flat'),
            yaw_deg=self.vr_yaw.value(), pitch_deg=self.vr_pitch.value(),
            roll_deg=self.vr_roll.value(), fov_deg=self.vr_fov.value(),
            out_width=384, out_height=216,
        )
        self.vr_preview.setPixmap(_rgb_to_pixmap(prev))

    def _run_vr(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        proj = str(self.vr_proj.currentData() or 'flat')
        out = _vr_out_dir(self._window) / f'{Path(media.name).stem}_vr360_{proj}_{uuid4().hex[:6]}.mp4'
        res = render_vr360_reframe_video(
            media.path, out, projection=proj,
            yaw_deg=self.vr_yaw.value(), pitch_deg=self.vr_pitch.value(),
            roll_deg=self.vr_roll.value(), fov_deg=self.vr_fov.value(),
            out_width=self._window.project.width, out_height=self._window.project.height,
        )
        self._import_mp4(res, 'VR360')
        self.status_lbl.setText(tr('360° VR reframe rendered cleanly -> {name}', name=res.name))

    # --- Tab 2: 4-Point Screen Replacement ---
    def _build_screen_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.scr_preview = QLabel()
        self.scr_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scr_preview.setMinimumHeight(200)
        self.scr_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.scr_preview)

        form = QFormLayout()
        ins_row = QHBoxLayout()
        self.ins_edit = QLineEdit()
        self.ins_edit.setPlaceholderText(tr('Select replacement image or video to warp onto screen…'))
        pick = QPushButton(tr('Browse…'))
        pick.clicked.connect(self._pick_insert_media)
        ins_row.addWidget(self.ins_edit, 1); ins_row.addWidget(pick)
        form.addRow(tr('Insert Screen Content'), ins_row)

        self.q_tlx = QDoubleSpinBox(); self.q_tlx.setRange(0.0, 1.0); self.q_tlx.setSingleStep(0.02); self.q_tlx.setValue(0.28)
        self.q_tly = QDoubleSpinBox(); self.q_tly.setRange(0.0, 1.0); self.q_tly.setSingleStep(0.02); self.q_tly.setValue(0.18)
        self.q_brx = QDoubleSpinBox(); self.q_brx.setRange(0.0, 1.0); self.q_brx.setSingleStep(0.02); self.q_brx.setValue(0.76)
        self.q_bry = QDoubleSpinBox(); self.q_bry.setRange(0.0, 1.0); self.q_bry.setSingleStep(0.02); self.q_bry.setValue(0.74)
        self.scr_glare = QDoubleSpinBox(); self.scr_glare.setRange(0.0, 0.5); self.scr_glare.setSingleStep(0.04); self.scr_glare.setValue(0.14)
        for sp in (self.q_tlx, self.q_tly, self.q_brx, self.q_bry, self.scr_glare):
            sp.valueChanged.connect(self._refresh_screen_preview)
        r_c = QHBoxLayout()
        r_c.addWidget(QLabel('TL')); r_c.addWidget(self.q_tlx); r_c.addWidget(self.q_tly)
        r_c.addWidget(QLabel('BR')); r_c.addWidget(self.q_brx); r_c.addWidget(self.q_bry)
        form.addRow(tr('Screen Quad Corners'), r_c)
        form.addRow(tr('Glass Reflection Sheen'), self.scr_glare)
        layout.addLayout(form)

        btn = QPushButton(tr('Render 4-Point Screen Replacement & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_screen_replace)
        layout.addWidget(btn)
        return tab

    def _pick_insert_media(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose Screen Insert Image or Video'), '', 'Media (*.png *.jpg *.jpeg *.webp *.mp4 *.mov)')
        if path:
            self.ins_edit.setText(path)
            p = Path(path)
            if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'):
                bgr = cv2.imread(path)
                if bgr is not None:
                    self._insert_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                cap = cv2.VideoCapture(path)
                ok, bgr = cap.read() if cap.isOpened() else (False, None)
                cap.release()
                if ok and bgr is not None:
                    self._insert_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._refresh_screen_preview()

    def _current_quad(self):
        x0, y0 = self.q_tlx.value(), self.q_tly.value()
        x1, y1 = max(x0 + 0.06, self.q_brx.value()), max(y0 + 0.06, self.q_bry.value())
        return ((x0, y0), (x1, y0 + 0.03), (x1 - 0.02, y1), (x0 + 0.02, y1 - 0.02))

    def _refresh_screen_preview(self):
        prev = composite_screen_replace_rgb(self._sample_rgb, self._insert_rgb, self._current_quad(), glass_glare=self.scr_glare.value())
        self.scr_preview.setPixmap(_rgb_to_pixmap(prev))

    def _run_screen_replace(self):
        media = self._current_media()
        ins_path = self.ins_edit.text().strip()
        if media is None or not ins_path or not Path(ins_path).is_file():
            QMessageBox.information(self, tr('Missing Media'), tr('Select both a background video and an insert image/video first.'))
            return
        out = _vr_out_dir(self._window) / f'{Path(media.name).stem}_screen_{uuid4().hex[:6]}.mp4'
        res = render_screen_replace_video(media.path, ins_path, out, self._current_quad(), glass_glare=self.scr_glare.value())
        self._import_mp4(res, 'ScreenReplace')
        self.status_lbl.setText(tr('4-point screen replacement rendered -> {name}', name=res.name))

    # --- Tab 3: Action Ghost Clone Trail ---
    def _build_clone_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Automatically segments moving subjects against the scene background and stamps frozen translucent action clones across the shot for sports, dance or music-video sequences.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.cl_int = QSpinBox(); self.cl_int.setRange(2, 30); self.cl_int.setValue(8); self.cl_int.setSuffix(' f')
        self.cl_max = QSpinBox(); self.cl_max.setRange(1, 10); self.cl_max.setValue(5)
        self.cl_opac = QDoubleSpinBox(); self.cl_opac.setRange(0.2, 0.9); self.cl_opac.setSingleStep(0.05); self.cl_opac.setValue(0.55)
        self.cl_thr = QDoubleSpinBox(); self.cl_thr.setRange(8.0, 50.0); self.cl_thr.setSingleStep(2.0); self.cl_thr.setValue(18.0)
        form.addRow(tr('Freeze Interval (Frames)'), self.cl_int)
        form.addRow(tr('Max Simultaneous Clones'), self.cl_max)
        form.addRow(tr('Ghost Clone Opacity'), self.cl_opac)
        form.addRow(tr('Motion Detection Threshold'), self.cl_thr)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Action Ghost Clone Trail & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_ghost_clone)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_ghost_clone(self):
        media = self._current_media()
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        out = _vr_out_dir(self._window) / f'{Path(media.name).stem}_ghost_{uuid4().hex[:6]}.mp4'
        res = render_ghost_clone_trail_video(
            media.path, out, clone_interval=self.cl_int.value(), max_clones=self.cl_max.value(),
            clone_opacity=self.cl_opac.value(), motion_threshold=self.cl_thr.value(),
        )
        self._import_mp4(res, 'GhostClone')
        self.status_lbl.setText(tr('Action ghost clone trail rendered -> {name}', name=res.name))


def open_vr_compositor_dialog(window, initial_tab: int = 0):
    dlg = VrCompositorDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
