"""Pro Color Science Dialog: RGB Channel Mixer, Split-Tone & 24-Patch Color Chart Calibration."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from .color_advanced import (
    ChannelMixerSplitTone, apply_channel_mixer_split_tone,
    bake_color_transform_to_cube, calibrate_from_24_patch_chart,
)
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


_MIXER_PRESETS: tuple[tuple[str, str, ChannelMixerSplitTone], ...] = (
    ('identity', 'Neutral Identity', ChannelMixerSplitTone()),
    (
        'teal_orange', 'Cinema Teal & Orange',
        ChannelMixerSplitTone(
            r_row=(1.08, -0.04, -0.04), g_row=(-0.02, 1.02, 0.0), b_row=(-0.06, 0.04, 1.02),
            shadow_rgb=(0.12, 0.56, 0.72), shadow_strength=0.42,
            highlight_rgb=(0.99, 0.72, 0.36), highlight_strength=0.38,
            balance=0.48,
        ),
    ),
    (
        'warm_vintage', 'Warm Film Stock',
        ChannelMixerSplitTone(
            r_row=(1.05, 0.03, -0.04), g_row=(0.0, 1.0, 0.02), b_row=(0.02, -0.04, 0.94),
            shadow_rgb=(0.24, 0.20, 0.32), shadow_strength=0.28,
            highlight_rgb=(1.0, 0.86, 0.62), highlight_strength=0.34,
            balance=0.52,
        ),
    ),
    (
        'cool_cyber', 'Cool Midnight Neon',
        ChannelMixerSplitTone(
            r_row=(0.96, 0.0, 0.06), g_row=(0.0, 1.02, 0.04), b_row=(0.04, 0.06, 1.08),
            shadow_rgb=(0.16, 0.22, 0.78), shadow_strength=0.45,
            highlight_rgb=(0.96, 0.38, 0.82), highlight_strength=0.30,
            balance=0.46,
        ),
    ),
    (
        'mono_ir', 'Monochrome Silver Cinema',
        ChannelMixerSplitTone(
            r_row=(0.30, 0.59, 0.11), g_row=(0.30, 0.59, 0.11), b_row=(0.30, 0.59, 0.11),
            shadow_rgb=(0.18, 0.24, 0.34), shadow_strength=0.22,
            highlight_rgb=(0.98, 0.94, 0.84), highlight_strength=0.18,
            balance=0.50,
        ),
    ),
)


def _sample_window_preview_rgb(window, width: int = 400, height: int = 225) -> np.ndarray:
    """Grab a clean RGB uint8 sample from the active viewer or selected clip media."""
    video = getattr(window, 'video', None)
    img = None
    if video is not None:
        if getattr(video, 'proxy_frame', None) is not None and not video.proxy_image.isNull():
            img = video.proxy_image
        elif not video.image.isNull():
            img = video.image
    if img is not None and not img.isNull():
        rgb_img = img.convertToFormat(QImage.Format.Format_RGB888)
        h, w = rgb_img.height(), rgb_img.width()
        bpl = rgb_img.bytesPerLine()
        raw = np.frombuffer(rgb_img.constBits(), dtype=np.uint8, count=h * bpl).reshape(h, bpl)
        arr = np.ascontiguousarray(raw[:, :w * 3].reshape(h, w, 3))
        return cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)

    clip = window.selected_clip() if hasattr(window, 'selected_clip') else None
    if clip is not None:
        media = next((m for m in window.project.media if m.id == clip.media_id), None)
        if media is not None and Path(media.path).is_file():
            cap = cv2.VideoCapture(str(media.path))
            if cap.isOpened():
                ok, bgr = cap.read()
                cap.release()
                if ok and bgr is not None:
                    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_AREA)

    # Synthetic studio reference gradient fallback when no frame is loaded
    grad = np.zeros((height, width, 3), dtype=np.uint8)
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(40, 220, height, dtype=np.uint8)[:, None]
    grad[:, :, 0] = x[None, :]
    grad[:, :, 1] = y
    grad[:, :, 2] = (255 - x)[None, :]
    return grad


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _lut_output_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    if proj_path:
        base = Path(proj_path).expanduser().parent / '.cutcat_luts'
    else:
        base = Path(tempfile.gettempdir()) / 'cutcat_luts'
    base.mkdir(parents=True, exist_ok=True)
    return base


class ColorAdvancedDialog(QDialog):
    """2-Tab Cinema Color Lab: RGB Channel Mixer + Split-Tone & 24-Patch Color Chart Calibration."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._sample_rgb = _sample_window_preview_rgb(window, 380, 214)
        self._shadow_rgb = (0.20, 0.45, 0.85)
        self._highlight_rgb = (0.98, 0.76, 0.42)

        self.setWindowTitle(tr('Color Science Lab · Channel Mixer, Split-Tone & 24-Patch Calibration'))
        self.resize(740, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_mixer_tab(), tr('Channel Mixer & Split-Tone'))
        self.tabs.addTab(self._build_chart_tab(), tr('24-Patch Chart Calibration'))
        self.tabs.setCurrentIndex(max(0, min(1, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        close_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_box.rejected.connect(self.reject)
        root.addWidget(close_box)

        self._refresh_mixer_preview()
        self._refresh_chart_preview()
        apply_ui_layout_tokens(self)

    def _build_mixer_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel(tr('Creative Look Preset')))
        self.preset_combo = QComboBox()
        for key, label, _spec in _MIXER_PRESETS:
            self.preset_combo.addItem(tr(label), key)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        top.addWidget(self.preset_combo, 1)
        layout.addLayout(top)

        self.mixer_preview = QLabel()
        self.mixer_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mixer_preview.setMinimumHeight(200)
        self.mixer_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.mixer_preview)

        # 3x3 RGB Matrix
        mat_box = QGroupBox(tr('RGB Channel Mixer Matrix (3×3)'))
        grid = QGridLayout(mat_box)
        grid.setSpacing(6)
        grid.addWidget(QLabel(''), 0, 0)
        for col_idx, col_lbl in enumerate((tr('In Red'), tr('In Green'), tr('In Blue'))):
            lbl = QLabel(col_lbl)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(lbl, 0, col_idx + 1)

        self._mat_spins: list[list[QDoubleSpinBox]] = []
        for row_idx, row_lbl in enumerate((tr('Out Red'), tr('Out Green'), tr('Out Blue'))):
            grid.addWidget(QLabel(row_lbl), row_idx + 1, 0)
            row_spins: list[QDoubleSpinBox] = []
            for col_idx in range(3):
                sp = QDoubleSpinBox()
                sp.setRange(-2.0, 2.0)
                sp.setSingleStep(0.04)
                sp.setDecimals(2)
                sp.setValue(1.0 if row_idx == col_idx else 0.0)
                sp.valueChanged.connect(self._refresh_mixer_preview)
                grid.addWidget(sp, row_idx + 1, col_idx + 1)
                row_spins.append(sp)
            self._mat_spins.append(row_spins)
        layout.addWidget(mat_box)

        # Split-Tone Controls
        st_box = QGroupBox(tr('Shadow / Highlight Split-Tone'))
        st_form = QFormLayout(st_box)
        st_form.setSpacing(6)

        sh_row = QHBoxLayout()
        self.shadow_color_btn = QPushButton(tr('Shadow Tint Color'))
        self.shadow_color_btn.clicked.connect(lambda: self._pick_tint_color('shadow'))
        self.shadow_str = QDoubleSpinBox()
        self.shadow_str.setRange(0.0, 1.0); self.shadow_str.setSingleStep(0.05); self.shadow_str.setValue(0.0)
        self.shadow_str.valueChanged.connect(self._refresh_mixer_preview)
        sh_row.addWidget(self.shadow_color_btn)
        sh_row.addWidget(self.shadow_str)
        st_form.addRow(tr('Shadows Tint & Strength'), sh_row)

        hi_row = QHBoxLayout()
        self.highlight_color_btn = QPushButton(tr('Highlight Tint Color'))
        self.highlight_color_btn.clicked.connect(lambda: self._pick_tint_color('highlight'))
        self.highlight_str = QDoubleSpinBox()
        self.highlight_str.setRange(0.0, 1.0); self.highlight_str.setSingleStep(0.05); self.highlight_str.setValue(0.0)
        self.highlight_str.valueChanged.connect(self._refresh_mixer_preview)
        hi_row.addWidget(self.highlight_color_btn)
        hi_row.addWidget(self.highlight_str)
        st_form.addRow(tr('Highlights Tint & Strength'), hi_row)

        self.balance_spin = QDoubleSpinBox()
        self.balance_spin.setRange(0.1, 0.9); self.balance_spin.setSingleStep(0.05); self.balance_spin.setValue(0.50)
        self.balance_spin.valueChanged.connect(self._refresh_mixer_preview)
        st_form.addRow(tr('Split-Tone Balance Pivot'), self.balance_spin)
        layout.addWidget(st_box)

        act_row = QHBoxLayout()
        reset_btn = QPushButton(tr('Reset Neutral'))
        reset_btn.clicked.connect(self._reset_mixer)
        apply_btn = QPushButton(tr('Bake 3D LUT & Apply to Selected Clip'))
        apply_btn.setObjectName('primary')
        apply_btn.clicked.connect(self._apply_mixer_lut)
        act_row.addWidget(reset_btn)
        act_row.addStretch(1)
        act_row.addWidget(apply_btn)
        layout.addLayout(act_row)
        self._update_color_buttons()
        return tab

    def _build_chart_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        note = QLabel(tr('Align the 4×6 sampling grid over a standard 24-patch color checker chart in the frame, then solve a calibrated 3D LUT automatically.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        self.chart_preview = QLabel()
        self.chart_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chart_preview.setMinimumHeight(220)
        self.chart_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.chart_preview)

        form = QFormLayout()
        self.chart_x0 = QDoubleSpinBox(); self.chart_x0.setRange(0.0, 0.8); self.chart_x0.setSingleStep(0.02); self.chart_x0.setValue(0.20)
        self.chart_y0 = QDoubleSpinBox(); self.chart_y0.setRange(0.0, 0.8); self.chart_y0.setSingleStep(0.02); self.chart_y0.setValue(0.20)
        self.chart_x1 = QDoubleSpinBox(); self.chart_x1.setRange(0.2, 1.0); self.chart_x1.setSingleStep(0.02); self.chart_x1.setValue(0.80)
        self.chart_y1 = QDoubleSpinBox(); self.chart_y1.setRange(0.2, 1.0); self.chart_y1.setSingleStep(0.02); self.chart_y1.setValue(0.80)
        for sp in (self.chart_x0, self.chart_y0, self.chart_x1, self.chart_y1):
            sp.valueChanged.connect(self._refresh_chart_preview)
        row_tl = QHBoxLayout(); row_tl.addWidget(self.chart_x0); row_tl.addWidget(self.chart_y0)
        row_br = QHBoxLayout(); row_br.addWidget(self.chart_x1); row_br.addWidget(self.chart_y1)
        form.addRow(tr('Chart Top-Left (X, Y)'), row_tl)
        form.addRow(tr('Chart Bottom-Right (X, Y)'), row_br)
        layout.addLayout(form)

        self.chart_status = QLabel('')
        self.chart_status.setWordWrap(True)
        layout.addWidget(self.chart_status)

        cal_btn = QPushButton(tr('Auto-Calibrate 24-Patch Chart & Apply LUT'))
        cal_btn.setObjectName('primary')
        cal_btn.clicked.connect(self._run_chart_calibration)
        layout.addWidget(cal_btn)
        return tab

    def _current_spec(self) -> ChannelMixerSplitTone:
        return ChannelMixerSplitTone(
            r_row=tuple(float(s.value()) for s in self._mat_spins[0]),
            g_row=tuple(float(s.value()) for s in self._mat_spins[1]),
            b_row=tuple(float(s.value()) for s in self._mat_spins[2]),
            shadow_rgb=self._shadow_rgb,
            shadow_strength=float(self.shadow_str.value()),
            highlight_rgb=self._highlight_rgb,
            highlight_strength=float(self.highlight_str.value()),
            balance=float(self.balance_spin.value()),
        )

    def _update_color_buttons(self):
        sr, sg, sb = [int(round(c * 255)) for c in self._shadow_rgb]
        hr, hg, hb = [int(round(c * 255)) for c in self._highlight_rgb]
        self.shadow_color_btn.setStyleSheet(f'background:rgb({sr},{sg},{sb}); color:#FFFFFF; font-weight:600;')
        self.highlight_color_btn.setStyleSheet(f'background:rgb({hr},{hg},{hb}); color:#11131A; font-weight:600;')

    def _pick_tint_color(self, which: str):
        cur = self._shadow_rgb if which == 'shadow' else self._highlight_rgb
        init = QColor(int(cur[0] * 255), int(cur[1] * 255), int(cur[2] * 255))
        chosen = QColorDialog.getColor(init, self, tr('Select Split-Tone Tint Color'))
        if not chosen.isValid():
            return
        rgb = (chosen.redF(), chosen.greenF(), chosen.blueF())
        if which == 'shadow':
            self._shadow_rgb = rgb
        else:
            self._highlight_rgb = rgb
        self._update_color_buttons()
        self._refresh_mixer_preview()

    def _on_preset_selected(self, idx: int):
        if not (0 <= idx < len(_MIXER_PRESETS)):
            return
        spec = _MIXER_PRESETS[idx][2]
        rows = (spec.r_row, spec.g_row, spec.b_row)
        for r in range(3):
            for c in range(3):
                self._mat_spins[r][c].blockSignals(True)
                self._mat_spins[r][c].setValue(rows[r][c])
                self._mat_spins[r][c].blockSignals(False)
        self._shadow_rgb = spec.shadow_rgb
        self._highlight_rgb = spec.highlight_rgb
        self.shadow_str.blockSignals(True); self.shadow_str.setValue(spec.shadow_strength); self.shadow_str.blockSignals(False)
        self.highlight_str.blockSignals(True); self.highlight_str.setValue(spec.highlight_strength); self.highlight_str.blockSignals(False)
        self.balance_spin.blockSignals(True); self.balance_spin.setValue(spec.balance); self.balance_spin.blockSignals(False)
        self._update_color_buttons()
        self._refresh_mixer_preview()

    def _reset_mixer(self):
        self.preset_combo.setCurrentIndex(0)
        self._on_preset_selected(0)

    def _refresh_mixer_preview(self):
        spec = self._current_spec()
        f = self._sample_rgb.astype(np.float32) / 255.0
        graded = np.clip(np.round(apply_channel_mixer_split_tone(f, spec) * 255.0), 0, 255).astype(np.uint8)
        # Side-by-side split before/after preview
        h, w = graded.shape[:2]
        half = w // 2
        comp = graded.copy()
        comp[:, :half] = self._sample_rgb[:, :half]
        comp[:, max(0, half - 1):min(w, half + 1)] = (167, 139, 250)
        self.mixer_preview.setPixmap(_rgb_to_pixmap(comp))

    def _refresh_chart_preview(self):
        pm = _rgb_to_pixmap(self._sample_rgb)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = pm.width(), pm.height()
        x0 = min(self.chart_x0.value(), self.chart_x1.value() - 0.05) * w
        x1 = max(self.chart_x1.value(), self.chart_x0.value() + 0.05) * w
        y0 = min(self.chart_y0.value(), self.chart_y1.value() - 0.05) * h
        y1 = max(self.chart_y1.value(), self.chart_y0.value() + 0.05) * h
        p.setPen(QPen(QColor('#34D399'), 2))
        p.drawRect(int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        p.setPen(QPen(QColor(52, 211, 153, 150), 1))
        for c in range(1, 6):
            gx = x0 + (x1 - x0) * (c / 6.0)
            p.drawLine(int(gx), int(y0), int(gx), int(y1))
        for r in range(1, 4):
            gy = y0 + (y1 - y0) * (r / 4.0)
            p.drawLine(int(x0), int(gy), int(x1), int(gy))
        p.end()
        self.chart_preview.setPixmap(pm)

    def _apply_cube_to_selected_clip(self, cube_path: Path, message: str):
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is None:
            QMessageBox.information(
                self, tr('LUT Baked'),
                tr('Saved 3D LUT to:\n{path}\nSelect a clip on the timeline to apply it directly.', path=str(cube_path)),
            )
            return
        new_grade = deepcopy(clip.grade)
        new_grade.enabled = True
        new_grade.lut_path = str(cube_path.resolve())
        new_grade.lut_strength = 1.0
        self._window.edit(lambda: self._window.editor.update_clip(clip.id, grade=new_grade))
        self._window.statusBar().showMessage(message, 5000)

    def _apply_mixer_lut(self):
        spec = self._current_spec()
        out_cube = _lut_output_dir(self._window) / f'channel_mixer_{uuid4().hex[:8]}.cube'
        bake_color_transform_to_cube(
            lambda pts: apply_channel_mixer_split_tone(pts, spec),
            out_cube,
            title='CutCat Channel Mixer & Split-Tone',
            size=17,
        )
        self._apply_cube_to_selected_clip(out_cube, tr('Baked Channel Mixer & Split-Tone 3D LUT onto clip (1 Undo).'))
        self.accept()

    def _run_chart_calibration(self):
        x0 = min(self.chart_x0.value(), self.chart_x1.value() - 0.05)
        x1 = max(self.chart_x1.value(), self.chart_x0.value() + 0.05)
        y0 = min(self.chart_y0.value(), self.chart_y1.value() - 0.05)
        y1 = max(self.chart_y1.value(), self.chart_y0.value() + 0.05)
        quad = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        out_cube = _lut_output_dir(self._window) / f'chart24_cal_{uuid4().hex[:8]}.cube'
        cube, _mat, delta = calibrate_from_24_patch_chart(self._sample_rgb, quad, out_cube)
        self.chart_status.setText(tr('Calibrated 24-patch chart LUT saved · mean RGB error reduced by {delta:.3f}.', delta=delta))
        self._apply_cube_to_selected_clip(cube, tr('Applied 24-Patch Color Chart Calibration LUT (1 Undo).'))


def open_color_advanced_dialog(window, initial_tab: int = 0):
    dlg = ColorAdvancedDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
