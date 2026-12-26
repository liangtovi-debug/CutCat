"""Color Master Lab Dialog: CIE 1931 Chromaticity Scope, PowerGrade Stills Album & 3D LUT Lab."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QTabWidget,
    QVBoxLayout, QWidget,
)

from .cie_chromaticity import render_cie1931_scope_rgb
from .i18n import tr
from .lut_lab import (
    adjust_cube_lut_strength, blend_cube_luts, eval_cube_lut_trilinear,
    identity_cube_lut, invert_cube_lut, load_cube_lut, save_cube_lut,
)
from .power_grade_gallery import (
    PowerGradeEntry, apply_power_grade_to_clip, delete_power_grade,
    export_power_grade_bundle, import_power_grade_bundle, list_power_grades,
    save_power_grade,
)
from .ui_color_advanced import _lut_output_dir, _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens


class ColorMasterLabDialog(QDialog):
    """3-Tab Mastering Color Suite: CIE 1931 Scope, PowerGrade Stills Album & 3D LUT Lab."""

    def __init__(self, window, initial_tab: int = 0, gallery_dir: str | Path | None = None):
        super().__init__(window)
        self._window = window
        self._gallery_dir = gallery_dir
        self._sample_rgb = _sample_window_preview_rgb(window, 400, 225)
        self._power_grades: list[PowerGradeEntry] = []

        self.setWindowTitle(tr('Color Master Lab · CIE 1931 Scope, PowerGrade Album & 3D LUT Lab'))
        self.resize(780, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_cie_tab(), tr('CIE 1931 Chromaticity Scope'))
        self.tabs.addTab(self._build_powergrade_tab(), tr('PowerGrade Stills Album'))
        self.tabs.addTab(self._build_lut_lab_tab(), tr('3D LUT Blend & Invert Lab'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_cie_scope()
        self._reload_power_grades()
        self._refresh_lut_preview()
        apply_ui_layout_tokens(self)

    # --- Tab 1: CIE 1931 Chromaticity Gamut Scope ---
    def _build_cie_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        top = QHBoxLayout()
        self.chk_p3 = QCheckBox(tr('Show DCI-P3 Gamut Triangle'))
        self.chk_p3.setChecked(True)
        self.chk_bt2020 = QCheckBox(tr('Show BT.2020 Gamut Triangle'))
        self.chk_bt2020.setChecked(True)
        self.chk_p3.toggled.connect(self._refresh_cie_scope)
        self.chk_bt2020.toggled.connect(self._refresh_cie_scope)
        ref_btn = QPushButton(tr('Refresh Monitor Frame'))
        ref_btn.clicked.connect(self._recapture_cie_frame)
        top.addWidget(self.chk_p3)
        top.addWidget(self.chk_bt2020)
        top.addStretch(1)
        top.addWidget(ref_btn)
        layout.addLayout(top)

        self.cie_label = QLabel()
        self.cie_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cie_label.setMinimumHeight(380)
        self.cie_label.setStyleSheet('background:#0A0D14; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.cie_label, 1)

        self.cie_stats = QLabel('')
        self.cie_stats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.cie_stats)
        return tab

    def _recapture_cie_frame(self):
        self._sample_rgb = _sample_window_preview_rgb(self._window, 400, 225)
        self._refresh_cie_scope()
        self._refresh_lut_preview()

    def _refresh_cie_scope(self):
        img, stats = render_cie1931_scope_rgb(
            self._sample_rgb, width=410, height=410,
            show_p3=bool(self.chk_p3.isChecked()),
            show_bt2020=bool(self.chk_bt2020.isChecked()),
        )
        self.cie_label.setPixmap(_rgb_to_pixmap(img))
        self.cie_stats.setText(tr(
            'Rec.709 Gamut Coverage: {cov:.1f}% · Mean (x, y): ({mx:.3f}, {my:.3f}) · 98% Chroma Spread: {sp:.3f}',
            cov=stats['rec709_coverage_pct'], mx=stats['mean_x'], my=stats['mean_y'], sp=stats['chroma_98pct'],
        ))

    # --- Tab 2: PowerGrade Stills Album ---
    def _build_powergrade_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Save complete color grades and cinema optics with preview stills into your persistent cross-project library and apply them to any clip in 1 click.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        bar = QHBoxLayout()
        grab_btn = QPushButton(tr('Grab Still (Save Current Clip Grade)'))
        grab_btn.setObjectName('primary')
        grab_btn.clicked.connect(self._grab_power_grade)
        imp_btn = QPushButton(tr('Import .ccgrade…'))
        imp_btn.clicked.connect(self._import_pg)
        exp_btn = QPushButton(tr('Export .ccgrade…'))
        exp_btn.clicked.connect(self._export_pg)
        del_btn = QPushButton(tr('Delete Still'))
        del_btn.clicked.connect(self._delete_pg)
        bar.addWidget(grab_btn); bar.addWidget(imp_btn); bar.addWidget(exp_btn); bar.addWidget(del_btn)
        layout.addLayout(bar)

        self.pg_list = QListWidget()
        self.pg_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.pg_list.setIconSize(QSize(160, 90))
        self.pg_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.pg_list.setSpacing(10)
        self.pg_list.itemDoubleClicked.connect(lambda *_: self._apply_selected_pg())
        layout.addWidget(self.pg_list, 1)

        apply_btn = QPushButton(tr('Apply Selected PowerGrade to Clip'))
        apply_btn.setObjectName('primary')
        apply_btn.clicked.connect(self._apply_selected_pg)
        layout.addWidget(apply_btn)
        return tab

    def _reload_power_grades(self):
        self._power_grades = list_power_grades(self._gallery_dir)
        self.pg_list.clear()
        for entry in self._power_grades:
            if entry.thumbnail_path and Path(entry.thumbnail_path).is_file():
                pm = QPixmap(entry.thumbnail_path).scaled(160, 90, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            else:
                pm = _rgb_to_pixmap(self._sample_rgb).scaled(160, 90, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            icon = QIcon()
            icon.addPixmap(pm, QIcon.Mode.Normal, QIcon.State.Off)
            icon.addPixmap(pm, QIcon.Mode.Selected, QIcon.State.Off)
            item = QListWidgetItem(icon, entry.name)
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setToolTip(f'{entry.name}\n{entry.created_at}')
            self.pg_list.addItem(item)

    def _selected_pg(self) -> PowerGradeEntry | None:
        item = self.pg_list.currentItem()
        if item is None:
            return None
        eid = item.data(Qt.ItemDataRole.UserRole)
        return next((e for e in self._power_grades if e.id == eid), None)

    def _grab_power_grade(self):
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is None:
            QMessageBox.information(self, tr('Select a clip'), tr('Select a clip on the timeline first.'))
            return
        name, ok = QInputDialog.getText(self, tr('Save PowerGrade Still'), tr('PowerGrade preset name:'), text=tr('Cinema Look'))
        if not ok or not name.strip():
            return
        save_power_grade(
            name.strip(), clip.grade, optics=getattr(clip, 'optics', None),
            preview_rgb_u8=self._sample_rgb, gallery_dir=self._gallery_dir,
        )
        self._reload_power_grades()
        self._window.statusBar().showMessage(tr('Saved PowerGrade still "{name}" to library.', name=name.strip()), 4000)

    def _apply_selected_pg(self):
        entry = self._selected_pg()
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if entry is None or clip is None:
            QMessageBox.information(self, tr('Select PowerGrade & Clip'), tr('Choose a saved PowerGrade still and select a timeline clip first.'))
            return
        apply_power_grade_to_clip(self._window.editor, clip.id, entry)
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self._window.statusBar().showMessage(tr('Applied PowerGrade "{name}" onto selected clip (1 Undo).', name=entry.name), 4000)

    def _import_pg(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Import PowerGrade Bundle'), '', 'PowerGrade (*.ccgrade *.json)')
        if path:
            import_power_grade_bundle(path, gallery_dir=self._gallery_dir)
            self._reload_power_grades()

    def _export_pg(self):
        entry = self._selected_pg()
        if entry is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr('Export PowerGrade Bundle'), f'{entry.name}.ccgrade', 'PowerGrade (*.ccgrade)')
        if path:
            export_power_grade_bundle(entry, path)

    def _delete_pg(self):
        entry = self._selected_pg()
        if entry is not None:
            delete_power_grade(entry.id, gallery_dir=self._gallery_dir)
            self._reload_power_grades()

    # --- Tab 3: 3D LUT Lab ---
    def _build_lut_lab_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.lut_preview = QLabel()
        self.lut_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lut_preview.setMinimumHeight(196)
        self.lut_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.lut_preview)

        form = QFormLayout()
        r_a = QHBoxLayout()
        self.lut_a_edit = QLineEdit()
        ba = QPushButton(tr('Browse…')); ba.clicked.connect(lambda: self._pick_lut(self.lut_a_edit))
        r_a.addWidget(self.lut_a_edit, 1); r_a.addWidget(ba)
        form.addRow(tr('Primary LUT A (.cube)'), r_a)

        r_b = QHBoxLayout()
        self.lut_b_edit = QLineEdit()
        bb = QPushButton(tr('Browse…')); bb.clicked.connect(lambda: self._pick_lut(self.lut_b_edit))
        r_b.addWidget(self.lut_b_edit, 1); r_b.addWidget(bb)
        form.addRow(tr('Secondary LUT B (.cube)'), r_b)

        self.lut_op = QComboBox()
        self.lut_op.addItem(tr('Parallel Blend (LUT A + LUT B)'), 'parallel')
        self.lut_op.addItem(tr('Cascade Chain (LUT A -> LUT B)'), 'cascade')
        self.lut_op.addItem(tr('Intensity & Tone Trim (LUT A)'), 'trim')
        self.lut_op.addItem(tr('Invert / Reverse 3D LUT (LUT A)'), 'invert')
        self.lut_op.currentIndexChanged.connect(self._refresh_lut_preview)
        form.addRow(tr('3D LUT Operation'), self.lut_op)

        p_row = QHBoxLayout()
        self.lut_mix = QDoubleSpinBox(); self.lut_mix.setRange(0.0, 1.5); self.lut_mix.setSingleStep(0.05); self.lut_mix.setValue(0.50)
        self.lut_contrast = QDoubleSpinBox(); self.lut_contrast.setRange(0.6, 1.5); self.lut_contrast.setSingleStep(0.05); self.lut_contrast.setValue(1.00)
        self.lut_warmth = QDoubleSpinBox(); self.lut_warmth.setRange(-0.25, 0.25); self.lut_warmth.setSingleStep(0.02); self.lut_warmth.setValue(0.00)
        for sp in (self.lut_mix, self.lut_contrast, self.lut_warmth):
            sp.valueChanged.connect(self._refresh_lut_preview)
        p_row.addWidget(QLabel(tr('Mix / Strength'))); p_row.addWidget(self.lut_mix)
        p_row.addWidget(QLabel(tr('Contrast'))); p_row.addWidget(self.lut_contrast)
        p_row.addWidget(QLabel(tr('Warmth'))); p_row.addWidget(self.lut_warmth)
        form.addRow(tr('Blend & Trim Controls'), p_row)
        layout.addLayout(form)

        run_btn = QPushButton(tr('Bake Combined .cube LUT & Apply to Clip'))
        run_btn.setObjectName('primary')
        run_btn.clicked.connect(self._bake_and_apply_lut)
        layout.addWidget(run_btn)
        return tab

    def _pick_lut(self, edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(self, tr('Select 3D .cube LUT File'), '', '3D LUT (*.cube)')
        if path:
            edit.setText(path)
            self._refresh_lut_preview()

    def _compute_processed_lut(self):
        pa = self.lut_a_edit.text().strip()
        pb = self.lut_b_edit.text().strip()
        lut_a = load_cube_lut(pa) if pa and Path(pa).is_file() else identity_cube_lut(17, 'Identity A')
        op = str(self.lut_op.currentData() or 'parallel')
        if op in ('parallel', 'cascade'):
            lut_b = load_cube_lut(pb) if pb and Path(pb).is_file() else adjust_cube_lut_strength(identity_cube_lut(17), 1.0, contrast_trim=1.12, warmth_trim=0.06, title='Warm Cinema')
            out = blend_cube_luts(lut_a, lut_b, mix=float(self.lut_mix.value()), mode=op, size=17)
            return adjust_cube_lut_strength(out, 1.0, contrast_trim=float(self.lut_contrast.value()), warmth_trim=float(self.lut_warmth.value()))
        if op == 'invert':
            return invert_cube_lut(lut_a, size=17)
        return adjust_cube_lut_strength(lut_a, strength=float(self.lut_mix.value()), contrast_trim=float(self.lut_contrast.value()), warmth_trim=float(self.lut_warmth.value()))

    def _refresh_lut_preview(self):
        try:
            lut = self._compute_processed_lut()
            f = self._sample_rgb.astype(np.float32) / 255.0
            graded = np.clip(np.round(eval_cube_lut_trilinear(lut, f) * 255.0), 0, 255).astype(np.uint8)
            h, w = graded.shape[:2]
            comp = graded.copy()
            comp[:, :w // 2] = self._sample_rgb[:, :w // 2]
            comp[:, max(0, w // 2 - 1):min(w, w // 2 + 1)] = (167, 139, 250)
            self.lut_preview.setPixmap(_rgb_to_pixmap(comp))
        except Exception:
            self.lut_preview.setPixmap(_rgb_to_pixmap(self._sample_rgb))

    def _bake_and_apply_lut(self):
        lut = self._compute_processed_lut()
        out_cube = _lut_output_dir(self._window) / f'lutlab_{uuid4().hex[:8]}.cube'
        save_cube_lut(lut, out_cube)
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is not None:
            g = deepcopy(clip.grade)
            g.enabled = True
            g.lut_path = str(out_cube.resolve())
            g.lut_strength = 1.0
            self._window.edit(lambda: self._window.editor.update_clip(clip.id, grade=g))
            self._window.statusBar().showMessage(tr('Saved & applied combined 3D LUT -> {name} (1 Undo).', name=out_cube.name), 5000)
        else:
            QMessageBox.information(self, tr('3D LUT Saved'), tr('Saved processed 3D LUT to:\n{path}', path=str(out_cube)))


def open_color_master_lab_dialog(window, initial_tab: int = 0):
    dlg = ColorMasterLabDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
