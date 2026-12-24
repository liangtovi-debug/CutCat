"""Adjustment Layer (Cross-Track Global Color Grade & 3D LUT) editor dialog."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from .color_look_presets import COLOR_LOOK_LABELS, COLOR_LOOK_PRESETS
from .i18n import tr
from .model import Grade
from .ui_style import apply_ui_layout_tokens


class AdjustmentLayerDialog(QDialog):
    """Edit global color grading & 3D LUT parameters for a selected Adjustment Layer."""

    def __init__(self, window, effect_clip_id: str):
        super().__init__(window)
        self._window = window
        self._ec_id = effect_clip_id
        ec = next((item for item in window.project.effect_clips if item.id == effect_clip_id), None)
        if ec is None:
            raise ValueError('Unknown effect track clip')
        self._grade = deepcopy(ec.grade) if isinstance(ec.grade, Grade) else Grade(enabled=True)
        self.setWindowTitle(tr('Adjustment Layer · Color & LUT'))
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(tr('Adjustments apply globally to all video tracks underneath this Adjustment Layer in preview and export.'))
        intro.setWordWrap(True)
        intro.setProperty('secondaryText', True)
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(8)
        self.name_edit = QLineEdit(ec.name)
        form.addRow(tr('Layer name'), self.name_edit)

        self.enabled_check = QCheckBox(tr('Enable Adjustment Layer grade'))
        self.enabled_check.setChecked(bool(self._grade.enabled))
        form.addRow('', self.enabled_check)

        self.preset_choice = QComboBox()
        self.preset_choice.addItem(tr('Choose a look preset…'), None)
        for key in COLOR_LOOK_PRESETS:
            self.preset_choice.addItem(tr(COLOR_LOOK_LABELS[key][1]), key)
        self.preset_choice.currentIndexChanged.connect(self._apply_preset)
        form.addRow(tr('Look preset'), self.preset_choice)

        self._spins: dict[str, QDoubleSpinBox] = {}
        specs = (
            ('exposure', tr('Exposure (stops)'), -3.0, 3.0, 0.05),
            ('contrast', tr('Contrast'), 0.2, 2.5, 0.05),
            ('saturation', tr('Saturation'), 0.0, 2.5, 0.05),
            ('temperature', tr('Temperature'), -1.0, 1.0, 0.02),
            ('tint', tr('Tint'), -1.0, 1.0, 0.02),
            ('shadows', tr('Shadows'), -1.0, 1.0, 0.02),
            ('highlights', tr('Highlights'), -1.0, 1.0, 0.02),
            ('color_boost', tr('Color boost'), -1.0, 1.0, 0.02),
        )
        for key, label, lo, hi, step in specs:
            spin = QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setDecimals(2)
            spin.setValue(float(getattr(self._grade, key, 0.0)))
            self._spins[key] = spin
            form.addRow(label, spin)

        lut_row = QHBoxLayout()
        self.lut_edit = QLineEdit(self._grade.lut_path or '')
        self.lut_edit.setPlaceholderText(tr('Optional 3D .cube LUT file'))
        browse_btn = QPushButton(tr('Browse…'))
        browse_btn.clicked.connect(self._browse_lut)
        clear_btn = QPushButton(tr('Clear'))
        clear_btn.clicked.connect(lambda: self.lut_edit.clear())
        lut_row.addWidget(self.lut_edit, 1)
        lut_row.addWidget(browse_btn)
        lut_row.addWidget(clear_btn)
        form.addRow(tr('3D LUT (.cube)'), lut_row)

        self.lut_strength = QDoubleSpinBox()
        self.lut_strength.setRange(0.0, 1.0)
        self.lut_strength.setSingleStep(0.05)
        self.lut_strength.setDecimals(2)
        self.lut_strength.setValue(float(getattr(self._grade, 'lut_strength', 1.0)))
        form.addRow(tr('LUT strength'), self.lut_strength)
        layout.addLayout(form)

        buttons = QDialogButtonBox()
        reset_btn = QPushButton(tr('Reset'))
        reset_btn.clicked.connect(self._reset_defaults)
        apply_btn = QPushButton(tr('Apply'))
        apply_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(reset_btn, QDialogButtonBox.ButtonRole.ResetRole)
        buttons.addButton(apply_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        apply_btn.clicked.connect(self._commit)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)
        apply_ui_layout_tokens(self)

    def _apply_preset(self):
        key = self.preset_choice.currentData()
        if not key:
            return
        preset = COLOR_LOOK_PRESETS.get(key)
        if preset is None:
            return
        for field_name, val in preset.items():
            if field_name in self._spins:
                self._spins[field_name].setValue(float(val))
        self.enabled_check.setChecked(True)

    def _browse_lut(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr('Select 3D LUT (.cube)'), str(Path.home()), tr('3D LUT (*.cube)')
        )
        if path:
            self.lut_edit.setText(path)
            self.enabled_check.setChecked(True)

    def _reset_defaults(self):
        d = Grade(enabled=True)
        for key, spin in self._spins.items():
            spin.setValue(float(getattr(d, key, 0.0)))
        self.lut_edit.clear()
        self.lut_strength.setValue(1.0)

    def _commit(self):
        grade = deepcopy(self._grade)
        grade.enabled = bool(self.enabled_check.isChecked())
        for key, spin in self._spins.items():
            setattr(grade, key, float(spin.value()))
        grade.lut_path = self.lut_edit.text().strip()
        grade.lut_strength = float(self.lut_strength.value())
        cube = None
        if grade.lut_path and grade.enabled and grade.lut_strength > 0:
            cube = self._window._check_look_lut(grade.lut_path)
            if cube is None:
                return
        name = self.name_edit.text().strip() or tr('Adjustment Layer')
        updated = self._window.edit(lambda: self._window.editor.update_effect_clip(
            self._ec_id, name=name, is_adjustment_layer=True, grade=grade
        ))
        if updated is None:
            return
        if cube is not None and cube.look_domain == 'unknown':
            from .lut_contract import LOOK_NOTICE
            self._window.statusBar().showMessage(tr(LOOK_NOTICE), 15000)
        self.accept()


def open_adjustment_layer_dialog(window, effect_clip_id: str) -> None:
    dlg = AdjustmentLayerDialog(window, effect_clip_id)
    dlg.exec()
    dlg.deleteLater()
