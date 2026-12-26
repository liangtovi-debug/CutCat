"""Cinema Optics & Physical Film Finishing Dialog (Halation, Lens Defish, Chromatic Aberration, Flare, Deflicker)."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .cinema_optics import CinemaOpticsSettings
from .i18n import tr


class CinemaOpticsDialog(QDialog):
    def __init__(self, window, clip_id: str):
        super().__init__(window)
        self._window = window
        self._clip_id = clip_id
        self.setWindowTitle(tr('Cinema Optics & Film Finishing'))
        self.resize(470, 400)

        clip = next((c for c in window.project.clips if c.id == clip_id), None)
        if clip is None:
            raise ValueError('Unknown clip')
        opt = clip.optics if isinstance(getattr(clip, 'optics', None), CinemaOpticsSettings) else CinemaOpticsSettings()

        root = QVBoxLayout(self)
        root.setSpacing(8)
        intro = QLabel(tr('Non-destructive optical finishing evaluated directly in float32 RGB (live preview & final export): physical 35mm red-orange Halation, radial lens distortion correction, chromatic aberration, anamorphic streak flare & temporal deflicker.'))
        intro.setWordWrap(True)
        intro.setStyleSheet('color: #A4ACC4; font-size: 8.8pt;')
        root.addWidget(intro)

        self.enabled_check = QCheckBox(tr('Enable Cinema Optics on this clip'))
        self.enabled_check.setChecked(opt.enabled or not opt.is_default())
        root.addWidget(self.enabled_check)

        form = QFormLayout()
        def _spin(lo, hi, val, step, suffix=''):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(2)
            s.setValue(float(val))
            if suffix:
                s.setSuffix(suffix)
            return s

        self.halation_amt = _spin(0.0, 1.0, opt.halation_amount, 0.05)
        self.halation_thr = _spin(0.4, 0.98, opt.halation_threshold, 0.02)
        self.halation_rad = _spin(2.0, 48.0, opt.halation_radius, 2.0, ' px')
        self.lens_k1 = _spin(-0.5, 0.5, opt.lens_k1, 0.02)
        self.lens_k2 = _spin(-0.3, 0.3, opt.lens_k2, 0.02)
        self.ca_spin = _spin(0.0, 1.0, opt.chromatic_aberration, 0.05)
        self.flare_spin = _spin(0.0, 1.0, opt.anamorphic_flare, 0.05)
        self.deflicker_spin = _spin(0.0, 1.0, opt.deflicker_strength, 0.05)

        form.addRow(tr('35mm Halation strength'), self.halation_amt)
        form.addRow(tr('Halation highlight threshold'), self.halation_thr)
        form.addRow(tr('Halation glow radius'), self.halation_rad)
        form.addRow(tr('Lens undistort K1 (barrel/pincushion)'), self.lens_k1)
        form.addRow(tr('Lens undistort K2 (fine edge)'), self.lens_k2)
        form.addRow(tr('Optical chromatic aberration'), self.ca_spin)
        form.addRow(tr('Anamorphic streak flare'), self.flare_spin)
        form.addRow(tr('Temporal deflicker strength'), self.deflicker_spin)
        root.addLayout(form)

        # Quick cinema presets row
        preset_row = QHBoxLayout()
        p_film = QPushButton(tr('35mm Halation Look'))
        p_film.clicked.connect(self._preset_35mm)
        p_defish = QPushButton(tr('Action-Cam Defish'))
        p_defish.clicked.connect(self._preset_defish)
        p_reset = QPushButton(tr('Reset Optics'))
        p_reset.clicked.connect(self._preset_reset)
        for b in (p_film, p_defish, p_reset):
            preset_row.addWidget(b)
        root.addLayout(preset_row)

        btns = QHBoxLayout()
        btns.addStretch(1)
        apply_btn = QPushButton(tr('Apply Cinema Optics'))
        apply_btn.clicked.connect(self._apply)
        cancel_btn = QPushButton(tr('Cancel'))
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(apply_btn)
        btns.addWidget(cancel_btn)
        root.addLayout(btns)

    def _preset_35mm(self):
        self.enabled_check.setChecked(True)
        self.halation_amt.setValue(0.45)
        self.halation_thr.setValue(0.76)
        self.halation_rad.setValue(18.0)
        self.ca_spin.setValue(0.18)
        self.flare_spin.setValue(0.20)

    def _preset_defish(self):
        self.enabled_check.setChecked(True)
        self.lens_k1.setValue(-0.24)
        self.lens_k2.setValue(0.06)

    def _preset_reset(self):
        self.enabled_check.setChecked(False)
        self.halation_amt.setValue(0.0)
        self.halation_thr.setValue(0.78)
        self.halation_rad.setValue(14.0)
        self.lens_k1.setValue(0.0)
        self.lens_k2.setValue(0.0)
        self.ca_spin.setValue(0.0)
        self.flare_spin.setValue(0.0)
        self.deflicker_spin.setValue(0.0)

    def _apply(self):
        opt = CinemaOpticsSettings(
            enabled=self.enabled_check.isChecked(),
            halation_amount=float(self.halation_amt.value()),
            halation_threshold=float(self.halation_thr.value()),
            halation_radius=float(self.halation_rad.value()),
            lens_k1=float(self.lens_k1.value()),
            lens_k2=float(self.lens_k2.value()),
            chromatic_aberration=float(self.ca_spin.value()),
            anamorphic_flare=float(self.flare_spin.value()),
            deflicker_strength=float(self.deflicker_spin.value()),
        )
        val = None if opt.is_default() else opt
        res = self._window.edit(lambda: self._window.editor.update_clip(self._clip_id, optics=val))
        if res is not None:
            self._window.statusBar().showMessage(tr('Applied Cinema Optics settings (single Undo).'), 4000)
            self.accept()


def open_cinema_optics_dialog(window):
    clip = window.selected_clip()
    if clip is None or not window.project.is_video_track(clip.track):
        QMessageBox.information(window, tr('Cinema Optics & Film Finishing'), tr('Select a video clip on the timeline first.'))
        return
    dlg = CinemaOpticsDialog(window, clip.id)
    dlg.exec()
