"""Explicit per-export HDR controls. No implicit SDR or project grade."""
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QVBoxLayout
from .hdr_grade import HDRGrade
from .i18n import tr
from .i18n_widgets import QDialog, QDoubleSpinBox, QPushButton
from .ui_interval_preview import plain_label


class HDRGradeDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowTitle(tr('HDR output trim · OCIO'))
        self.setMinimumWidth(390)
        box = QVBoxLayout(self)
        label = plain_label(tr('Apply exposure and saturation to the full sequence in linear Rec.2020. '
                               'Output keeps the original HLG or PQ transfer. Out-of-range RGB will clip. '
                               'These settings affect this export only.'))
        label.setWordWrap(True)
        box.addWidget(label)
        form = QFormLayout()
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(-3.,3.)
        self.exposure.setSingleStep(.1)
        self.exposure.setSuffix(' EV')
        self.saturation = QDoubleSpinBox()
        self.saturation.setRange(0,200)
        self.saturation.setValue(100)
        self.saturation.setSuffix(' %')
        form.addRow(tr('Exposure'),self.exposure)
        form.addRow(tr('Saturation'),self.saturation)
        box.addLayout(form)
        self.caption_white = None
        if getattr(getattr(owner, 'project', None), 'captions', None):
            self.caption_white = QDoubleSpinBox()
            self.caption_white.setDecimals(0)
            self.caption_white.setRange(80, 400)
            self.caption_white.setValue(203)
            self.caption_white.setSuffix(tr(' nits'))
            form.addRow(tr('Subtitle white'), self.caption_white)
            note = plain_label(tr('Burn in all subtitle layers after the HDR trim. '
                                  '203 nits is reference white for PQ and for HLG on a 1,000-nit display.'))
            note.setWordWrap(True)
            box.addWidget(note)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton(tr('Cancel'))
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        save = QPushButton(tr('Choose output file…'))
        save.setObjectName('primary')
        save.clicked.connect(self.accept)
        actions.addWidget(save)
        box.addLayout(actions)

    def value(self):
        return HDRGrade(self.exposure.value(), self.saturation.value()/100,
                        self.caption_white.value() if self.caption_white is not None else None)
