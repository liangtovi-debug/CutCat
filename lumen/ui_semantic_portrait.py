"""Explicit local semantic portrait options inside the existing Beauty inspector."""
from dataclasses import replace

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFileDialog, QColorDialog, QMessageBox, QVBoxLayout, QSizePolicy
from .i18n import tr
from .i18n_widgets import QWidget, QLabel, QComboBox, QCheckBox, QPushButton, QDoubleSpinBox
from .semantic_portrait import REGIONS, choose_runtime, runtime_selected


class SemanticPortraitPanel(QWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.syncing = False
        box = QVBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        toggle = QCheckBox(tr('AI regions and tint'))
        self.content = QWidget()
        self.content.hide()
        toggle.toggled.connect(self.content.setVisible)
        box.addWidget(toggle)
        box.addWidget(self.content)
        body = QVBoxLayout(self.content)
        body.setContentsMargins(2,2,2,2)
        body.setSpacing(5)
        self.status = QLabel()
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        self.features = self._button(body, tr('Import face parser'), lambda: editor._import_portrait_model('features'))
        self.use_features = QCheckBox(tr('Eyes, lips and teeth'))
        self.use_features.setToolTip(tr('Refine eye, brow, lip and teeth masks with EasyPortrait.'))
        self.use_features.toggled.connect(lambda active:self._change(use_feature_mask=active))
        body.addWidget(self.use_features)
        self.selfie = self._button(body, tr('Import six-class model'), lambda: editor._import_portrait_model('selfie'))
        self.runtime = self._button(body, tr('Choose LiteRT Python…'), self._choose)
        self.use_selfie = QCheckBox(tr('Protect skin edits'))
        self.use_selfie.setToolTip(tr('Keep retouching away from clothing and background. Tint affects all matching regions in the frame.'))
        self.use_selfie.toggled.connect(lambda active:self._change(use_selfie_mask=active))
        body.addWidget(self.use_selfie)
        self.region = QComboBox()
        self.region.setAccessibleName(tr('Tint region'))
        for key, label in zip(REGIONS, ('Background','Hair','Body skin','Face skin','Clothing','Accessories')):
            self.region.addItem(tr(label),key)
        self.region.currentIndexChanged.connect(lambda *_:self._change(tint_region=self.region.currentData()))
        body.addWidget(self.region)
        self.color = self._button(body, tr('Choose tint…'), self._pick)
        self.mix = QDoubleSpinBox()
        self.mix.setRange(0,100)
        self.mix.setDecimals(1)
        self.mix.setSuffix(' %')
        self.mix.setPrefix(tr('Tint strength · '))
        self.mix.setAccessibleName(tr('Tint strength'))
        self.mix.setKeyboardTracking(False)
        self.mix.valueChanged.connect(lambda value:self._change(tint_mix=value/100.))
        body.addWidget(self.mix)

    def _button(self, layout, label, callback):
        button = QPushButton(label)
        button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def _choose(self):
        path,_ = QFileDialog.getOpenFileName(self, tr('Select Python in the local ai-edge-litert environment'))
        if not path:
            return
        if QMessageBox.question(self, tr('Local processing'), tr('Start the selected Python and installed packages for this session? Only choose a trusted environment. It receives 256 × 256 preview and render frames locally.'),
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            choose_runtime(path)
        except Exception:
            QMessageBox.warning(self,tr('Local processing'),tr('LiteRT startup failed. Check the virtual environment and model version.'))
        self.editor.refresh_beauty_controls()

    def _pick(self):
        clip = self.editor._selected_beauty_clip()
        if clip is None:
            return
        color = QColorDialog.getColor(QColor(clip.beauty.tint_rgb),self,tr('Choose tint…'))
        if color.isValid() and self.editor._selected_beauty_clip() is clip:
            self._change(tint_rgb=color.name())

    def _change(self, **changes):
        if self.syncing:
            return
        clip = self.editor._selected_beauty_clip()
        if not self.editor._beauty_edit_allowed(clip):
            return
        if changes.get('tint_mix', 0.) > 0:
            changes['enabled'] = True
        self.editor._commit_beauty_settings(replace(clip.beauty,**changes), tr('Portrait beauty updated.'))

    def refresh(self, settings, editable):
        assets = self.editor._portrait_assets
        ready = 'selfie' in assets and runtime_selected()
        self.syncing = True
        try:
            self.use_features.setChecked(settings.use_feature_mask)
            self.use_features.setEnabled(editable and ('features' in assets or settings.use_feature_mask))
            self.runtime.setEnabled('selfie' in assets)
            self.use_selfie.setChecked(settings.use_selfie_mask)
            self.use_selfie.setEnabled(editable and (ready or settings.use_selfie_mask))
            self.status.setText(tr('Six-class model ready for this session.') if ready else
                                tr('Import the selfie model, then choose a local LiteRT Python for each session. Face parsing works independently.'))
            self.region.setCurrentIndex(self.region.findData(settings.tint_region))
            self.mix.setValue(settings.tint_mix*100)
            self.color.setText(tr('Tint · {hex}', hex=settings.tint_rgb))
            for control in (self.region,self.mix,self.color):
                control.setEnabled(editable and ready and settings.use_selfie_mask)
        finally:
            self.syncing = False
