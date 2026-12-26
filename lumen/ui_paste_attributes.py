"""Obsidian Studio dialog for Selective Paste Clip Attributes (single Undo)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout,
    QLabel, QPushButton, QVBoxLayout,
)

from .i18n import tr, tr_error
from .paste_attributes import ClipAttributeSnapshot, build_attribute_updates, count_attribute_targets


class PasteAttributesDialog(QDialog):
    """Choose exactly which attributes to batch-paste across target timeline clips."""

    def __init__(self, window, snapshot: ClipAttributeSnapshot, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.snapshot = snapshot
        self.setObjectName('pasteAttributesDialog')
        self.setWindowTitle(tr('Paste Clip Attributes'))
        self.setMinimumWidth(440)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        banner = QFrame()
        banner.setStyleSheet('QFrame { background: #171525; border: 1px solid #2c2845; border-radius: 10px; }')
        bl = QVBoxLayout(banner)
        bl.setContentsMargins(12, 10, 12, 10)
        src_lbl = QLabel(tr('Source clip: {name}', name=snapshot.source_name))
        src_lbl.setStyleSheet('border: none; color: #f0edff; font-weight: 600;')
        bl.addWidget(src_lbl)
        root.addWidget(banner)

        self.scope_combo = QComboBox()
        self.scope_combo.addItem(tr('Selected timeline clip(s)'), 'selected')
        self.scope_combo.addItem(tr('All other clips on the same track'), 'same_track')
        self.scope_combo.currentIndexChanged.connect(self._refresh_summary)
        root.addWidget(self.scope_combo)

        fx_count = len(snapshot.effects)
        key_count = len(snapshot.motion_keyframes)
        tr_t = snapshot.transform
        tr_desc = f'Scale {tr_t.scale * 100:.0f}%' + (' · PiP' if snapshot.composite.transparent_outside_transform else '')

        self.chk_grade = QCheckBox(tr('Color grade & LUT'))
        self.chk_grade.setToolTip(tr(
            'Keep each clip’s input encoding. Without a source LUT, keep the target input LUT and its bypass state.'))
        self.chk_effects = QCheckBox(tr('Clip effects ({count} item(s))', count=fx_count))
        self.chk_transform = QCheckBox(tr('Transform & PiP composite ({detail})', detail=tr_desc))
        self.chk_motion = QCheckBox(tr('Bezier motion keyframes ({count} keys · auto-fit duration)', count=key_count))
        self.chk_audio = QCheckBox(tr('Audio gain & fades ({gain:+.1f} dB · {fi}/{fo}f)',
                                      gain=snapshot.gain_db, fi=snapshot.fade_in, fo=snapshot.fade_out))

        self.chk_grade.setChecked(snapshot.source_is_video)
        self.chk_effects.setChecked(snapshot.source_is_video and fx_count > 0)
        self.chk_transform.setChecked(snapshot.source_is_video and (not tr_t.is_identity() or not snapshot.composite.is_legacy()))
        self.chk_motion.setChecked(snapshot.source_is_video and key_count > 0)
        self.chk_audio.setEnabled(snapshot.source_has_audio)
        self.chk_audio.setChecked(snapshot.source_has_audio and not snapshot.source_is_video)

        for chk in (self.chk_grade, self.chk_effects, self.chk_transform, self.chk_motion):
            chk.setEnabled(snapshot.source_is_video)
        for chk in (self.chk_grade, self.chk_effects, self.chk_transform, self.chk_motion, self.chk_audio):
            chk.toggled.connect(self._refresh_summary)
            root.addWidget(chk)

        self.summary_label = QLabel('')
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            'background: #1b182e; border: 1px solid #352f59; border-radius: 8px; '
            'padding: 8px 10px; color: #dcd8f5;'
        )
        root.addWidget(self.summary_label)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel_btn = QPushButton(tr('Cancel'))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr('Paste Attributes'))
        self.apply_btn.setProperty('primary', True)
        self.apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_btn.clicked.connect(self._apply)
        actions.addWidget(cancel_btn)
        actions.addWidget(self.apply_btn)
        root.addLayout(actions)

        self._refresh_summary()

    def _target_clips(self) -> list:
        project = self.window.project
        if self.scope_combo.currentData() == 'same_track':
            return [c for c in project.clips if c.track == self.snapshot.source_track and c.id != self.snapshot.source_clip_id]
        ids = set(getattr(self.window, 'selected_clip_ids', ()))
        single = self.window.selected_clip()
        if single is not None:
            ids.add(single.id)
        return [c for c in project.clips if c.id in ids]

    def _choices(self):
        return dict(
            include_grade=self.chk_grade.isChecked(),
            include_effects=self.chk_effects.isChecked(),
            include_transform=self.chk_transform.isChecked(),
            include_motion=self.chk_motion.isChecked(),
            include_audio=self.chk_audio.isChecked(),
        )

    def _refresh_summary(self):
        try:
            count = count_attribute_targets(
                self.window.project, self._target_clips(), self.snapshot, **self._choices())
        except ValueError as exc:
            self.apply_btn.setEnabled(False)
            self.summary_label.setText(tr_error(exc))
            return
        self.apply_btn.setEnabled(bool(count))
        if count:
            self.summary_label.setText(tr(
                'Ready to paste selected attributes to {count} clip(s) in a single Undo step.',
                count=count,
            ))
        else:
            self.summary_label.setText(tr('Select an attribute and a compatible clip that would change.'))

    def _apply(self):
        try:
            updates = build_attribute_updates(
                self.window.project, self._target_clips(), self.snapshot, **self._choices())
        except ValueError as exc:
            self.summary_label.setText(tr_error(exc))
            return
        if not updates:
            return
        if len(updates) == 1:
            cid, props = next(iter(updates.items()))
            ok = self.window.edit(lambda: self.window.editor.update_clip(cid, **props))
        else:
            ok = self.window.edit(lambda: self.window.editor.update_clips_batch(updates))
        if ok is not None:
            self.window.statusBar().showMessage(
                tr('Pasted selected attributes to {count} clip(s).', count=len(updates)), 6000,
            )
            self.accept()
