"""Single-clip grade transfer, deliberately separate from source interpretation."""
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QMessageBox

from .grade_transfer import copy_grade, grade_for_paste, is_picture_clip
from .i18n import tr, tr_error
from .i18n_widgets import QWidget, QLabel, QPushButton


class GradeTransferPanelMixin:
    def build_grade_transfer_controls(self):
        self._copied_grade = None
        self.grade_transfer_controls = QWidget()
        layout = QVBoxLayout(self.grade_transfer_controls)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.copy_grade_button = QPushButton(tr('Copy grade'))
        self.copy_grade_button.clicked.connect(self.copy_selected_grade)
        self.paste_grade_button = QPushButton(tr('Paste grade'))
        self.paste_grade_button.clicked.connect(self.paste_selected_grade)
        row.addWidget(self.copy_grade_button)
        row.addWidget(self.paste_grade_button)
        layout.addLayout(row)
        sync_row = QHBoxLayout()
        sync_row.setSpacing(4)
        self.apply_grade_track_button = QPushButton(tr('Sync → Track'))
        self.apply_grade_track_button.setMinimumWidth(0)
        self.apply_grade_track_button.setStyleSheet('padding: 4px 6px;')
        self.apply_grade_track_button.setToolTip(tr('Apply this clip’s creative grade and LUT to all unlocked video clips on the same track (single Undo; preserves each clip’s input encoding).'))
        self.apply_grade_track_button.clicked.connect(lambda: self.apply_grade_batch('track'))
        self.apply_grade_all_button = QPushButton(tr('Sync → All'))
        self.apply_grade_all_button.setMinimumWidth(0)
        self.apply_grade_all_button.setStyleSheet('padding: 4px 6px;')
        self.apply_grade_all_button.setToolTip(tr('Apply this clip’s creative grade and LUT to all unlocked video clips across every video track (single Undo; preserves each clip’s input encoding).'))
        self.apply_grade_all_button.clicked.connect(lambda: self.apply_grade_batch('all_video'))
        sync_row.addWidget(self.apply_grade_track_button)
        sync_row.addWidget(self.apply_grade_all_button)
        layout.addLayout(sync_row)
        gt_tip = tr(
            'Copies all creative controls, correction enable/bypass, curves and LUT strength. '
            'Source input normalization, restoration, stabilization, transforms, effects and audio are not copied.')
        self.grade_transfer_controls.setToolTip(gt_tip)
        self.grade_transfer_note = QLabel(gt_tip)
        self.grade_transfer_note.setWordWrap(True)
        self.grade_transfer_note.hide()
        self.grade_animation_note = QLabel(tr('Window keys keep their clip-local timeline frames when pasted; no duration or speed scaling. Keys outside the target clip remain saved, with endpoint holds.'))
        self.grade_animation_note.setWordWrap(True)
        self.grade_animation_note.setStyleSheet('color: #9b97b6; font-size: 8pt;')
        layout.addWidget(self.grade_transfer_note)
        layout.addWidget(self.grade_animation_note)
        self.grade_transfer_status = QLabel()
        self.grade_transfer_status.setWordWrap(True)
        self.grade_transfer_status.setStyleSheet('color: #8c88a8; font-size: 8.5pt;')
        layout.addWidget(self.grade_transfer_status)
        self.copy_grade_button.setToolTip(tr(
            'Keep the committed grade privately in this window, including across project changes. '
            'Nothing is sent to the system clipboard. Closing this window clears the copy.'))
        self.paste_grade_button.setToolTip(tr(
            'Replace one selected picture clip’s complete creative grade in one undo step. '
            'The target’s input normalization stays unchanged. Any assigned LUT must still be the same readable file.'))
        self.paste_grade_button.setAccessibleDescription(tr('Window keys keep their clip-local timeline frames when pasted; no duration or speed scaling. Keys outside the target clip remain saved, with endpoint holds.'))
        self.refresh_grade_transfer_controls()
        return self.grade_transfer_controls

    def _grade_transfer_clip(self):
        clip = self.selected_parameter_clip()
        if getattr(self, 'active_selection_type', 'clip') != 'clip':
            return None
        return clip if clip and is_picture_clip(self.project, clip.id) else None

    def refresh_grade_transfer_controls(self):
        if not hasattr(self, 'copy_grade_button'):
            return
        clip = self._grade_transfer_clip()
        copied = self._copied_grade
        try:
            animated = bool(copied and copied.grade_for_input(clip.grade.input_encoding if clip else 'rec709').qualifier.window_keyframes)
        except (ValueError, AttributeError):
            animated = False
        self.grade_animation_note.setVisible(animated or bool(clip and clip.grade.qualifier.window_keyframes))
        self.copy_grade_button.setEnabled(clip is not None)
        if hasattr(self, 'apply_grade_track_button'):
            self.apply_grade_track_button.setEnabled(clip is not None)
            self.apply_grade_all_button.setEnabled(clip is not None)
        changed = False
        if clip and copied:
            try:
                changed = copied.grade_for_input(clip.grade.input_encoding) != clip.grade
            except ValueError:
                pass
        self.paste_grade_button.setEnabled(bool(clip and copied and changed))
        if copied is None:
            self.grade_transfer_status.setText(tr('No grade copied in this window.'))
        elif clip and not changed:
            self.grade_transfer_status.setText(tr('Selected clip already has this creative grade. Input normalization is unchanged.'))
        elif copied.lut_identity is not None and not copied.lut_identity.declared_rec709:
            from .lut_contract import LOOK_NOTICE
            self.grade_transfer_status.setText(tr(LOOK_NOTICE))
        elif copied.lut_identity is not None:
            self.grade_transfer_status.setText(tr('Grade copied. The original LUT file must stay readable and unchanged, even when bypassed.'))
        else:
            self.grade_transfer_status.setText(tr('Grade copied privately in this window. Select a picture clip to paste.'))

    def copy_selected_grade(self):
        clip = self._grade_transfer_clip()
        if clip is None:
            self.refresh_grade_transfer_controls()
            return
        try:
            # Replace the last successful copy only after all validation succeeds.
            copied = copy_grade(self.project, clip.id)
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot copy grade'), tr_error(exc))
            return
        self._copied_grade = copied
        self.refresh_grade_transfer_controls()

    def paste_selected_grade(self):
        clip = self._grade_transfer_clip()
        if clip is None or self._copied_grade is None:
            self.refresh_grade_transfer_controls()
            return
        try:
            grade = grade_for_paste(self.project, clip.id, self._copied_grade)
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot paste grade'), tr_error(exc))
            return
        if grade != clip.grade:
            self.edit(lambda: self.editor.update_clip(clip.id, grade=grade))
        self.refresh_grade_transfer_controls()

    def apply_grade_batch(self, scope: str = 'track'):
        clip = self._grade_transfer_clip()
        if clip is None:
            self.statusBar().showMessage(tr('Select a video clip first to sync its grade.'), 5000)
            return
        try:
            count = self.edit(lambda: self.editor.apply_grade_to_clips(clip.id, scope=scope))
        except Exception as exc:
            self.statusBar().showMessage(tr_error(exc), 6000)
            return
        if count:
            if scope == 'track':
                self.statusBar().showMessage(tr('Synced grade to {count} clip(s) on this track (Ctrl+Z to undo).', count=count), 6000)
            else:
                self.statusBar().showMessage(tr('Synced grade to {count} video clip(s) across timeline (Ctrl+Z to undo).', count=count), 6000)
        self.refresh_grade_transfer_controls()
