"""Local project recovery UI. Recovery is a choice, never an automatic open."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import uuid

from PySide6.QtCore import QStandardPaths, QTimer, Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QLabel, QPushButton, QMessageBox, QPlainTextEdit

from .i18n import tr, tr_error, locale_events
from .model import Editor
from .project_recovery import RecoveryStore


def project_fingerprint(project):
    return hashlib.sha256(json.dumps(project.to_dict(), sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()


class RecoveryDialog(QDialog):
    """Nonmodal browser; closing it never discards any snapshots or current edits."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.resize(720, 420)
        layout = QVBoxLayout(self)
        self.help = QLabel(); self.help.setWordWrap(True); layout.addWidget(self.help)
        self.items = QListWidget(); layout.addWidget(self.items)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setFixedHeight(70)
        layout.addWidget(self.details)
        self.notice = QLabel(); self.notice.setWordWrap(True); self.notice.setTextFormat(Qt.TextFormat.PlainText); layout.addWidget(self.notice)
        row = QHBoxLayout(); layout.addLayout(row)
        self.restore = QPushButton(); self.discard = QPushButton(); self.refresh_button = QPushButton(); self.close_button = QPushButton()
        for button in (self.restore, self.discard, self.refresh_button, self.close_button): row.addWidget(button)
        self.restore.clicked.connect(self.restore_selected)
        self.discard.clicked.connect(self.discard_selected)
        self.refresh_button.clicked.connect(self.reload)
        self.close_button.clicked.connect(self.close)
        self.items.currentRowChanged.connect(self.update_buttons)
        locale_events.changed.connect(self.retranslate)
        self.retranslate(); self.reload()

    def retranslate(self, *_):
        self.setWindowTitle(tr('Recover unsaved projects'))
        self.help.setText(tr('Snapshots stay on this computer. Restore opens an unsaved copy; originals and media are never replaced. Close keeps snapshots for later.'))
        self.restore.setText(tr('Restore copy'))
        self.discard.setText(tr('Discard snapshot'))
        self.refresh_button.setText(tr('Refresh'))
        self.close_button.setText(tr('Close'))

    def update_buttons(self, *_):
        row = self.items.currentRow()
        selected = 0 <= row < self.items.count()
        self.restore.setEnabled(0 <= row < len(getattr(self, 'entries', [])) and not self.owner.jobs)
        self.discard.setEnabled(selected)
        if 0 <= row < len(getattr(self, 'entries', [])):
            entry = self.entries[row]
            self.details.setPlainText((entry.original_path or tr('Untitled project')) + '\n' + entry.created_utc)
        else:
            self.details.clear()

    def reload(self):
        self.entries, warnings = self.owner.recovery_entries()
        # Keep the identity of the displayed set, not a later status-bar scan.
        self.tokens = dict(self.owner.recovery_store.listed_tokens)
        self.items.clear()
        for entry in self.entries:
            label = entry.original_path or tr('Untitled project')
            timestamp = datetime.fromisoformat(entry.created_utc).astimezone().strftime('%Y-%m-%d %H:%M:%S %z')
            self.items.addItem(f'{entry.project_name} · {timestamp}')
            self.items.item(self.items.count() - 1).setToolTip(label)
        self.unreadable = list(getattr(self.owner.recovery_store, 'unrecoverable_identities', ()))
        for identity in self.unreadable:
            self.items.addItem(tr('Unreadable recovery session · {identity}', identity=identity))
        self.notice.setText(tr('Some recovery files could not be read: {error}', error='; '.join(warnings)[:500]) if warnings else
                            (tr('Select a snapshot to restore or discard.') if self.entries else tr('No recoverable projects. Active sessions are not listed.')))
        self.update_buttons()

    def restore_selected(self):
        index = self.items.currentRow()
        if 0 <= index < len(self.entries) and self.owner.restore_recovery(self.entries[index]):
            self.close()

    def discard_selected(self):
        index = self.items.currentRow()
        if not 0 <= index < self.items.count(): return
        identity = self.entries[index].identity if index < len(self.entries) else self.unreadable[index - len(self.entries)]
        owner = self.owner
        if not owner._can_review_project() or owner._restoring or owner._confirming_discard:
            return
        state = owner._dialog_state()
        tokens = self.tokens
        answer = QMessageBox.question(self, tr('Discard recovery snapshot?'),
            tr('Discard all recovery snapshots for this session? This does not delete the original project or media.'),
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Discard: return
        try:
            if (tokens is not self.tokens or index != self.items.currentRow()
                    or not self.isVisible() or not owner._still_reviewing(state)
                    or identity == owner.recovery_identity):
                self.notice.setText(tr('Selection changed. Refresh the recovery list.'))
                return
            owner.recovery_store.discard(identity, expected=tokens.get(identity))
        except Exception as exc:
            self.notice.setText(tr('Recovery needs attention: {error}', error=tr_error(exc))); return
        self.reload(); self.owner.refresh_recovery_status()


class RecoveryMixin:
    def _document_revision(self):
        # Qt modal loops dispatch callbacks, including worker completions.
        # Content can also change without the editor advancing its revision.
        return (self.editor, self.editor.session_id, self.editor.revision, self.revision,
                project_fingerprint(self.project), self._job_generation, frozenset(self.jobs),
                self.closing)

    def _document_state(self):
        return (self._document_revision(), self.project_path, self.dirty,
                self.saved_project_fingerprint, self.recovery_identity,
                self.recovery_original_path, self._protected_draft_projects)

    def _dialog_state(self):
        return self._document_state(), self._preview_tab_epoch, getattr(self, '_project_tabs', None)

    def _can_review_project(self):
        return not self.closing and self._preview_tab_is_current()

    def _still_reviewing(self, state):
        if self._can_review_project() and state == self._dialog_state():
            return True
        self.statusBar().showMessage(tr('The project or active tab changed. Review your edits and try again.'), 8000)
        return False

    def init_recovery(self, root=None):
        self._restoring = self._confirming_discard = self._recovered_copy = False
        self._pending_recovery_source = None
        root = Path(root) if root is not None else Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / 'project-recovery-v1'
        self.recovery_store = RecoveryStore(root)
        from .project_autosave import IncrementalProjectAutosaver
        self.delta_autosaver = IncrementalProjectAutosaver(root / 'delta-autosave')
        self.recovery_identity = str(uuid.uuid4())
        self.recovery_original_path = None
        self.recovery_last_fingerprint = None
        self.saved_project_fingerprint = project_fingerprint(self.project)
        self.recovery_dialog = None
        self.recovery_message = 'Local recovery · every 30 seconds'
        self.recovery_error = ''
        self.recovery_button = QPushButton(self)
        self.recovery_button.setMaximumWidth(380)
        self.recovery_button.clicked.connect(self.open_recovery)
        self.statusBar().addPermanentWidget(self.recovery_button)
        self.recovery_timer = QTimer(self)
        self.recovery_timer.setInterval(30_000)
        self.recovery_timer.timeout.connect(self.autosave_recovery)
        self.recovery_timer.start()
        locale_events.changed.connect(self.refresh_recovery_status)
        self.refresh_recovery_status()

    def recovery_entries(self, *, capture_tokens=True):
        try:
            entries, warnings = self.recovery_store.list_entries(capture_tokens=capture_tokens)
            return entries, [tr_error(warning) for warning in warnings]
        except Exception as exc:
            return [], [tr_error(exc)]

    def refresh_recovery_status(self, *_):
        entries, warnings = self.recovery_entries(capture_tokens=False)
        error = self.recovery_error or '; '.join(warnings)
        if error:
            text = tr('Recovery needs attention')
            detail = tr('Recovery needs attention: {error}', error=error)
        elif entries:
            text = tr('Recovery · {count} available', count=len(entries)); detail = text
        else:
            text = tr(self.recovery_message); detail = text
        self.recovery_button.setText(text)
        self.recovery_button.setToolTip(detail + '\n' + tr('Open recovery manager. Snapshots do not replace Save.'))

    def open_recovery(self):
        if self.recovery_dialog is None:
            self.recovery_dialog = RecoveryDialog(self)
        else:
            self.recovery_dialog.reload()
        self.recovery_dialog.show(); self.recovery_dialog.raise_(); self.recovery_dialog.activateWindow()

    def autosave_recovery(self):
        if self.closing: return
        try:
            fingerprint = project_fingerprint(self.project)
            # Compare content, not UI revision: selection, playback and undo to
            # the saved baseline must not produce duplicate/empty snapshots.
            if fingerprint == self.saved_project_fingerprint:
                if self.recovery_last_fingerprint is not None:
                    self.recovery_store.discard(self.recovery_identity)
                    self.recovery_last_fingerprint = None
                    self.recovery_message = 'Local recovery · every 30 seconds'
                    self.recovery_error = ''
                    self.refresh_recovery_status()
                return
            if not self.dirty or fingerprint == self.recovery_last_fingerprint: return
            self.recovery_store.write(self.project, self.recovery_identity,
                                      self.project_path or self.recovery_original_path)
            try:
                rev = int(getattr(self, '_delta_autosave_rev', 0)) + 1
                self._delta_autosave_rev = rev
                self.delta_autosaver.save_if_changed(
                    self.project.to_dict(),
                    revision=rev,
                    project_key=self.recovery_identity,
                    # Recovery snapshots are already written synchronously
                    # below. Commit the small delta beside them so a close,
                    # cancel or immediate retry cannot observe a half-written
                    # section set from a daemon thread.
                    async_write=False,
                )
            except Exception:
                pass
            self.recovery_last_fingerprint = fingerprint
            self.recovery_message = 'Recovery snapshot saved locally'
            self.recovery_error = ''
        except Exception as exc:
            self.recovery_error = tr_error(exc)
        self.refresh_recovery_status()

    def finish_recovery_session(self):
        """Called only after an actual save, accepted replacement or close."""
        try:
            self.recovery_store.discard(self.recovery_identity)
            self.recovery_error = ''
        except Exception as exc:
            self.recovery_error = tr_error(exc)
        finally:
            self.recovery_store.release(self.recovery_identity)
        self.recovery_last_fingerprint = None

    def reset_recovery_session(self):
        self._recovered_copy = False
        self.recovery_identity = str(uuid.uuid4())
        self.recovery_original_path = self.project_path
        self.recovery_last_fingerprint = None
        self.saved_project_fingerprint = project_fingerprint(self.project)
        self.recovery_message = 'Local recovery · every 30 seconds'
        self.refresh_recovery_status()

    @staticmethod
    def _same_project_file(path, destination: Path):
        path = Path(path).expanduser().resolve()
        return path == destination or (path.exists() and destination.exists() and path.samefile(destination))

    def guard_recovery_destination(self, destination: Path):
        # During a restored, not-yet-saved session, the original is protected
        # even when it is not open or its path is currently missing.
        if ((self.project_path is None and self.recovery_original_path
             and self._same_project_file(self.recovery_original_path, destination))
                or (self._pending_recovery_source
                    and self._same_project_file(self._pending_recovery_source, destination))):
            raise ValueError(tr('A recovered copy cannot replace its original project. Choose a different filename.'))

    def recovery_saved(self):
        self.finish_recovery_session()
        self.reset_recovery_session()

    def restore_recovery(self, entry):
        tabs = getattr(self, '_project_tabs', None)
        if (entry.identity == self.recovery_identity or self._restoring or self._confirming_discard
                or not self._can_review_project() or getattr(tabs, '_confirming_close', False)):
            return False
        def compound_open():
            return (getattr(self, '_compound_parent', None) is not None or
                    (tabs and any(getattr(page, '_compound_parent', None) is self for page in tabs.pages())))

        if compound_open():
            self.statusBar().showMessage(tr('Close the compound editor before restoring a project.'), 8000)
            return False
        if self.jobs:
            self.statusBar().showMessage(tr('Finish or cancel active work before restoring.'), 8000); return False
        # Load/validate and claim before asking to replace current work. A stale
        # selection or corrupt file must never throw away the current session.
        self._restoring = True
        claimed = prepared = False
        try:
            self.recovery_store.load(entry)
            claimed = True
            self._pending_recovery_source = entry.original_path
            reviewed = self._document_revision(), self._preview_tab_epoch
            if not self.confirm_discard():
                return False
            # Save may legitimately adopt a path and reset the recovery ID.
            # It may never approve a different editor, edit, job or page.
            if (not self._can_review_project() or tabs is not getattr(self, '_project_tabs', None)
                    or compound_open() or reviewed != (self._document_revision(), self._preview_tab_epoch)):
                return False
            project = self.recovery_store.load(entry)
            editor = Editor(project)
            fingerprint = project_fingerprint(project)
            prepared = True
        except Exception as exc:
            self.recovery_error = tr_error(exc)
            self.refresh_recovery_status()
            return False
        finally:
            self._restoring = False
            self._pending_recovery_source = None
            if claimed and not prepared:
                self.recovery_store.release(entry.identity)
        self.finish_recovery_session()
        self.invalidate_preview_frame(new_source=True, clear_reference=True)
        self.sound_audition.stop(); self.player.stop()
        from PySide6.QtCore import QUrl
        self.player.setSource(QUrl())
        self.editor = editor  # No undo history crosses project boundary.
        self._recovered_copy = True
        self.project_path = None       # Save must ask for a destination.
        self.clear_clip_selection(); self.active_selection_type = 'clip'
        self.dirty = True; self.revision += 1; self.preview_revision = -1
        self.timeline.playhead = 0; self.preview_paths.clear()
        self.recovery_identity = entry.identity
        self.recovery_original_path = entry.original_path
        self.saved_project_fingerprint = None
        self.recovery_last_fingerprint = fingerprint
        self.recovery_message = 'Recovered copy · Save As to keep it'
        self.refresh(); self.refresh_recovery_status()
        self.preview_label.setText(tr('Recovered copy · Build preview, then Save As to keep your edits.'))
        self._project_lut_notice()
        if project.missing_media():
            self.statusBar().showMessage(tr('Some recovered media is missing. Use Relink missing media.'), 15000)
        return True
