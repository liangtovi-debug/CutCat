"""Shared folder preview. Directory I/O requires a specific user action."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView,
                               QMessageBox, QTableWidgetItem, QVBoxLayout)

from .i18n import tr
from .i18n_widgets import QDialog, QTableWidget
from .project_review import INVALID, STALE
from .render import ExportCancellation
from .review_folder import Publication, preview, FOLDER_ERROR, TOO_LARGE, NOTHING, DAMAGED
from .ui_interval_preview import plain_label
from .ui_transcript_edit import _action


class SharedReviewDialog(QDialog):
    def __init__(self, review):
        super().__init__(review)
        self.source = review
        self.sheet = review._sheet()
        self.sheet.check(review.owner.project)
        self.actor = review.author.text().strip()
        self.directory = getattr(review, '_review_folder', '')
        self.job = self.pending = None
        self.closed = False
        self.setWindowTitle(tr('Shared review folder'))
        self.resize(820, 485)
        layout = QVBoxLayout(self)
        identity = tr('Version {version} · ID {token} · {rate:.3f} fps · {count} frames',
                      version=self.sheet.version, token=self.sheet.version_id[:24],
                      rate=self.sheet.fps_num/self.sheet.fps_den, count=self.sheet.duration_frames)
        layout.addWidget(plain_label(identity))
        layout.addWidget(plain_label(tr('Choose a local or LAN folder. Reading and publishing are manual. Only review data is shared. Reviewer names are not authenticated.')))
        row = QHBoxLayout()
        self.choose = _action('Choose folder…',self.pick,row)
        self.location = plain_label(self.directory)
        row.addWidget(self.location,1)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.read = _action('Preview shared comments', self.scan, row)
        self.send = _action('Publish my comments…', self.send_notes, row)
        row.addStretch()
        self.cancel = _action('Cancel task', self.cancel_job, row)
        layout.addLayout(row)
        self.table = QTableWidget(0,5)
        self.table.setHorizontalHeaderLabels([tr('Change'),tr('Timecode'),tr('Reviewer'),tr('Comment'),tr('Resolved')])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(3,QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1,155)
        layout.addWidget(self.table,1)
        self.status = plain_label(tr('Preview first. A merge only updates the local review table. Use Import as markers separately for one-step Undo.'))
        layout.addWidget(self.status)
        controls = QHBoxLayout()
        _action('Close', self.reject, controls)
        controls.addStretch()
        self.merge = _action('Merge into review', self.stage, controls)
        self.merge.setObjectName('primary')
        layout.addLayout(controls)
        self.finished.connect(self._closed)
        self._buttons()

    def _buttons(self):
        available = bool(self.directory) and self.job is None
        self.read.setEnabled(available)
        self.send.setEnabled(available)
        self.cancel.setEnabled(self.job is not None)
        self.choose.setEnabled(self.job is None)
        self.merge.setEnabled(available and self.pending is not None and
                              (self.pending.added>0 or self.pending.closed>0))

    def pick(self):
        options = QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks
        chosen = QFileDialog.getExistingDirectory(self,tr('Choose folder…'),'',options)
        if chosen:
            self.directory = self.source._review_folder = chosen
            self.pending = None
            self.table.setRowCount(0)
            self.location.setText(chosen)
            self.status.setText(tr('Folder selected. No review files have been read.'))
            self._buttons()

    def _current(self):
        if self.closed or not self.source._active():
            return False
        try:
            self.sheet.check(self.source.owner.project)
            return self.source._sheet() == self.sheet and self.source.author.text().strip() == self.actor
        except ValueError:
            return False

    def _closed(self, *_):
        self.closed = True
        if self.job is None:
            self.deleteLater()
        else:
            self.cancel_job()

    def cancel_job(self):
        if self.job is not None:
            self.job.cancel.set()

    def _finish(self):
        canceled = self.job.cancel.is_set()
        self.job = None
        if self.closed:
            self.deleteLater()
            return
        self._buttons()
        if canceled:
            self.status.setText(tr('Canceled'))

    def _work(self, operation, *, writing=False):
        window = self.source.owner
        if self.job is not None or window.jobs:
            self.status.setText(tr('Finish or cancel the current task first.'))
            return
        if not self._current():
            self.status.setText(tr(STALE))
            return
        self.pending = None
        self.table.setRowCount(0)
        label = tr('Publishing review…') if writing else tr('Reading review folder…')

        def start(job):
            self.job = job
            job.cancel = ExportCancellation() if writing else job.cancel
            job.finished.connect(self._finish)
            self.status.setText(label)
            self._buttons()

        def worker(cancel, progress):
            try:
                return operation(cancel), ''
            except (ValueError, OSError) as error:
                reason = str(error)
                if reason not in (TOO_LARGE, DAMAGED, INVALID, FOLDER_ERROR):
                    reason = FOLDER_ERROR
                return None,reason

        def done(result):
            data, error = result
            if self.closed:
                return
            if error:
                self.status.setText(tr(error))
            elif writing:
                self.status.setText(tr('Published a new review file · {name}', name=data.name))
            elif not self._current():
                self.status.setText(tr(STALE))
            else:
                self.show_preview(data)
        window.start_job(label,worker,done,'review_folder',before_start=start)

    def scan(self):
        directory, sheet = self.directory, self.sheet
        self._work(lambda cancel: preview(directory,sheet,cancel))

    def show_preview(self, result):
        from .ui import timecode
        self.pending = result
        previous = {(n.frame,n.author,n.text): n for n in self.sheet.notes}
        self.table.setRowCount(len(result.review.notes))
        for row, note in enumerate(result.review.notes):
            old = previous.get((note.frame,note.author,note.text))
            state = tr('New comment') if old is None else tr('Updated') if old != note else tr('Unchanged')
            for i, value in enumerate((state, timecode(note.frame,self.source.owner.project),
                                       note.author, note.text, '✓' if note.resolved else '—')):
                self.table.setItem(row, i, QTableWidgetItem(value))
        self.status.setText(tr('{files} files · {people} publishers · {added} new · {closed} resolved · {dupes} duplicates · {orphan} unmatched resolutions',
                               files=result.files,people=result.participants,added=result.added,
                               closed=result.closed,dupes=result.duplicate_count,orphan=result.orphan_resolutions))

    def stage(self):
        if self.pending is None or self.job is not None:
            return
        if not self._current():
            self.status.setText(tr(STALE))
            return
        self.source.display_review(self.pending.review)
        self.accept()

    def send_notes(self):
        try:
            part = Publication.prepare(self.sheet,self.actor)
        except ValueError:
            self.status.setText(tr(NOTHING))
            return
        directory = self.directory
        confirmation = QMessageBox(self)
        confirmation.setWindowTitle(tr('Publish my comments…'))
        confirmation.setTextFormat(Qt.TextFormat.PlainText)
        confirmation.setText(tr('Publish as {author} to {path}? This writes {own} of your comments and {count} resolution IDs for other reviewers. Anyone with folder access may read them.',
                                author=self.actor,path=directory,own=len(part.own.notes), count=len(part.resolved)))
        confirmation.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        confirmation.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if confirmation.exec() == QMessageBox.StandardButton.Yes:
            self._work(lambda cancel: part.publish(directory,cancel),writing=True)


def open_shared(review):
    if not review._active() or review.owner.jobs:
        review.status.setText(tr('Finish or cancel the current task first.'))
        return
    try:
        dialog = SharedReviewDialog(review)
    except ValueError as exc:
        review._error(exc)
        return
    dialog.open()
