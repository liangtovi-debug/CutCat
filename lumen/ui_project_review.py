"""Local revision-bound review notes and one-undo marker handoff."""
from dataclasses import replace
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout
from .i18n import tr, tr_error
from .i18n_widgets import QDialog, QLineEdit, QSpinBox, QTableWidget
from .project_review import CONFLICT, INVALID, STALE, Note, Review, import_markers, merged_notes
from .ui_interval_preview import plain_label
from .ui_media_bins import local_import_path
from .ui_transcript_edit import _action


class ReviewDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.editor = window.editor
        self.session = self.editor.session_id
        self.snapshot = Review.capture(window.project, 'v1')
        self.setWindowTitle(tr('Local review'))
        self.resize(810, 480)
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Share feedback as JSON with another editor who has the same timeline. The file includes comments, version, timing and a timeline fingerprint. It contains no media.')))
        header = QHBoxLayout()
        self.version = QLineEdit('v1')
        self.author = QLineEdit()
        self.author.setPlaceholderText(tr('Reviewer'))
        self.version.setMaxLength(48)
        self.author.setMaxLength(48)
        header.addWidget(plain_label(tr('Review version')))
        header.addWidget(self.version)
        header.addWidget(self.author, 2)
        _action('Load comments', self.load, header)
        _action('Save comments', self.save, header)
        from .ui_review_folder import open_shared
        self.shared = _action('Shared folder…', lambda: open_shared(self), header)
        box.addLayout(header)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([tr('Timecode'), tr('Reviewer'), tr('Comment'), tr('Resolved')])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 155)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemDoubleClicked.connect(self.jump)
        box.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.frame = QSpinBox()
        self.frame.setRange(0, min(2147483647, self.snapshot.duration_frames - 1))
        self.frame.setPrefix('f ')
        self.frame.setValue(window.timeline.playhead)
        row.addWidget(self.frame)
        _action('Use playhead', lambda: self.frame.setValue(window.timeline.playhead), row)
        self.text = QLineEdit()
        self.text.setMaxLength(2048)
        self.text.setPlaceholderText(tr('Write a comment…'))
        self.text.returnPressed.connect(self.add_note)
        row.addWidget(self.text, 1)
        _action('Add comment', self.add_note, row)
        box.addLayout(row)
        self.status = plain_label(tr('Double-click timecode to seek. Orange markers are open, green markers resolved. Save before closing to keep comments outside the timeline.'))
        box.addWidget(self.status)
        bottom = QHBoxLayout()
        _action('Remove row', self.remove, bottom)
        bottom.addStretch()
        _action('Close', self.reject, bottom)
        self.apply = _action('Import as markers', self.publish, bottom)
        self.apply.setObjectName('primary')
        box.addLayout(bottom)

    def _active(self):
        w = self.owner
        return not w.closing and w.editor is self.editor and w.editor.session_id == self.session and w._preview_tab_is_current()

    def _append(self, note):
        from .ui import timecode
        row = self.table.rowCount()
        self.table.insertRow(row)
        stamp = QTableWidgetItem(timecode(note.frame, self.owner.project))
        stamp.setData(Qt.ItemDataRole.UserRole, note.frame)
        stamp.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        self.table.setItem(row, 0, stamp)
        self.table.setItem(row, 1, QTableWidgetItem(note.author))
        self.table.setItem(row, 2, QTableWidgetItem(note.text))
        checked = QTableWidgetItem()
        checked.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
        checked.setCheckState(Qt.CheckState.Checked if note.resolved else Qt.CheckState.Unchecked)
        self.table.setItem(row, 3, checked)

    def _sheet(self):
        notes = tuple(Note(self.table.item(i, 0).data(Qt.ItemDataRole.UserRole),
                           self.table.item(i, 1).text().strip(), self.table.item(i, 2).text().strip(),
                           self.table.item(i, 3).checkState() == Qt.CheckState.Checked)
                      for i in range(self.table.rowCount()))
        return replace(self.snapshot, version=self.version.text().strip(), notes=notes)

    def _error(self, error):
        self.status.setText(tr(str(error)) if str(error) in (INVALID, STALE, CONFLICT) else tr_error(error))

    def add_note(self):
        try:
            if not self._active():
                raise ValueError(STALE)
            self.snapshot.check(self.owner.project)
            note = Note(self.frame.value(), self.author.text().strip(), self.text.text().strip())
            replace(self.snapshot, notes=(*self._sheet().notes, note))
            self._append(note)
            self.text.clear()
            self.table.selectRow(self.table.rowCount() - 1)
            self.status.setText(tr('Comment added. Save the review or import markers.'))
        except ValueError as error:
            self._error(error)

    def jump(self, item):
        if item.column() == 0 and self._active():
            try:
                self.snapshot.check(self.owner.project)
                self.owner.seek_frame(item.data(Qt.ItemDataRole.UserRole))
            except ValueError as error:
                self._error(error)

    def remove(self):
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)

    def save(self):
        try:
            payload = self._sheet().encode()
            filename, _ = QFileDialog.getSaveFileName(self, tr('Save comments'), 'review.json', 'JSON (*.json)')
            if not filename:
                return
            path = local_import_path(filename)
            if path.suffix.lower() != '.json':
                path = path.with_name(path.name + '.json')
            with path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(payload)
            self.status.setText(tr('Saved {path}', path=str(path)))
        except FileExistsError:
            self.status.setText(tr('Choose a new filename'))
        except (OSError, ValueError) as error:
            self._error(error)

    def load(self):
        filename, _ = QFileDialog.getOpenFileName(self, tr('Load comments'), '', 'JSON (*.json)')
        if not filename:
            return
        try:
            if not self._active():
                raise ValueError(STALE)
            self.snapshot.check(self.owner.project)
            sheet = Review.read(local_import_path(filename), self.owner.project)
            if self.table.rowCount():
                current = self._sheet()
                if current.version != sheet.version:
                    self.status.setText(tr('Save or clear the current review before loading another version.'))
                    return
                sheet = replace(sheet, notes=merged_notes((*current.notes,*sheet.notes)))
            self.display_review(sheet)
        except (OSError, ValueError) as error:
            self._error(error)

    def display_review(self, sheet):
        self.version.setText(sheet.version)
        self.table.setRowCount(0)
        for note in sorted(sheet.notes, key=lambda n: n.frame):
            self._append(note)
        self.status.setText(tr('{count} comments in review. Check them before importing markers.', count=len(sheet.notes)))

    def publish(self):
        try:
            if not self._active() or self.owner.jobs:
                raise ValueError(STALE)
            count = import_markers(self.owner.editor, self._sheet())
            if count:
                self.owner.marker_metadata_changed()
            self.status.setText(tr('{count} markers added or updated.', count=count))
        except ValueError as error:
            self._error(error)


def open_review(window):
    if not window.project.duration_frames or window.closing:
        window.statusBar().showMessage(tr('Add clips before starting a review.'), 5000)
        return
    previous = getattr(window, 'review_notes_dialog', None)
    if previous is not None and previous._active():
        try:
            previous.snapshot.check(window.project)
        except ValueError:
            if previous.isVisible():
                previous.raise_()
                previous.status.setText(tr(STALE))
                return
        else:
            previous.show()
            previous.raise_()
            return
    if previous is not None:
        previous.close()
        previous.deleteLater()
    window.review_notes_dialog = ReviewDialog(window)
    window.review_notes_dialog.show()
