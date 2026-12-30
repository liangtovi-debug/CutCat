"""Non-destructive sentence selects from project captions."""
from copy import deepcopy

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QFileDialog, QSizePolicy, QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from .i18n import tr, tr_error
from .i18n_widgets import QComboBox, QDialog, QLineEdit
from .transcript_edit import (
    apply_text_rough_cut_to_editor, batch_replace_caption_text,
    export_captions_file, reflow_captions_safe_area, transcript_preview,
)
from .ui_interval_preview import action_button, plain_label


def _action(title, fn, row):
    button = action_button(title, fn, row)
    button.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
    return button


class TranscriptEditDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.source = deepcopy(window.project)
        self.context = self._context()
        self.preview = None
        self.setWindowTitle(tr('Transcript edit'))
        self.resize(820, 530)
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Check lines to keep. Double-click a line to seek. Unchecked lines and pauses between lines are cut from the draft.')))
        row = QHBoxLayout()
        self.layer = QComboBox()
        for index in sorted({cue.layer for cue in self.source.captions}):
            self.layer.addItem(tr('Subtitle layer {n}', n=index + 1), index)
        row.addWidget(self.layer)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr('Filter by dialogue…'))
        row.addWidget(self.search, 1)
        _action('Keep visible', lambda: self._check_visible(Qt.CheckState.Checked), row)
        _action('Skip visible', lambda: self._check_visible(Qt.CheckState.Unchecked), row)
        box.addLayout(row)

        # P0-3 Batch Search/Replace, Safe-Area CJK/EN Reflow & Subtitle Format Export bar
        edit_row = QHBoxLayout()
        self.replace_edit = QLineEdit()
        self.replace_edit.setPlaceholderText(tr('Replace matched text with…'))
        edit_row.addWidget(self.replace_edit, 1)
        _action('Replace All', self._replace_all, edit_row)
        _action('Safe-Area Reflow', self._reflow_safe_area, edit_row)
        _action('Export SRT / VTT / ASS…', self._export_subtitles, edit_row)
        box.addLayout(edit_row)
        self.lines = QTreeWidget()
        self.lines.setRootIsDecorated(False)
        self.lines.setHeaderLabels([tr('Source interval'), tr('Dialogue'), tr('Draft interval')])
        self.lines.header().setStretchLastSection(False)
        self.lines.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.lines.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.lines.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        box.addWidget(self.lines, 1)
        self.status = plain_label('')
        box.addWidget(self.status)
        box.addWidget(plain_label(tr('Adjacent lines keep continuous media. The draft keeps audio routing, mute and solo, clip corrections and selected captions. Video FX tracks, stickers, transitions, markers, groups and links stay in the original project.')))
        row = QHBoxLayout()
        _action('Cancel', self.reject, row)
        row.addStretch()
        self.review = _action('Preview changes', self.preview_changes, row)
        self.apply_inplace = _action('Apply Cut to Timeline (1 Undo)', self.apply_to_timeline, row)
        self.apply_inplace.setEnabled(False)
        self.create = _action('Open draft', self.publish, row)
        self.create.setObjectName('primary')
        box.addLayout(row)
        self.search.textChanged.connect(self._filter)
        self.lines.itemDoubleClicked.connect(self._seek)
        self.lines.itemChanged.connect(self._invalidate)
        self.layer.currentIndexChanged.connect(self._set_layer)
        self._set_layer()

    def _set_layer(self, *_):
        layer = self.layer.currentData()
        self.cues = sorted((cue for cue in self.source.captions if cue.layer == layer), key=lambda c: c.start)
        self.rows = []
        with QSignalBlocker(self.lines):
            self.lines.clear()
            for cue in self.cues:
                item = QTreeWidgetItem(self.lines, [self.interval(cue), ' '.join(cue.text.splitlines()), ''])
                item.setCheckState(0, Qt.CheckState.Checked)
                self.rows.append(item)
        self._filter(self.search.text())
        self._invalidate()

    def interval(self, cue):
        from .ui import timecode
        first, last = (timecode(n, self.source).split('  ·')[0] for n in (cue.start, cue.end))
        return f'{first} – {last}'

    def _context(self):
        w = self.owner
        return (w.editor, w.editor.session_id, w.editor.revision, w.revision, w._preview_tab_epoch)

    def _check_visible(self, state):
        with QSignalBlocker(self.lines):
            for item in self.rows:
                if not item.isHidden():
                    item.setCheckState(0, state)
        self._invalidate()

    def _filter(self, query):
        for row, cue in zip(self.rows, self.cues):
            row.setHidden(query.casefold() not in cue.text.casefold())

    def _seek(self, item, column):
        if self._context() == self.context:
            self.owner.seek_frame(self.cues[self.lines.indexOfTopLevelItem(item)].start)

    def _kept(self):
        return [cue for row, cue in zip(self.rows, self.cues) if row.checkState(0) == Qt.CheckState.Checked]

    def _invalidate(self, *_):
        if self.preview:
            with QSignalBlocker(self.lines):
                for item in self.rows:
                    item.setText(2, '')
        self.preview = None
        self.create.setEnabled(False)
        if hasattr(self, 'apply_inplace'):
            self.apply_inplace.setEnabled(False)
        count = len(self._kept())
        self.review.setEnabled(count > 0)
        self.status.setText(tr('Keeping {kept} of {total} lines, including hidden rows.', kept=count, total=len(self.rows)))

    def preview_changes(self):
        try:
            self.preview = transcript_preview(self.source, [cue.id for cue in self._kept()])
        except ValueError as exc:
            self._invalidate()
            self.status.setText(tr(str(exc)) if str(exc) in ('A selected caption has no underlying media.',
                                'Select one or more current captions.') else tr_error(exc))
            return
        draft = self.preview.draft
        intervals = iter(draft.captions)
        with QSignalBlocker(self.lines):
            for row in self.rows:
                row.setText(2, self.interval(next(intervals)) if row.checkState(0) == Qt.CheckState.Checked else '—')
        self.status.setText(tr('{lines} lines · {pieces} clips · {old:.2f}s → {new:.2f}s · {removed} frames removed',
                              lines=len(draft.captions), pieces=len(draft.clips), old=float(self.source.duration_frames / self.source.fps),
                              new=float(draft.duration_frames / draft.fps), removed=self.preview.removed_frames))
        self.create.setEnabled(True)
        if hasattr(self, 'apply_inplace'):
            self.apply_inplace.setEnabled(True)

    def _replace_all(self):
        find_q = self.search.text()
        if not find_q:
            self.status.setText(tr('Enter search text first before replacing.'))
            return
        hits = self.owner.edit(lambda: batch_replace_caption_text(
            self.owner.editor, find_q, self.replace_edit.text(), layer=self.layer.currentData(),
        ))
        self.source = deepcopy(self.owner.project)
        self.context = self._context()
        self._set_layer()
        self.status.setText(tr('Replaced {n} subtitle occurrence(s) (1 Undo).', n=int(hits or 0)))

    def _reflow_safe_area(self):
        changed = self.owner.edit(lambda: reflow_captions_safe_area(
            self.owner.editor, layer=self.layer.currentData(),
        ))
        self.source = deepcopy(self.owner.project)
        self.context = self._context()
        self._set_layer()
        self.status.setText(tr('Reflowed {n} long subtitle line(s) for safe-area punctuation (1 Undo).', n=int(changed or 0)))

    def _export_subtitles(self):
        out_path, _ = QFileDialog.getSaveFileName(
            self, tr('Export Subtitles (SRT / VTT / ASS)'), 'subtitles.srt',
            'SubRip (*.srt);;WebVTT (*.vtt);;Advanced SubStation Alpha (*.ass)',
        )
        if not out_path:
            return
        try:
            saved = export_captions_file(self.owner.project, out_path, layer=self.layer.currentData())
            self.status.setText(tr('Exported subtitles cleanly to {name}.', name=saved.name))
        except Exception as exc:
            self.status.setText(str(exc))

    def apply_to_timeline(self):
        if self.preview is None:
            return
        w = self.owner
        if w.closing or w.jobs or not w._preview_tab_is_current() or self.context != self._context() or self.source != w.project:
            self._invalidate()
            self.status.setText(tr('The source project changed. Generate the draft again from the current project.'))
            return
        kept_ids = [cue.id for cue in self._kept()]
        res = w.edit(lambda: apply_text_rough_cut_to_editor(w.editor, kept_ids))
        if res is not None:
            self.source = deepcopy(w.project)
            self.context = self._context()
            self._set_layer()
            self.status.setText(tr('Applied synced text rough-cut directly to timeline (1 Undo).'))

    def publish(self):
        if self.preview is None:
            return
        w = self.owner
        if w.closing or w.jobs or not w._preview_tab_is_current() or self.context != self._context() or self.source != w.project:
            self._invalidate()
            self.status.setText(tr('The source project changed. Generate the draft again from the current project.'))
            return
        draft = self.preview.draft
        self.preview = None
        self.accept()
        w._open_movie_draft(draft, label='Transcript draft')


def open_transcript_edit(window):
    if window.jobs:
        window.statusBar().showMessage(tr('Finish or cancel the current task first.'), 5000)
        return
    if not window.project.captions or not window.project.clips:
        window.statusBar().showMessage(tr('Add clips and import or transcribe timed subtitles first.'), 7000)
        return
    dialog = TranscriptEditDialog(window)
    dialog.exec()
    dialog.deleteLater()
