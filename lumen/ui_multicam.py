"""Synchronized camera samples and manual switching on the common source span."""
from copy import deepcopy
from fractions import Fraction
import math

from PySide6.QtCore import Qt, QSize, QSignalBlocker
from PySide6.QtGui import QImage, QPixmap, QIcon
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout
from .i18n import tr, tr_error
from .i18n_widgets import QCheckBox, QComboBox, QDialog, QSpinBox, QTableWidget
from .multicam import (MIN_CLOCK_SECONDS, PREVIEW_SIZE, INVALID_CUTS, NO_OVERLAP, NO_AUDIO,
                       SELECT_CAMERAS, cameras, build_multicam_draft, clock_signature,
                       measure_clocks, preview_frames, shared_interval, suggest_offsets)
from .ui_interval_preview import plain_label
from .ui_transcript_edit import _action

_REASONS = {'reference': 'Clock reference', 'missing': 'Missing or unreadable audio',
            'short': 'Audio too short', 'silent': 'Silent audio', 'ambiguous': 'Unclear match'}


def _table(headers, stretch):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels([tr(label) for label in headers])
    table.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    return table


class MulticamDialog(QDialog):
    def __init__(self, window, media_ids):
        super().__init__(window)
        self.owner = window
        self.source = deepcopy(window.project)
        self.media_ids = tuple(media_ids)
        self.inputs = cameras(self.source, media_ids)
        self.context = self._context()
        self.job = None
        self.closed = False
        self.switches = {0: 0}
        self.checks = ()
        self.proofs = None
        self.pending_draft = None
        self.unmatched = set()
        self.clock_boxes = []
        self.setWindowTitle(tr('Multicam'))
        self.resize(1050, 690)
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Camera 1 sets the clock. Compare the first 24 seconds of audio within ±12 seconds. Positive offsets skip frames on that camera. Only the shared interval is used.')))
        clocks = QHBoxLayout()
        self.measure = _action('Check clock drift', self.check_clocks, clocks)
        self.measure.setObjectName('measureCameraDrift')
        guidance = tr('For at least 40 seconds of overlap, compare seven points. '
                      'Tick a correction to adjust offset and speed in the draft.')
        self.measure.setToolTip(guidance)
        clocks.addWidget(plain_label(guidance))
        box.addLayout(clocks)
        self.angles = _table(['Camera', 'Offset (frames)', 'Audio sync', 'Source frame',
                              'Sync preview', 'Clock correction'], 0)
        self.angles.setIconSize(QSize(*PREVIEW_SIZE))
        for col, width in enumerate([120, 122, 165, 104, 202, 170]):
            self.angles.setColumnWidth(col, width)
        self.angles.setRowCount(len(self.inputs))
        self.offset_boxes = []
        self.master = QComboBox()
        self.camera = QComboBox()
        for index, media in enumerate(self.inputs):
            name = f'{index+1} · {media.name}'
            self.camera.addItem(str(index + 1), index)
            if media.has_audio:
                self.master.addItem(str(index + 1), index)
            self.angles.setItem(index, 0, QTableWidgetItem(name))
            self.angles.item(index, 0).setToolTip(name)
            self.angles.setRowHeight(index, 112)
            offset = QSpinBox()
            offset.setRange(-2_000_000_000, 2_000_000_000)
            offset.setKeyboardTracking(False)
            offset.setEnabled(index > 0)
            offset.valueChanged.connect(lambda *_args, i=index: self._offset_changed(i))
            self.angles.setCellWidget(index, 1, offset)
            self.offset_boxes.append(offset)
            clock = QCheckBox()
            clock.setObjectName(f'cameraClock{index}')
            clock.toggled.connect(lambda checked, i=index: self._toggle_clock(i,checked))
            self.angles.setCellWidget(index, 5, clock)
            self.clock_boxes.append(clock)
            for col in (2, 3, 4):
                self.angles.setItem(index, col, QTableWidgetItem(''))
        self._set_checks()
        self.master.addItem(tr('Silent'), None)
        self.angles.itemDoubleClicked.connect(lambda item: self.camera.setCurrentIndex(item.row()))
        box.addWidget(self.angles, 3)
        self.manual = QCheckBox(tr('I checked the offsets manually for cameras without a clear match.'))
        self.manual.setChecked(False)
        self.manual.toggled.connect(self._refresh)
        box.addWidget(self.manual)
        action = QHBoxLayout()
        self.analyze = _action('Sync by audio', self.sync, action)
        self.frame = QSpinBox()
        self.frame.setKeyboardTracking(False)
        self.frame.setPrefix('f ')
        self.frame.valueChanged.connect(self._positions)
        action.addWidget(plain_label(tr('Draft frame')))
        action.addWidget(self.frame)
        self.inspect = _action('Preview cameras', self.inspect_frame, action)
        action.addStretch()
        action.addWidget(plain_label(tr('Camera')))
        action.addWidget(self.camera)
        self.set_cut = _action('Set switch', self.switch, action)
        self.remove_cut = _action('Remove switch', self.remove, action)
        box.addLayout(action)
        self.cuts = _table(['Draft interval', 'Camera', 'Source interval'], 1)
        self.cuts.setColumnWidth(0, 220)
        self.cuts.setColumnWidth(2, 184)
        self.cuts.cellClicked.connect(self._pick)
        box.addWidget(self.cuts, 2)
        self.status = plain_label('')
        box.addWidget(self.status)
        row = QHBoxLayout()
        row.addWidget(plain_label(tr('Master audio')))
        row.addWidget(self.master)
        row.addStretch()
        self.stop = _action('Cancel task', self.stop_job, row)
        _action('Close', self.reject, row)
        self.create = _action('Open draft', self.publish, row)
        self.create.setObjectName('primary')
        box.addLayout(row)
        self.finished.connect(self._closed)
        self._refresh()

    def _context(self):
        w = self.owner
        return w.editor, w.editor.session_id, w.revision, w.editor.revision, w._preview_tab_epoch

    def current(self):
        return (not self.closed and not self.owner.closing and self.context == self._context()
                and self.owner._preview_tab_is_current())

    def _closed(self, *_):
        self.closed = True
        if self.job is None:
            self.deleteLater()
        else:
            self.stop_job()

    def stop_job(self):
        if self.job is not None:
            self.job.cancel.set()

    def _offsets(self):
        return tuple(box.value() for box in self.offset_boxes)

    def _speeds(self):
        return tuple(self.checks[i].speed if box.isChecked() else Fraction(1)
                     for i,box in enumerate(self.clock_boxes))

    def _set_checks(self, checks=()):
        self.checks = checks
        for i,box in enumerate(self.clock_boxes):
            with QSignalBlocker(box):
                box.setChecked(False)
            if not checks:
                box.setText(tr('Clock reference') if not i else tr('Not measured'))
                box.setToolTip(self.measure.toolTip())
                continue
            check = checks[i]
            if check.reason in ('drift','offset'):
                if check.reason=='drift':
                    box.setText(tr('Apply {frames:+.1f} f',frames=check.drift_frames))
                else:
                    box.setText(tr('Offset {frames:+d} f',frames=check.offset))
                box.setToolTip(tr('{count}/7 matches · offset {offset:+d} f · rate {speed:.6f}×. '
                                  'Applies to both video and the selected master audio.',
                                  count=check.matches, offset=check.offset, speed=float(check.speed)))
            else:
                label = {'reference':tr('Clock reference'), 'missing':tr('Missing or unreadable audio'),
                         'stable':tr('No clear drift'), 'short':tr('Audio too short'),
                         'uncertain':tr('Inconsistent timing')}[check.reason]
                box.setText(label)
                box.setToolTip(label)

    def _toggle_clock(self,index,checked):
        if not self.checks or self.checks[index].reason not in ('drift','offset'):
            with QSignalBlocker(self.clock_boxes[index]):
                self.clock_boxes[index].setChecked(False)
            return
        value = self.checks[index].offset if checked else self.baseline[index]
        with QSignalBlocker(self.offset_boxes[index]):
            self.offset_boxes[index].setValue(value)
        self.manual.setChecked(False)
        self.manual.setVisible(any(not self.clock_boxes[i].isChecked() for i in self.unmatched))
        self._refresh()

    def _clear_checks(self):
        for i,box in enumerate(self.clock_boxes):
            if box.isChecked():
                with QSignalBlocker(self.offset_boxes[i]):
                    self.offset_boxes[i].setValue(self.baseline[i])
        self.proofs = None
        self._set_checks()

    def _offset_changed(self, index):
        self._clear_checks()
        self.manual.setChecked(False)
        self.manual.setVisible(bool(self.unmatched))
        self.angles.item(index, 2).setText(tr('Manual'))
        self._refresh()

    def check_clocks(self):
        project, inputs = self.source, self.inputs
        offsets = self.baseline if self.checks else self._offsets()
        def measure(cancel, progress):
            signatures = clock_signature(inputs)
            checks = measure_clocks(project,inputs,offsets,cancel,progress)
            return checks, clock_signature(inputs, signatures)
        def accept(result):
            self._clear_checks()
            self.baseline = offsets
            checks,self.proofs = result
            self._set_checks(checks)
            self.manual.setChecked(False)
            self.manual.setVisible(bool(self.unmatched))
        self._work(tr('Comparing camera clocks…'),measure,accept)

    def _positions(self, *_):
        for row in range(len(self.inputs)):
            self.angles.item(row, 4).setIcon(QIcon())
            self.angles.item(row, 3).setText('')
        try:
            offsets = self._offsets()
            rates = self._speeds()
            start, _ = shared_interval(self.source, self.inputs, offsets, speeds=rates)
        except ValueError:
            return
        for i, offset in enumerate(offsets):
            position = (start+self.frame.value())*rates[i]+offset
            self.angles.item(i, 3).setText(str(math.floor(position)))

    def _refresh(self, *_):
        idle = self.job is None
        self.angles.setEnabled(idle)
        self.frame.setEnabled(idle)
        self.master.setEnabled(idle)
        self.camera.setEnabled(idle)
        self.analyze.setEnabled(idle)
        self.measure.setEnabled(False)
        for i,box in enumerate(self.clock_boxes):
            box.setEnabled(bool(self.checks) and self.checks[i].reason in ('drift','offset'))
            self.offset_boxes[i].setEnabled(i>0 and not box.isChecked())
        self.stop.setEnabled(not idle)
        self.cuts.setEnabled(idle)
        self.set_cut.setEnabled(idle)
        self.remove_cut.setEnabled(idle)
        self.manual.setEnabled(idle)
        self.create.setEnabled(False)
        self.inspect.setEnabled(False)
        self.cuts.setRowCount(0)
        self._positions()
        offsets = self._offsets()
        try:
            rates = self._speeds()
            start, end = shared_interval(self.source, self.inputs, offsets, speeds=rates)
        except ValueError:
            self.status.setText(tr(NO_OVERLAP))
            return
        span = end - start
        self.measure.setEnabled(idle and self.inputs[0].has_audio and any(m.has_audio for m in self.inputs[1:])
                                and span>=MIN_CLOCK_SECONDS*self.source.fps)
        self.frame.setMaximum(min(2_000_000_000, span - 1))
        self.inspect.setEnabled(idle)
        points = sorted(self.switches)
        self.cuts.setRowCount(len(points))
        for row, first in enumerate(points):
            angle = self.switches[first]
            last = points[row+1] if row+1 < len(points) else span
            lo = (start+first)*rates[angle]+offsets[angle]
            hi = (start+last)*rates[angle]+offsets[angle]
            self.cuts.setItem(row, 0, QTableWidgetItem(f'[{first}, {last})'))
            self.cuts.setItem(row, 1, QTableWidgetItem(f'{angle+1} · {self.inputs[angle].name}'))
            self.cuts.setItem(row, 2, QTableWidgetItem(f'[{lo}, {hi})'))
        if points[-1] >= span:
            self.status.setText(tr(INVALID_CUTS))
            return
        ready = self.manual.isHidden() or self.manual.isChecked()
        self.create.setEnabled(idle and ready)
        self.status.setText(tr('Shared interval · {frames} frames · {seconds:.2f}s · {fps:g} fps. Cuts use the chosen master audio without switching sound.',
                               frames=span, seconds=float(span / self.source.fps), fps=float(self.source.fps)))

    def _work(self, label, operation, success):
        if self.job is not None or self.owner.jobs or not self.current():
            return
        def started(job):
            self.job = job
            self._refresh()
            self.status.setText(label)
            job.finished.connect(self._finished)
        self.owner.start_job(label, operation, success, 'multicam', before_start=started, is_current=self.current)

    def _finished(self):
        ready, self.pending_draft = self.pending_draft, None
        canceled = self.job.cancel.is_set()
        self.job = None
        if self.closed:
            self.deleteLater()
        elif ready is not None and not canceled and self.current() and self.owner.project == self.source:
            self._open(ready)
        else:
            self._refresh()
            for i, pixels in enumerate(getattr(self, 'images', ())):
                width, height = PREVIEW_SIZE
                picture = QImage(pixels, width, height, width*3, QImage.Format.Format_RGB888).copy()
                self.angles.item(i, 4).setIcon(QIcon(QPixmap.fromImage(picture)))
            self.images = ()

    def sync(self):
        project, inputs = self.source, self.inputs
        def accept(result):
            self._clear_checks()
            self.unmatched = {i for i,s in enumerate(result) if s.offset is None}
            for i, suggestion in enumerate(result):
                with QSignalBlocker(self.offset_boxes[i]):
                    if suggestion.offset is not None:
                        self.offset_boxes[i].setValue(suggestion.offset)
                msg = (tr('Correlation {value:.2f}', value=suggestion.correlation)
                       if suggestion.reason == 'matched' else tr(_REASONS[suggestion.reason]))
                self.angles.item(i, 2).setText(msg)
            self.manual.setChecked(False)
            self.manual.setVisible(any(s.offset is None for s in result))
        self._work(tr('Analyzing camera audio…'),
                   lambda cancel, progress: suggest_offsets(project, inputs, cancel, progress), accept)

    def inspect_frame(self):
        project, inputs = self.source, self.inputs
        frame, offsets, rates = self.frame.value(), self._offsets(), self._speeds()
        proofs = self.proofs if any(c.isChecked() for c in self.clock_boxes) else None
        def inspect(cancel,progress):
            if proofs:
                clock_signature(inputs,proofs)
            result = preview_frames(project, inputs, offsets, frame, cancel, progress, speeds=rates)
            if proofs:
                clock_signature(inputs,proofs)
            return result
        self._work(tr('Loading camera previews…'),inspect,lambda images: setattr(self,'images',images))

    def _pick(self, row, col):
        frame = sorted(self.switches)[row]
        self.frame.setValue(frame)
        self.camera.setCurrentIndex(self.switches[frame])

    def switch(self):
        self.switches[self.frame.value()] = self.camera.currentData()
        self._refresh()

    def remove(self):
        row = self.cuts.currentRow()
        if row > 0:
            del self.switches[sorted(self.switches)[row]]
            self._refresh()

    def publish(self):
        if not self.current() or self.owner.jobs or self.source != self.owner.project:
            self.status.setText(tr('The source project changed. Generate the draft again from the current project.'))
            return
        if not self.manual.isHidden() and not self.manual.isChecked():
            return
        try:
            draft = build_multicam_draft(self.source, self.media_ids, self._offsets(),
                                         sorted(self.switches.items()), self.master.currentData(), speeds=self._speeds())
        except ValueError as exc:
            self.status.setText(tr(str(exc)) if str(exc) in (INVALID_CUTS, NO_OVERLAP, NO_AUDIO) else tr_error(exc))
            return
        if any(c.isChecked() for c in self.clock_boxes):
            inputs, proofs = self.inputs, self.proofs
            self._work(tr('Checking camera files…'),
                       lambda cancel,progress: clock_signature(inputs,proofs),
                       lambda result: setattr(self,'pending_draft',draft))
        else:
            self._open(draft)

    def _open(self,draft):
        self.accept()
        self.owner._open_movie_draft(draft, label='Multicam draft')


def open_multicam(window):
    if window.jobs or window.closing:
        window.statusBar().showMessage(tr('Finish or cancel the current task first.'), 5000)
        return
    try:
        dialog = MulticamDialog(window, window.selected_media_ids())
    except ValueError:
        window.statusBar().showMessage(tr(SELECT_CAMERAS), 6000)
        return
    dialog.open()
    dialog.sync()
