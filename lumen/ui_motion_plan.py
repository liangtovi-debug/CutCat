"""Scene review, branded HTML titles and a detached timeline draft."""
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView,
                               QTableWidgetItem, QVBoxLayout)

from .i18n import tr, tr_error
from .i18n_widgets import QCheckBox, QComboBox, QDialog, QLineEdit, QSpinBox, QTableWidget
from .motion_plan import (BrandKit, EASINGS, INVALID_PLAN, MAX_SHOTS, Shot, Storyboard,
                          MAX_REFERENCE_FRAMES, MAX_REFERENCE_SECONDS, MotionPoint, TARGET_CONFLICT,
                          board_draft, check_motion_target, detect_board,
                          encode_brand, encode_motion, preview_html, read_document, slice_motion)
from .ui_interval_preview import plain_label
from .ui_media_bins import local_import_path
from .ui_transcript_edit import _action


def _context(w):
    return w.editor, w.editor.session_id, w.editor.revision, w.revision, w._preview_tab_epoch, w.selection_generation


def _read_only(text):
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    return item


class ReferenceMotionDialog(QDialog):
    """Modal review keeps new motion out of the board until explicitly used."""
    def __init__(self, parent, shot, row):
        super().__init__(parent)
        self.board, self.shot, self.row = parent, shot, row
        self._job = self._result = None
        self._closed = False
        self.setWindowTitle(tr('Reference motion'))
        self.resize(660, 500)
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Choose another local video. Read {count} frames at the project rate. '
                                     'Use 4–90 frames, up to five seconds, without cuts or rotation.',
                                     count=shot.end-shot.first)))
        controls = QHBoxLayout()
        controls.addWidget(plain_label(tr('Reference start frame')))
        self.first = QSpinBox()
        self.first.setRange(0, int(60*parent.source.fps))
        controls.addWidget(self.first)
        self.extract = _action('Extract from video…', self.analyze, controls)
        box.addLayout(controls)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([tr('Shot frame'), tr('X (%)'), tr('Y (%)'), tr('Zoom (%)')])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        box.addWidget(self.table, 1)
        box.addWidget(plain_label(tr('Edit offsets as percentages of the target canvas (−50 to 50). '
                                     'Zoom ranges from 50 to 200%. Movement can expose frame edges.')))
        self.status = plain_label('')
        box.addWidget(self.status)
        actions = QHBoxLayout()
        self.remove = _action('Remove key', self._remove, actions)
        actions.addStretch()
        _action('Cancel', self.reject, actions)
        self.use = _action('Use motion', self.commit, actions)
        box.addLayout(actions)
        self.finished.connect(self._finish)
        self._populate(shot.motion)

    def _populate(self, keys):
        self.table.setRowCount(len(keys))
        for index, key in enumerate(keys):
            self.table.setItem(index, 0, _read_only(str(key.frame)))
            for col, value in enumerate((key.x, key.y, key.scale), 1):
                self.table.setItem(index, col, QTableWidgetItem(f'{value*100:.6f}'.rstrip('0').rstrip('.')))
        if keys:
            self.table.setCurrentCell(0, 1)
        self._controls()

    def _controls(self):
        ready = self._job is None
        for widget in (self.extract, self.first, self.table):
            widget.setEnabled(ready)
        self.remove.setEnabled(ready and bool(self.table.rowCount()))
        self.use.setEnabled(ready and bool(self.shot.motion or self.table.rowCount()))

    def _finish(self, *_):
        self._closed = True
        if self._job is not None:
            self._job.cancel.set()
        if self.board.motion_dialog is self:
            self.board.motion_dialog = None
        self.deleteLater()

    def _remove(self):
        if self.table.currentRow() >= 0:
            self.table.removeRow(self.table.currentRow())
        self._controls()

    def _current(self):
        window = self.board.owner
        return (not self._closed and not window.closing and window._preview_tab_is_current()
                and self.board.context == _context(window) and self.board.source == window.project)

    def analyze(self):
        if not self._current() or self.board.owner.jobs or self._job is not None:
            return
        from .reference_motion import extract_reference_motion, ReferenceError, RANGE
        count = self.shot.end - self.shot.first
        if (not 4 <= count <= MAX_REFERENCE_FRAMES or
                count > MAX_REFERENCE_SECONDS*self.board.source.fps):
            self.status.setText(tr(RANGE))
            return
        path, _ = QFileDialog.getOpenFileName(self, tr('Select a separate reference video'), '',
                                              'Video (*.mov *.mp4 *.mkv *.avi *.webm)')
        if not path or not self._current():
            return
        start, source, clip = self.first.value(), self.board.source, self.board.clip
        def operation(cancel, progress):
            try:
                return extract_reference_motion(source, clip, path, start, count, cancel=cancel, progress=progress)
            except ReferenceError as exc:
                return exc
        def done(result):
            self._job = None
            self._controls()
            if not self._current():
                self.status.setText(tr('The source project changed. Generate the draft again from the current project.'))
                return
            if isinstance(result, ReferenceError):
                self.status.setText(tr(result.message, frame=result.frame))
                return
            self._result = result
            self._populate(result.keys)
            self.status.setText(tr('{count} keys · at least {points} matched points · worst 90th percentile error {error:.2f} px',
                                   count=len(result.keys), points=result.min_points, error=result.max_residual))
        def start_job(job):
            self._job = job
            self._controls()
            self.status.setText(tr('Measuring reference motion…'))
            job.finished.connect(self._finished_job)
        self.board.owner.start_job(tr('Measuring reference motion…'), operation, done, 'reference_motion',
                                   before_start=start_job, is_current=lambda: not self._closed)

    def _finished_job(self):
        if not self._closed and self._job is not None:
            self._job = None
            self._controls()
            self.status.setText(tr('No new motion was applied.'))

    def commit(self):
        if self._job is not None or not self._current():
            self.status.setText(tr('The source project changed. Generate the draft again from the current project.'))
            return
        if self._result is not None and not self._result.is_current():
            from .reference_motion import CHANGED
            self.status.setText(tr(CHANGED))
            return
        try:
            keys = tuple(MotionPoint(int(self.table.item(i, 0).text()),
                                     *(round(float(self.table.item(i, c).text())/100, 8) for c in (1, 2, 3)))
                         for i in range(self.table.rowCount()))
            if self.board._read().shots[self.row] != self.shot:
                raise ValueError
            replace(self.shot, motion=keys)
        except (TypeError, ValueError, IndexError, OverflowError):
            self.status.setText(tr('Check shot frames, position and zoom values.'))
            return
        self.board.set_motion(self.row, keys)
        self.accept()


class MotionPlanDialog(QDialog):
    def __init__(self, window, clip, board):
        super().__init__(window)
        self.owner = window
        self.context = _context(window)
        self.source = deepcopy(window.project)
        self.clip = next(c for c in self.source.clips if c.id == clip.id)
        self.setWindowTitle(tr('Storyboard'))
        self.resize(990, 600)
        self.motion_dialog = None
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Check shots to keep and edit their titles. In and out frames are relative to the selected clip. Out is exclusive.')))
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([tr('Keep'), tr('In frame'), tr('Out frame'), tr('Shot title'),
                                              tr('Slide easing'), tr('Motion keys')])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 66)
        self.table.setColumnWidth(4, 145)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        box.addWidget(self.table, 1)
        tools = QHBoxLayout()
        _action('Move up', lambda: self.move(-1), tools)
        _action('Move down', lambda: self.move(1), tools)
        _action('Split in half', self.split, tools)
        tools.addStretch()
        _action('Open Motion.md', lambda: self.load(False), tools)
        _action('Save Motion.md', lambda: self.save('motion'), tools)
        box.addLayout(tools)
        motion = QHBoxLayout()
        self.motion_button = _action('Reference motion…', self.edit_motion, motion)
        self.clear_motion = _action('Clear motion', self._clear_motion, motion)
        self.confirm_import = QCheckBox(tr('Apply imported motion to this target clip'))
        self.confirm_import.setVisible(any(s.motion for s in board.shots))
        motion.addWidget(self.confirm_import)
        motion.addStretch()
        box.addLayout(motion)
        branding = QHBoxLayout()
        self.fields = {}
        for key, label in [('name', tr('Brand')), ('accent', tr('Accent')), ('background', tr('Background')), ('text', tr('Text color'))]:
            field = QLineEdit()
            field.setAccessibleName(label)
            field.setToolTip(label)
            field.setMaxLength(64 if key == 'name' else 7)
            self.fields[key] = field
            branding.addWidget(plain_label(label))
            branding.addWidget(field, 2 if key == 'name' else 1)
        box.addLayout(branding)
        box.addWidget(plain_label(tr('HTML animates text and brand colors only. The draft includes the selected video cuts with their embedded audio and editable slide-up subtitles. Use a new filename to save.')))
        self.status = plain_label('')
        box.addWidget(self.status)
        row = QHBoxLayout()
        _action('Load brand', lambda: self.load(True), row)
        _action('Save brand', lambda: self.save('brand'), row)
        row.addStretch()
        _action('Close', self.reject, row)
        _action('Export HTML preview', lambda: self.save('html'), row)
        _action('Open draft', self.publish, row).setObjectName('primary')
        box.addLayout(row)
        self._set_brand(board.brand)
        self._fill(board.shots)
        self.table.itemChanged.connect(self._summary)

    def _set_brand(self, brand):
        for key, field in self.fields.items():
            field.setText(getattr(brand, key))

    def _brand(self):
        return BrandKit(**{k: f.text().strip() for k, f in self.fields.items()})

    def _fill(self, shots, index=0):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self._motion = [s.motion for s in shots]
        for i, shot in enumerate(shots):
            self.table.insertRow(i)
            keep = QTableWidgetItem()
            keep.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            keep.setCheckState(Qt.CheckState.Checked if shot.keep else Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, keep)
            for col, text in enumerate((str(shot.first), str(shot.end), shot.title), 1):
                self.table.setItem(i, col, QTableWidgetItem(text))
            easing = QComboBox()
            easing.addItems(list(EASINGS))
            easing.setCurrentText(shot.easing)
            self.table.setCellWidget(i, 4, easing)
            self.table.setItem(i, 5, _read_only(str(len(shot.motion))))
        self.table.blockSignals(False)
        self.table.setCurrentCell(index, 3)
        self._summary()

    def _read(self):
        shots = []
        for row in range(self.table.rowCount()):
            first, end, title = (self.table.item(row, i).text().strip() for i in range(1, 4))
            shots.append(Shot(int(first), int(end), title, self.table.cellWidget(row, 4).currentText(),
                              self.table.item(row, 0).checkState() == Qt.CheckState.Checked,
                              motion=self._motion[row]))
        plan = Storyboard(self.source.fps_num, self.source.fps_den, self._brand(), tuple(shots))
        plan.check(self.source, self.clip)
        return plan

    def _summary(self, *_):
        try:
            plan = self._read()
        except (ValueError, TypeError):
            self.status.setText(tr(INVALID_PLAN))
            return
        self.status.setText(tr('{kept}/{total} shots · {frames} frames · {seconds:.2f}s · {fps:g} fps',
                               kept=sum(s.keep for s in plan.shots), total=len(plan.shots), frames=plan.frames,
                               seconds=float(plan.frames / self.source.fps), fps=float(self.source.fps)))

    def move(self, delta):
        i = self.table.currentRow()
        j = i + delta
        if i < 0 or not 0 <= j < self.table.rowCount():
            return
        try:
            rows = list(self._read().shots)
            rows[i], rows[j] = rows[j], rows[i]
            self._fill(rows, j)
        except ValueError:
            self.status.setText(tr(INVALID_PLAN))

    def set_motion(self, row, keys):
        self._motion[row] = keys
        self.table.item(row, 5).setText(str(len(keys)))
        if not any(self._motion):
            self.confirm_import.hide()
        self._summary()

    def _clear_motion(self):
        row = self.table.currentRow()
        if row >= 0:
            self.set_motion(row, ())

    def edit_motion(self):
        row = self.table.currentRow()
        if row < 0 or self.motion_dialog is not None or self.owner.jobs:
            return
        try:
            shot = self._read().shots[row]
            check_motion_target(self.clip)
        except ValueError as exc:
            self.status.setText(tr(TARGET_CONFLICT if str(exc) == TARGET_CONFLICT else INVALID_PLAN))
            return
        self.motion_dialog = ReferenceMotionDialog(self, shot, row)
        self.motion_dialog.open()

    def split(self):
        i = self.table.currentRow()
        if i < 0:
            return
        try:
            rows = list(self._read().shots)
            shot = rows[i]
            if len(rows) >= MAX_SHOTS or shot.end - shot.first < 2:
                self.status.setText(tr('This shot cannot be split further.'))
                return
            middle = (shot.first + shot.end) // 2
            offset = middle - shot.first
            rows[i:i+1] = [replace(shot, end=middle, motion=slice_motion(shot.motion, 0, offset)),
                           replace(shot, first=middle, motion=slice_motion(shot.motion, offset, shot.end-shot.first))]
            self._fill(rows, i + 1)
        except ValueError:
            self.status.setText(tr(INVALID_PLAN))

    def load(self, brand):
        path, _ = QFileDialog.getOpenFileName(self, tr('Load brand') if brand else tr('Open Motion.md'), '',
                                              'JSON (*.json)' if brand else 'Motion (*.md)')
        if not path:
            return
        try:
            value = read_document(local_import_path(path), brand=brand)
            if brand:
                self._set_brand(value)
                self._summary()
            else:
                value.check(self.source, self.clip)
                self._set_brand(value.brand)
                self.confirm_import.setChecked(False)
                self.confirm_import.setVisible(any(s.motion for s in value.shots))
                self._fill(value.shots)
        except ValueError:
            self.status.setText(tr(INVALID_PLAN))
        except OSError as exc:
            self.status.setText(tr_error(exc))

    def save(self, kind):
        try:
            name, pattern = {'brand': ('brand.json', 'JSON (*.json)'), 'motion': ('Motion.md', 'Motion (*.md)'),
                             'html': ('preview.html', 'HTML (*.html)')}[kind]
            if kind == 'brand':
                content = encode_brand(self._brand())
            elif kind == 'motion':
                content = encode_motion(self._read())
            else:
                content = preview_html(self._read(), self.source.width, self.source.height)
            filename, _ = QFileDialog.getSaveFileName(self, tr('Storyboard'), name, pattern)
            if not filename:
                return
            path = local_import_path(filename)
            if path.suffix.lower() != Path(name).suffix:
                path = path.with_name(path.name + Path(name).suffix)
            with path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(content)
            self.status.setText(tr('Saved {path}', path=str(path)))
        except FileExistsError:
            self.status.setText(tr('Choose a new filename'))
        except ValueError:
            self.status.setText(tr(INVALID_PLAN))
        except OSError as exc:
            self.status.setText(tr_error(exc))

    def publish(self):
        w = self.owner
        if w.closing or w.jobs or not w._preview_tab_is_current() or self.context != _context(w) or self.source != w.project:
            self.status.setText(tr('The source project changed. Generate the draft again from the current project.'))
            return
        if not self.confirm_import.isHidden() and not self.confirm_import.isChecked():
            self.status.setText(tr('Review the imported motion and confirm this is a different target clip.'))
            return
        try:
            draft = board_draft(self.source, self.clip, self._read())
        except ValueError as exc:
            self.status.setText(tr(TARGET_CONFLICT if str(exc) == TARGET_CONFLICT else INVALID_PLAN))
            return
        self.accept()
        w._open_movie_draft(draft, label='Storyboard draft')


def open_motion_plan(window):
    if window.jobs or window.closing:
        window.statusBar().showMessage(tr('Finish or cancel the current task first.'), 5000)
        return
    selected = window.selected_parameter_clip()
    if not selected or not window.project.is_video_track(selected.track):
        window.statusBar().showMessage(tr('Select a local video clip on the timeline.'), 6000)
        return
    context = _context(window)
    project = deepcopy(window.project)
    clip = next(c for c in project.clips if c.id == selected.id)
    def current():
        return not window.closing and context == _context(window) and window._preview_tab_is_current()

    def operation(cancel, progress):
        return detect_board(project, clip, cancel=cancel)

    def show(board):
        if current() and project == window.project:
            dialog = MotionPlanDialog(window, clip, board)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.open()

    window.start_job(tr('Detecting shots locally…'), operation,
                     lambda board: QTimer.singleShot(0, window, lambda: show(board)), 'storyboard', is_current=current)
