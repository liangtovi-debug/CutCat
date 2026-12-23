"""Batch delivery UI. Reuse existing validated single-export profile selection."""
from pathlib import Path
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout

from .color_output import EXPORT_PROFILES
from .delivery_queue import DeliveryBatch, Delivery, QueueCancellation
from .i18n import tr, tr_error
from .i18n_widgets import QDialog, QTableWidget
from .ui_color_export import choose_export_settings
from .ui_interval_preview import plain_label
from .ui_media_bins import local_import_path
from .ui_transcript_edit import _action

_STATES = {'ready': 'Queued', 'running': 'Exporting…', 'done': 'Completed',
           'failed': 'Failed', 'canceled': 'Canceled', 'skipped': 'Not started'}


class DeliveryQueueDialog(QDialog):
    item_state = Signal(int, str, str)

    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.context = self._context()
        self.items = []
        self.states = []
        self.job = None
        self.setWindowTitle(tr('Export queue'))
        self.resize(830, 440)
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Add a new file for each format. All exports use one snapshot of the current timeline. Keep source files in place. Cancel keeps completed files.')))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([tr('Output file'), tr('Format'), tr('Resolution and rate'), tr('Status')])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        box.addWidget(self.table, 1)
        self.status = plain_label('')
        box.addWidget(self.status)
        row = QHBoxLayout()
        self.add = _action('Add output…', self.add_output, row)
        self.remove = _action('Remove output', self.remove_output, row)
        row.addStretch()
        self.dismiss = _action('Close', self.reject, row)
        self.stop = _action('Cancel queue', self.cancel, row)
        self.start = _action('Start queue', self.start_queue, row)
        self.start.setObjectName('primary')
        box.addLayout(row)
        self.item_state.connect(self._update_item)
        self._buttons()

    def _context(self):
        w = self.owner
        return w.editor, w.editor.session_id, w.editor.revision, w.revision

    def _buttons(self):
        idle = self.job is None
        self.add.setEnabled(idle)
        self.remove.setEnabled(idle and bool(self.items))
        self.stop.setEnabled(not idle)
        self.dismiss.setEnabled(idle)
        self.start.setEnabled(idle and any(state != 'done' for state in self.states))

    def reject(self):
        if self.job is None:
            super().reject()

    def add_output(self):
        if self.job is not None:
            return
        p = self.owner.project
        settings = choose_export_settings(p, self)
        if settings is None:
            return
        suffix = EXPORT_PROFILES[settings.profile].suffixes[0]
        width, height = settings.output_size or (p.width, p.height)
        fps = settings.output_rate or p.fps
        path, _ = QFileDialog.getSaveFileName(self, tr('Choose a new filename'),
                         f'film-{len(self.items)+1:02}-{width}x{height}{suffix}', f'Video (*{suffix})')
        if not path:
            return
        try:
            target = local_import_path(path).absolute()
            if target.suffix.lower() != suffix:
                target = target.with_name(target.name + suffix)
            if target.exists() or target.is_symlink() or any(i.output == target for i in self.items):
                self.status.setText(tr('Choose a different filename for each output.'))
                return
        except (OSError, ValueError) as exc:
            self.status.setText(tr_error(exc))
            return
        row = len(self.items)
        self.items.append(Delivery(target, settings))
        self.states.append('ready')
        self.table.insertRow(row)
        detail = f'{width}×{height} · {float(fps):.3f} fps'
        if settings.video_bitrate_kbps:
            detail += f' · {settings.video_bitrate_kbps} kb/s'
        if settings.optical_flow:
            detail += ' · ' + tr('Optical Flow')
        for col, text in enumerate([target.name, settings.profile, detail, tr('Queued')]):
            item = QTableWidgetItem(text)
            item.setToolTip(str(target) if col == 0 else text)
            self.table.setItem(row, col, item)
        self.table.selectRow(row)
        self.status.clear()
        self._buttons()

    def remove_output(self):
        row = self.table.currentRow()
        if self.job is None and 0 <= row < len(self.items):
            self.items.pop(row)
            self.states.pop(row)
            self.table.removeRow(row)
            self._buttons()

    def cancel(self):
        if self.job is not None:
            self.job.cancel.set()
            self.stop.setEnabled(False)
            self.status.setText(tr('Canceling…'))

    def _update_item(self, row, state, error):
        self.states[row] = state
        self.table.item(row, 3).setText(tr(_STATES[state]))
        self.table.item(row, 3).setToolTip(tr_error(error) if error else tr(_STATES[state]))
        if error:
            self.status.setText(tr_error(error))
        elif state == 'running':
            self.status.setText(tr('Exporting {name}', name=self.items[row].output.name))

    def start_queue(self):
        w = self.owner
        if self.job is not None or w.jobs or w.closing:
            return
        if self.context != self._context() or not w._preview_tab_is_current():
            self.status.setText(tr('The project changed. Close and reopen the queue.'))
            return
        rows = tuple(i for i, state in enumerate(self.states) if state != 'done')
        if not rows:
            return
        try:
            batch = DeliveryBatch.capture(w.project, [self.items[i] for i in rows])
        except ValueError as exc:
            self.status.setText(tr_error(exc))
            return
        for i in rows:
            self._update_item(i, 'ready', '')
        emit = self.item_state.emit

        def operation(cancel, progress):
            batch.run(cancel, progress, lambda i, state, detail: emit(rows[i], state, detail))

        def started(job):
            job.cancel = QueueCancellation()
            self.job = job
            self._buttons()
            job.finished.connect(self._finished)

        w.start_job(tr('Export queue'), operation, lambda _: None, 'export', before_start=started)

    def _finished(self):
        self.job = None
        for i, state in enumerate(self.states):
            if state in ('running', 'ready'):
                self._update_item(i, 'skipped', '')
        self.status.setText(tr('{ok} of {total} files completed. Hover over failed items for details.',
                               ok=self.states.count('done'), total=len(self.items)))
        self._buttons()


def open_queue(window):
    prev = getattr(window, 'delivery_queue_dialog', None)
    if prev is not None and prev.isVisible():
        prev.raise_()
        return
    if window.jobs or not window.project.clips:
        window.statusBar().showMessage(tr('Add clips and finish the current task before exporting.'), 6000)
        return
    window.delivery_queue_dialog = DeliveryQueueDialog(window)
    window.delivery_queue_dialog.show()


def register_delivery_actions(window, menu):
    from .ui_project_review import open_review
    window.review_notes_action = menu.addAction(tr('Local review…'), lambda: open_review(window))
    window.delivery_queue_action = menu.addAction(tr('Export queue…'), lambda: open_queue(window))
