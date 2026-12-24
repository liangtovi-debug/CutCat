"""Select a box on an isolated clip frame, then bind a checked path in one edit."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from .color_picker_source import _source_identity
from .i18n import tr, tr_error
from .i18n_widgets import QComboBox, QDialog, QLabel, QProgressBar, QPushButton
from .object_tracking import (
    bind_track_to_caption, bind_track_to_mask, bind_track_to_overlay,
    track_clip_object, tracking_reference, verify_tracking_source,
)
from .sticker_assets import sticker_input_paths
from .ui_style import apply_ui_layout_tokens


class _TrackBoxCanvas(QWidget):
    """Select only displayed pixels. Never use the monitor, a proxy or a default box."""

    box_changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self._image = QImage()
        self.box_norm = None
        self._origin = None
        self.setMinimumSize(340, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_frame(self, rgb):
        height, width, _ = rgb.shape
        self._image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def _image_rect(self):
        iw, ih = self._image.width(), self._image.height()
        if not iw or not ih:
            return QRectF()
        scale = min((self.width() - 16) / iw, (self.height() - 16) / ih)
        w, h = iw * scale, ih * scale
        return QRectF((self.width() - w) * .5, (self.height() - h) * .5, w, h)

    def _to_norm(self, pt):
        rect = self._image_rect()
        x, y = (pt.x() - rect.left()) / rect.width(), (pt.y() - rect.top()) / rect.height()
        return min(1., max(0., x)), min(1., max(0., y))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._image_rect().contains(event.position()):
            self._origin = self._to_norm(event.position())
            self.box_norm = None
            self.box_changed.emit()
            self.update()

    def mouseMoveEvent(self, event):
        if self._origin is not None:
            x0, y0 = self._origin
            x1, y1 = self._to_norm(event.position())
            self.box_norm = ((x0+x1)/2, (y0+y1)/2, abs(x1-x0), abs(y1-y0))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            self.mouseMoveEvent(event)
            self._origin = None
            if min(self.box_norm[2:]) <= 0:
                self.box_norm = None
            self.box_changed.emit()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#0B0D14'))
        if self._image.isNull():
            return
        rect = self._image_rect()
        painter.drawImage(rect, self._image)
        if self.box_norm:
            cx, cy, w, h = self.box_norm
            box = QRectF(rect.left() + (cx-w/2)*rect.width(), rect.top() + (cy-h/2)*rect.height(),
                         w*rect.width(), h*rect.height())
            painter.setPen(QPen(QColor('#2DD4BF'), 2.0))
            painter.setBrush(QColor(45, 212, 191, 36))
            painter.drawRect(box)
            painter.drawPoint(box.center())


def _sticker_state(item, cancel=None):
    # The worker verifies the content digest during binding. Capture identities
    # before that verification, and check them again just before committing.
    return tuple(_source_identity(p) for p in sticker_input_paths(item.asset_path, cancel))


def _bind(project, clip, kind, item, result, cancel):
    if kind == 'mask':
        return {'mask': bind_track_to_mask(clip, result)}, None
    if kind == 'caption':
        caption = bind_track_to_caption(item, clip, result)
        return dict(pos_x=caption.pos_x, pos_y=caption.pos_y,
                    tracking_keyframes=caption.tracking_keyframes), None
    state = _sticker_state(item, cancel)
    sticker = bind_track_to_overlay(item, clip, result, canvas_size=(project.width, project.height),
                                    cancel=cancel)
    return {'keyframes': sticker.keyframes}, state


def apply_checked_tracking(w, clip_id, kind, target_id, changes) -> bool:
    """Commit a current, already verified worker result or restore the displayed project."""
    editor, revision, dirty = w.editor, w.revision, w.dirty
    try:
        return editor.apply_object_tracking(clip_id, kind, target_id, changes, on_changed=w.changed)
    except Exception:
        # The transaction has already restored its project and both history stacks.
        if w.editor is editor and (w.revision != revision or w.dirty != dirty):
            w.revision, w.dirty = revision, dirty
            w.quick_monitor.stop()
            w.invalidate_preview_frame()
            w.refresh()
        raise


class ObjectTrackerDialog(QDialog):
    """Keep an isolated reference until the result is applied or explicitly dismissed."""

    def __init__(self, window, clip):
        super().__init__(window)
        self.owner = window
        self._original = window.project
        self._snapshot = deepcopy(window.project)
        self.clip = next(c for c in self._snapshot.clips if c.id == clip.id)
        self._start = int(window.timeline.playhead)
        self._initial = self._context()
        self._token = self._job = None
        self._closed = self._started = False
        self.setWindowTitle(tr('General Object Tracker'))
        self.resize(680, 590)
        root = QVBoxLayout(self)
        root.setSpacing(10)

        def note(text):
            label = QLabel(text)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            root.addWidget(label)
            return label

        self.intro = note(tr('Selected clip only · frames {first}–{last}. Drag around a distinct, textured object.',
                             first=self._start, last=clip.end - 1))
        self.canvas = _TrackBoxCanvas(self)
        root.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        label = QLabel(tr('Bind tracked path to'))
        row.addWidget(label)
        self.target_combo = QComboBox()
        self.target_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        label.setBuddy(self.target_combo)
        self._targets = [('mask', self.clip)]
        self.target_combo.addItem(tr('Video mask · fixed size'), 'mask')
        # A clip selection clears caption/sticker selection in the editor.
        # Use explicit snapshot identities, not an unrelated last selection.
        for kind, items in (('caption', self._snapshot.captions), ('overlay', self._snapshot.overlays)):
            for index, item in enumerate(items, 1):
                if item.start >= clip.end or item.end <= self._start:
                    continue
                self._targets.append((kind, item))
                name = (tr('Caption {number}', number=index) if kind == 'caption'
                        else tr('Sticker {number}', number=index))
                title = item.text if kind == 'caption' else Path(item.asset_path).name
                title = ' '.join(title.split())
                self.target_combo.addItem(tr('{name} · {first}–{last} · {title}', name=name,
                                             first=item.start, last=item.end-1,
                                             title=title if len(title) <= 32 else title[:31] + '…'), kind)
        row.addWidget(self.target_combo, 1)
        root.addLayout(row)
        self.hint = note('')
        self.warning = note(tr('Review every frame. Tracking cannot guarantee coverage or protect identities.'))
        self.status_lbl = note('')
        row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.hide()
        row.addWidget(self.progress, 1)
        row.addStretch()
        self.close_btn = QPushButton(tr('Close'))
        self.track_btn = QPushButton(tr('Start Tracking'))
        self.track_btn.setObjectName('primary')
        row.addWidget(self.close_btn)
        row.addWidget(self.track_btn)
        root.addLayout(row)
        self.target_combo.currentIndexChanged.connect(self._refresh)
        self.canvas.box_changed.connect(self._box_changed)
        self.track_btn.clicked.connect(self.start_tracking)
        self.close_btn.clicked.connect(self.reject)
        self._refresh()
        apply_ui_layout_tokens(self)

    def _context(self):
        w = self.owner
        return (w._tracking_context(), w.selection_generation, w.selection, tuple(w.selected_clip_ids),
                w.active_selection_type, w.timeline.playhead)

    def _current(self):
        w = self.owner
        return (not self._closed and not w.closing and w._preview_tab_is_current()
                and self._context() == self._initial and w.active_selection_type == 'clip'
                and w.project is self._original and w.project == self._snapshot
                and w.selected_parameter_clip() == self.clip
                and not w.project.is_track_edit_locked(self.clip.track))

    def _target(self):
        index = self.target_combo.currentIndex()
        return self._targets[index] if index >= 0 else (None, None)

    def _restriction(self):
        kind, item = self._target()
        if kind == 'mask':
            if self._start != self.clip.start:
                return tr('For a mask, move the playhead to the clip start and reopen the tracker.')
            if not item.mask.is_default():
                return tr('This clip already has a mask. Existing settings will not be replaced.')
            if not item.transform.is_identity() or item.motion_keyframes or item.composite.split_side:
                return tr('Tracking masks require a clip without transforms, motion keys or split screen.')
        elif item is None or item.start < self._start or item.end > self.clip.end:
            return tr('The tracking path must cover the entire target. Adjust its duration or track again.')
        elif kind == 'caption':
            if item.tracking_keyframes:
                return tr('This caption already has tracking keys. Choose a different caption.')
        elif len(item.keyframes) != 1 or item.keyframes[0].frame != 0:
            return tr('This sticker already has motion keys. Choose a static sticker.')
        elif not item.enabled or item.keyframes[0].opacity == 0:
            return tr('Choose a visible sticker for tracking.')
        return None

    def _box_changed(self):
        if self.canvas.box_norm:
            self.status_lbl.setText(tr('Ready to track. Drag again to replace the box.'))
        else:
            self.status_lbl.setText(tr('Drag a box over the target region'))
        self._refresh()

    def _refresh(self):
        kind, _ = self._target()
        restriction = self._restriction()
        self.hint.setText(restriction or {
            'mask': tr('The mask moves with the object and keeps its largest tracked width and height.'),
            'caption': tr('Move the caption only. Layout limits may shift the text near edges.'),
            'overlay': tr('Move and resize the sticker. Keep its initial scale and opacity.'),
        }[kind])
        ready = self._token is not None and self._job is None
        self.canvas.setEnabled(ready)
        self.target_combo.setEnabled(self._job is None)
        self.track_btn.setEnabled(ready and not restriction and self.canvas.box_norm is not None)
        self.close_btn.setText(tr('Cancel') if self._job else tr('Close'))

    def done(self, code):
        self._closed = True
        if code != QDialog.DialogCode.Accepted and self._job is not None:
            self._job.cancel.set()
        super().done(code)

    def _discard(self):
        self._token = None
        message = tr('Tracking discarded. The project, selection or playhead changed. Reopen the tracker.')
        self.status_lbl.setText(message)
        self.owner.statusBar().showMessage(message, 6500)
        self._refresh()

    def _run(self, label, work, receive):
        if not self._current():
            self._discard()
            return
        if self.owner.jobs:
            self.status_lbl.setText(tr('Select a video clip and finish any current task first.'))
            return
        self.status_lbl.setText(label)

        def operation(cancel, progress):
            try:
                return work(cancel, progress), None
            except Exception as exc:
                return None, str(exc)

        def deliver(outcome):
            if self._closed:
                return
            if not self._current() or self.owner.jobs.difference((self._job,)):
                self._discard()
                return
            value, error = outcome
            if error is not None:
                self.status_lbl.setText(tr_error(error))
                return
            try:
                receive(value)
            except Exception as exc:
                self.status_lbl.setText(tr_error(exc))

        def started(job):
            self._job = job
            self._refresh()
            self.progress.setValue(0)
            self.progress.show()
            job.progress.connect(self._progress)
            job.finished.connect(self._finished)

        self.owner.start_job(label, operation, deliver, 'object_tracking', before_start=started)

    def _progress(self, value):
        if not self._closed:
            self.progress.setValue(max(0, min(100, round(100 * value))))

    def _finished(self):
        job, self._job = self._job, None
        if not self._closed:
            if job.cancel.is_set():
                self.status_lbl.setText(tr('Tracking canceled. No changes were made.'))
            self.progress.hide()
            self._refresh()

    def showEvent(self, event):
        super().showEvent(event)
        if self._started:
            return
        self._started = True
        project, clip_id, start = self._snapshot, self.clip.id, self._start

        def reference(cancel, progress):
            return tracking_reference(project, clip_id, start, cancel=cancel, progress=progress)

        def show_frame(value):
            rgb, token = value
            verify_tracking_source(self.owner.project, clip_id, token)
            self.canvas.set_frame(rgb)
            self._token = token
            self.status_lbl.setText(tr('Drag a box over the target region'))

        self._run(tr('Loading selected clip…'), reference, show_frame)

    def start_tracking(self):
        if not self.track_btn.isEnabled() or self._job is not None:
            return
        project, clip, start = self._snapshot, self.clip, self._start
        kind, item = self._target()
        box, token = self.canvas.box_norm, self._token

        def track(cancel, progress):
            result = track_clip_object(project, clip.id, start, box, cancel=cancel,
                                       progress=progress, expected_source=token)
            if (result.source_token != token or result.clip_id != clip.id or result.start_frame != start
                    or len(result.points) != clip.end-start):
                raise ValueError('The tracking path does not match the clip.')
            lost = max(result.lost_frames, sum(not p.reliable or not .45 <= p.confidence <= 1
                                               for p in result.points))
            if lost:
                return lost, None, None
            changes, state = _bind(project, clip, kind, item, result, cancel)
            return 0, changes, state

        def apply(value):
            lost, changes, state = value
            if lost:
                self.status_lbl.setText(tr('Uncertain frames · {count} of {total}. No changes were made.',
                                           count=lost, total=clip.end-start))
                return
            if (kind, item) != self._target() or box != self.canvas.box_norm:
                self._discard()
                return
            w = self.owner
            try:
                if kind == 'overlay' and state != _sticker_state(item):
                    self._discard()
                    return
                verify_tracking_source(w.project, clip.id, token)
            except (ValueError, OSError):
                self._token = None
                raise
            applied = apply_checked_tracking(w, clip.id, kind, item.id, changes)
            if not applied:
                self.status_lbl.setText(tr('The existing settings already match the tracked path.'))
                return
            w.statusBar().showMessage(
                tr('Frames tracked · {count}. Undo once to revert. Review every frame.', count=clip.end-start), 7000)
            self.accept()

        self._run(tr('Tracking object…'), track, apply)


def open_object_tracker(window):
    clip = window.selected_parameter_clip()
    if window.closing or window.jobs or not window._preview_tab_is_current():
        window.statusBar().showMessage(tr('Select a video clip and finish any current task first.'), 5000)
        return None
    if window.active_selection_type != 'clip' or clip is None or not window.project.is_video_track(clip.track):
        window.statusBar().showMessage(tr('Select a video clip on the timeline first.'), 5000)
        return None
    if window.project.is_track_edit_locked(clip.track):
        window.explain_track_edit_lock()
        return None
    if not clip.start <= window.timeline.playhead < clip.end:
        window.statusBar().showMessage(tr('Move the playhead inside the selected clip and try again.'), 5000)
        return None
    dlg = ObjectTrackerDialog(window, clip)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
