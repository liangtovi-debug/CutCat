"""Non-destructive MODNet edge adjustments and source-anchored brush repair."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QFormLayout, QSizePolicy

from . import matte_refine as refine
from .i18n import tr, tr_error
from .i18n_widgets import (QComboBox, QDialog, QDoubleSpinBox, QLabel, QPushButton,
                           QSpinBox, QWidget)


def prepare_frame(project, clip_id, index, cancel):
    from .beauty import apply_beauty_rgb
    from .foreground_matting import portrait_matte_rgb_u8
    from .frame_grade_preview import capture_grade_preview_snapshot
    clip = next(c for c in project.clips if c.id == clip_id)
    snap = capture_grade_preview_snapshot(project, clip_id, clip.start + index, cancel)
    rgb = apply_beauty_rgb(snap.frame, clip.beauty)
    encoded = np.rint(np.clip(rgb, 0., 1.) * 65535.).astype('<u2')
    rgb8 = ((encoded.astype(np.uint32) + 128) // 257).astype(np.uint8)
    alpha = portrait_matte_rgb_u8(rgb8, cancel=cancel)
    if not snap.is_current(project):
        raise ValueError(tr('The picture changed. Reopen the cutout editor.'))
    return encoded, alpha, snap.identity.source_identity


class BrushCanvas(QWidget):
    painted = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(280, 185)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = QImage()
        self.points = []
        self.radius = .025
        self.keep = True
        self.highlight = None
        self.indicator = QTimer(self)
        self.indicator.setSingleShot(True)
        self.indicator.timeout.connect(self._hide_highlight)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _hide_highlight(self):
        self.highlight = None
        self.update()

    def picture_rect(self):
        if self.image.isNull():
            return QRectF()
        scale = min(self.width()/self.image.width(), self.height()/self.image.height())
        w, h = self.image.width()*scale, self.image.height()*scale
        return QRectF((self.width()-w)/2, (self.height()-h)/2, w, h)

    def _point(self, pos):
        rect = self.picture_rect()
        if not rect.contains(pos) or rect.isEmpty():
            return None
        return [(pos.x()-rect.x())/rect.width(), (pos.y()-rect.y())/rect.height()]

    def mousePressEvent(self, event):
        point = self._point(event.position())
        if event.button() == Qt.LeftButton and point is not None:
            self.points = [point]
            self.update()

    def mouseMoveEvent(self, event):
        if self.points:
            point = self._point(event.position())
            if point is None:
                self._finish()
            elif math.dist(point,self.points[-1]) > .001:
                if len(self.points) == refine.MAX_POINTS:
                    self.points = self.points[::2]
                self.points.append(point)
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.mouseMoveEvent(event)
            self._finish()

    def _finish(self):
        points, self.points = self.points, []
        if points:
            self.painted.emit(points)
            self.update()

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#101017'))
        if self.image.isNull():
            return
        rect = self.picture_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect,self.image)
        painter.setClipRect(rect)
        if self.points or self.highlight:
            if self.points:
                points, keep, radius = self.points, self.keep, self.radius
            else:
                stroke = self.highlight
                points, keep, radius = stroke['points'], stroke['keep'], stroke['radius']
            pen = QPen(QColor('#906cebc4' if keep else '#90ff6969'))
            pen.setWidthF(max(1., 2*radius*min(rect.width(),rect.height())))
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            previous = None
            for x,y in points:
                point = QPointF(rect.x()+x*rect.width(), rect.y()+y*rect.height())
                painter.drawLine(previous or point,point)
                previous = point


class MatteDialog(QDialog):
    def __init__(self, owner, clip, effect):
        super().__init__(owner)
        self.owner, self.clip, self.effect = owner, deepcopy(clip), deepcopy(effect)
        self.origin = owner.editor, owner.editor.session_id, owner.editor.revision
        self.setWindowTitle(tr('Refine portrait cutout'))
        self.setWindowModality(Qt.WindowModal)
        self.resize(940, 575)
        self._closed = False
        self._job = None
        self._tracking = False
        self._source_stamp = self._tracked_source = None
        self._history = []
        self._frame = None
        self._data = deepcopy(getattr(effect,'matte',refine.defaults()))
        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.timeout.connect(self._render)
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        root.addLayout(body,1)
        self.canvas = BrushCanvas()
        body.addWidget(self.canvas,1)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        body.addLayout(form)
        self.view = QComboBox()
        self.view.addItems([tr('Checkerboard'),tr('Alpha matte'),tr('Source picture')])
        self.view.currentIndexChanged.connect(self._schedule)
        form.addRow(tr('View'),self.view)
        self.edge = QSpinBox()
        self.edge.setRange(-32,32)
        self.edge.setSuffix(' px')
        self.softness = QDoubleSpinBox()
        self.softness.setRange(0.,16.)
        self.softness.setSingleStep(.25)
        self.softness.setSuffix(' px')
        self.despill = QDoubleSpinBox()
        self.despill.setRange(0.,100.)
        self.despill.setSuffix(' %')
        for key,title,spin in (('edge','Shrink − / expand +',self.edge),
                               ('softness','Edge softness',self.softness),('despill','Color spill removal',self.despill)):
            spin.setValue(self._data[key]*(100 if key=='despill' else 1))
            spin.valueChanged.connect(self._schedule)
            form.addRow(tr(title),spin)
        self.sample = QSpinBox()
        self.sample.setRange(0,clip.duration-1)
        self.sample.setValue(owner.timeline.playhead-clip.start)
        form.addRow(tr('Clip frame'),self.sample)
        self.read = QPushButton(tr('Load this frame'))
        self.read.clicked.connect(self.load)
        form.addRow(self.read)
        self.tool = QComboBox()
        self.tool.addItems([tr('Keep foreground'),tr('Erase background')])
        form.addRow(tr('Brush'),self.tool)
        self.radius = QSpinBox()
        self.radius.setRange(1,max(1,min(owner.project.width,owner.project.height)//4))
        self.radius.setValue(max(1,round(min(owner.project.width,owner.project.height)*.025)))
        self.radius.setSuffix(' px')
        form.addRow(tr('Brush radius'),self.radius)
        self.scope = QComboBox()
        self.scope.addItems([tr('Current frame'),tr('Entire clip'),tr('Frame range')])
        self.first, self.last = QSpinBox(), QSpinBox()
        for control in (self.first, self.last):
            control.setRange(0,clip.duration-1)
            control.setValue(self.sample.value())
        form.addRow(tr('Brush range'),self.scope)
        form.addRow(tr('First frame'),self.first)
        form.addRow(tr('Last frame'),self.last)
        self.stroke = QComboBox()
        self.stroke.setObjectName('matteStrokeChoice')
        self.stroke.setMinimumContentsLength(8)
        self.stroke.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.stroke.activated.connect(self._highlight_stroke)
        form.addRow(tr('Visible stroke'), self.stroke)
        self.track = QPushButton(tr('Track selected stroke'))
        self.track.setObjectName('trackMatteStroke')
        self.track.clicked.connect(self.track_stroke)
        form.addRow(self.track)
        actions = QHBoxLayout()
        self.undo = QPushButton(tr('Undo stroke'))
        self.undo.clicked.connect(self._undo)
        actions.addWidget(self.undo)
        self.clear = QPushButton(tr('Clear all strokes'))
        self.clear.clicked.connect(self._clear)
        actions.addWidget(self.clear)
        form.addRow(actions)
        self.note = QLabel('')
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        help_text = QLabel(tr('Paint before clip transforms. To follow movement, select a textured stroke and 2–60 frames including the loaded frame. Tracking moves the stroke without scaling or rotating it.'))
        help_text.setWordWrap(True)
        root.addWidget(help_text)
        row = QHBoxLayout()
        row.addStretch()
        cancel = QPushButton(tr('Cancel'))
        cancel.clicked.connect(self.reject)
        self.apply = QPushButton(tr('Apply cutout'))
        self.apply.setObjectName('primary')
        self.apply.clicked.connect(self.commit)
        row.addWidget(cancel)
        row.addWidget(self.apply)
        root.addLayout(row)
        for combo in (self.tool,self.scope):
            combo.currentIndexChanged.connect(self._controls)
        for spin in (self.sample,self.radius,self.first,self.last):
            spin.valueChanged.connect(self._controls)
        self.canvas.painted.connect(self._paint)
        self.finished.connect(self._finish)
        self._controls()

    def _current(self):
        w = self.owner
        return (not self._closed and not w.closing
                and self.origin == (w.editor, w.editor.session_id, w.editor.revision)
                and w.effect_clip() == self.clip and w.selected_effect() == self.effect)

    def _finish(self, *_):
        self._closed = True
        self.render_timer.stop()
        if self._job is not None:
            self._job.cancel.set()
        if self.owner.matte_dialog is self:
            self.owner.matte_dialog = None
        self.deleteLater()

    def _interval(self):
        if self.scope.currentIndex() == 1:
            return 0, self.clip.duration
        if self.scope.currentIndex() == 2:
            return self.first.value(), self.last.value()+1
        return self.sample.value(), self.sample.value()+1

    def _controls(self,*_):
        valid = self._current()
        ready = valid and self._job is None and self._frame == self.sample.value()
        self.apply.setEnabled(ready)
        self.read.setEnabled(valid and self._job is None)
        self.sample.setEnabled(self._job is None)
        self.canvas.radius = self.radius.value()/min(self.owner.project.width,self.owner.project.height)
        self.canvas.keep = self.tool.currentIndex() == 0
        idle = valid and self._job is None
        for widget in (self.tool, self.scope, self.radius, self.edge, self.softness, self.despill):
            widget.setEnabled(idle)
        self.first.setEnabled(idle and self.scope.currentIndex()==2)
        self.last.setEnabled(idle and self.scope.currentIndex()==2)
        count = len(self._data['strokes'])
        self.undo.setEnabled(idle and bool(count or self._history))
        self.clear.setEnabled(idle and bool(count))
        first,end = self._interval()
        inside = first <= self.sample.value() < end
        selected = self.stroke.currentData() is not None
        self.stroke.setEnabled(ready and selected)
        self.track.setText(tr('Stop tracking') if self._tracking else tr('Track selected stroke'))
        self.track.setEnabled(self._tracking or (ready and inside and selected
                                                 and 2 <= end-first <= refine.MAX_TRACK_FRAMES))
        self.canvas.setEnabled(ready and inside and count < refine.MAX_STROKES)
        if not valid:
            self.note.setText(tr('The picture changed. Reopen the cutout editor.'))
        elif not ready:
            self.note.setText(tr('Load the requested source frame before painting.'))
        elif not inside:
            self.note.setText(tr('The brush range must include the displayed frame.'))
        elif selected and end-first > refine.MAX_TRACK_FRAMES:
            self.note.setText(tr('Choose 2–60 frames including the loaded frame.'))
        else:
            self.note.setText(tr('Frame {frame} · {count} / 128 strokes', frame=self._frame,count=count))

    def load(self):
        if not self._current() or self.owner.jobs or self._job is not None:
            return
        project, cid, frame = deepcopy(self.owner.project),self.clip.id,self.sample.value()
        self._frame = None
        def operation(cancel, progress):
            try:
                return prepare_frame(project,cid,frame,cancel)
            except Exception as exc:
                return str(exc)
        def done(result):
            self._job = None
            self._controls()
            if not self._current():
                return
            if isinstance(result,str):
                self.note.setText(tr_error(result))
                return
            self._rgb, self._alpha, self._source_stamp = result
            self._frame = frame
            self._refresh_strokes()
            self._controls()
            self._render()
        def start(job):
            self._job = job
            self._controls()
            self.note.setText(tr('Preparing portrait matte…'))
            job.finished.connect(self._job_finished)
        self.owner.start_job(tr('Preparing portrait matte…'),operation,done,'matte_refine',
                             before_start=start,is_current=lambda:not self._closed)

    def _job_finished(self):
        if self._job is not None and not self._closed:
            cancelled = self._tracking and self._job.cancel.is_set()
            self._tracking = False
            self._job = None
            self._controls()
            if cancelled:
                self.note.setText(tr('Tracking cancelled. Stroke unchanged.'))

    def _refresh_strokes(self, selected=None):
        self.canvas._hide_highlight()
        if selected is None:
            selected = self.stroke.currentData()
        self.stroke.clear()
        for index, stroke in refine.active_strokes(self._data, self.clip, self._frame):
            kind = tr('Keep foreground') if stroke['keep'] else tr('Erase background')
            self.stroke.addItem(tr('Stroke {number} · {kind}', number=index+1, kind=kind), index)
        found = self.stroke.findData(selected) if selected is not None else -1
        self.stroke.setCurrentIndex(found if found >= 0 else self.stroke.count()-1)

    def _highlight_stroke(self, *_):
        index = self.stroke.currentData()
        if index is not None:
            self.canvas.highlight = self._data['strokes'][index]
            self.canvas.indicator.start(1000)
            self.canvas.update()

    def _remember(self):
        # Brush records are never mutated in place. Keep one undo operation
        # for an entire follow pass, even when it creates dozens of strokes.
        self._history.append((list(self._data['strokes']), self.stroke.currentData(), self._tracked_source))
        del self._history[:-refine.MAX_STROKES]

    def _same_source(self, stamp):
        from .color_picker_source import _source_identity
        try:
            path = next(m.path for m in self.owner.project.media if m.id == self.clip.media_id)
            return _source_identity(path) == stamp
        except (OSError, ValueError, RuntimeError, StopIteration):
            return False

    def track_stroke(self):
        if self._tracking:
            self._job.cancel.set()
            self.track.setEnabled(False)
            self.note.setText(tr('Stopping tracking…'))
            return
        if not self._current() or self.owner.jobs or self._job is not None or not self.track.isEnabled():
            return
        from .matte_tracking import follow_stroke, TrackingError
        project, cid, frame = deepcopy(self.owner.project), self.clip.id, self._frame
        selected, stamp = self.stroke.currentData(), self._source_stamp
        data = deepcopy(self._settings())
        first, end = self._interval()
        if self._tracked_source is not None and self._tracked_source != stamp:
            self.note.setText(tr('Source changed. Reopen the cutout editor.'))
            return
        def operation(cancel, progress):
            try:
                return follow_stroke(project, cid, data, selected, frame, first, end,
                                     cancel=cancel, progress=progress, expected_source=stamp)
            except TrackingError as error:
                return error
        def done(result):
            self._tracking = False
            self._job = None
            self._controls()
            if not self._current():
                return
            if isinstance(result, TrackingError):
                self.note.setText(tr(result.message, frame=result.frame))
                return
            if not self._same_source(result.identity):
                self.note.setText(tr('Source changed. Reopen the cutout editor.'))
                return
            self._remember()
            self._tracked_source = result.identity
            self._data['strokes'] = result.strokes
            self._refresh_strokes(result.selected)
            self._controls()
            self._render()
            self.note.setText(tr('Tracked frames {first}–{last}. Load another frame to check the result before applying.',
                                 first=first, last=end-1))
        def start(job):
            self._job = job
            self._tracking = True
            self._controls()
            self.note.setText(tr('Tracking brush movement…'))
            job.finished.connect(self._job_finished)
        self.owner.start_job(tr('Tracking brush movement…'), operation, done, 'matte_refine',
                             before_start=start, is_current=lambda: not self._closed)

    def _schedule(self,*_):
        self.render_timer.start(70)

    def _settings(self):
        return dict(self._data,edge=self.edge.value(),softness=self.softness.value(),despill=self.despill.value()/100.)

    def _render(self):
        if self._frame is None or self._closed:
            return
        data = refine.local_settings(self._settings(),self.clip)
        matte = refine.refine_alpha(self._alpha,data,self._frame)
        h,w = matte.shape
        strength = self.effect.amount
        matte8 = np.rint((1-strength+strength*matte)*255).astype(np.uint8)
        if self.view.currentIndex()==1:
            image = QImage(matte8.data,w,h,w,QImage.Format_Grayscale8)
        else:
            rgb = self._rgb
            if self.view.currentIndex()==0 and data['despill']:
                rgb = rgb.copy()
                refine.despill_rgb16(rgb,matte,data['despill']*strength)
            rgb8 = ((rgb.astype(np.uint32)+128)//257).astype(np.uint8)
            if self.view.currentIndex()==0:
                for y0 in range(0,h,128):
                    yy,xx = np.ogrid[y0:min(h,y0+128),:w]
                    bg = (54+32*((yy//20+xx//20)%2)).astype(np.float32)
                    weight = matte8[y0:y0+128].astype(np.float32)/255.
                    part = rgb8[y0:y0+128]
                    part[:] = np.rint(part*weight[...,None]+(bg*(1-weight))[...,None])
            image = QImage(rgb8.data,w,h,w*3,QImage.Format_RGB888)
        self.canvas.image = image.copy()
        self.canvas.update()

    def _paint(self,points):
        if not self.canvas.isEnabled() or not self._current():
            return
        brush = refine.make_stroke(self.clip,*self._interval(),self.canvas.keep,self.canvas.radius,points)
        self._remember()
        self._data['strokes'].append(brush)
        self._refresh_strokes(len(self._data['strokes'])-1)
        self._controls()
        self._schedule()

    def _undo(self):
        if self._job is not None or not self._current():
            return
        if self._history:
            strokes, selected, self._tracked_source = self._history.pop()
            self._data['strokes'] = strokes
            self._refresh_strokes(selected)
        elif self._data['strokes']:
            self._data['strokes'].pop()
            self._refresh_strokes()
        self._controls()
        self._schedule()

    def _clear(self):
        if self._job is not None or not self._current():
            return
        self._remember()
        self._data['strokes'].clear()
        self._tracked_source = None
        self._refresh_strokes()
        self._controls()
        self._schedule()

    def commit(self):
        self._controls()
        if not self.apply.isEnabled() or self.owner.jobs:
            return
        if self._tracked_source is not None and not self._same_source(self._tracked_source):
            self.note.setText(tr('Source changed. Reopen the cutout editor.'))
            return
        result = self.owner.edit(lambda:self.owner.editor.refine_cutout(
            self.clip.id,self.effect.id,self._settings()))
        if result is not None:
            self.accept()


def open_cutout_editor(window):
    clip,effect = window.effect_clip(),window.selected_effect()
    if (window.closing or window.jobs or not clip or not effect or effect.kind!='portrait_cutout'
            or window.project.is_track_edit_locked(clip.track)):
        return
    if not effect.enabled or effect.amount<=0 or window._staged_effect_fields:
        window.statusBar().showMessage(tr('Enable the cutout and apply its strength before refining.'),6000)
        return
    strongest = max((e for e in clip.effects if e.kind=='portrait_cutout' and e.enabled),key=lambda e:e.amount)
    if strongest is not effect:
        window.statusBar().showMessage(tr('Select the strongest active portrait cutout on this clip.'),6000)
        return
    if getattr(window,'matte_dialog',None) is not None:
        window.matte_dialog.raise_()
        return
    dialog = window.matte_dialog = MatteDialog(window,clip,effect)
    dialog.show()
    dialog.load()
    return dialog
