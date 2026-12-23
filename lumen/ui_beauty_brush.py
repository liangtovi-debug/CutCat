"""Inspect the source face and stage face-relative retouch strokes locally."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPainterPath
from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QWidget
from . import beauty_brush as brush
from .beauty import BeautySettings, apply_beauty_rgb, _relative_faces
from .face_detect import detect_faces_rgb_u8
from .i18n import tr
from .i18n_widgets import QLabel, QCheckBox, QPushButton, QComboBox, QSpinBox

_TOOLS = ('Spot repair','Local smoothing','Reduce shine','Lift shadows','Teeth whitening brush','Protect original detail')


def _face_crop(rgb,face):
    x0=max(0,int(face.x-.25*face.w))
    y0=max(0,int(face.y-.25*face.h))
    x1=min(rgb.shape[1],math.ceil(face.x+1.25*face.w))
    y1=min(rgb.shape[0],math.ceil(face.y+1.25*face.h))
    return np.ascontiguousarray(rgb[y0:y1,x0:x1]),x0,y0


class BrushCanvas(QWidget):
    def __init__(self,dialog):
        super().__init__()
        self.dialog=dialog
        self.setObjectName('portraitBrushCanvas')
        self.setAccessibleName(tr('Face brush canvas'))
        self.setMinimumSize(256,230)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.staged=None
        self.pointer=None
        self.face=None
        self.image=QImage()

    def set_face(self,rgb,face):
        self.staged=None
        self.anchor=brush.face_box(face,rgb.shape)
        self.base,x0,y0=_face_crop(rgb,face)
        self.visible=_relative_faces(self.dialog.faces,x0,y0)
        self.face=next(f for f in self.visible if f.index==face.index)
        self.render_strokes()

    def render_strokes(self):
        self.staged=None
        strokes=[s for s in self.dialog.strokes if self.dialog.target<0 or s['face']==self.dialog.target]
        self.marks=brush.bind_strokes(strokes,self.dialog.faces,self.dialog.shape)
        settings=BeautySettings(enabled=True, master_strength=self.dialog.master,
                                retouch_strokes=self.marks, target_face_index=self.face.index)
        value=apply_beauty_rgb(self.base.astype(np.float32)/255.,settings,faces=self.visible)
        pixels=np.ascontiguousarray(np.rint(value*255).astype(np.uint8))
        h,w=pixels.shape[:2]
        self.image=QImage(pixels.data,w,h,w*3,QImage.Format.Format_RGB888).copy()
        self.dialog.undo_button.setEnabled(bool(self.dialog.strokes))
        self.dialog.clear_button.setEnabled(bool(self.dialog.strokes))
        self.dialog.count.setText(tr('Strokes · {count} / {limit}',count=len(self.dialog.strokes),limit=brush.MAX_STROKES))
        self.update()

    def geometry_for_image(self):
        w,h=self.image.width(),self.image.height()
        scale=min(self.width()/max(1,w),self.height()/max(1,h))
        return QRectF((self.width()-w*scale)/2,(self.height()-h*scale)/2,w*scale,h*scale),scale

    def _append(self,pos):
        target,scale=self.geometry_for_image()
        if not self.staged or not target.contains(pos) or not scale:
            return
        point=brush.local_point(self.face,(pos.x()-target.x())/scale,(pos.y()-target.y())/scale)
        points=self.staged['points']
        if (all(abs(v)<=.85 for v in point) and (not points or math.dist(points[-1],point)>.002)):
            if len(points)==brush.MAX_POINTS:
                points[:]=points[::2]+[points[-1]]
            points.append(point)
        self.update()

    def mousePressEvent(self,event):
        if (event.button()==Qt.MouseButton.LeftButton and self.face
                and len(self.dialog.strokes)<brush.MAX_STROKES):
            self.staged=dict(face=self.face.index,anchor=list(self.anchor),tool=self.dialog.tool.currentData(),
                             radius=self.dialog.radius.value()/100.,strength=self.dialog.amount.value()/100.,
                             points=[])
            self._append(event.position())
            event.accept()

    def mouseMoveEvent(self,event):
        self.pointer=event.position()
        if self.staged:
            self._append(event.position())
        self.update()

    def mouseReleaseEvent(self,event):
        if self.staged and event.button()==Qt.MouseButton.LeftButton:
            self._append(event.position())
            if self.staged['points']:
                if self.dialog.target >= 0:
                    self.staged['face']=self.dialog.target
                self.dialog.strokes.append(self.staged)
            self.render_strokes()
            event.accept()

    def leaveEvent(self,event):
        self.pointer=None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self,event):
        if self.image.isNull():
            return
        target,scale=self.geometry_for_image()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setClipRect(target)
            painter.drawImage(target,self.image)
            painter.translate(target.topLeft())
            painter.scale(scale,scale)
            overlay=self.marks if self.dialog.marks.isChecked() else []
            for stroke in [*overlay,self.staged]:
                if not stroke or not stroke['points'] or stroke['face']!=self.face.index:
                    continue
                points=brush.pixel_points(self.face,stroke)
                hue=QColor('#ffb471' if stroke['tool']=='protect' else '#3fe7d2')
                hue.setAlpha(132 if stroke is self.staged else 84)
                width=stroke['radius']*self.face.w*1.5
                painter.setPen(QPen(hue,width,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin))
                path=QPainterPath(QPointF(*points[0]))
                for xy in points[1:]:
                    path.lineTo(QPointF(*xy))
                if len(points)>1:
                    painter.drawPath(path)
                else:
                    painter.drawPoint(QPointF(*points[0]))
            if self.pointer:
                painter.setPen(QPen(QColor('#ffffff'),1.2/scale))
                radius=self.dialog.radius.value()*.01*self.face.w
                painter.drawEllipse((self.pointer-target.topLeft())/scale,radius,radius)


def _editable_faces(faces, settings, shape):
    target = settings.target_face_index
    if not settings.distinguish_faces or target < 0:
        return faces
    anchored = [s for s in settings.retouch_strokes if s['face']==target and 'anchor' in s]
    if anchored:
        matched = {s['face'] for s in brush.bind_strokes(anchored,faces,shape)}
        if len(matched)!=1:
            return ()
        target = matched.pop()
    return tuple(f for f in faces if f.index==target)


class RetouchDialog(QDialog):
    def __init__(self,parent,rgb,faces,settings):
        super().__init__(parent)
        self.setObjectName('portraitBrushDialog')
        self.setWindowTitle(tr('Retouch brush'))
        self.resize(680,650)
        self.faces,self.shape=faces,rgb.shape
        faces=_editable_faces(faces,settings,rgb.shape)
        self.target=settings.target_face_index if settings.distinguish_faces else -1
        self.master=settings.master_strength
        self.strokes=deepcopy(settings.retouch_strokes)
        root=QVBoxLayout(self)
        options=QHBoxLayout()
        self.face_picker=QComboBox()
        self.face_picker.setAccessibleName(tr('Face to retouch'))
        for face in faces:
            self.face_picker.addItem(tr('Face {index}',index=face.index+1),face.index)
        self.tool=QComboBox()
        self.tool.setAccessibleName(tr('Brush mode'))
        for key,title in zip(brush.TOOLS,_TOOLS,strict=True):
            self.tool.addItem(tr(title),key)
        options.addWidget(self.face_picker,1)
        options.addWidget(self.tool,2)
        self.marks=QCheckBox(tr('Show marks'))
        self.marks.setChecked(True)
        options.addWidget(self.marks)
        root.addLayout(options)
        self.canvas=BrushCanvas(self)
        root.addWidget(self.canvas,1)
        tips=QLabel(tr('Marks follow the selected face using its eye line. Orange protects detail. Preview shows brush edits only. Check occlusions and cuts after applying.'))
        tips.setWordWrap(True)
        root.addWidget(tips)
        values=QHBoxLayout()
        self.radius=QSpinBox()
        self.amount=QSpinBox()
        for spin,title,maximum,initial in [(self.radius,tr('Radius · % of face width'),25,6),
                                           (self.amount,tr('Brush strength'),100,70)]:
            spin.setAccessibleName(title)
            spin.setRange(1,maximum)
            spin.setSuffix(' %')
            spin.setValue(initial)
            values.addWidget(QLabel(title))
            values.addWidget(spin)
        root.addLayout(values)
        actions=QHBoxLayout()
        self.count=QLabel()
        actions.addWidget(self.count)
        self.undo_button=QPushButton(tr('Undo stroke'))
        self.clear_button=QPushButton(tr('Clear strokes'))
        self.undo_button.clicked.connect(self._undo)
        self.clear_button.clicked.connect(self._clear)
        actions.addWidget(self.undo_button)
        actions.addWidget(self.clear_button)
        actions.addStretch()
        for title,callback in [(tr('Cancel'),self.reject),(tr('Apply'),self.accept)]:
            button=QPushButton(title)
            button.clicked.connect(callback)
            actions.addWidget(button)
        root.addLayout(actions)
        self.face_picker.currentIndexChanged.connect(lambda i:self.canvas.set_face(rgb,faces[i]))
        self.marks.toggled.connect(lambda *_:self.canvas.update())
        self.radius.valueChanged.connect(lambda *_:self.canvas.update())
        self.canvas.set_face(rgb,faces[0])

    def _undo(self):
        if self.strokes:
            self.strokes.pop()
            self.canvas.render_strokes()

    def _clear(self):
        self.strokes.clear()
        self.canvas.render_strokes()


def open_brush(window):
    """Only publish a completed edit against its original project, frame and clip."""
    from .color_picker_source import _source_identity
    from .source_playback import capture_crisp_still_frame
    from .model import Project
    from .clip_transform import ClipTransform
    from .clip_mask import ClipMask
    from .clip_composite import ClipComposite
    clip=window._selected_beauty_clip()
    if not window._beauty_edit_allowed(clip) or getattr(window,'beauty_source_job',None):
        return
    media=next((m for m in window.project.media if m.id==clip.media_id),None)
    if not media or media.compound_id or not media.has_video:
        window.statusBar().showMessage(tr('Select a source video clip for the retouch brush.'),5000)
        return
    if clip.beauty.master_strength<=0:
        window.statusBar().showMessage(tr('Raise beauty strength above zero to use the brush.'),5000)
        return
    window.quick_monitor.stop(keep_picture=True)
    frame=window.timeline.playhead
    if not clip.start<=frame<clip.end:
        window.statusBar().showMessage(tr('Move the playhead inside the selected clip.'),5000)
        return
    p=window.project
    editor,revision=window.editor,window.revision
    isolated=replace(deepcopy(clip),start=0,track=0,transform=ClipTransform(),
                     mask=ClipMask(),composite=ClipComposite(),effects=[],
                     motion_keyframes=[],beauty=BeautySettings())
    source=Project(width=p.width,height=p.height,fps_num=p.fps_num,fps_den=p.fps_den,
                   media=[deepcopy(media)],clips=[isolated])
    settings=deepcopy(clip.beauty)
    def current():
        selected=window._selected_beauty_clip()
        return (not window.closing and editor is window.editor and revision==window.revision
                and selected is not None and selected.id==clip.id and frame==window.timeline.playhead
                and window._beauty_edit_allowed(selected))
    def worker(cancel,progress):
        identity=_source_identity(media.path)
        w,h,data=capture_crisp_still_frame(source,frame-clip.start,cancel=cancel,
                                           bypass_adjustments=True,max_long_edge=1280)
        rgb=np.frombuffer(data,np.uint8).reshape(h,w,3)
        faces=detect_faces_rgb_u8(rgb,score_threshold=.42,max_side=640,max_faces=6)
        return (rgb,faces,identity)
    def show(result):
        rgb,faces,identity=result
        if not _editable_faces(faces,settings,rgb.shape):
            window.statusBar().showMessage(tr('No visible face here. Select a clear frame and try again.'),6000)
            return
        dialog=RetouchDialog(window,rgb,faces,settings)
        try:
            if dialog.exec()!=QDialog.DialogCode.Accepted or dialog.strokes==settings.retouch_strokes:
                return
            if not current() or identity!=_source_identity(media.path):
                window.statusBar().showMessage(tr('The source changed. Reopen the retouch brush.'),6000)
                return
            settings.retouch_strokes=deepcopy(dialog.strokes)
            if dialog.strokes:
                settings.enabled=True
            window._commit_beauty_settings(settings,tr('Brush edits applied to this clip.'))
        except (ValueError,OSError,RuntimeError):
            window.statusBar().showMessage(tr('The source changed. Reopen the retouch brush.'),6000)
        finally:
            dialog.deleteLater()
    window.start_job(tr('Preparing face brush…'),worker,show,'beauty_source',is_current=current)
