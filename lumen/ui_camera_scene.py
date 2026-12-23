"""Experimental, reversible short-shot editor for perspective PNG layers."""
from copy import deepcopy
from dataclasses import replace

from PySide6.QtCore import QSignalBlocker, QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QMessageBox, QVBoxLayout

from . import camera_scene as core
from .camera_tracking import Unreliable
from .i18n import tr, tr_error
from .i18n_widgets import QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QLabel, QSpinBox, QWidget
from .render import ExportCancellation
from .ui_interval_preview import plain_label
from .ui_media_bins import ALL_MEDIA, local_import_path
from .ui_transcript_edit import _action

REJECTED = 'No reliable camera solve. Check calibration and use a textured, static scene with parallax. Existing keys unchanged.'
INVALID_VIEW = 'A plane faces away from the camera or crosses the near plane. Adjust its position or rotation.'


def _number(lo, hi, step=.1):
    box = QDoubleSpinBox()
    box.setDecimals(5)
    box.setRange(lo, hi)
    box.setSingleStep(step)
    box.setKeyboardTracking(False)
    return box


class CameraSceneDialog(QDialog):
    def __init__(self, owner, media, first=0):
        super().__init__(owner)
        self.owner = owner
        self.source = deepcopy(media)
        self.fps = owner.project.fps
        self.snapshot = self._context()
        self.closed = self.dirty = False
        self.job = self.plate = self.scene = None
        self.setWindowTitle(tr('Camera and 3D planes · experimental'))
        self.resize(940,630)
        box = QVBoxLayout(self)
        box.addWidget(plain_label(tr('Original source · {name}. Up to 60 project frames at 960 × 540 pixels or equivalent. Output is a new silent SDR clip. Timeline adjustments and audio are excluded.', name=media.name)))
        row = QHBoxLayout()
        maximum = min(2_000_000_000,owner.project.media_frames(media))
        self.first = QSpinBox()
        self.first.setRange(0,maximum-2)
        self.first.setValue(first)
        self.count = QSpinBox()
        self._range()
        self.count.setValue(min(24,self.count.maximum()))
        self.first.valueChanged.connect(self._range)
        for label,widget in ((tr('Source start frame'), self.first), (tr('Frame count'), self.count)):
            row.addWidget(plain_label(label))
            row.addWidget(widget)
        self.read = _action('Load range', self.load, row)
        self.stop = _action('Cancel task', self.cancel, row)
        row.addStretch()
        _action('Close', self.reject, row)
        box.addLayout(row)

        self.panel = QWidget()
        layout = QVBoxLayout(self.panel)
        layout.setContentsMargins(0,0,0,0)
        box.addWidget(self.panel,1)
        row = QHBoxLayout()
        self.focal = _number(10,10000,1.)
        row.addWidget(plain_label(tr('Focal length (scaled px)')))
        row.addWidget(self.focal)
        self.focal.valueChanged.connect(self._lens_changed)
        self.calibrated = QCheckBox(tr('Calibrated · fixed lens, centered principal point'))
        row.addWidget(self.calibrated)
        self.solve = _action('Solve camera', self.solve_camera, row)
        self.calibrated.toggled.connect(self.solve.setEnabled)
        self.solve.setEnabled(False)
        layout.addLayout(row)
        body = QHBoxLayout()
        self.viewer = QLabel(tr('Load a source range to begin.'))
        self.viewer.setStyleSheet('background: #101018; border-radius: 6px;')
        self.viewer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.viewer.setMinimumSize(200,180)
        body.addWidget(self.viewer,1)
        controls=QVBoxLayout()
        row=QHBoxLayout()
        self.target = QComboBox()
        self.target.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.target,1)
        self.plus = _action('+',self.add_plane,row)
        self.minus = _action('−',self.remove_plane,row)
        controls.addLayout(row)
        self.texture_button = _action('Load PNG texture…', self.choose_texture, controls)
        controls.addWidget(plain_label(tr('Position in baseline units. Rotation axis vector in degrees. Positive Z points into the scene.')))
        grid=QGridLayout()
        self.fields=[]
        for i, label in enumerate(('X','Y','Z','Rx','Ry','Rz',tr('Width'),tr('Opacity'))):
            lo,hi,step=((-1000,1000,.1) if i<3 else (-360,360,1) if i<6 else
                        (.01,100,.1) if i==6 else (0.,1.,.05))
            field=_number(lo,hi,step)
            field.setFixedWidth(112)
            field.setAccessibleName(label)
            field.valueChanged.connect(self.record)
            grid.addWidget(QLabel(label),i%4,2*(i//4))
            grid.addWidget(field,i%4,2*(i//4)+1)
            self.fields.append(field)
        controls.addLayout(grid)
        self.key_list = QComboBox()
        self.key_list.activated.connect(self.jump)
        controls.addWidget(self.key_list)
        key_row = QHBoxLayout()
        self.write_key = _action('Set key', self.record, key_row)
        self.drop_key = _action('Remove key', self.erase, key_row)
        controls.addLayout(key_row)
        body.addLayout(controls)
        layout.addLayout(body,1)
        row = QHBoxLayout()
        _action('‹', lambda: self.frame.stepDown(), row)
        self.frame = QSpinBox()
        self.frame.setPrefix('f ')
        self.frame.valueChanged.connect(self.refresh)
        row.addWidget(self.frame)
        _action('›', lambda: self.frame.stepUp(), row)
        self.size_note = plain_label('')
        row.addWidget(self.size_note,1)
        _action('Open scene…', self.open_description, row)
        _action('Save scene…', self.save_description, row)
        self.render_button = _action('Render to media bin…', self.export, row)
        self.render_button.setObjectName('primary')
        layout.addLayout(row)
        self.status = plain_label(tr('Save a scene to keep camera keys, plane keys and embedded PNG textures. Reopen with the same source range.'))
        box.addWidget(self.status)
        self.timer=QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.draw)
        self.finished.connect(self._closed)
        self._idle()

    def _range(self,*_):
        self.count.setRange(2,min(self.first.maximum()+2-self.first.value(),core.MAX_FRAMES))

    def _context(self):
        w=self.owner
        return w.editor, w.editor.session_id, w.editor.revision, w.revision, w._preview_tab_epoch

    def current(self):
        return (not self.closed and not self.owner.closing and self.owner._preview_tab_is_current()
                and self.snapshot==self._context())

    def _idle(self):
        idle=self.job is None
        for widget in (self.first,self.count,self.read):
            widget.setEnabled(idle)
        self.panel.setEnabled(idle and self.scene is not None)
        self.stop.setEnabled(not idle)

    def cancel(self):
        if self.job is not None:
            self.job.cancel.set()

    def _closed(self,*_):
        self.closed=True
        self.timer.stop()
        if self.job is None:
            self.deleteLater()
        else:
            self.cancel()

    def _finished(self):
        canceled=self.job.cancel.is_set()
        self.job=None
        if self.closed:
            self.deleteLater()
            return
        self._idle()
        if canceled:
            self.status.setText(tr('Canceled'))
        elif not self.current():
            self.status.setText(tr('The project changed. Reopen the camera tool.'))

    def _work(self,label,operation,deliver,*,writing=False):
        if self.job is not None or self.owner.jobs or not self.current():
            self.status.setText(tr('The project changed. Reopen the camera tool.'))
            return
        def started(job):
            self.job=job
            if writing:
                job.cancel=ExportCancellation()
            self.timer.stop()
            self._idle()
            self.status.setText(label)
            job.finished.connect(self._finished)
        def worker(cancel,progress):
            try:
                return operation(cancel,progress),None
            except Unreliable as exc:
                return None,(INVALID_VIEW if writing else REJECTED,exc.reason)
            except Exception as exc:
                return None,(str(exc),'')
        def success(pair):
            value,error=pair
            if error is not None:
                self._error(*error)
                return
            deliver(value)
        self.owner.start_job(label,worker,success,'camera_scene',before_start=started,is_current=self.current)

    def _error(self,message,code=''):
        known=(REJECTED,INVALID_VIEW,core.SOURCE,core.FAILED,core.INVALID,core.MISMATCH,
               core.COLLISION,core.BAD_TEXTURE,core.EXPORT)
        self.status.setText((tr(message) if message in known else tr_error(message)) + (f' ({code})' if code else ''))

    def _replace_ok(self):
        return (not self.dirty or QMessageBox.question(self,tr('Replace camera scene?'),
                tr('Unsaved camera and plane edits will be replaced. Continue?'))==QMessageBox.StandardButton.Yes)

    def load(self):
        if not self._replace_ok():
            return
        first,count,source,fps=self.first.value(),self.count.value(),self.source,self.fps
        def done(plate):
            self.plate=plate
            self.frame.setRange(0,len(plate.frames)-1)
            self.frame.setValue(0)
            h,w=plate.frames.shape[1:3]
            self.size_note.setText(f'{w} × {h} · [{first}, {first+count}) · {fps} fps')
            self._install(core.initial_scene(plate))
            self.status.setText(tr('Manual camera. Calibrate the focal length before solving.'))
        self._work(tr('Loading camera frames…'),lambda cancel,p:core.decode_plate(source,fps,first,count,cancel),done)

    def _install(self,scene):
        self.scene=scene
        with QSignalBlocker(self.focal):
            self.focal.setValue(scene.focal)
        self.calibrated.setChecked(False)
        self.dirty=False
        self._targets(1)

    def _targets(self,index):
        with QSignalBlocker(self.target):
            self.target.clear()
            self.target.addItem(tr('Camera'))
            for i in range(len(self.scene.layers)):
                self.target.addItem(tr('Plane {n}',n=i+1))
            self.target.setCurrentIndex(index)
        self.refresh()

    def _lens_changed(self,number):
        self.scene=replace(self.scene,focal=number)
        self.dirty=True
        self.calibrated.setChecked(False)
        self.refresh()

    def solve_camera(self):
        if not self.calibrated.isChecked():
            return
        if len(self.scene.camera)>1 and QMessageBox.question(self,tr('Replace camera keys?'),
                tr('A successful solve will replace the camera keys only.')) != QMessageBox.StandardButton.Yes:
            return
        plate,scene=self.plate,self.scene
        def done(value):
            self.scene,stats=value
            self.dirty=True
            self._targets(0)
            quality=stats['anchors']
            self.status.setText(tr('Camera keys · {count} · inliers {n} · median parallax {angle:.2f}°',
                                count=len(self.scene.camera),n=quality['inliers'],angle=quality['median_parallax_deg']))
        self._work(tr('Solving calibrated camera…'),lambda cancel,p:core.camera_solve(plate,scene,cancel,p),done)

    def add_plane(self):
        n=len(self.scene.layers)
        if n < core.MAX_LAYERS:
            new=core.Layer((core.Key(0,(.5*n,0.,6.-n)),))
            self.scene=replace(self.scene,layers=(*self.scene.layers,new))
            self.dirty=True
            self._targets(n+1)

    def remove_plane(self):
        index=self.target.currentIndex()-1
        if index>=0 and len(self.scene.layers)>1:
            layers=list(self.scene.layers)
            layers.pop(index)
            self.scene=replace(self.scene,layers=tuple(layers))
            self.dirty=True
            self._targets(min(index+1,len(layers)))

    def _layer_update(self,**changes):
        layers=list(self.scene.layers)
        index=self.target.currentIndex()-1
        layers[index]=replace(layers[index],**changes)
        self.scene=replace(self.scene,layers=tuple(layers))
        self.dirty=True

    def choose_texture(self):
        path,_=QFileDialog.getOpenFileName(self,tr('Load PNG texture…'),'','PNG (*.png)')
        if path:
            try:
                with local_import_path(path).open('rb') as stream:
                    raw=stream.read(core.MAX_BYTES+1)
                core.texture(raw)
                self._layer_update(png=raw)
                self.refresh()
            except (OSError,ValueError) as exc:
                self._error(str(exc))

    def keys(self):
        i=self.target.currentIndex()
        return self.scene.camera if i==0 else self.scene.layers[i-1].keys

    def _store(self,keys):
        if self.target.currentIndex()==0:
            self.scene=replace(self.scene,camera=keys)
        else:
            self._layer_update(keys=keys)
        self.dirty=True
        self.refresh()

    def record(self,*_):
        values=tuple(field.value() for field in self.fields)
        frame=self.frame.value()
        keys={key.frame:key for key in self.keys()}
        keys[frame]=core.Key(frame,values[:3],values[3:6],*values[6:])
        self._store(tuple(keys[i] for i in sorted(keys)))

    def erase(self):
        keys=tuple(k for k in self.keys() if k.frame!=self.frame.value())
        if keys:
            self._store(keys)

    def jump(self,index):
        if index>=0:
            self.frame.setValue(self.key_list.itemData(index))

    def refresh(self,*_):
        if self.scene is None:
            return
        camera=self.target.currentIndex()==0
        self.texture_button.setEnabled(not camera)
        self.minus.setEnabled(not camera and len(self.scene.layers)>1)
        self.plus.setEnabled(len(self.scene.layers)<core.MAX_LAYERS)
        keys=self.keys()
        at=self.frame.value()
        current=core.interpolate(keys,at)
        for i,value in enumerate((*current.position,*current.rotation,current.width,current.opacity)):
            field=self.fields[i]
            with QSignalBlocker(field):
                field.setValue(value)
            field.setEnabled(not camera or i<6)
        self.key_list.clear()
        index=-1
        for i,k in enumerate(keys):
            self.key_list.addItem(f'◆  f{k.frame}',k.frame)
            if k.frame==at:
                index=i
        self.key_list.setCurrentIndex(index)
        self.drop_key.setEnabled(index>=0 and len(keys)>1)
        self.timer.start(65)

    def draw(self):
        if self.closed or self.scene is None:
            return
        try:
            rgb=core.render_frame(self.plate,self.scene,self.frame.value())
        except Unreliable as exc:
            self.viewer.setText(tr(INVALID_VIEW))
            self._error(INVALID_VIEW,exc.reason)
            self.render_button.setEnabled(False)
            return
        h,w=rgb.shape[:2]
        image=QImage(rgb.data,w,h,w*3,QImage.Format.Format_RGB888).copy()
        self.viewer.setPixmap(QPixmap.fromImage(image).scaled(480,330,Qt.AspectRatioMode.KeepAspectRatio,
                                                              Qt.TransformationMode.SmoothTransformation))
        self.render_button.setEnabled(True)

    def save_description(self):
        path,_=QFileDialog.getSaveFileName(self,tr('Save scene…'),'shot.camera.json','JSON (*.json)')
        if not path:
            return
        try:
            target=local_import_path(path)
            if target.suffix.lower()!='.json':
                target=target.with_name(target.name+'.camera.json')
            with target.open('x',encoding='utf-8',newline='\n') as stream:
                stream.write(core.encode_scene(self.plate,self.scene))
            self.dirty=False
            self.status.setText(tr('Saved {path}',path=str(target)))
        except (OSError,ValueError) as exc:
            self._error(str(exc))

    def open_description(self):
        path,_=QFileDialog.getOpenFileName(self,tr('Open scene…'),'','JSON (*.json)')
        if not path:
            return
        try:
            with local_import_path(path).open('rb') as stream:
                scene=core.decode_scene(self.plate,stream.read(core.MAX_FILE+1))
            if self._replace_ok():
                self._install(scene)
                self.status.setText(tr('Camera scene loaded.'))
        except (OSError,ValueError) as exc:
            self._error(str(exc))

    def export(self):
        path,_=QFileDialog.getSaveFileName(self,tr('Render to media bin…'),'camera-scene.mp4','MP4 (*.mp4)')
        if not path:
            return
        try:
            path=local_import_path(path)
            if path.suffix.lower()!='.mp4':
                path=path.with_name(path.name+'.mp4')
            if path.resolve() in (local_import_path(m.path).resolve() for m in self.owner.project.media if not m.compound_id):
                raise ValueError(core.COLLISION)
        except (OSError,ValueError) as exc:
            self._error(str(exc))
            return
        plate,scene=self.plate,self.scene
        def done(media):
            w=self.owner
            added=w.edit(lambda:w.editor.import_media_batch([media]))
            if added:
                self.snapshot=self._context()
                w.media_scope=ALL_MEDIA
                w.media_search.clear()
                w.media_type_filter.setCurrentIndex(0)
                w.media_usage_filter.setCurrentIndex(0)
                w.refresh_media_browser()
                self.status.setText(tr('Rendered and added {name} to the media bin.',name=media.name))
        self._work(tr('Rendering camera scene…'),lambda cancel,p:core.export_scene(
            plate,scene,path,cancel=cancel,progress=p),done,writing=True)


def open_camera_scene(window):
    if window.jobs or window.closing:
        window.statusBar().showMessage(tr('Finish or cancel the current task first.'),5000)
        return
    selected=window.selected_media_ids()
    clip=window.selected_parameter_clip()
    first=0
    if len(selected)==1:
        mid=selected[0]
    elif clip is not None and window.project.is_video_track(clip.track):
        mid=clip.media_id
        first=int(clip.source_in)
    else:
        mid=None
    media=next((m for m in window.project.media if m.id==mid and m.has_video and not m.compound_id),None)
    if media is None or window.project.media_frames(media)<2:
        window.statusBar().showMessage(tr(core.SOURCE),7000)
        return
    dialog=CameraSceneDialog(window,media,first)
    dialog.open()
