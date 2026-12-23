"""Value graph for the staged picture motion editor."""
from dataclasses import replace
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QVBoxLayout
from .i18n_widgets import QWidget, QComboBox, QLineEdit, QLabel, QPushButton
from .i18n import tr, tr_error
from .clip_motion import MOTION_FIELDS, MOTION_FIELD_BOUNDS, evaluate_clip_motion
from .motion_formula import bake


class MotionGraph(QWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.field = 'x'
        self.setMinimumHeight(160)
        self.setMinimumWidth(120)
        self.drag = None
        self.setToolTip(tr('Drag a key vertically to change its value. Apply animation to commit.'))

    def plot(self):
        return QRectF(45, 10, max(1,self.width()-58), self.height()-24)

    def bounds(self):
        if self.drag:
            return self.drag[1]
        values = [getattr(k,self.field) for k in self.editor.keys]
        if self.field == 'opacity':
            return 0.,1.
        pad = .1 if self.field == 'scale' else 25.
        lo = min(values,default=0)
        hi = max(values,default=1)
        margin = max(pad,(hi-lo)*.12)
        return lo-margin,hi+margin

    def point(self, frame, value):
        r=self.plot()
        low,high=self.bounds()
        return QPointF(r.left()+frame*r.width()/max(1,self.editor.duration-1),
                       r.bottom()-(value-low)*r.height()/(high-low))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r=self.plot()
        p.fillRect(r,QColor('#10151f'))
        lo,hi=self.bounds()
        for i in range(5):
            value = lo+(hi-lo)*i/4
            y=self.point(0,value).y()
            p.setPen(QColor('#2b3547'))
            p.drawLine(QPointF(r.left(),y),QPointF(r.right(),y))
            p.setPen(QColor('#b5c2dc'))
            p.drawText(QRectF(0,y-10,42,20),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f'{value:.3g}')
        e=self.editor
        if not e.keys:
            p.drawText(r,Qt.AlignmentFlag.AlignCenter,tr('No keys yet'))
            return
        p.setPen(QPen(QColor('#ffae71'),1))
        p.drawLine(self.point(e.local_frame,lo), self.point(e.local_frame,hi))
        path=QPainterPath()
        for i in range(97):
            t=round((e.duration-1)*i/96)
            v=evaluate_clip_motion(e.keys,t)[MOTION_FIELDS.index(self.field)]
            (path.lineTo if i else path.moveTo)(self.point(t,v))
        p.setPen(QPen(QColor('#44d6c2'),1.7))
        p.drawPath(path)
        for k in e.keys:
            if 0 <= k.frame < e.duration:
                p.setBrush(QColor('#ffae71' if k.frame==e.local_frame else '#244356'))
                p.drawEllipse(self.point(k.frame,getattr(k,self.field)),4,4)

    def mousePressEvent(self,event):
        e = self.editor
        if e._dirty or not e.check_current() or event.button()!=Qt.MouseButton.LeftButton:
            return
        for i,k in enumerate(e.keys):
            if 0<=k.frame<e.duration and (self.point(k.frame,getattr(k,self.field))-event.position()).manhattanLength()<12:
                self.drag=i,self.bounds()
                e.select_key(k.frame)
                return

    def mouseMoveEvent(self,event):
        if self.drag and self.editor.check_current():
            i,(lo,hi)=self.drag
            key=self.editor.keys[i]
            r=self.plot()
            v=lo+(r.bottom()-event.position().y())*(hi-lo)/r.height()
            a,b=MOTION_FIELD_BOUNDS[self.field]
            self.editor.keys[i]=replace(key,**{self.field:min(b,max(a,v))})
            self.editor.load_values()
            self.update()

    def mouseReleaseEvent(self,event):
        self.drag=None
        self.update()


def add_curve_tools(editor, layout):
    toggle=QPushButton(tr('Value graph and expression…'))
    toggle.setCheckable(True)
    layout.addWidget(toggle)
    card=QWidget()
    body=QVBoxLayout(card)
    body.setContentsMargins(0,0,0,0)
    selector=QComboBox()
    for name,label in zip(MOTION_FIELDS,('Position X · px','Position Y · px','Scale','Picture opacity')):
        selector.addItem(tr(label),name)
    body.addWidget(selector)
    canvas=MotionGraph(editor)
    editor.value_graph=canvas
    def change():
        canvas.field=selector.currentData()
        canvas.update()
    selector.currentIndexChanged.connect(change)
    body.addWidget(canvas)
    note=QLabel(tr('t seconds · f frame · u progress · v value. Use sin, cos, abs, sqrt, min, max and pi. Existing keys keep their times. Empty curves get up to 64 samples.'))
    note.setWordWrap(True)
    body.addWidget(note)
    formula=QLineEdit()
    formula.setMaxLength(256)
    formula.setPlaceholderText('v + 20 * sin(2 * pi * u)')
    body.addWidget(formula)
    def stage():
        if editor._dirty or not editor.check_current() or editor.key_timeline.gesture_active:
            return
        try:
            editor.keys=bake(editor.keys,editor.evaluated(),editor.duration,editor.window.project.fps,
                             canvas.field,formula.text())
        except (ValueError,ArithmeticError) as exc:
            editor.status.setText(tr_error(exc))
            return
        editor.status.setText(tr('No project changes until Apply.'))
        editor.load_values()
    button=QPushButton(tr('Bake expression to editable keys'))
    button.clicked.connect(stage)
    body.addWidget(button)
    layout.addWidget(card)
    card.hide()
    toggle.toggled.connect(card.setVisible)
