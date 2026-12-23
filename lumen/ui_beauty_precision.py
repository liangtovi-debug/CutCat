"""Advanced portrait settings. They are part of the same clip edit as the base controls."""
from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout, QSizePolicy
from .i18n import tr
from .i18n_widgets import QComboBox, QCheckBox, QPushButton, QLabel, QWidget
from .beauty import DETAIL_FIELDS, BODY_FIELDS, SIDE_CONTROLS, SIDE_FIELDS
from .color_widgets import ResolveSliderBar

_TITLES = {
    'oil_control': 'Reduce shine',
    'blemish_repair': 'Blemish repair',
    'pore_refine': 'Refine pores',
    'eye_bags': 'Soften eye bags',
    'tear_trough': 'Soften tear troughs',
    'smile_lines': 'Soften smile lines',
    'forehead_fill': 'Forehead light',
    'cheek_fill': 'Cheek light',
    'chin_fill': 'Chin light',
    'eye_socket_fill': 'Eye socket light',
    'eye_size': 'Eye size',
    'eye_height': 'Eye opening',
    'eye_length': 'Eye length',
    'brow_lift': 'Brow lift',
    'cheek_slim': 'Cheekbone width',
    'jaw_slim': 'Jaw width',
    'mouth_lift': 'Mouth corner',
    'body_slim': 'Body slimming',
    'leg_length': 'Leg length',
    'shoulder_shape': 'Shoulder line',
    'neck_length': 'Neck length',
    'teeth_guard': 'Protect lips and tongue',
}

_PAGES = (
    ('Skin repair', DETAIL_FIELDS[:6]+('teeth_guard',), 'Shine, blemishes and pores have separate controls. Lip protection works with teeth whitening.'),
    ('Light sculpting', DETAIL_FIELDS[6:], 'Lift local shadows without changing face shape.'),
    ('Side adjustments', SIDE_CONTROLS, 'Left and right refer to the person before mirroring. Center each slider to remove its offset.'),
    ('Body shaping', BODY_FIELDS, 'Import a pose model first. Use one upright subject with visible shoulders and hips. Leg length requires both knees and ankles in view.'),
)


def _compact(widget):
    widget.setMinimumWidth(0)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
    return widget


class PrecisionPanel(QWidget):
    def __init__(self,editor):
        super().__init__()
        self.editor=editor
        self.sliders={}
        self.values={}
        self.labels={}
        self.sections=[]
        box=QVBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        heading=QHBoxLayout()
        self.toggle=QCheckBox(tr('Detailed retouching'))
        self.toggle.setObjectName('beautyPrecisionToggle')
        heading.addWidget(_compact(self.toggle),3)
        self.brush=QPushButton(tr('Retouch brush'))
        self.brush.setObjectName('beautyBrush')
        self.brush.clicked.connect(self.open_brush)
        heading.addWidget(_compact(self.brush),2)
        box.addLayout(heading)
        self.content=QWidget()
        self.content.hide()
        self.toggle.toggled.connect(self.content.setVisible)
        box.addWidget(self.content)
        body=QVBoxLayout(self.content)
        body.setContentsMargins(3,0,3,4)
        nav=QHBoxLayout()
        self.choice=QComboBox()
        self.choice.setObjectName('beautyDetailGroup')
        self.choice.setAccessibleName(tr('Retouching group'))
        nav.addWidget(_compact(self.choice),3)
        self.reset=QPushButton(tr('Reset section'))
        self.reset.clicked.connect(self.reset_section)
        nav.addWidget(_compact(self.reset),2)
        body.addLayout(nav)
        for title,keys,help_text in _PAGES:
            self.choice.addItem(tr(title))
            panel=QWidget()
            form=QVBoxLayout(panel)
            form.setContentsMargins(1,0,1,0)
            form.setSpacing(5)
            hint=QLabel(tr(help_text))
            hint.setObjectName('sectionHint')
            hint.setWordWrap(True)
            form.addWidget(hint)
            if keys==SIDE_CONTROLS:
                for key in keys:
                    row=QHBoxLayout()
                    for side in ('left','right'):
                        col=QVBoxLayout()
                        self._slider(col,side+'_'+key,key,side)
                        row.addLayout(col,1)
                    form.addLayout(row)
            else:
                for key in keys:
                    self._slider(form,key,key)
            self.sections.append(panel)
            body.addWidget(panel)
        self.choice.currentIndexChanged.connect(self._section)
        self._section(0)

    def _section(self,index):
        for i,widget in enumerate(self.sections):
            widget.setVisible(i==index)

    def _title(self,key,side):
        name=tr(_TITLES[key])
        if side=='left':
            return tr('Left · {name}',name=name)
        if side=='right':
            return tr('Right · {name}',name=name)
        return name

    def _slider(self,layout,key,title,side=None):
        row=QHBoxLayout()
        caption=QLabel(self._title(title,side))
        self.labels[key]=(caption,title,side)
        caption.setMinimumWidth(0)
        caption.setWordWrap(True)
        caption.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        value=QLabel('0%')
        value.setObjectName('sectionHint')
        value.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(caption,1)
        row.addWidget(value)
        layout.addLayout(row)
        slider=ResolveSliderBar(-1. if side else 0.,1.,0.,step=.01,accent='#53bfad')
        slider.setObjectName('beautyDetail_'+key)
        slider.setAccessibleName(self._title(title,side))
        slider.setToolTip(tr('Double-click to reset to 0%'))
        slider.previewed.connect(lambda v,n=key:self._preview(n,v))
        slider.committed.connect(lambda v,n=key:self.editor._on_beauty_slider_committed(n,v))
        self.sliders[key]=slider
        self.values[key]=value
        layout.addWidget(slider)

    def _preview(self,key,value):
        self.values[key].setText(f'{round(value*100)}%')
        self.editor._on_beauty_slider_previewed(key,value)

    def refresh(self,settings,editable):
        self.brush.setEnabled(editable)
        count=len(settings.retouch_strokes)
        self.brush.setText(tr('Brush · {count}',count=count) if count else tr('Retouch brush'))
        self.reset.setEnabled(editable)
        for key,slider in self.sliders.items():
            v=getattr(settings,key)
            available=key not in BODY_FIELDS or 'body' in self.editor._portrait_assets or v!=0
            slider.setEnabled(editable and available)
            slider.set_value(v)
            self.values[key].setText(f'{round(100*v)}%')

    def retranslate(self):
        for key,(caption,title,side) in self.labels.items():
            caption.setText(self._title(title,side))
            self.sliders[key].setAccessibleName(self._title(title,side))

    def reset_section(self):
        clip=self.editor._selected_beauty_clip()
        if not self.editor._beauty_edit_allowed(clip):
            return
        spec=deepcopy(clip.beauty)
        keys=_PAGES[self.choice.currentIndex()][1]
        for key in SIDE_FIELDS if keys==SIDE_CONTROLS else keys:
            setattr(spec,key,0.)
        if spec!=clip.beauty:
            self.editor._commit_beauty_settings(spec,tr('Portrait beauty updated.'))

    def open_brush(self):
        from .ui_beauty_brush import open_brush
        open_brush(self.editor)
