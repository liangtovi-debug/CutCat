"""Functional checks of clip-bound detail, side trims, safety and paint tools."""
from copy import deepcopy
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from lumen.beauty import (BeautySettings, apply_beauty_rgb, ADVANCED_FIELDS, SIDE_FIELDS,
                          SIDE_CONTROLS, DETAIL_FIELDS, BODY_FIELDS, validate_beauty_settings)
from lumen import beauty_brush as brush
from lumen.face_detect import FaceTrackSmoother
from lumen.model import Project, Clip, Editor, Media
from test_beauty_independent_geometry import face


def picture():
    y,x=np.mgrid[0:320,0:320]
    image=np.empty((320,320,3),dtype=np.float32)
    image[...,0]=.63+x/2500+y/2500
    image[...,1]=.47+x/3000+y/3000
    image[...,2]=.36+x/4000+y/4000
    return image


def mark(tool='repair',who=0,x=116,y=181,radius=.08):
    return dict(face=who,tool=tool,radius=radius,strength=1.,points=[brush.local_point(face(),x,y)])


def fixture():
    item=Media('m','fixture.mp4','fixture',10,320,320)
    p=Project(width=320,height=320,fps_num=30,media=[item],
              clips=[Clip('a','m',0,0,0,48),Clip('b','m',0,48,0,48)])
    p.validate()
    return p


@pytest.mark.parametrize('field',SIDE_FIELDS)
@pytest.mark.parametrize('value',[.8,-.8])
def test_local_side_is_independent(field,value):
    image=picture()
    result=apply_beauty_rgb(image,BeautySettings(enabled=True,**{field:value}),faces=(face(),))
    d=np.abs(image-result)
    assert np.isfinite(result).all() and result.min()>=0 and result.max()<=1
    right,left=d[:,:142],d[:,158:]
    affected,other=(left,right) if field.startswith('left_') else (right,left)
    assert affected.max()>.00005 and other.max()<1.e-6
    assert np.array_equal(image,picture())


def test_compensating_one_side_and_no_detection():
    src=picture()
    half=BeautySettings(enabled=True,big_eyes=.7,left_eye_size=-.7)
    single=BeautySettings(enabled=True,right_eye_size=.7)
    np.testing.assert_array_equal(apply_beauty_rgb(src,half,faces=(face(),)),
                                  apply_beauty_rgb(src,single,faces=(face(),)))
    np.testing.assert_array_equal(apply_beauty_rgb(src,single,faces=()),src)
    np.testing.assert_array_equal(apply_beauty_rgb(src,replace(single,master_strength=0),faces=(face(),)),src)


@pytest.mark.parametrize('key',ADVANCED_FIELDS)
def test_parameters_are_validated_roundtrip_and_undo(key):
    for bad in (True,-1.01,1.01,math.inf,math.nan,'0.5',None):
        with pytest.raises(ValueError):
            BeautySettings.from_dict({key:bad})
    if key not in SIDE_FIELDS:
        with pytest.raises(ValueError):
            BeautySettings.from_dict({key:-.1})
    value=-.48 if key in SIDE_FIELDS else .48
    settings=BeautySettings(enabled=True,**{key:value})
    project=fixture()
    editor=Editor(project)
    original=editor.project.to_dict()
    editor.update_clip('a',beauty=settings)
    data=editor.project.to_dict()
    assert data['clips'][0]['beauty'][key]==value
    assert 'beauty' not in data['clips'][1]
    assert Project.from_dict(json.loads(json.dumps(data))).clips[0].beauty==settings
    editor.undo()
    assert editor.project.to_dict()==original
    editor.redo()
    assert editor.project.to_dict()==data


def test_strokes_saved_without_pixel_payload_and_defaults_compatible():
    initial=BeautySettings(enabled=True,whiten=.3).to_dict()
    assert not set(ADVANCED_FIELDS).intersection(initial) and 'retouch_strokes' not in initial
    p=fixture()
    p.clips[0].beauty=BeautySettings(enabled=True,retouch_strokes=[mark()])
    data=p.to_dict()
    copy=Project.from_dict(json.loads(json.dumps(data)))
    assert copy==p and copy.clips[0].beauty.is_active()
    assert set(data['clips'][0]['beauty']['retouch_strokes'][0])=={'face','radius','strength','tool','points'}


@pytest.mark.parametrize('field,bad',[('tool','invalid'),('face',True),('face',17),('points',[]),
    ('points',[[1.,0]]),('points',[[float('nan'),.1]]),('radius',0),('radius',True),
    ('points',[[0.,0.]]*(brush.MAX_POINTS+1)),('strength',-1),('extra','invalid')])
def test_invalid_stroke_data_fails_closed(field,bad):
    stroke=mark()
    stroke[field]=bad
    with pytest.raises(ValueError):
        validate_beauty_settings(BeautySettings(enabled=True,retouch_strokes=[stroke]))
    with pytest.raises(ValueError):
        BeautySettings.from_dict(dict(retouch_strokes=[mark()]*(brush.MAX_STROKES+1)))


@pytest.mark.parametrize('angle',[0.,.32,-.35])
def test_painted_spot_tracks_roll_and_translation(angle):
    src=picture()
    stroke=mark('lighten')
    f=face(181,angle=angle)
    cx,cy=brush.pixel_points(f,stroke)[0]
    inv=brush.local_point(f,cx,cy)
    assert np.allclose(inv,stroke['points'][0],atol=.0001)
    spec=BeautySettings(enabled=True,retouch_strokes=[stroke])
    out=apply_beauty_rgb(src,spec,faces=(f,))
    assert np.mean(out[round(cy),round(cx)]-src[round(cy),round(cx)])>.005
    y,x=np.mgrid[:320,:320]
    far=(x-cx)**2+(y-cy)**2>30**2
    assert not np.any(out[far]!=src[far])
    assert np.array_equal(apply_beauty_rgb(src,spec,faces=(replace(f,index=1),)),src)


def test_stale_tracker_or_missing_face_cannot_receive_brush():
    src=picture()
    settings=BeautySettings(enabled=True,retouch_strokes=[mark('lighten')],oil_control=.7)
    tracker=FaceTrackSmoother()
    apply_beauty_rgb(src,settings,faces=(face(),),tracker=tracker)
    assert np.array_equal(apply_beauty_rgb(src,settings,faces=(),tracker=tracker),src)


@pytest.mark.parametrize('tool',['repair','smooth','shine','lighten','teeth'])
def test_each_brush_has_local_effect_and_protection_wins(tool):
    rgb=picture()
    rgb[180:183,115:118]=(.89,.87,.73)
    stroke=mark(tool)
    full=np.ones((320,320),np.float32)
    masks=dict(protected=np.zeros_like(full),inner_mouth=full,face_neck=full)
    edited=brush.paint(rgb,rgb,[stroke],(face(),),full,masks,1.)
    assert np.max(abs(edited-rgb))>.00001
    assert np.array_equal(edited[:40],rgb[:40])
    result=brush.paint(rgb,rgb,[mark('protect',radius=.15),stroke],(face(),),full,masks,1.)
    np.testing.assert_allclose(result[181,116],rgb[181,116],atol=.003)
    assert np.array_equal(brush.paint(rgb,rgb,[stroke],(),full,masks,1.),rgb)


def test_enamel_guard_rejects_lip_and_tongue_chroma():
    samples=np.float32([[[.90,.88,.73],[.8,.35,.33],[.77,.50,.49],[.28,.25,.17]]])
    weights=brush.enamel(samples)[0]
    assert weights[0]>.9 and not weights[1:].any()
