"""Face-relative strokes must not follow stale left-to-right detection numbers."""
from dataclasses import replace
from copy import deepcopy

import numpy as np
import pytest

from lumen.beauty import BeautySettings, apply_beauty_rgb
from lumen.beauty_brush import bind_strokes, face_box, local_point
from lumen.face_detect import FaceTrackSmoother
from test_beauty_independent_geometry import face


def dab(target, image, tool='lighten'):
    return dict(tool=tool,face=target.index,anchor=face_box(target,image.shape),
                points=[local_point(target,target.cx-34,181)],strength=1.,radius=.1)


@pytest.mark.parametrize('target',[-1,0,1])
def test_brush_binds_to_marked_subject_on_a_still_and_during_export(target):
    image=np.full((320,430,3),(.69,.53,.4),np.float32)
    a,b=face(100,0),face(300,1)
    alone=replace(b,index=0)
    setting=BeautySettings(enabled=True, target_face_index=target,
                           retouch_strokes=[dab(b if target==1 else alone,image)])
    saved=deepcopy(setting.to_dict())
    setting=BeautySettings.from_dict(saved)
    tracker=FaceTrackSmoother()
    for faces in [(a,b),(alone,)]:
        output=apply_beauty_rgb(image,setting,faces=faces,tracker=tracker)
        assert np.max(abs(output[181,266]-image[181,266]))>.01
        np.testing.assert_array_equal(output[:,:190],image[:,:190])
    still=apply_beauty_rgb(image,setting,faces=(alone,))
    np.testing.assert_allclose(output,still,atol=1e-6)
    np.testing.assert_array_equal(image,apply_beauty_rgb(image,setting,faces=(a,),tracker=tracker))
    assert saved==setting.to_dict()


def test_ambiguous_anchor_or_missing_detections_skip_and_resize_is_invariant():
    src=np.full((320,430,3),(.69,.53,.4),np.float32)
    subject=face(250,1)
    mark=dab(subject,src)
    assert bind_strokes([mark],(face(222,0),face(278,1)),src.shape)==[]
    assert bind_strokes([mark],(),src.shape)==[]
    mapped=bind_strokes([mark],(replace(subject,index=0).scaled(2,2),),(640,860))
    assert mapped[0]['face']==0 and 'anchor' not in mapped[0]
    assert mark['face']==1 and 'anchor' in mark


@pytest.mark.parametrize('invalid',[[.5,.5,0,.5],[-2,.5,.5,.5],[.1,.2],[1.,1.,True,1.],
                                    [.4,float('nan'),.1,.1],None])
def test_reject_invalid_box(invalid):
    mark=dab(face(),np.empty((320,320,3)))
    with pytest.raises(ValueError):
        BeautySettings.from_dict({'retouch_strokes':[dict(mark,anchor=invalid)]})


def test_full_strength_guard_includes_final_semantic_tint(monkeypatch):
    from lumen import semantic_portrait
    src=np.full((320,320,3),(.69,.53,.4),np.float32)
    monkeypatch.setattr(semantic_portrait,'selfie',lambda rgb: np.ones((16,16,6),np.float32))
    monkeypatch.setattr(semantic_portrait,'region_weight',lambda scores,shape: np.ones(shape[:2],np.float32))
    monkeypatch.setattr(semantic_portrait,'apply_tint',lambda image,*args: image*.8)
    settings=BeautySettings(enabled=True,retouch_strokes=[dab(face(),src,'protect')],
                            whiten=.65,use_selfie_mask=True,tint_mix=.8,tint_region='face_skin')
    result=apply_beauty_rgb(src,settings,faces=(face(),))
    np.testing.assert_allclose(src[181,116],result[181,116],atol=1e-6)
    assert np.max(np.abs(src[181,185]-result[181,185]))>.01
