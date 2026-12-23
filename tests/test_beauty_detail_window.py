"""Compare native-resolution local processing with the full mask evaluator."""
from dataclasses import replace

import numpy as np
import pytest

from lumen import beauty
from lumen.beauty_brush import face_box, local_point
from lumen.face_detect import FaceTrackSmoother
from test_beauty_independent_geometry import face


@pytest.mark.parametrize('brush', [False,True])
def test_original_pixel_crop_tracks_a_moving_person_and_matches_full_frame(monkeypatch,brush):
    rng=np.random.default_rng(92)
    pixels=rng.normal(.57,.06,size=(720,1280,3)).astype(np.float32)
    pixels[...,0]+=.12
    pixels[...,2]-=.08
    poses=[face(650.45+i*8,angle=.12).scaled(1.,1.07) for i in range(3)]
    initial=poses[0]
    strokes=[dict(face=0,tool='lighten',strength=.7,radius=.1,
                  anchor=face_box(initial,pixels.shape),
                  points=[local_point(initial,initial.cx-32,initial.cy+22)])] if brush else []
    cfg=beauty.BeautySettings(enabled=True,retouch_strokes=strokes,
                              **dict.fromkeys(beauty.DETAIL_FIELDS,.85))
    assert beauty._precision_window(cfg,(initial,),1280,720)
    track=FaceTrackSmoother()
    results=[beauty.apply_beauty_rgb(pixels,cfg,faces=(f,),tracker=track) for f in poses]
    monkeypatch.setattr(beauty,'_precision_window',lambda *a:None)
    reference=FaceTrackSmoother()
    for result,f in zip(results,poses):
        expected=beauty.apply_beauty_rgb(pixels,cfg,faces=(f,),tracker=reference)
        assert np.max(np.abs(expected-pixels))>.005
        np.testing.assert_allclose(result,expected,rtol=0,atol=2.e-5)
        np.testing.assert_array_equal(result[450:],pixels[450:])


@pytest.mark.parametrize('flag',['use_feature_mask','use_face_mesh','use_selfie_mask',
                                'smooth','whiten','glow','clarity','even_tone'])
def test_global_filters_or_mask_models_keep_the_original_frame(flag):
    local=beauty.BeautySettings(enabled=True,pore_refine=1.)
    assert beauty._precision_window(local,(face(),),3840,2160)
    assert beauty._precision_window(replace(local,**{flag:True}),(face(),),3840,2160) is None
