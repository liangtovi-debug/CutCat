"""Motion-compensated tests for modification strength, independent of raw motion."""
from dataclasses import replace
import gc
import weakref

import numpy as np
import pytest

from lumen.beauty import BeautySettings, apply_beauty_rgb
from lumen.beauty_detail import DETAIL_FIELDS, apply_detail, begin_detail_frame
from lumen.face_detect import FaceTrackSmoother
from test_beauty_detail import FACE, ZONES, image, moved, sphere


TARGETS = dict(ZONES, oil_control=(129,60), blemish_repair=(81,142), pore_refine=(178,139))


def fixture():
    src = image(310,280)
    sphere(src,129,60,3,(.765,.605,.475))
    sphere(src,81,142,2,(.745,.48,.35))
    src[139,178] += .035
    return src


def process(src, cfg, tracker, weight=.75, face=FACE, masks=None):
    begin_detail_frame(tracker)
    faces = () if face is None else (face,)
    skin = np.full(src.shape[:2], weight, dtype=np.float32) if np.isscalar(weight) else weight
    return apply_detail(src,cfg,faces,skin,masks or {},tracker=tracker)


@pytest.mark.parametrize('field', DETAIL_FIELDS)
def test_alternating_skin_confidence_on_a_translating_face_reduces_jitter(field):
    src = fixture()
    tracker = FaceTrackSmoother()
    cfg = BeautySettings(enabled=True,**{field:.83})
    x,y = TARGETS[field]
    raw, filtered = [], []
    for n in range(9):
        shifted = np.roll(src, 3*n, axis=1)
        face = moved(FACE,dx=3*n)[0]
        weight = .70 if n%2 else .84
        expected=process(shifted,cfg,None,weight,face)
        result=process(shifted,cfg,tracker,weight,face)
        # Correction magnitudes are measured in the moving coordinate system.
        for out, sequence in ((expected,raw),(result,filtered)):
            sequence.append(float(np.max(np.abs(out[y,x+3*n]-shifted[y,x+3*n]))))
        unchanged = np.all(expected==shifted,axis=2)
        np.testing.assert_array_equal(result[unchanged],shifted[unchanged])
        np.testing.assert_array_equal(result[:18], shifted[:18])
        np.testing.assert_array_equal(result[:,270:], shifted[:,270:])
        np.testing.assert_array_equal(result[:,:24], shifted[:,:24])
        np.testing.assert_array_equal(result[-18:], shifted[-18:])
    first = np.mean(np.abs(np.diff(raw)))
    second = np.mean(np.abs(np.diff(filtered)))
    assert first > .0004 and .05*first < second < .65*first
    assert abs(np.mean(raw)-np.mean(filtered)) < first*.25


def test_small_roll_and_translation_register_the_previous_strength():
    t = FaceTrackSmoother()
    src = image(320,320)
    cfg = BeautySettings(enabled=True,cheek_fill=.9)
    gate = np.zeros(src.shape[:2], np.float32)
    gate[139:146,78:85] = .70
    process(src,cfg,t,gate)
    face, transform=moved(FACE,16,4,.2)
    x,y=map(round,transform((81,142)))
    original=process(src,cfg,None,.82,face)
    tracked=process(src,cfg,t,.82,face)
    assert src[y,x,0] < tracked[y,x,0] < original[y,x,0]-.0005
    np.testing.assert_array_equal(tracked[142,81], original[142,81])


@pytest.mark.parametrize('key',['occlusion','accessories','glasses','hair','protected'])
def test_occlusion_clears_covered_measurements_on_reentry(key):
    src=fixture()
    cfg=BeautySettings(enabled=True,cheek_fill=.9)
    t=FaceTrackSmoother()
    process(src,cfg,t,.67)
    overlay=np.zeros(src.shape[:2], np.float32)
    overlay[122:156,66:102]=1.
    obscured=process(src,cfg,t,.76,masks={key:overlay})
    np.testing.assert_array_equal(obscured[overlay>0], src[overlay>0])
    recovered=process(src,cfg,t,.82)
    reference=process(src,cfg,None,.82)
    np.testing.assert_array_equal(recovered[overlay>0],reference[overlay>0])


@pytest.mark.parametrize('reason',['miss','skip','settings','slot','color_cut','jump','edge','disabled'])
def test_breaks_temporal_continuity_when_support_becomes_unreliable(reason):
    src=image(320,320)
    cfg=BeautySettings(enabled=True,cheek_fill=.80)
    t=FaceTrackSmoother()
    face=FACE
    process(src,cfg,t,.7)
    if reason=='miss':
        process(src,cfg,t,face=None)
    elif reason=='skip':
        begin_detail_frame(t)  # caller took an early return on this frame
    elif reason=='settings':
        cfg=replace(cfg,cheek_fill=.74)
    elif reason=='slot':
        face=replace(face,index=3)
    elif reason=='color_cut':
        src[35:130,35:220,0]-=.22
    elif reason=='jump':
        face=moved(face,38,0)[0]
    elif reason=='edge':
        src[143,81]=.2
    else:
        process(src,replace(cfg,enabled=False),t)
    reference=process(src,cfg,None,.81,face)
    result=process(src,cfg,t,.81,face)
    if reason=='edge':
        np.testing.assert_array_equal(result[142,81],reference[142,81])
    else:
        np.testing.assert_array_equal(result,reference)


def test_vanished_defects_and_reversed_corrections_do_not_leave_trails():
    t=FaceTrackSmoother()
    cfg=BeautySettings(enabled=True,pore_refine=.8)
    src=image()
    src[142,81]+=.021
    process(src,cfg,t)
    darker=image()
    darker[142,81]-=.016
    result=process(darker,cfg,t)
    reference=process(darker,cfg,None)
    assert reference[142,81,0] > darker[142,81,0]
    np.testing.assert_array_equal(result[142,81],reference[142,81])
    clean=image()
    np.testing.assert_array_equal(process(clean,cfg,t),clean)


def test_no_rgb_or_tracker_ownership_and_bounded_landmark_grid():
    src=image(830,820)
    face=FACE.scaled(3.,3.)
    t=FaceTrackSmoother()
    cfg=BeautySettings(enabled=True,forehead_fill=.6)
    old=weakref.ref(src)
    process(src,cfg,t,.72,face)
    del src
    gc.collect()
    assert old() is None
    src=image(830,820)
    before=process(src,cfg,None,.82,face)
    result=process(src,cfg,t,.82,face)
    assert np.max(abs(result-before))>.0005
    state=t._cutcat_detail_temporal
    assert state.samples[0].field.nbytes<=256*256*3*4
    reference=weakref.ref(t)
    del t
    gc.collect()
    assert reference() is None


def test_scene_cut_with_identical_mean_color_resets_whole_face():
    cfg=BeautySettings(enabled=True,cheek_fill=.9)
    t=FaceTrackSmoother()
    a,b=image(),image()
    a[50:120,65:205]+=.16
    a[155:225,65:205]-=.16
    b[50:120,65:205]-=.16
    b[155:225,65:205]+=.16
    process(a,cfg,t,.68)
    expected=process(b,cfg,None,.81)
    result=process(b,cfg,t,.81)
    np.testing.assert_array_equal(result,expected)


def test_changed_luminance_is_excluded_locally_but_other_cheek_is_stable():
    src=image()
    cfg=BeautySettings(enabled=True,cheek_fill=.9)
    t=FaceTrackSmoother()
    process(src,cfg,t,.68)
    src[127:158,64:104]+=.065
    result=process(src,cfg,t,.81)
    expected=process(src,cfg,None,.81)
    np.testing.assert_array_equal(result[142,81],expected[142,81])
    assert np.max(abs(result[142,178]-expected[142,178]))>.001


def test_integrated_output_reduces_fluctuating_surround_at_constant_subject():
    # The highlight remains still while adjacent low-contrast skin varies.
    # Compare actual displayed brightness, not just intermediate gain values.
    cfg=BeautySettings(enabled=True,oil_control=.92)
    tracker=FaceTrackSmoother()
    direct, temporal=[], []
    for i in range(9):
        frame=image()
        sphere(frame,129,60,9,frame[0,0]+(.013 if i%2 else 0.))
        sphere(frame,129,60,3,frame[0,0]+.074)
        reference=apply_beauty_rgb(frame,cfg,faces=(FACE,))
        result=apply_beauty_rgb(frame,cfg,faces=(FACE,),tracker=tracker)
        direct.append(reference[60,129,1])
        temporal.append(result[60,129,1])
    assert np.abs(np.diff(direct)).mean() > .001
    assert np.abs(np.diff(temporal)).mean() < .58*np.abs(np.diff(direct)).mean()
    no_face=apply_beauty_rgb(frame,cfg,faces=(),tracker=tracker)
    np.testing.assert_array_equal(no_face,frame)
    sphere(frame,129,60,9,frame[0,0]+.013)
    sphere(frame,129,60,3,frame[0,0]+.074)
    np.testing.assert_array_equal(apply_beauty_rgb(frame,cfg,faces=(FACE,),tracker=tracker),
                                  apply_beauty_rgb(frame,cfg,faces=(FACE,)))
