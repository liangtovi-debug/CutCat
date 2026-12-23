"""Original body shaping, pose validation and exact background conservation."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from lumen import beauty_body as body, portrait_models as models
from lumen.beauty import BeautySettings, apply_beauty_rgb
from lumen.face_detect import DetectedFace


def subject():
    face = DetectedFace(0, 107, 26, 42, 54, (118, 47), (138, 47),
                        (128, 58), (121, 69), (135, 69), .93)
    xy = np.zeros((33, 2), np.float32)
    xy[[0, 2, 5, 9, 10]] = [face.nose, face.right_eye, face.left_eye,
                             face.right_mouth, face.left_mouth]
    xy[[11, 12, 23, 24]] = [(83, 108), (173, 108), (98, 212), (158, 212)]
    xy[[25, 26, 27, 28]] = [(106, 282), (150, 282), (104, 365), (152, 365)]
    quality = np.full(33, .97, np.float32)
    mask = np.zeros((400, 256), np.float32)
    cv2.ellipse(mask, (128, 56), (29, 37), 0, 0, 360, 1., -1)
    cv2.rectangle(mask, (116, 75), (140, 125), 1., -1)
    cv2.rectangle(mask, (75, 100), (181, 136), 1., -1)
    cv2.rectangle(mask, (94, 116), (162, 229), 1., -1)
    for center in (105, 151):
        cv2.rectangle(mask, (center-16, 206), (center+16, 378), 1., -1)
    y,x = np.mgrid[:400, :256].astype(np.float32)
    # Two coordinate ramps reveal the exact inverse map; the third channel
    # covers inside and outside with a high-contrast calibration grid.
    rgb = np.stack((x/256, y/400, ((x % 13 < 2) | (y % 11 < 2)).astype(np.float32)), axis=-1)
    return rgb, face, xy, mask, quality


@pytest.fixture
def posed(monkeypatch):
    rgb, face, xy, mask, quality = subject()
    def pose(image, *, with_visibility=False):
        return (xy, mask, quality) if with_visibility else (xy, mask)
    monkeypatch.setattr(models, 'estimate_pose', pose)
    return rgb, face, xy, mask, quality


def settings(**values):
    return BeautySettings(enabled=True, **values)


@pytest.mark.parametrize('name', body._FIELDS)
def test_controls_are_independent_and_protect_face_floor_and_background(posed,name):
    rgb, face, _, mask, _ = posed
    original = rgb.copy()
    result = body.apply_body(rgb, settings(**{name:1.}), (face,))
    assert result.shape == rgb.shape and result.dtype == np.float32
    assert np.isfinite(result).all() and 0 <= result.min() < result.max() <= 1.
    assert np.count_nonzero(result != rgb) > 300
    np.testing.assert_array_equal(rgb, original)
    np.testing.assert_array_equal(result[:90], rgb[:90])
    np.testing.assert_array_equal(result[365:], rgb[365:])
    np.testing.assert_array_equal(result[mask == 0], rgb[mask == 0])
    if name == 'body_slim':
        assert result[178, 103, 0] < rgb[178, 103, 0]
        assert result[178, 153, 0] > rgb[178, 153, 0]
        np.testing.assert_array_equal(result[...,1], rgb[...,1])
    else:
        np.testing.assert_array_equal(result[...,0], rgb[...,0])
        if name == 'leg_length':
            lift = 400*(result[...,1]-rgb[...,1])
            assert 0 < lift[282,106] < lift[212,106] < 11
            assert not np.any(lift[:142])
        elif name == 'shoulder_shape':
            assert result[108, 83, 1] > rgb[108, 83, 1]
            assert result[108, 173, 1] > rgb[108, 173, 1]
            assert result[108, 128, 1] == rgb[108, 128, 1]
        elif name == 'neck_length':
            assert result[108, 128, 1] < rgb[108, 128, 1]
            np.testing.assert_array_equal(result[165:], rgb[165:])


@pytest.mark.parametrize('name', body._FIELDS)
def test_master_strength_scales_once_including_model_entry(posed,name):
    rgb, face, *_ = posed
    a = body.apply_body(rgb, settings(master_strength=.5, **{name:1.}), (face,))
    b = body.apply_body(rgb, settings(**{name:.5}), (face,))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(apply_beauty_rgb(rgb,settings(**{name:.5}),faces=(face,)), b)


def test_one_pose_and_one_combined_map_per_row_protect_soft_background(posed, monkeypatch):
    rgb, face, xy, mask, confidence = posed
    mask[135:180, 99:107] = .45
    calls, rows = [], []
    remap = cv2.remap
    def track(*args, **kwargs):
        rows.append(args[1].shape[0])
        return remap(*args, **kwargs)
    def pose(*args, **kwargs):
        calls.append(kwargs)
        return xy, mask, confidence
    monkeypatch.setattr(models, 'estimate_pose', pose)
    monkeypatch.setattr(cv2, 'remap', track)
    rgb.setflags(write=False)
    result = body.apply_body(rgb,settings(**dict.fromkeys(body._FIELDS,1.)),(face,))
    assert calls == [{'with_visibility': True}]
    assert sum(rows) <= rgb.shape[0] and max(rows) <= 128
    np.testing.assert_array_equal(result[mask<=.5],rgb[mask<=.5])
    np.testing.assert_array_equal(result[:90],rgb[:90])
    assert np.any(result[100:350]!=rgb[100:350])


@pytest.mark.parametrize('fault', ['silent','disabled','zero','multi','wrong_target','missing_target','old_only'])
def test_bypass_does_not_start_an_extra_network(monkeypatch,fault):
    rgb, face, *_ = subject()
    opts = settings(body_slim=1.)
    faces = (face,)
    if fault == 'silent':
        opts.master_strength=0.
    elif fault == 'disabled':
        opts.enabled=False
    elif fault == 'zero':
        opts.body_slim=0.
    elif fault == 'multi':
        faces = face,replace(face,index=1,x=10)
    elif fault == 'wrong_target':
        opts.target_face_index=1
    elif fault == 'missing_target':
        opts.target_face_index=0
        faces=()
    else:
        opts=settings(waist_slim=.9)
    monkeypatch.setattr(models, 'estimate_pose', lambda *a,**k:pytest.fail('unexpected pose call'))
    np.testing.assert_array_equal(body.apply_body(rgb,opts,faces),rgb)


@pytest.mark.parametrize('fault', [
    'low_shoulder','bad_hip','missing_mask','occluded','outside','two_subjects','head_clipped',
    'flipped','empty','ambiguous','loss','low_face','distant_face','low_nose','missing_model'])
def test_untrusted_pose_does_not_deform_the_image(posed,monkeypatch,fault):
    rgb, face, xy, mask, quality = posed
    if fault=='low_shoulder':
        quality[11]=.3
    elif fault=='bad_hip':
        xy[24,0]=np.nan
    elif fault=='missing_mask':
        mask[13,4]=np.nan
    elif fault=='occluded':
        mask[139:180,:]=0.
    elif fault=='outside':
        xy[11,0]=-10
    elif fault=='two_subjects':
        mask[50:360,210:245]=1.
    elif fault=='head_clipped':
        face=replace(face,y=-5)
    elif fault=='flipped':
        xy[[23,24]]=xy[[24,23]]
    elif fault=='empty':
        mask[:]=0.
    elif fault=='ambiguous':
        mask[:]=1.
    elif fault=='loss':
        monkeypatch.setattr(models, 'estimate_pose', lambda *a,**k:None)
    elif fault=='low_face':
        face=replace(face,score=.32)
    elif fault=='distant_face':
        face=replace(face,x=20)
    elif fault=='low_nose':
        quality[0]=.33
    else:
        def missing(*a,**k):
            raise ValueError('Import the matching portrait model in Beauty.')
        monkeypatch.setattr(models,'estimate_pose',missing)
    result=body.apply_body(rgb,settings(**dict.fromkeys(body._FIELDS,1.)),(face,))
    np.testing.assert_array_equal(result,rgb)


@pytest.mark.parametrize('fault',['crossed','seated','ankles','feet','partial'])
def test_leg_length_needs_two_fully_visible_supported_legs(posed,fault):
    rgb,face,xy,mask,q=posed
    if fault=='crossed':
        xy[[27,28]]=xy[[28,27]]
    elif fault=='seated':
        xy[25,1]=210
    elif fault=='ankles':
        q[28]=.3
    elif fault=='feet':
        mask[285:]=0.
    else:
        xy[27,1]=399
    np.testing.assert_array_equal(body.apply_body(rgb,settings(leg_length=1.),(face,)),rgb)
    other=body.apply_body(rgb,settings(body_slim=.8,leg_length=.8),(face,))
    np.testing.assert_array_equal(other,body.apply_body(rgb,settings(body_slim=.8),(face,)))


def test_body_visibility_api_keeps_existing_waist_result(monkeypatch):
    points = np.zeros((39,5),np.float32)
    points[:,3:5] = 4.
    points[26,3]=-4
    monkeypatch.setattr(models,'_predict',lambda *args:(
        points,np.array([.89]),np.zeros((256,256),np.float32),None,None))
    image=np.zeros((71,63,3),np.float32)
    x, mask = models.estimate_pose(image)
    y, matte, q = models.estimate_pose(image,with_visibility=True)
    np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(mask,matte)
    assert len(q)==33 and q[26]<.03 and q[11]==pytest.approx(.89)


def test_shrink_moves_an_actual_silhouette_without_bending_its_surroundings(posed):
    rgb,face,_,mask,_=posed
    image=rgb.copy()
    image[...,2]=mask
    result=body.apply_body(image,settings(body_slim=1.),(face,))
    source_width=np.count_nonzero(image[178,:,2]>.5)
    new_width=np.count_nonzero(result[178,:,2]>.5)
    assert source_width-11 < new_width < source_width-2
    np.testing.assert_array_equal(result[mask==0],image[mask==0])


def test_hands_crossing_the_waist_are_anchored(posed):
    rgb,face,xy,*_=posed
    xy[13]=[95,148]
    xy[15]=[111,180]
    result=body.apply_body(rgb,settings(body_slim=1.,leg_length=.9),(face,))
    np.testing.assert_array_equal(result[175:185,107:115],rgb[175:185,107:115])
    assert np.any(result[166:186,144:158]!=rgb[166:186,144:158])


def test_tiny_full_body_without_a_detected_face_needs_a_complete_pose_head(posed):
    rgb,_,xy,mask,quality=posed
    opts=settings(body_slim=.8)
    result=body.apply_body(rgb,opts,())
    assert np.any(result!=rgb)
    np.testing.assert_array_equal(result[:90],rgb[:90])
    quality[2]=.8
    np.testing.assert_array_equal(body.apply_body(rgb,opts,()),rgb)


def test_borderline_leg_detection_uses_a_gentle_strength_ramp(posed):
    rgb,face,_,_,quality=posed
    opts=settings(leg_length=1.)
    full=body.apply_body(rgb,opts,(face,))
    quality[25]=.655
    partial=body.apply_body(rgb,opts,(face,))
    assert .4 < ((partial[212,106,1]-rgb[212,106,1])/
                 (full[212,106,1]-rgb[212,106,1])) < .6


def test_small_disconnected_foreground_island_stays_static(posed):
    rgb,face,_,mask,_=posed
    mask[171:183,84:91]=1.
    result=body.apply_body(rgb,settings(body_slim=1.),(face,))
    assert np.any(result[166:186,99:122]!=rgb[166:186,99:122])
    np.testing.assert_array_equal(result[171:183,84:91],rgb[171:183,84:91])


def test_continuous_body_filters_relative_jitter_without_altering_stills(posed):
    from lumen.face_detect import FaceTrackSmoother
    rgb,face,xy,_,_=posed
    tracker=FaceTrackSmoother()
    opts=settings(body_slim=.85,neck_length=.8,shoulder_shape=.8,leg_length=.75)
    original=xy.copy()
    plain,stable=[],[]
    for delta in [-2.,2.]*5:
        xy[:]=original
        xy[[11,12],1]+=delta
        xy[[23,24],0]+=delta
        xy[[25,26],0]-=delta
        raw=body.apply_body(rgb,opts,(face,))
        sequential=body.apply_body(rgb,opts,(face,),tracker=tracker)
        if not plain:
            np.testing.assert_array_equal(raw,sequential)
        plain.append(raw[...,0:2])
        stable.append(sequential[...,0:2])
        np.testing.assert_array_equal(body.apply_body(rgb,opts,(face,)),raw)
    def wobble(images):
        return np.mean(np.abs(np.diff(images,axis=0)))
    assert wobble(stable) < .73*wobble(plain)
    assert np.linalg.norm(tracker._cutcat_body.torso-xy[body._TORSO])>0


def test_beauty_entry_passes_its_continuous_tracker_to_body_edit(posed):
    from lumen.face_detect import FaceTrackSmoother
    rgb,face,xy,_,_=posed
    tracker=FaceTrackSmoother()
    opts=settings(body_slim=.9,leg_length=.7)
    apply_beauty_rgb(rgb,opts,faces=(face,),tracker=tracker)
    previous=tracker._cutcat_body
    xy[[23,24],0]+=2.
    apply_beauty_rgb(rgb,opts,faces=(face,),tracker=tracker)
    assert tracker._cutcat_body is not previous
    assert np.linalg.norm(tracker._cutcat_body.torso-xy[body._TORSO])>.1


def test_rigid_translation_is_not_delayed_and_face_state_is_untouched(posed):
    from lumen.face_detect import FaceTrackSmoother
    rgb,face,xy,mask,_=posed
    tracker=FaceTrackSmoother()
    tracker.update((face,))
    tracker.stabilize_mesh(0,np.zeros((478,2),np.float32))
    before=tracker._meshes[0].copy()
    opts=settings(body_slim=1.,leg_length=.8)
    body.apply_body(rgb,opts,(face,),tracker)
    xy[:,0]+=6.
    mask[:]=np.roll(mask,6,axis=1)
    shifted=np.roll(rgb,6,axis=1)
    moved=(replace(face,x=face.x+6),)
    expected=body.apply_body(shifted,opts,moved)
    emitted=body.apply_body(shifted,opts,moved,tracker)
    np.testing.assert_array_equal(emitted,expected)
    np.testing.assert_array_equal(tracker._meshes[0],before)
    assert tracker._prev==[face] and tracker._missed==0


@pytest.mark.parametrize('event',['lost','multiple','weak','missing','disabled','offscreen'])
def test_unusable_frame_forgets_body_history_immediately(posed,monkeypatch,event):
    from lumen.face_detect import FaceTrackSmoother
    rgb,face,xy,mask,quality=posed
    tracker=FaceTrackSmoother()
    opts=settings(body_slim=1.)
    body.apply_body(rgb,opts,(face,),tracker)
    assert tracker._cutcat_body is not None
    with monkeypatch.context() as patch:
        if event=='lost':
            # A pose-only shot may still have a valid single-frame edit.
            body.apply_body(rgb,opts,(),tracker)
        elif event=='multiple':
            body.apply_body(rgb,opts,(face,replace(face,index=1)),tracker)
        elif event=='weak':
            quality[11]=.2
            body.apply_body(rgb,opts,(face,),tracker)
            quality[11]=.97
        elif event=='missing':
            patch.setattr(models,'estimate_pose',lambda *a,**k:None)
            body.apply_body(rgb,opts,(face,),tracker)
        elif event=='disabled':
            body.apply_body(rgb,replace(opts,enabled=False),(face,),tracker)
        else:
            body.apply_body(rgb,opts,(replace(face,x=-2.),),tracker)
    assert tracker._cutcat_body is None
    xy[[23,24],0]+=3.
    np.testing.assert_array_equal(body.apply_body(rgb,opts,(face,),tracker),
                                  body.apply_body(rgb,opts,(face,)))


@pytest.mark.parametrize('event',['cut','subject_cut','identity','strength','new_tracker'])
def test_camera_cut_or_new_subject_does_not_transfer_previous_shape(posed,event):
    from lumen.face_detect import FaceTrackSmoother
    rgb,face,xy,mask,_=posed
    tracker=FaceTrackSmoother()
    opts=settings(body_slim=1.,leg_length=1.)
    body.apply_body(rgb,opts,(face,),tracker)
    xy[[23,24],0]+=3.
    if event=='cut':
        rgb=rgb*.08
    elif event=='subject_cut':
        rgb[100:220,100:170]=.02
    elif event=='identity':
        face=replace(face,index=1)
    elif event=='strength':
        opts.master_strength=.7
    else:
        tracker=FaceTrackSmoother()
    result=body.apply_body(rgb,opts,(face,),tracker)
    np.testing.assert_array_equal(result,body.apply_body(rgb,opts,(face,)))
    np.testing.assert_array_equal(tracker._cutcat_body.torso,xy[body._TORSO])


def test_never_propagate_legs_or_previous_background_after_occlusion(posed):
    from lumen.face_detect import FaceTrackSmoother
    rgb,face,xy,mask,quality=posed
    tracker=FaceTrackSmoother()
    opts=settings(body_slim=1.,leg_length=1.,neck_length=1.)
    body.apply_body(rgb,opts,(face,),tracker)
    quality[27]=.1
    mask[152:181,95:105]=0.
    face=replace(face,h=face.h+10)
    result=body.apply_body(rgb,opts,(face,),tracker)
    assert tracker._cutcat_body.legs is None
    np.testing.assert_array_equal(result[mask==0],rgb[mask==0])
    np.testing.assert_array_equal(result[:90],rgb[:90])
    np.testing.assert_array_equal(result[260:],rgb[260:])
