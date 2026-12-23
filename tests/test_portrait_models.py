"""Optional MediaPipe assets. Synthetic inputs only, no model downloads."""
from dataclasses import replace

import numpy as np
import pytest

from lumen import portrait_models as models
from lumen.beauty import BeautySettings, apply_beauty_rgb
from lumen.face_detect import FaceTrackSmoother
from lumen.model import Clip, Editor, Project, Media
from test_beauty_independent_geometry import face
from test_ui import app, window, populate


@pytest.mark.parametrize('kind', ['body','face'])
def test_wrong_hash_never_reaches_dnn_or_overwrites_a_local_model(kind,tmp_path,monkeypatch):
    monkeypatch.setattr(models,'model_root',lambda:tmp_path)
    target=tmp_path/models.MODELS[kind][0]
    target.write_bytes(b'previous file')
    source=tmp_path/'bad'
    source.write_bytes(b'0'*models.MODELS[kind][1])
    monkeypatch.setattr(models,'_predict',lambda *_:pytest.fail('invalid network'))
    with pytest.raises(ValueError,match='checksum'):
        models.install(kind,source)
    assert target.read_bytes()==b'previous file'


def test_mesh_regions_stay_inside_target_and_iris_is_separate():
    points=np.full((478,2), 20.,np.float32)
    points[[469,470,471,472]]=[[8,10],[10,8],[12,10],[10,12]]
    points[[78,82,13,312,308,317,14,87]]=[[30,30],[33,29],[35,29],[37,29],[40,30],[37,32],[35,32],[33,32]]
    masks={'eyes':np.zeros((64,64),np.float32)}
    models.mesh_masks(masks,[points])
    assert masks['iris'][10,10]>.95 and masks['iris'][30,35]==0.
    assert masks['inner_mouth'][30,35]>.8 and masks['inner_mouth'][10,10]==0.
    assert all(np.max(mask[50:])==0. for mask in masks.values())


def test_mesh_low_confidence_does_not_retouch_unrelated_pixels(monkeypatch):
    rgb=np.random.default_rng(10).random((320,320,3),dtype=np.float32)
    monkeypatch.setattr(models,'_predict',lambda *_:(np.ones((1,1434)),np.array([-3.]),None))
    settings=BeautySettings(enabled=True,use_face_mesh=True,eye_pupil=1.)
    assert np.array_equal(apply_beauty_rgb(rgb,settings,faces=(face(),)),rgb)
    with pytest.raises(ValueError):
        BeautySettings.from_dict({'waist_slim':1.2})


def test_dense_mesh_smoothing_keeps_translation_and_damps_individual_jitter():
    mesh=np.zeros((478,2),np.float32)
    mesh[473]=[46.,0.]
    tracker=FaceTrackSmoother(alpha=.5)
    tracker.stabilize_mesh(0,mesh)
    moved=mesh+[3,1]
    moved[20,1]+=2.
    out=tracker.stabilize_mesh(0,moved)
    np.testing.assert_equal(out[468], [3.,1.])
    np.testing.assert_equal(out[20], [3.,2.])


def test_one_person_waist_displacement_respects_pose_and_body_matte(monkeypatch):
    y,x=np.mgrid[:200,:200].astype(np.float32)
    rgb=np.stack([x/200,y/200,x*0+.4],axis=-1)
    coords=np.zeros((33,2),np.float32)
    coords[[11,12,23,24]]=[[65,40],[135,40],[76,140],[124,140]]
    mask=(np.abs(x-100)<35).astype(np.float32)
    monkeypatch.setattr(models,'estimate_pose',lambda _: (coords,mask))
    result=models.slim_waist(rgb,1.)
    assert result[112,80,0]<rgb[112,80,0] and result[112,120,0]>rgb[112,120,0]
    assert np.array_equal(result[:65],rgb[:65])
    assert np.array_equal(result[mask==0],rgb[mask==0])
    opts=BeautySettings(enabled=True,waist_slim=1.)
    assert np.array_equal(apply_beauty_rgb(rgb,opts,faces=(face(),face(180,1))),rgb)
    monkeypatch.setattr(models,'estimate_pose',lambda _:None)
    assert np.array_equal(models.slim_waist(rgb,1.),rgb)


def test_optional_controls_persist_and_are_undoable_without_model_paths():
    p=Project(media=[Media('m','m.mov','m',1.,20,20)],clips=[Clip('c','m',0,0,0,30)])
    e=Editor(p)
    settings=BeautySettings(enabled=True,use_face_mesh=True,waist_slim=.6)
    e.update_clip('c',beauty=settings)
    assert Project.from_dict(p.to_dict()).clips[0].beauty==settings
    e.undo()
    assert e._clip('c').beauty.is_default()
    e.redo()
    assert e._clip('c').beauty==settings


def test_ui_import_toggles_only_verified_controls(window,tmp_path,monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    populate(window,tmp_path)
    window._portrait_assets.clear()
    window.refresh_beauty_controls()
    assert not window.mesh_enabled.isEnabled() and not window.waist_slider.isEnabled()
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a:('fixture.task',''))
    seen=[]
    monkeypatch.setattr(models,'install',lambda kind,path:seen.append(kind))
    window.load_mesh.click()
    window.mesh_enabled.click()
    assert window.selected_clip().beauty.use_face_mesh
    window.load_pose.click()
    assert seen==['face','body'] and window.waist_slider.isEnabled()
    window.waist_slider.committed.emit(.45)
    assert window.selected_clip().beauty.waist_slim==.45
    window.undo()
    assert window.selected_clip().beauty.waist_slim==0.
