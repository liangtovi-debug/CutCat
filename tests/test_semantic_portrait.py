"""Semantic mask, model trust and editor lifecycle tests, offline fixtures only."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lumen import portrait_models, semantic_portrait as semantic
from lumen.beauty import BeautySettings, apply_beauty_rgb
from lumen.model import Project
from test_beauty_independent_geometry import face
from test_ui import app, window, populate


@pytest.mark.parametrize('region', semantic.REGIONS)
def test_tint_changes_only_the_selected_class(monkeypatch, region):
    p = np.eye(6, dtype=np.float32)[np.repeat(np.arange(6),12)][None].repeat(60,axis=0)
    monkeypatch.setattr(semantic, 'selfie', lambda rgb:p)
    rgb = np.full((60,72,3), .5, np.float32)
    st = BeautySettings(enabled=True,use_selfie_mask=True,tint_region=region,tint_mix=.8,tint_rgb='#e04080')
    out = apply_beauty_rgb(rgb,st,faces=())
    active = p[...,semantic.REGIONS.index(region)]>0.
    assert np.array_equal(out[~active],rgb[~active])
    assert np.min(out[active,0] - rgb[active,0]) > .1
    assert np.array_equal(apply_beauty_rgb(rgb,replace(st,tint_mix=0.),faces=()),rgb)


def test_skin_edits_protect_hair_clothes_and_background(monkeypatch):
    p = np.eye(6,dtype=np.float32)[np.repeat(np.arange(6),50)][None].repeat(300,axis=0)
    monkeypatch.setattr(semantic,'selfie',lambda rgb:p)
    src = np.empty((300,300,3),np.float32)
    src[:]=[.72,.58,.44]
    opts=BeautySettings(enabled=True,use_selfie_mask=True,whiten=.7,relight=.7,contour=.6)
    out=apply_beauty_rgb(src,opts,faces=(face(),))
    skin=(p[...,2]+p[...,3])>.5
    assert np.array_equal(out[~skin],src[~skin])
    assert np.mean(np.abs(out[skin]-src[skin]))>.03


def test_face_parser_uses_the_teeth_class_and_skips_all_other_classes(monkeypatch):
    src=np.full((300,300,3),.65,np.float32)
    logits=np.zeros((1,8,512,512),np.float32)
    logits[:,1]=5.
    logits[:,7,200:260,200:260]=20.
    def predict(kind,blob):
        assert kind=='features' and blob.shape==(1,3,512,512)
        return [logits]
    monkeypatch.setattr(portrait_models,'_predict',predict)
    opts=BeautySettings(enabled=True,use_feature_mask=True,whiten_teeth=.8)
    out=apply_beauty_rgb(src,opts,faces=(face(),))
    assert out[145,145,2]>src[145,145,2]
    assert np.array_equal(src[180:],out[180:])
    logits[:,7]=0.
    assert np.array_equal(src,apply_beauty_rgb(src,opts,faces=(face(),)))


def test_model_and_interpreter_require_explicit_trust(tmp_path,monkeypatch):
    monkeypatch.setattr(portrait_models,'model_root',lambda:tmp_path)
    monkeypatch.setattr(semantic,'_runtime',None)
    monkeypatch.setattr(semantic.media_process,'Popen',lambda *a,**k:pytest.fail('unapproved executable'))
    with pytest.raises(ValueError,match='LiteRT'):
        semantic.selfie(np.zeros((64,64,3),np.float32))
    with pytest.raises(ValueError,match='trusted'):
        semantic.choose_runtime(tmp_path/'unknown.exe')
    for kind in ('selfie','features'):
        file=tmp_path/(kind+'.invalid')
        file.write_bytes(b'corrupted')
        with pytest.raises(ValueError):
            portrait_models.install(kind,file)
    with pytest.raises(ValueError):
        BeautySettings.from_dict({'tint_region':'arbitrary'})
    with pytest.raises(ValueError):
        BeautySettings.from_dict({'python_path':'untrusted.exe'})


def test_ui_mask_tint_undo_reload_and_missing_runtime(window,tmp_path,monkeypatch):
    import lumen.ui_semantic_portrait as panel
    populate(window,tmp_path)
    w=window.semantic_portrait
    window._portrait_assets.update(('selfie','features'))
    monkeypatch.setattr(panel,'runtime_selected',lambda:True)
    window.refresh_beauty_controls()
    w.use_features.click()
    w.use_selfie.click()
    w.region.setCurrentIndex(w.region.findData('clothes'))
    w.mix.setValue(45.)
    opts=window.selected_clip().beauty
    assert opts.use_feature_mask and opts.use_selfie_mask and opts.tint_mix==.45
    assert Project.from_dict(window.project.to_dict()).clips[0].beauty==opts
    window.undo()
    assert window.selected_clip().beauty.tint_mix==0.
    monkeypatch.setattr(panel,'runtime_selected',lambda:False)
    window.refresh_beauty_controls()
    assert not w.mix.isEnabled() and w.use_selfie.isEnabled()
    w.use_selfie.click()
    assert not window.selected_clip().beauty.use_selfie_mask
