"""Byte-exact monitor FX compilation, clip and adjustment-track clocks."""
from dataclasses import replace
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lumen import gpu_effects as effects
from lumen.clip_motion import ClipMotionKeyframe
from lumen.clip_mask import ClipMask
from lumen.live_effects import EffectStage
from lumen.model import Clip, ClipEffect, EffectTrackClip, Project

W, H = 128, 80
KINDS = ('negative', 'sepia_tone', 'monochrome', 'saturation_boost')


def _picture():
    image = np.random.default_rng(43).integers(0,256,(H,W,4),dtype=np.uint8)
    image[...,3] = 255
    return image


def _clip(kinds=KINDS, amount=.73):
    return Clip('picture','m',0,11,4,24,
                effects=[ClipEffect(f'e{i}',kind,amount) for i,kind in enumerate(kinds)])


def _track():
    return EffectTrackClip('fx','Tint',0,11,24,_clip().effects,
                           mix_keys=[ClipMotionKeyframe(0,opacity=0.,interpolation='ease_in_out'),
                                     ClipMotionKeyframe(10,opacity=1.),
                                     ClipMotionKeyframe(14,opacity=.6)])


def _cpu_tables(spec, rgba):
    if not spec:
        return rgba.copy()
    ops, matrices, mix, atlas = effects.compile_table(spec)
    original = rgba[...,:3].astype(np.int32)
    rgb = original
    for i, code in enumerate(ops):
        if code == 0:
            break
        if code < 0:
            rgb = np.clip((rgb@matrices[i].T + 512) >> 10, 0, 255)
        else:
            gray = (rgb@np.array([9798,19235,3735], np.int32)+16384) >> 15
            rgb = atlas[(code-1)*256 + gray[..., None], rgb].astype(np.int32)
    if mix:
        rgb = atlas[(mix-1)*256 + rgb, original]
    result = rgba.copy()
    result[...,:3] = rgb
    return result


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('amount', [.1,.17,.5,.73,1.])
def test_tables_match_live_effect_stage_exactly(kind, amount):
    src = _picture()
    src[...,3] = np.arange(W,dtype=np.uint8)
    clip = _clip((kind,),amount)
    token = Event()
    stage = EffectStage(Project(),W,H,token)
    try:
        spec = effects.clip_filter(clip,15)
        assert spec
        expected = stage.clip_effects(clip,15,src,token)
        np.testing.assert_array_equal(_cpu_tables(spec,src),expected)
    finally:
        stage.close()


def test_keyed_track_mix_uses_local_frame_after_clipping():
    image = _picture()
    track = _track()
    token = Event()
    stage = EffectStage(Project(effect_clips=[track]),W,H,token)
    try:
        for frame in (10,11,12,15,21,23,26,34,35):
            spec = effects.clip_filter(track,frame)
            assert spec is not None
            if frame in (10,11,35):
                assert not spec
            target = stage.track_effects(frame,image,token)
            np.testing.assert_array_equal(_cpu_tables(spec,image),target)
        assert effects.clip_filter(track,22).mix == pytest.approx(.9)
    finally:
        stage.close()


def test_incomplete_stacks_and_resampling_must_return_to_cpu():
    clip = _clip()
    assert effects.clip_filter(clip,11)
    assert effects.clip_filter(clip,10) is not None and not effects.clip_filter(clip,10)
    for unsupported in ('brightness','contrast','blur','face_brighten','ghost_trail','portrait_cutout'):
        assert effects.clip_filter(_clip(('negative',unsupported)),11) is None
    assert effects.clip_filter(_clip((*KINDS,'negative')),11) is None
    clip.effects.append(ClipEffect('off','blur',3.,enabled=False))
    assert effects.clip_filter(clip,11)
    clip.motion_keyframes = [ClipMotionKeyframe(0,x=0.,opacity=.1),
                             ClipMotionKeyframe(2,x=1.,opacity=.5)]
    assert effects.clip_filter(clip,11).mix == 1.
    assert effects.clip_filter(clip,12) is None
    assert effects.clip_filter(clip,13)
    clip.transform.rotation = 12
    assert effects.clip_filter(clip,13) is None


def _exercise(device):
    from test_gpu_picture import _chart, _layer
    src = _picture()
    track = _track()
    token = Event()
    stage = EffectStage(Project(effect_clips=[track]),W,H,token)
    try:
        for kinds in [*( (k,) for k in KINDS), KINDS, KINDS[::-1]]:
            for a in (.1, .5, .73, 1.):
                clip = _clip(kinds,a)
                spec = effects.clip_filter(clip,15)
                target = stage.clip_effects(clip,15,src,token)
                out = device.render([(*_layer(src),0,None,None,spec)])
                np.testing.assert_array_equal(out,target,err_msg=f'{kinds} at {a}')
        for frame in (10,11,12,15,21,23,26,34,35):
            out = device.render([(*_layer(src),0,None,None,effects.clip_filter(track,frame))])
            np.testing.assert_array_equal(out,stage.track_effects(frame,src,token))
        assert len(device._filters.cache) <= 8
        lut = np.repeat(np.arange(255,-1,-1,dtype=np.uint8)[:,None],4,axis=1)
        field = np.full((H//4,W//4,4), [30/255,-15/255,5/255,.5],np.float32)
        front = np.full_like(src,[22,48,170,255])
        fx = _clip(('negative',),.8)
        spec = effects.clip_filter(fx,15)
        layer = _layer(front,.75,mask=ClipMask(shape='ellipse'),transparent=True)
        result = device.render([(*layer,0,lut,field,spec)])
        corrected = np.full_like(src,[255,192,90,255])
        target = stage.clip_effects(fx,15,corrected,token)
        np.testing.assert_allclose(result[40,64,:3], target[40,64,:3]*.375,atol=1)
        assert result[0,0,:3].max() == 0
        np.testing.assert_array_equal(device.render([(*layer,0,lut,field,spec),_layer(src)]),src)
        # A native HDR picture with a point effect is equivalent to the
        # original GPU decode followed by the byte-domain CPU effect.
        _, native = _chart('arib-std-b67','bt2020nc',True,False)
        plain = device.render([_layer(native)])
        result = device.render([(*_layer(native),0,None,None,spec)])
        np.testing.assert_array_equal(result,_cpu_tables(spec,plain))
    finally:
        stage.close()


def test_native_shader_or_explicit_platform_fallback():
    from PySide6.QtWidgets import QApplication
    from lumen.gpu_layers import MonitorGPU
    app = QApplication.instance() or QApplication([])
    gpu = MonitorGPU()
    if not gpu.prepare_surface():
        assert gpu.disabled
        if app.platformName() == 'windows':
            pytest.skip('Windows GL surface unavailable')
        return
    with ThreadPoolExecutor(1) as pool:
        try:
            if not pool.submit(gpu.ensure_device).result():
                pytest.skip('Hardware GL unavailable')
            pool.submit(_exercise, gpu.device).result()
        finally:
            pool.submit(gpu.close).result()
    app.processEvents()
