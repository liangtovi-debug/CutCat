"""Compare the actual offscreen Windows shader with independent CPU samples."""
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from lumen.clip_composite import ClipComposite
from lumen.clip_mask import BLEND_MODES, ClipMask
from lumen.clip_transform import ClipTransform
from lumen.color_look_presets import COLOR_LOOK_PRESETS
from lumen.gpu_layers import MonitorGPU
from lumen.live_effects import EffectStage
from lumen.model import Project, Clip, Grade
from test_ui import app


def _reference(base,top,mode):
    a,b=base.astype(float)/255,top.astype(float)/255
    if mode=='screen': return 1-(1-a)*(1-b)
    if mode=='multiply': return a*b
    if mode=='overlay': return np.where(a>=.5,1-2*(1-a)*(1-b),2*a*b)
    if mode=='lighten': return np.maximum(a,b)
    if mode=='darken': return np.minimum(a,b)
    if mode=='addition': return np.minimum(a+b,1)
    return b


def test_windows_shader_luts_and_blending(app):
    if app.platformName()!='windows':
        pytest.skip('Native GL hardware comparison runs on the Windows Qt platform')
    gpu=MonitorGPU()
    if not gpu.prepare_surface() or not gpu.ensure_device():
        pytest.skip('OpenGL 3.3 hardware unavailable')
    token=Event()
    rng=np.random.default_rng(345)
    stage=EffectStage(Project(),112,64,token)
    clip=Clip('source','m',0,0,0,12)
    neutral=ClipTransform()
    mask=ClipMask()
    try:
        base,top=rng.integers(0,256,(2,64,112,4),dtype=np.uint8)
        base[...,3]=255
        first=(base,neutral,1,mask,False)
        factor=top[...,3:]/255*.7
        for i,mode in enumerate(BLEND_MODES):
            value=gpu.device.render([first,(top,neutral,.7,mask,True,i,None)])
            target=(factor*_reference(base[...,:3],top[...,:3],mode)*255+(1-factor)*base[...,:3])
            np.testing.assert_allclose(value[...,:3],target,atol=1.2)
        for fields in [dict(linear_exposure=.5),*COLOR_LOOK_PRESETS.values()]:
            graded=replace(clip,grade=Grade(**deepcopy(fields)))
            table=stage.shader_table(graded,token)
            if table is None:
                continue
            expected=stage.grade(graded,0,base,token)
            actual=gpu.device.render([(*first,0,table)])
            np.testing.assert_allclose(actual,expected,atol=2)
        np.testing.assert_array_equal(gpu.device.render([first]),base)
    finally:
        stage.close()
        gpu.close()
        app.processEvents()
