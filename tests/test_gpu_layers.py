"""Real hidden-window scrub preview plus platform-independent CPU fallback checks."""
from copy import deepcopy
from dataclasses import replace
from threading import Event, get_ident
import subprocess

import numpy as np
import pytest

from lumen import gpu_layers, source_playback, ui_quick_monitor
from lumen.clip_composite import ClipComposite
from lumen.clip_mask import ClipMask, MaskCenterKey
from lumen.clip_motion import ClipMotionKeyframe
from lumen.clip_transform import ClipTransform
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, ClipEffect, Editor, Grade, Media, Project
from test_ui import app, window, pump_until


def scene():
    return Project(width=160, height=90, fps_num=24,
        media=[Media('a','a.mp4','Red',1,160,90), Media('b','b.mp4','Blue',1,160,90)],
        clips=[
            Clip('upper','b',1,0,0,12,grade=Grade(linear_exposure=-.5),
                 composite=ClipComposite(True,.6),
                 transform=ClipTransform(rotation=8,mirror_x=True),
                 motion_keyframes=[ClipMotionKeyframe(0,x=3,y=4,scale=.76,opacity=.45),
                                   ClipMotionKeyframe(10,x=13,y=4,scale=.76,opacity=.95)],
                 mask=ClipMask(shape='ellipse',feather=.1,
                               center_keys=[MaskCenterKey(0,.5,.5),MaskCenterKey(11,.6,.5)])),
            Clip('base','a',0,0,0,12,grade=Grade(saturation=.78))])


def test_layer_order_and_keyed_parameters_are_detached():
    p = scene()
    before = deepcopy(p)
    bottom, top = gpu_layers.eligible_layers(p,3)
    assert (bottom.id, top.id) == ('base','upper')
    t, opacity, mask, transparent = gpu_layers._layer_parameters(top,3,.5,.5)
    assert (t.x,t.y,t.scale,t.rotation,opacity) == pytest.approx((3,2,.76,8,.60))
    assert t.mirror_x and transparent
    assert mask.center_x == pytest.approx(.5+.1*3/11)
    assert not mask.center_keys and p == before


@pytest.mark.parametrize('case', ['one','fx','hdr','beauty','key','blend','restoration',
                                   'window','compound','interpolation','slog','inactive'])
def test_unverified_combinations_use_existing_cpu_path(case):
    from lumen.qualifier import WindowKeyframe
    p = scene()
    top = p.clips[0]
    if case == 'one': p.clips.pop()
    if case == 'fx': top.effects = [ClipEffect('fx','negative',1)]
    if case == 'hdr': p.media[1].color_transfer='arib-std-b67'
    if case == 'beauty': top.beauty.enabled=True; top.beauty.smooth=.7
    if case == 'key': top.spatial_key.mode='chroma'
    if case == 'blend': top.composite.blend_mode='screen'
    if case == 'restoration': top.restoration.enabled=True
    if case == 'window': top.grade.qualifier.window_keyframes=[WindowKeyframe()]
    if case == 'compound': p.media[0].compound_id='nested'
    if case == 'interpolation': top.frame_interpolation='blend'
    if case == 'slog': top.grade.input_encoding='apple_log_bt2020'
    if case == 'inactive': top.start=6
    assert not gpu_layers.eligible_layers(p,3)


def test_driver_failure_delegates_to_cpu_and_cancel_never_decodes(monkeypatch):
    p = scene()
    backend = gpu_layers.MonitorGPU()
    backend.surface = object()
    attempts = []
    def rejected(surface):
        attempts.append('gl')
        raise RuntimeError('No supported context')
    def cpu(*args,**kwargs):
        attempts.append('cpu')
        return (1,1,b'abc')
    monkeypatch.setattr(gpu_layers,'_GL',rejected)
    monkeypatch.setattr(source_playback,'capture_scrub_frame',cpu)
    token = Event()
    for _ in range(2):
        assert ui_quick_monitor._scrub_on_worker(backend,p,(3,False),token) == (1,1,b'abc')
    token.set()
    with pytest.raises(ui_quick_monitor.rendered.RangePreviewCancelled):
        ui_quick_monitor._scrub_on_worker(backend,p,(3,False),token)
    assert attempts == ['gl','cpu','cpu']


def test_hidden_editor_delivers_composited_scrub_on_worker(window, app, tmp_path, monkeypatch):
    p = scene()
    for idx, color in enumerate(('red','blue')):
        path = tmp_path/(color+'.mp4')
        subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-f','lavfi','-i',
                        f'color=c={color}:s=160x90:r=24:d=0.5','-c:v','libx264','-pix_fmt','yuv420p',
                        '-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
                        '-colorspace','bt709',str(path)],check=True,timeout=25)
        p.media[idx] = replace(probe(path),id=p.media[idx].id)
    window.editor = Editor(p)
    initial = window.project.to_dict()
    window.refresh()
    q = window.quick_monitor
    outputs = []
    accept = q._accept
    def observe(work, pixels):
        if work.kind == 'scrub':
            outputs.append(pixels)
        accept(work,pixels)
    monkeypatch.setattr(q,'_accept',observe)
    q.seek(1,moved=True,prefer_scrub=True)
    q.seek(3,moved=True,prefer_scrub=True)
    pump_until(app,lambda: bool(outputs),timeout=45)
    assert not window.isVisible() and len(outputs)==1
    assert window.video.proxy_frame == 3
    q.stop()
    def image(result):
        return np.frombuffer(result[2],np.uint8).reshape(90,160,3).astype(int)
    observed = image(outputs[0])
    cpu = image(source_playback.capture_scrub_frame(p,3))
    if q.scrub_gpu.frames:
        assert q.scrub_gpu.renderer and q.scrub_gpu.device.owner != get_ident()
        assert np.abs(observed-cpu).mean() < 5
        assert np.abs(observed[[2,45],[2,80]]-cpu[[2,45],[2,80]]).max() <= 6
    else:
        np.testing.assert_array_equal(observed,cpu)
    if app.platformName() == 'offscreen':
        assert q.scrub_gpu.frames == 0 and q.scrub_gpu.surface is None
    assert observed[2,2,0] > 180 and observed[45,80,2] > 100
    assert window.project.to_dict() == initial and not window.editor.can_undo
    q.close()
    q.pool.shutdown(wait=True)
    assert q.scrub_gpu.device is None and q.scrub_gpu.surface is None
