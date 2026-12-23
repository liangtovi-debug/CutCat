"""Verify the original-resolution monitor contract and its fallback boundaries."""
from copy import deepcopy
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import beauty, live_stream, live_portrait
from lumen.clip_transform import ClipTransform
from lumen.model import ClipEffect, Grade, Project
from test_live_portrait import scene
from test_gpu_playback import footage, project
from test_gpu_picture import _solid


@pytest.mark.parametrize('w,h',[(2160,3840),(3840,2160),(4096,2160),(320,180)])
def test_original_never_selects_a_proxy_or_scales_the_canvas(w,h,tmp_path):
    p=Project(width=w,height=h)
    s=live_stream.Stream(p,0,None,tmp_path,quality='native',viewport=(120,60))
    assert s.canvas==(w,h) and s.proxy_root is None and s.viewport==(120,60)
    assert live_stream.Stream(p,0,None,tmp_path).proxy_root==tmp_path
    assert s.queue.maxsize*4*w*h<=96*1024**2


@pytest.mark.parametrize('w,h',[(3841,2160),(4098,2160),(2500,2500)])
def test_unsupported_canvas_fails_explicitly(w,h):
    with pytest.raises(ValueError):
        live_stream._geometry(Project(width=w,height=h),'native')


def test_short_gap_allows_validated_matte_but_resets_face_tracker(monkeypatch):
    p,c=scene(160,120)
    stage=live_portrait.PortraitStage(p,160,120)
    cancel=Event()
    image=np.full((120,160,4),50,np.uint8)
    image[...,3]=255
    calls=[]
    def infer(rgb,cancel):
        calls.append(int(rgb[0,0,0]))
        return np.ones((120,160),np.float32)
    monkeypatch.setattr(stage,'_infer',infer)
    try:
        stage.apply(c,3,image,cancel)
        old_tracker=stage._history[c.id].tracker
        stage.apply(c,6,image,cancel)
        assert stage._history[c.id].tracker is not old_tracker
        assert stage.reused==1 and calls==[50]
        stage.apply(c,8,np.full_like(image,255),cancel)
        stage.apply(c,7,image,cancel)
        stage.apply(c,15,image,cancel)
        assert calls==[50,255,50,50]
    finally:
        stage.close()


def test_slow_continuous_preview_checks_motion_and_reuses_refresh_owner(monkeypatch):
    p,c=scene(160,120)
    stage=live_portrait.PortraitStage(p,160,120)
    stage.continuous=True
    cancel=Event()
    image=np.full((120,160,4),48,np.uint8)
    monkeypatch.setattr(stage,'_infer',lambda rgb,cancel:np.ones(rgb.shape[:2],np.float32))
    try:
        stage.apply(c,3,image,cancel)
        first=stage._history[c.id]
        tracker=first.tracker
        stage.apply(c,9,image+1,cancel)
        assert first is stage._history[c.id]
        assert first.tracker is not tracker
        assert stage.propagated==stage.prefetched==1
        owner,job=stage._pending
        assert owner is first
        job.result(timeout=3)
        stage.apply(c,13,image+1,cancel)
        assert stage.reused==1
        stage.apply(c,15,np.full_like(image,242),cancel)
        assert stage.inferences==3  # original, refresh, and actual cut
    finally:
        stage.close()


class Device:
    shader_looks=True

    def __init__(self):
        self.calls=[]

    def render(self, batch, *, canvas, **options):
        self.calls.append((batch,canvas,options))
        w,h=options.get('viewport') or canvas
        rgba=np.full((h,w,4),80,np.uint8)
        rgba[...,3]=255
        return rgba


def graph(p):
    gpu=SimpleNamespace(device=Device())
    result=live_stream.LiveGraph(p,gpu,p.width,p.height,Event())
    assert result.direct_planes()
    result.native_layers=True
    result.prepare_portraits()
    return result


def test_skin_delta_and_soft_mask_are_applied_to_the_original_plane(monkeypatch):
    p,c=scene(1280,720)
    c.effects[0].amount=.5
    c.beauty=beauty.BeautySettings(enabled=True,whiten=.45)
    c.transform=ClipTransform(x=25,scale=.7)
    original=deepcopy(p)
    g=graph(p)
    try:
        assert g.portrait_size==(512,288)
        def modified(rgb,*unused):
            out=rgb.copy()
            out[...,1]+=10
            out[...,2]-=20
            return out
        def alpha(rgb,cancel):
            assert list(rgb[5,6])==[80,90,60]
            return np.full(rgb.shape[:2],.25,np.float32)
        monkeypatch.setattr(live_portrait,'_beautify',modified)
        monkeypatch.setattr(g.portrait,'_infer',alpha)
        src=_solid(80)
        g.viewport=(160,90)
        out=g.render(4,[c],[src])
        assert out.shape==(90,160,4)
        analysis,final=g.gpu.device.calls
        assert analysis[1:]==((512,288),dict(analysis=True))
        assert final[1]==(1280,720) and final[2]['owned_image']
        layer=final[0][0]
        assert layer[0] is src and layer[1].x==25 and len(layer)==8
        field=layer[-1]
        assert field.shape==(288,512,4) and field.dtype==np.float32
        assert field.flags.c_contiguous
        np.testing.assert_allclose(field[0,0],[0,10/255,-20/255,159/255],atol=1e-6)
        assert p==original
        g.render(5,[c],[src])
        assert len(g.gpu.device.calls)==3
        assert g.gpu.device.calls[-1][0][0][-1] is field
    finally:
        g.close()


@pytest.mark.parametrize('setting',['big_eyes','waist_slim','slim_face'])
def test_face_geometry_must_not_be_approximated_by_a_colour_delta(setting):
    p,c=scene(1280,720)
    c.beauty=beauty.BeautySettings(enabled=True,**{setting:.3})
    g=graph(p)
    try:
        assert g.portrait_size is None
        assert (g.portrait.width,g.portrait.height)==(1280,720)
    finally:
        g.close()


def test_supported_negative_stays_with_the_native_pixels():
    from lumen.gpu_effects import PixelFilter
    p,c=scene(160,120)
    c.effects=[ClipEffect('e','negative',1.)]
    g=graph(p)
    try:
        src=_solid(100)
        g.render(4,[c],[src])
        assert len(g.gpu.device.calls)==1
        item=g.gpu.device.calls[0][0][0]
        assert item[0] is src and item[7] is None
        assert item[8]==PixelFilter((('negative',1.),))
    finally:
        g.close()


def test_clip_effect_reads_original_picture_and_preserves_transform(monkeypatch):
    from lumen import gpu_effects
    monkeypatch.setattr(gpu_effects,'clip_filter',lambda clip,frame:None)
    p,c=scene(160,120)
    c.effects=[ClipEffect('e','negative',1.)]
    c.transform=ClipTransform(x=10)
    g=graph(p)
    try:
        src=_solid(105)
        g.render(4,[c],[src])
        first,second=g.gpu.device.calls
        assert first[0][0][1].is_identity()
        assert first[0][0][0] is src
        corrected=second[0][0]
        assert corrected[1].x==10
        assert tuple(corrected[0][32,22])==(175,175,175,255)
    finally:
        g.close()


@pytest.mark.parametrize('quality',['native','auto'])
def test_real_movs_in_doubled_timeline_keep_both_source_clocks(project,monkeypatch,tmp_path,quality):
    from lumen import uhd_reader, uhd_pipe
    from lumen.timing import sample_boundary
    monkeypatch.setattr(uhd_reader,'available',lambda:False)
    reader=uhd_pipe.UHDReader
    monkeypatch.setattr(uhd_pipe,'UHDReader',lambda p,c:reader(p,c,backend='software'))
    project.fps_num*=2
    project.validate()
    original=deepcopy(project)
    gpu=SimpleNamespace(device=Device(),ensure_device=lambda:True,media_proofs={},playback_frames=0)
    (tmp_path/'registry.json').write_text('{}',encoding='utf8')
    s=live_stream.Stream(project,0,gpu,tmp_path,quality=quality,viewport=(80,44))
    s.run()
    assert s.error is None and s.done.is_set()
    assert s.reader=='ffmpeg' and s.decoder=='ffmpeg-software'
    assert s.produced==14 and s.layers_drawn==28
    assert s.decoded_frames==15 and s.reused_frames==13
    for frame,(batch,size,args) in enumerate(gpu.device.calls):
        assert size==(160,90) and args['viewport']==(80,44)
        assert args.get('retain_base',False)==(frame%2==1 and frame<13)
        bottom,top=batch
        assert bottom[0].pixels[0,0]==32+5*((frame+1)//2)
        assert top[0].pixels[0,0]==54+5*((frame+4)//2)
        packet=s.queue.get_nowait()
        assert packet.frame==frame and packet.pixels.shape==(44,80,4)
        assert packet.stop==sample_boundary(frame+1,project.fps)
        assert len(packet.pcm)==(packet.stop-packet.first)*4
    assert s.queue.empty() and s.proxy_count==0 and project==original


def test_decoding_preference_never_changes_the_canvas_or_gpu_compositor(project):
    project.width,project.height=2160,3840
    for m in project.media:
        m.width,m.height=3840,2160
    gpu=SimpleNamespace(renderer='AMD Radeon 780M Graphics')
    mock=SimpleNamespace(UHDReader=lambda project,cancel,backend='auto':backend)
    s=live_stream.Stream(project,0,gpu,quality='native')
    assert s._open_original_reader(mock,external=True)=='software'
    assert s._open_original_reader(mock,external=False)=='auto'
    s.decoder_policy='hardware'
    assert s._open_original_reader(mock,external=True)=='auto'
    s.decoder_policy='software'
    assert s._open_original_reader(mock,external=False)=='software'
    assert s.canvas==(2160,3840) and s.gpu is gpu
    s.decoder_policy='auto'
    gpu.renderer='different renderer'
    assert s._open_original_reader(mock,external=True)=='auto'


def test_independent_track_warmup_does_not_reopen_ongoing_layers():
    def clip(at):
        return SimpleNamespace(start=at)
    bg,fg,a,b,c=map(clip,(0,0,300,328,395))
    cuts=((0,300,[bg,fg]),(300,328,[a,fg]),(328,395,[a,b]),(395,450,[c,b]))
    p=Project(width=3840,height=2160,fps_num=60000,fps_den=1001)
    s=live_stream.Stream(p,0,None,quality='native')
    assert s._warm_targets(cuts,0)=={144:[(300,[a])],172:[(328,[b])]}
    assert s._warm_targets(cuts,1)=={300:[(328,[b]),(395,[c])]}
    assert s._warm_targets(cuts,3)=={}


def test_failed_reader_cannot_trigger_a_fallback_after_source_replacement(monkeypatch):
    from lumen.uhd_reader import OriginalChanged
    s=live_stream.Stream(Project(width=320,height=180),0,None)
    def replace_file():
        raise OriginalChanged('original changed between prefetch and playback')
    monkeypatch.setattr(s,'_produce',replace_file)
    s.run()
    assert s.invalidated.is_set() and s.cancel.is_set() and s.error=='Source changed'


def test_software_reader_is_available_when_optional_runtime_cannot_open(project,monkeypatch):
    from lumen import uhd_reader,uhd_pipe
    def broken(*args):
        raise ImportError('optional dependency unavailable')
    monkeypatch.setattr(uhd_reader,'supports',lambda p:True)
    monkeypatch.setattr(uhd_reader,'UHDReader',broken)
    reader=uhd_pipe.UHDReader
    monkeypatch.setattr(uhd_pipe,'UHDReader',lambda p,c:reader(p,c,backend='software'))
    gpu=SimpleNamespace(device=Device(),ensure_device=lambda:True,media_proofs={},playback_frames=0)
    s=live_stream.Stream(project,0,gpu,quality='native')
    s.run()
    assert s.error is None and s.produced==14 and s.decoder=='ffmpeg-software'


def test_buffer_reuse_is_safe_across_gui_and_numpy_lifetimes():
    import gc
    from PySide6.QtGui import QImage
    from lumen.gpu_picture import ImageFrame
    device=SimpleNamespace()
    shape=(1920,1080)
    def make(v):
        image=ImageFrame.allocate(*shape,device=device)
        image[:]=[v,2,3,255]
        return image
    first=make(9)
    alias=np.asarray(first)[::3,::5]
    old=first.ctypes.data
    del first
    gc.collect()
    second=make(27)
    assert second.ctypes.data!=old and alias[0,0,0]==9
    presentation=second.qimage
    del second,alias
    gc.collect()
    third=make(35)
    assert third.ctypes.data==old
    copy=QImage(third.qimage)
    del third
    gc.collect()
    newest=make(82)
    assert newest.ctypes.data!=old
    assert copy.pixelColor(0,0).red()==35 and presentation.pixelColor(0,0).red()==27
    assert newest.qimage.pixelColor(0,0).red()==82
    assert len(device._read_pool)<=6


def test_native_grade_is_attached_once_and_before_motion():
    p,c=scene(160,120)
    c.effects=[]
    c.grade=Grade(contrast=1.08,saturation=.87)
    c.transform=ClipTransform(x=10)
    g=graph(p)
    try:
        src=_solid(68)
        g.render(4,[c],[src])
        assert len(g.gpu.device.calls)==1
        layer=g.gpu.device.calls[0][0][0]
        assert layer[0] is src and layer[1].x==10 and layer[6] is not None
    finally:
        g.close()


@pytest.mark.parametrize("num,den",[(60,1),(60000,1001)])
def test_measured_dual_uhd_decoder_preference_is_scoped(monkeypatch,num,den):
    import os
    from dataclasses import replace
    p,c=scene(2160,3840)
    p.fps_num,p.fps_den=num,den
    p.media[0].fps_num,p.media[0].fps_den=30000,1001
    p.media.append(replace(p.media[0],id='other'))
    p.clips.append(replace(c,id='second',media_id='other',track=1))
    gpu=SimpleNamespace(renderer='AMD Radeon 780M Graphics')
    monkeypatch.setattr(os,'cpu_count',lambda:16)
    bridge=live_stream.qtav_reader
    monkeypatch.setattr(bridge,'UHDReader',lambda p,c,backend='auto':backend)
    s=live_stream.Stream(p,0,gpu,quality='native')
    def selected():
        return s._open_original_reader(bridge,external=False)
    if den!=1:
        assert selected()=='auto'
        return
    assert selected()=='software'
    s.decoder_policy='hardware'
    assert selected()=='auto'
    s.decoder_policy='auto'
    s.viewport=(1080,1920)
    assert selected()=='auto'
    s.viewport=None
    p.media[0].fps_num=60000
    assert selected()=='auto'
    p.media[0].fps_num=30000
    monkeypatch.setattr(os,'cpu_count',lambda:8)
    assert selected()=='auto'
    monkeypatch.setattr(os,'cpu_count',lambda:16)
    p.clips.pop()
    assert selected()=='auto'
    assert s.canvas==(2160,3840) and s.gpu is gpu
