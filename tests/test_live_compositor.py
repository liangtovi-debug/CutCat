"""Verify the actual live graph, per-pixel content and timing across cuts."""
from dataclasses import replace
from threading import Event
from copy import deepcopy

from PySide6.QtGui import QColor, QImage
import numpy as np
import pytest

from lumen import live_stream, live_portrait
from lumen.beauty import BeautySettings
from lumen.clip_composite import ClipComposite
from lumen.model import Caption, CaptionStyle, ClipEffect, Editor, Grade, Overlay, OverlayKeyframe
from lumen.sticker_assets import load_sticker
from test_gpu_playback import footage,project,_ffmpeg
from test_ui import window,app


class Composite:
    """Stand-in for the GL blend only. Keep both input RGBA surfaces for assertions."""
    def __init__(self):
        self.device = self
        self.media_proofs = {}
        self.playback_frames = 0
        self.inputs = []

    def ensure_device(self):
        return True

    def render(self, layers):
        self.inputs.append([a[0].copy() for a in layers])
        output = np.zeros_like(layers[0][0],dtype=np.float32)
        for image,_,opacity,_,_ in layers:
            a = image[...,3:].astype(np.float32)/255*opacity
            output = image * a + output * (1-a)
        output[...,3]=255
        return np.uint8(np.rint(output))


def test_real_graph_uses_exact_source_time_and_continuous_audio_at_edits(project):
    p=project
    front = p.clips[1]
    front.duration=6
    p.clips.append(replace(front,id='later',start=8,source_in=15))
    assert [(a,b,len(c)) for a,b,c in live_stream.spans(p,2)]==[(2,6,2),(6,8,1),(8,14,2)]
    gpu=Composite()
    s=live_stream.Stream(p,2,gpu)
    s.run()
    assert not s.error and s.produced==12
    frames=[s.queue.get_nowait() for _ in range(s.produced)]
    assert [len(item) for item in gpu.inputs]==[2]*4+[1]*2+[2]*6
    assert [f.frame for f in frames]==list(range(2,14))
    assert gpu.inputs[6][1][0,0,0] == pytest.approx((54+5*15-16)*255/219,abs=2)
    mix = live_stream.compile_audio_mix(p,{m.id:m for m in p.media})
    whole = _ffmpeg(*mix.inputs, '-filter_complex',mix.graph,'-map','[aout]','-f','s16le','-')
    assert b''.join(f.pcm for f in frames)==whole[s.offset*4:]


def test_beauty_alpha_color_clip_track_and_caption_share_one_frame(project,monkeypatch):
    p=project
    p.clips[0].grade=Grade(saturation=0)
    fg=p.clips[1]
    fg.composite.opacity=1
    fg.beauty=BeautySettings(enabled=True,whiten=.3)
    fg.effects=[ClipEffect('cut','portrait_cutout',1.),ClipEffect('mono','monochrome',1.)]
    Editor(p).add_effect_clip([ClipEffect('negative','negative',1.)],start=4,duration=4)
    p.caption_style=CaptionStyle(font_family='Arial',font_size=16,margin_bottom=8)
    p.captions=[Caption('title',5,1,'TEST')]
    p.validate()
    before=deepcopy(p)
    calls=[]
    def portrait(stage,clip,frame,rgba,cancel):
        assert clip.id==fg.id and clip.beauty.whiten==.3
        assert [e.kind for e in clip.effects]==['portrait_cutout']
        calls.append(frame)
        out=rgba.copy()
        out[:,:80,3]=0
        return out
    monkeypatch.setattr(live_portrait.PortraitStage,'apply',portrait)
    gpu=Composite()
    cancel=Event()
    graph=live_stream.LiveGraph(p,gpu,160,90,cancel)
    frames=np.empty((2,90,160,4),np.uint8)
    frames[0]=[165,160,95,255]
    frames[1]=[40,84,123,255]
    frames.setflags(write=False)
    try:
        result=[graph.render(i,p.clips,frames) for i in (3,4,5,8)]
    finally:
        graph.close()
    assert calls==[3,4,5,8] and before==p
    assert np.ptp(gpu.inputs[0][0][30,10,:3])<=1
    assert np.ptp(gpu.inputs[0][1][30,100,:3])<=1
    assert gpu.inputs[0][1][30,10,3]==0 and gpu.inputs[0][1][30,100,3]==255
    assert not np.array_equal(result[0][:,10],result[0][:,100])
    np.testing.assert_allclose(result[1][...,:3],255-result[0][...,:3],atol=1)
    assert np.count_nonzero(result[1]!=result[2])>30
    np.testing.assert_array_equal(result[0],result[3])


def test_live_sticker_timing_and_approval(project,tmp_path):
    path=tmp_path/'tag.png'
    img=QImage(20,16,QImage.Format.Format_RGBA8888)
    img.fill(QColor('red'))
    assert img.save(str(path))
    asset=load_sticker(path)
    project.overlays=[Overlay('o',str(path),asset.digest,3,3,keyframes=[
        OverlayKeyframe(0,10,20,1,1),OverlayKeyframe(2,50,20,1,1)])]
    project.validate()
    cancel=Event()
    graph=live_stream.LiveGraph(project,Composite(),160,90,cancel)
    frames=np.zeros((2,90,160,4),np.uint8)
    frames[:,:,:,3]=255
    try:
        for t,x in [(2,None),(3,10),(4,30),(5,50),(6,None)]:
            out=graph.render(t,project.clips,frames)
            red=out[...,0]
            assert np.count_nonzero(red)==(320 if x is not None else 0)
            if x is not None:
                assert red[20,x]==255
    finally:
        graph.close()
    img.fill(QColor('cyan'))
    assert img.save(str(path))
    with pytest.raises(ValueError):
        live_stream.LiveGraph(project,Composite(),160,90,cancel)


def test_live_caption_text_file_uses_single_line_feeds(tmp_path):
    from lumen.caption_render import _write_caption_textfile
    assert _write_caption_textfile(tmp_path,'甲\n乙').read_bytes()=='甲\n乙'.encode()


def test_unsupported_edit_never_substitutes_a_plain_frame(project):
    assert live_stream.supports(project,0)
    project.clips[0].frame_interpolation='blend'
    assert not live_stream.supports(project,0)


def test_media_bin_proxies_retain_original_mix_and_reject_stale_identity(project, tmp_path):
    from lumen.proxy_media import ProxyMediaStore
    source = project.media[0]
    before = deepcopy(project)
    record = ProxyMediaStore(tmp_path).generate(source.path, width=128, height=72)
    from pathlib import Path
    path = Path(record.proxy)
    assert path.is_file()
    gpu = Composite()
    stream = live_stream.Stream(project,0,gpu,proxy_root=tmp_path)
    stream.run()
    assert stream.error is None and stream.proxy_count == 1
    audio = b''.join(stream.queue.get_nowait().pcm for _ in range(14))
    mix = live_stream.compile_audio_mix(project,{m.id:m for m in project.media})
    whole = _ffmpeg(*mix.inputs,'-filter_complex',mix.graph,'-map','[aout]','-f','s16le','-')
    assert audio == whole
    path.write_bytes(b'invalid proxy')
    replay = live_stream.Stream(project,0,gpu,proxy_root=tmp_path)
    replay.run()
    assert replay.proxy_count == 0 and replay.error is None
    assert project == before


def test_rejected_lut_cannot_show_untreated_frames(project, tmp_path):
    project.clips[0].grade=Grade(enabled=True,lut_path=str(tmp_path/'absent.cube'),lut_strength=1.)
    stream=live_stream.Stream(project,0,Composite())
    stream.run()
    assert stream.done.is_set() and stream.error and not stream.produced


def test_many_camera_files_prebuffer_sample_exact_intervals(tmp_path,project):
    import shutil
    from queue import Queue
    from lumen.model import Clip
    p=project
    first=p.media[0]
    p.media=[]
    for index in range(5):
        path=tmp_path/f'clip-{index}.mp4'
        shutil.copyfile(first.path,path)
        p.media.append(replace(first,id=str(index),path=str(path)))
    p.clips=[Clip(f'c{k}',str(k%5),0,k*28,1,28,fade_in=2,fade_out=3,
                  gain_db=-k) for k in range(10)]
    p.validate()
    assert live_stream._windowed(p)
    assert sum(1 for _ in live_stream.spans(p,5))==10
    before=p.to_dict()
    stream=live_stream.Stream(p,5,Composite())
    stream.queue=Queue(maxsize=300)
    stream.run()
    assert stream.error is None and stream.done.is_set()
    frames=[stream.queue.get_nowait() for _ in range(stream.produced)]
    assert [item.frame for item in frames]==list(range(5,280))
    expected_mix=live_stream.compile_audio_mix(p,{m.id:m for m in p.media})
    expected=_ffmpeg(*expected_mix.inputs,'-filter_complex',expected_mix.graph,
                      '-map','[aout]','-f','s16le','-')
    assert b''.join(f.pcm for f in frames)==expected[stream.offset*4:]
    assert before==p.to_dict()


def test_quality_menu_is_a_monitor_preference(window,app):
    from PySide6.QtWidgets import QMenu
    from lumen.ui_live_playback import live_quality
    from lumen.live_stream import _geometry
    menu = window.findChild(QMenu,'livePreviewQuality')
    assert menu is not None
    options = {a.data():a for a in menu.actions() if a.isCheckable()}
    assert set(options) == {'auto','384','640','960','1280','native','off'}
    before = window.project.to_dict()
    assert live_quality(window)=='auto' and options['auto'].isChecked()
    for key in ('960','native','off','384','auto'):
        options[key].trigger()
        assert live_quality(window)==key and options[key].isChecked()
        assert window.project.to_dict()==before and not window.editor.can_undo
    assert _geometry(window.project,'960')[:2] == (960,540)
    window.set_ui_language('zh-CN',persist=False)
    app.processEvents()
    assert menu.title()=='实时预览画质'
    from lumen.ui_live_playback import decoder_preference
    decoding=menu.findChild(QMenu,'originalDecoder')
    choices={a.data():a for a in decoding.actions() if a.isCheckable()}
    assert choices.keys()=={'auto','hardware','software'}
    assert decoding.title()=='原片解码方式'
    for choice in ('software','hardware','auto'):
        choices[choice].trigger()
        assert decoder_preference(window)==choice and choices[choice].isChecked()
        assert window.project.to_dict()==before and not window.editor.can_undo
    assert all(any('一'<=ch<='鿿' for ch in a.text()) for a in options.values())


def test_gap_and_caption_tail_preserve_black_canvas_and_pcm(project):
    project.clips[0].duration=4
    project.clips[1].start=8
    project.clips[1].duration=5
    project.caption_style=CaptionStyle(font_family='Arial',font_size=16,margin_bottom=8)
    project.captions=[Caption('tail',13,3,'END')]
    project.validate()
    stream=live_stream.Stream(project,0,Composite())
    stream.run()
    assert not stream.error and stream.produced==project.duration_frames==16
    packets=[stream.queue.get_nowait() for _ in range(16)]
    assert not any(np.any(p.pixels[...,:3]) for p in packets[4:8])
    assert np.max(packets[-1].pixels[...,:3])>160
    assert all(p.stop==n.first for p,n in zip(packets,packets[1:]))
    assert packets[-1].stop==stream.samples


def test_late_title_uses_same_transport_and_honors_opt_out(window,app,project,monkeypatch):
    from lumen import ui_quick_monitor
    project.clips=project.clips[:1]
    project.captions=[Caption('cue',9,3,'END')]
    window.editor=Editor(project)
    window.refresh()
    monitor=window.quick_monitor
    monitor.stop()
    monkeypatch.setattr(ui_quick_monitor.QApplication,'platformName',lambda:'windows')
    monkeypatch.setattr(monitor.scrub_gpu,'disabled',False)
    monkeypatch.setattr(ui_quick_monitor.backend,'quick_bounds',lambda *_:(0,5))
    assert monitor.play_plan(0)[0]=='local'
    window.workspace_settings.setValue('monitor/liveQuality','off')
    assert monitor.play_plan(0)==('first',(0,5))


def test_live_clock_only_defers_root_layout_scans(app, monkeypatch):
    from PySide6.QtWidgets import QFormLayout, QLineEdit, QWidget
    from PySide6.QtCore import QEvent
    from lumen.ui_style import apply_ui_layout_tokens
    root = QWidget()
    form = QFormLayout(root)
    field = QLineEdit()
    form.addRow('Time',field)
    apply_ui_layout_tokens(root)
    controller = root._lumen_layout_controller
    calls = []
    monkeypatch.setattr(controller,'schedule',lambda: calls.append('queued'))
    controller.set_transport_running(True)
    for _ in range(100):
        assert not controller.eventFilter(root,QEvent(QEvent.Type.LayoutRequest))
    assert calls==[]
    for widget,kind in ((field,QEvent.Type.LayoutRequest),(root,QEvent.Type.Resize),
                        (root,QEvent.Type.FontChange),(field,QEvent.Type.Show)):
        assert not controller.eventFilter(widget,QEvent(kind))
    assert len(calls)==4
    controller.set_transport_running(False)
    controller.set_transport_running(False)
    assert len(calls)==5
    controller.eventFilter(root,QEvent(QEvent.Type.LayoutRequest))
    assert len(calls)==6
    root.close()


def test_playback_reserves_decoders_without_evicting_cached_tiles(app,monkeypatch):
    from concurrent.futures import Future
    from PySide6.QtCore import QObject
    from lumen.ui_thumbnails import ThumbnailController
    owner=QObject()
    notified=[]
    cache=ThumbnailController(owner,lambda:notified.append('redraw'))
    requests=[]
    def record(*args):
        future=Future()
        requests.append(future)
        return future
    monkeypatch.setattr(cache._pool,'submit',record)
    try:
        cache._cache[('a',0.,8,4)]='cached'
        assert cache.get('b',0,8,4) is None
        cache.set_transport_running(True)
        assert requests[0].cancelled()
        assert cache.get('a',0,8,4)=='cached'
        assert cache.get('c',0,8,4) is None and len(requests)==1
        cache.set_transport_running(False)
        cache.set_transport_running(True)
        app.processEvents()
        assert not notified
        cache.set_transport_running(False)
        app.processEvents()
        assert notified==['redraw']
        cache.get('c',0,8,4)
        assert len(requests)==2
    finally:
        cache.close()


@pytest.mark.parametrize('change_proxy',[False,True])
def test_queued_frames_are_revoked_after_worker_finishes(project,tmp_path,change_proxy):
    import shutil
    from pathlib import Path
    from lumen.proxy_media import ProxyMediaStore
    first=project.media[0]
    local=Path(shutil.copyfile(first.path,tmp_path/'local.mp4'))
    first.path=str(local)
    store=ProxyMediaStore(tmp_path/'proxies')
    rec=store.generate(local,width=128,height=72)
    stream=live_stream.Stream(project,0,Composite(),proxy_root=store.root)
    stream.enable_source_watch()
    try:
        stream.run()
        assert not stream.error and stream.done.is_set() and not stream.queue.empty()
        assert stream.proxy_count==1
        target=Path(rec.proxy) if change_proxy else local
        target.write_bytes(b'source changed after rendering')
        assert stream.invalidated.wait(4)
        assert stream.error and stream.cancel.is_set()
    finally:
        stream.cancel.set()
        stream._watcher.join(3)
        assert not stream._watcher.is_alive()


def test_wide_gamut_sdr_preview_does_not_assume_rec709(project,monkeypatch):
    from types import SimpleNamespace
    project.fps_num,project.fps_den=30,1
    video=dict(start_time='0',avg_frame_rate='30/1',r_frame_rate='30/1',
               pix_fmt='yuv420p',color_space='bt2020nc',color_transfer='bt709',
               color_primaries='bt2020',color_range='tv')
    monkeypatch.setattr(live_stream.proxy,'_metadata',lambda *args:(video,dict(start_time='0')))
    item=project.media[0]
    _,filters=live_stream._checked_sources(project,Composite(),[(item.id,(item.path,))],
        SimpleNamespace(check=lambda:None),live_stream._geometry(project)[2])
    assert 'pin=2020' in filters[item.id] and 'p=709' in filters[item.id]
    assert 'min=2020_ncl' in filters[item.id]


def test_late_music_does_not_stop_cut_transport(window,project,monkeypatch):
    from lumen import ui_quick_monitor
    for item in project.media:
        item.duration = 30.
    project.clips[0].duration=600
    project.clips[1].track=project.audio_tracks[0]
    project.clips[1].start=270
    project.clips[1].composite=ClipComposite()
    window.editor=Editor(project)
    window.refresh()
    monitor=window.quick_monitor
    monitor.stop()
    monkeypatch.setattr(ui_quick_monitor.QApplication,'platformName',lambda:'windows')
    monitor.scrub_gpu.disabled=False
    monkeypatch.setattr(ui_quick_monitor.backend,'quick_bounds',lambda *_:(0,239))
    assert monitor.play_plan(0)[0]=='local'


def test_matte_size_is_a_monitor_setting_only(window,app):
    from PySide6.QtWidgets import QMenu
    from lumen.ui_live_playback import matte_preference, live_quality
    settings = window.workspace_settings
    before = window.project.to_dict()
    quality = live_quality(window)
    masks = window.findChild(QMenu,'portraitMaskSize')
    items = {a.data():a for a in masks.actions() if a.isCheckable()}
    assert set(items)=={'256','384','512'}
    assert matte_preference(window)=='512' and items['512'].isChecked()
    for size in ('256','384','512'):
        items[size].trigger()
        assert matte_preference(window)==size and items[size].isChecked()
        assert live_quality(window)==quality and window.project.to_dict()==before
    settings.setValue('monitor/portraitMaskSize','unrecognized')
    assert matte_preference(window)=='512'
