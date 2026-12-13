"""Short native 8K delivery, distinct from native 8K project rendering."""
import subprocess
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image

from lumen.media import ffmpeg_binary, ffprobe_binary
from lumen.model import Overlay, OverlayKeyframe
from lumen.render import RenderEngine, RenderError
from lumen.sticker_assets import load_sticker
from lumen.ui_color_export import ExportProfileDialog
from test_studio_export_fps import decode, source
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor

UHD8 = (7680,4320)


@pytest.mark.parametrize('change_rate', [False, True])
def test_qt_8k_hevc_delivery_keeps_sticker_and_audio(app,make_editor,tmp_path,monkeypatch,change_rate):
    page=make_editor()
    samples=source(page,tmp_path,Fraction(25),3)
    p=page.project
    p.width,p.height=3840,2160
    sticker=tmp_path/'green.png'
    Image.new('RGBA',(192,128),(24,240,20,255)).save(sticker)
    p.overlays.append(Overlay('sticker',str(sticker),load_sticker(sticker).digest,0,3,
                              keyframes=[OverlayKeyframe(frame=0,x=500,y=400)]))
    p.validate()
    page.refresh()
    before,rev = p.to_dict(),page.revision
    control=tmp_path/'match.mp4'
    out=tmp_path/'deliver-8k.mp4'
    def choose(dialog, high=False):
        profile = dialog.profile_choice
        profile.setCurrentIndex(profile.findData('hevc_8bit'))
        if high:
            size = dialog.output_size_choice
            size.setCurrentIndex(size.findData('7680x4320'))
            assert dialog.uhd8_note.isVisible()
            assert not dialog.video_bitrate.isEnabled() and not dialog.optical_flow_choice.isEnabled()
            if change_rate:
                rate=dialog.output_rate_choice
                rate.setCurrentIndex(rate.findData('30000/1001'))
    # Only limit decoder concurrency for this large test file; still decode
    # every frame counted by ffprobe with the real decoder.
    check_output=subprocess.check_output
    def bounded_probe(args,*a,**kw):
        if args[0]==ffprobe_binary() and '-count_frames' in args:
            args=[*args[:-1],'-threads','1',args[-1]]
        return check_output(args,*a,**kw)
    monkeypatch.setattr(subprocess,'check_output',bounded_probe)
    export(app,page,monkeypatch,control,choose)
    v,a,_=export(app,page,monkeypatch,out,lambda dialog:choose(dialog,True))
    assert (v['width'],v['height']) == UHD8
    assert v['codec_name']=='hevc' and v['codec_tag_string']=='hvc1' and v['profile']=='Main'
    assert v['sample_aspect_ratio']=='1:1' and v['pix_fmt']=='yuv420p'
    assert Fraction(v['avg_frame_rate'])== (Fraction(30000,1001) if change_rate else 25)
    assert v['nb_read_frames']==('4' if change_rate else '3')
    assert Fraction(a['time_base'])*int(a['duration_ts'])==Fraction(samples,48000)
    pcm=('-map','0:a:0','-ac','1','-c:a','pcm_s16le','-f','s16le')
    assert decode(out,*pcm)==decode(control,*pcm)
    # Inspect a crop at the doubled project sticker coordinate, and a
    # background crop well outside it on the last (blue) source frame.
    def crop(x,y):
        cmd=[ffmpeg_binary(),'-v','error','-nostdin','-threads','1','-filter_threads','1',
             '-i',str(out),'-map','0:v:0','-vf',f'crop=16:16:{x}:{y},format=rgb24',
             '-threads:v','1','-f','rawvideo','pipe:1']
        return np.frombuffer(check_output(cmd,timeout=25),np.uint8).reshape(-1,16,16,3)
    badge=crop(1080,840)
    assert badge[:,:,:,1].min()>175 and badge[:,:,:,[0,2]].max()<95
    bg=crop(3800,2100)[-1]
    assert bg[:,:,2].min()>165 and bg[:,:,0].max()<85
    assert p.to_dict()==before and page.revision==rev
    print(f'8K HEVC stream level {v["level"]}; {v["nb_read_frames"]} decoded frames.')


def test_8k_compatibility_rejected_early(app,make_editor,tmp_path):
    page=make_editor()
    source(page,tmp_path,Fraction(25),3)
    p=page.project
    dialog=ExportProfileDialog(p,include_resolution=True)
    try:
        dialog.show()
        app.processEvents()
        box=dialog.output_size_choice
        box.setCurrentIndex(box.findData('7680x4320'))
        dialog.continue_button.click()
        assert dialog.validation_notice.isVisible() and dialog.selected_settings is None
        profile=dialog.profile_choice
        profile.setCurrentIndex(profile.findData('hevc_8bit'))
        rate=dialog.output_rate_choice
        rate.setCurrentIndex(rate.findData('60'))
        dialog.continue_button.click()
        assert dialog.validation_notice.isVisible() and dialog.selected_settings is None
    finally:
        dialog.reject()
    bad=tmp_path/'blocked.mp4'
    engine=RenderEngine()
    try:
        for codec in ('h264_8bit','h264_hw_8bit','av1_8bit','prores_422_hq_10bit'):
            with pytest.raises(RenderError, match='requires software H.265'):
                engine.render(p,bad,output_size=UHD8,export_profile=codec)
        for choice in ({'output_rate':Fraction(60)},{'optical_flow':True},{'video_bitrate_kbps':12000}):
            with pytest.raises(RenderError, match='up to 30 fps'):
                engine.render(p,bad,output_size=UHD8,export_profile='hevc_8bit',**choice)
        p.width,p.height=UHD8
        with pytest.raises(RenderError, match='project canvas up to 4K'):
            engine.render(p,bad,output_size=UHD8,export_profile='hevc_8bit')
        assert not bad.exists() and not list(tmp_path.glob('.lumen-render-*'))
    finally:
        engine.close()

