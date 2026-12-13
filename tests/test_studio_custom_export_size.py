"""Independent custom delivery geometry through the native export button."""
import json
import subprocess
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.render import RenderEngine, RenderError
from lumen.ui_color_export import ExportProfileDialog
from test_studio_export_fps import decode, source
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor


def picture(page, root):
    rate = Fraction(30000,1001)
    samples = source(page,root,rate,3)
    path = root/'source.mp4'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-y','-f','lavfi','-i',
                    'color=white:s=1280x720:r=30000/1001,drawbox=x=0:w=160:y=0:h=720:color=red:t=fill,'
                    'drawbox=x=1120:w=160:y=0:h=720:color=blue:t=fill',
                    '-frames:v','5','-pix_fmt','yuv420p','-c:v','libx264','-threads:v','1',str(path)],
                   check=True,timeout=20)
    p = page.project
    p.media[0] = probe(path)
    p.clips[0].media_id = p.media[0].id
    p.width,p.height = 1280,720
    p.validate()
    page.refresh()
    return samples


def select_size(dialog,size):
    combo = dialog.output_size_choice
    combo.setCurrentIndex(combo.findData('custom'))
    dialog.custom_width.setText(str(size[0]))
    dialog.custom_height.setText(str(size[1]))


@pytest.mark.parametrize('size,profile,flow', [
    ((1000,1000),'h264_8bit',False),
    ((720,1280),'hevc_8bit',True),
    ((1000,562),'prores_422_hq_10bit',False),
])
def test_qt_custom_resolution(app,make_editor,monkeypatch,tmp_path,size,profile,flow):
    page = make_editor()
    samples = picture(page,tmp_path)
    before, revision = page.project.to_dict(), page.revision
    output = tmp_path / ('picture.mov' if profile.startswith('prores') else 'picture.mp4')
    reference = tmp_path / 'match.mp4'

    def choose(dialog):
        assert dialog.output_size_choice.currentData() is None
        assert not dialog.custom_size_fields.isVisible()
        select_size(dialog,size)
        assert dialog.custom_size_fields.isVisible()
        dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData(profile))
        if flow:
            rate=dialog.output_rate_choice
            rate.setCurrentIndex(rate.findData('60000/1001'))
            assert dialog.optical_flow_choice.isEnabled()
            dialog.optical_flow_choice.click()
    _,base_audio,_ = export(app,page,monkeypatch,reference,lambda d:None)
    video,audio,_ = export(app,page,monkeypatch,output,choose)
    assert (video['width'],video['height']) == size
    assert video['sample_aspect_ratio']=='1:1'
    assert video['nb_read_frames'] == ('6' if flow else '3')
    assert Fraction(video['avg_frame_rate']) == Fraction(60000 if flow else 30000,1001)
    pcm=('-map','0:a:0','-ac','1','-c:a','pcm_s16le','-f','s16le')
    assert decode(output,*pcm)[:2*samples] == decode(reference,*pcm)[:2*samples]
    if flow:
        assert Fraction(audio['time_base'])*int(audio['duration_ts']) == Fraction(samples,48000)
    else:
        assert Fraction(audio['time_base'])*int(audio['duration_ts']) == Fraction(base_audio['time_base'])*int(base_audio['duration_ts'])
    rgb = np.frombuffer(decode(output,'-map','0:v:0','-frames:v','1',
                              '-pix_fmt','rgb24','-threads:v','1','-f','rawvideo'),np.uint8)
    w,h=size
    rgb=rgb.reshape(h,w,3)
    assert rgb[h//2, w//20,0]>150 and rgb[h//2,w//20,2]<55
    assert rgb[h//2,19*w//20,2]>150 and rgb[h//2,19*w//20,0]<55
    # Decode actual edges. Chroma-aligned padding is intentionally not
    # symmetric when an exact centered offset would be an odd pixel.
    bright = np.flatnonzero(rgb[:,w//2].min(axis=1) > 150)
    if size==(1000,1000):
        assert (bright[0], bright[-1]+1)==(218,780)
    elif size==(720,1280):
        assert (bright[0], bright[-1]+1)==(438,842)
    else:
        assert (bright[0], bright[-1]+1)==(0,562)
    assert page.project.to_dict() == before and page.revision == revision


def test_odd_custom_input_rejected_before_filename(app,make_editor,monkeypatch,tmp_path):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication,QFileDialog
    page = make_editor()
    source(page,tmp_path,Fraction(25),3)
    observed,filename = [],[]
    def check_dialog():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog,ExportProfileDialog)
            for size in ((1000,1001),(3840,3840),('12.5',1000),('',1000)):
                select_size(dialog,size)
                dialog.continue_button.click()
                observed.append((dialog.validation_notice.isVisible(),dialog.selected_settings))
        finally:
            dialog.reject()
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *_:(filename.append(True) or '', ''))
    QTimer.singleShot(0,check_dialog)
    page.export_button.click()
    assert observed == [(True,None)]*4 and not filename and not page.jobs


def test_custom_geometry_guard_does_not_publish(make_editor,tmp_path,monkeypatch):
    from lumen import render
    page = make_editor()
    source(page,tmp_path,Fraction(25),3)
    out = tmp_path/'invalid.mp4'
    engine=RenderEngine()
    run=render.subprocess.run
    def wrong_geometry(cmd,*a,**kw):
        result=run(cmd,*a,**kw)
        if 'stream=width,height,sample_aspect_ratio' in cmd:
            data=json.loads(result.stdout)
            data['streams'][0]['width'] += 2
            return SimpleNamespace(stdout=json.dumps(data))
        return result
    try:
        for size in ((1000,1001),(7682,4320),(3840,3840),(True,1280),(1000,)):
            with pytest.raises(RenderError,match='even widths and heights'):
                engine.render(page.project,out,output_size=size)
        monkeypatch.setattr(render.subprocess,'run',wrong_geometry)
        with pytest.raises(RenderError,match='verify the selected export size'):
            engine.render(page.project,out,output_size=(640,640))
        assert not out.exists() and not list(tmp_path.glob('.lumen-render-*'))
    finally:
        engine.close()

