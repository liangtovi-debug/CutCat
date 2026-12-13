"""Windows Qt delivery frame-rate verification with real decoded pixels and audio."""
import json
import subprocess
import wave
from fractions import Fraction
from math import ceil

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip
from lumen.timing import sample_boundary
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor


def source(page, tmp_path, rate, count):
    v, a = tmp_path/'source.mp4', tmp_path/'cue.wav'
    video = ('color=red:s=64x48:r=' + str(rate) +
             f",drawbox=color=blue:t=fill:enable='gte(n,{count-1})'")
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i', video,
                    '-frames:v', str(count+4), '-an', '-pix_fmt', 'yuv420p',
                    '-c:v', 'libx264', '-threads:v', '1', str(v)],
                   check=True, timeout=10)
    n = sample_boundary(count, rate)
    values = np.arange(n)
    pcm = np.where(values < n-450, 0, 18000*np.sin(values*2*np.pi*990/48000)).astype('<i2')
    with wave.open(str(a), 'wb') as wav:
        wav.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm.tobytes() + bytes(200))
    p = page.project
    p.width, p.height, p.fps_num, p.fps_den = 64, 48, rate.numerator, rate.denominator
    m, s = probe(v), probe(a)
    p.media.extend([m,s])
    p.clips.extend([Clip('video',m.id,p.video_tracks[0],0,0,count),
                    Clip('audio',s.id,p.audio_tracks[0],0,0,count)])
    p.validate()
    page.refresh()
    return n


def decode(file, *args):
    return subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i',
                                    str(file), *args, 'pipe:1'], timeout=15)


@pytest.mark.parametrize('old,new,count,codec', [
    (Fraction(30000,1001), Fraction(60000,1001), 12, 'h264_8bit'),
    (Fraction(60000,1001), Fraction(24000,1001), 13, 'hevc_8bit'),
    (Fraction(60000,1001), Fraction(24000,1001), 1, 'av1_8bit'),
    (Fraction(30000,1001), Fraction(60000,1001), 3, 'prores_422_hq_10bit'),
])
def test_qt_delivery_rate_without_retiming_audio(app, make_editor, monkeypatch, tmp_path,
                                                  old,new,count,codec):
    page = make_editor()
    n = source(page,tmp_path,old,count)
    before, revision = page.project.to_dict(), page.revision
    suffix = '.mov' if codec.startswith('prores') else '.mp4'
    control, target = tmp_path/('control'+suffix), tmp_path/('converted'+suffix)

    def select(dialog, convert=False):
        dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData(codec))
        rate = dialog.output_rate_choice
        assert rate.currentData() is None
        if convert:
            idx = rate.findData(str(new))
            assert idx >= 0
            rate.setCurrentIndex(idx)
            if codec == 'hevc_8bit':
                dialog.output_size_choice.setCurrentIndex(
                    dialog.output_size_choice.findData('2160x3840'))

    orig, _, _ = export(app,page,monkeypatch,control,select)
    v, audio, notices = export(app,page,monkeypatch,target,lambda dlg:select(dlg,True))
    expected = ceil(count * new / old)
    if codec == 'hevc_8bit':
        assert (v['width'], v['height']) == (2160,3840)
    assert orig['nb_read_frames'] == str(count)
    assert Fraction(v['avg_frame_rate']) == new and v['nb_read_frames'] == str(expected)
    assert int(audio['duration_ts'])*Fraction(audio['time_base']) == Fraction(n,48000)
    assert str(expected) in notices[-1]
    frames = json.loads(subprocess.check_output([
        ffprobe_binary(),'-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=pts','-of','json',str(target)],timeout=15))['frames']
    assert [int(f['pts'])*Fraction(v['time_base']) for f in frames] == [
        Fraction(i)/new for i in range(expected)]
    rgb=np.frombuffer(decode(target,'-map','0:v:0','-vf','scale=64:48','-pix_fmt','rgb24','-threads:v','1',
                              '-fps_mode','passthrough','-f','rawvideo'),np.uint8).reshape(expected,48,64,3)
    assert rgb[-1,24,32,2] > 175 and rgb[-1,24,32,0] < 65
    if count>1:
        assert rgb[0,24,32,0] > 175 and rgb[0,24,32,2] < 65
    opts=('-map','0:a:0','-ac','1','-c:a','pcm_s16le','-f','s16le')
    a=np.frombuffer(decode(control,*opts),'<i2')
    b=np.frombuffer(decode(target,*opts),'<i2')
    assert np.array_equal(a[:n],b[:n])
    assert np.max(np.abs(b[n-350:n-60])) > 3000
    assert page.project.to_dict() == before and page.revision == revision



def test_rate_validation_and_cancel_never_publish(make_editor, app, tmp_path):
    from lumen.i18n import set_locale
    from lumen.render import RenderEngine, RenderError
    from lumen.ui_color_export import ExportProfileDialog

    page = make_editor()
    source(page,tmp_path,Fraction(25),4)
    p = page.project
    try:
        set_locale('zh-CN')
        dialog = ExportProfileDialog(p, include_resolution=True)
        dialog.resize(380,360)
        dialog.show()
        app.processEvents()
        assert dialog.output_rate_choice.isVisible()
        assert dialog.output_rate_choice.accessibleName() == '导出帧率'
        assert dialog.output_rate_choice.currentData() is None
        idx = dialog.output_rate_choice.findData('60000/1001')
        assert dialog.output_rate_choice.itemText(idx) == '59.94 帧/秒'
        dialog.output_rate_choice.setCurrentIndex(idx)
        dialog.cancel_button.click()
        assert dialog.selected_settings is None
    finally:
        set_locale('en')
    engine = RenderEngine()
    path = tmp_path/'none.mp4'
    try:
        with pytest.raises(RenderError, match='supported export frame rate'):
            engine.render(p,path,output_rate=59.94)
        with pytest.raises(RenderError, match='only be selected for export'):
            engine.render(p,path,preview=True,output_rate=Fraction(30))
    finally:
        engine.close()
    assert not path.exists()


def test_wrong_staged_audio_duration_is_not_published(make_editor, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from lumen import render

    page = make_editor()
    source(page,tmp_path,Fraction(30000,1001),4)
    engine, hit = render.RenderEngine(), []
    original = render.subprocess.run

    def late_audio(cmd, *args, **kwargs):
        result = original(cmd,*args,**kwargs)
        if any('start_pts,duration_ts,time_base' in it for it in cmd):
            data = json.loads(result.stdout)
            data['streams'][1]['duration_ts'] += 100
            hit.append(True)
            return SimpleNamespace(stdout=json.dumps(data))
        return result
    monkeypatch.setattr(render.subprocess,'run',late_audio)
    path = tmp_path/'bad-timing.mp4'
    try:
        with pytest.raises(render.RenderError, match='selected frame rate and audio duration'):
            engine.render(page.project,path,output_rate=Fraction(60000,1001))
    finally:
        engine.close()
    assert hit == [True] and not path.exists() and not list(tmp_path.glob('.lumen-render-*'))
