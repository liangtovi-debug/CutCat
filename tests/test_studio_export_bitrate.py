"""Native exports verify delivered bitrate using encoded packet bytes."""
import json
import subprocess
from fractions import Fraction

import pytest

from lumen.color_output import av1_target_bitrate_blocked
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.render import RenderEngine, RenderError
from lumen.ui_color_export import ExportProfileDialog
from test_studio_export_fps import decode, source
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor


def noisy_edit(page,root):
    rate, count = Fraction(25), 100
    n = source(page,root,rate,count)
    path = root/'source.mp4'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-y','-f','lavfi','-i',
                    'testsrc2=size=320x180:rate=25,noise=alls=32:allf=t+u:all_seed=93',
                    '-frames:v',str(count+2),'-pix_fmt','yuv420p','-c:v','libx264',
                    '-crf','12','-threads:v','2',str(path)],check=True,timeout=35)
    p = page.project
    p.media[0] = probe(path)
    p.clips[0].media_id = p.media[0].id
    p.width, p.height = 320, 180
    p.validate()
    page.refresh()
    return n,count


def video_payload(path):
    out = subprocess.check_output([ffprobe_binary(),'-v','error','-select_streams','v:0',
                                  '-show_packets','-show_entries','packet=size','-of','json',str(path)],
                                  timeout=15)
    return sum(int(packet['size']) for packet in json.loads(out)['packets'])


@pytest.mark.parametrize('key,auto_crf', [('h264_8bit','18'),('hevc_8bit','22'),('av1_8bit','28')])
def test_qt_target_video_bitrate(app,make_editor,monkeypatch,tmp_path,key,auto_crf):
    from lumen import render
    page = make_editor()
    samples,count = noisy_edit(page,tmp_path)
    before, revision = page.project.to_dict(), page.revision
    started = []
    original = render.subprocess.Popen

    def record(args,*a,**kw):
        if '-progress' in args:
            started.append(list(args))
        return original(args,*a,**kw)
    monkeypatch.setattr(render.subprocess,'Popen',record)
    sizes, pcm = [], []
    auto_only = av1_target_bitrate_blocked(key)
    trials = (('', None),) if auto_only else (('', None), ('0.35', '350k'), ('1,4', '1400k'))
    for label,kbps in trials:
        path = tmp_path / (str(kbps)+'.mp4')
        def choose(dialog):
            dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData(key))
            assert dialog.video_bitrate.isEnabled() and not dialog.video_bitrate.text()
            dialog.video_bitrate.setText(label)
        video,audio,_ = export(app,page,monkeypatch,path,choose)
        assert (video['width'],video['height'],video['nb_read_frames']) == (320,180,str(count))
        assert Fraction(video['avg_frame_rate']) == 25
        assert int(audio['duration_ts'])*Fraction(audio['time_base']) == Fraction(samples,48000)
        pcm.append(decode(path,'-map','0:a:0','-ac','1','-c:a','pcm_s16le','-f','s16le'))
        sizes.append(video_payload(path))
        args=started[-1]
        if kbps:
            assert args.count('-b:v') == 1 and args[args.index('-b:v')+1] == kbps
            assert '-crf' not in args
            if key=='av1_8bit':
                assert args[args.index('-usage')+1] == 'realtime'
        else:
            assert args[args.index('-crf')+1] == auto_crf
            if key=='av1_8bit':
                assert args[args.index('-b:v')+1] == '0'
                assert args[args.index('-lag-in-frames')+1] == '8'
            else:
                assert '-b:v' not in args
    assert len(started) == len(trials)
    if auto_only:
        # Real automatic AV1 still decodes. The blocked custom requests and
        # preserved alternatives are covered at both entry points below.
        assert sizes[0] > 0 and pcm[0]
        assert page.project.to_dict() == before and page.revision == revision
        return
    assert sizes[2] > sizes[1]*2, sizes
    for wanted, packets in zip((350,1400),sizes[1:]):
        actual = packets * 8 / (count/25) / 1000
        assert 0.60*wanted <= actual <= 1.40*wanted, (actual,wanted)
    assert pcm[0] == pcm[1] == pcm[2]
    assert page.project.to_dict()==before and page.revision==revision
    print(key, 'video packet bytes (auto / 350k / 1400k):',sizes)


def test_bitrate_guard_preserves_profile_and_cancel(app,make_editor,tmp_path,monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication,QFileDialog
    page = make_editor()
    source(page,tmp_path,Fraction(25),3)
    checked, filenames = [],[]
    def choose():
        dlg = QApplication.activeModalWidget()
        try:
            assert isinstance(dlg,ExportProfileDialog)
            for text in ('0','200.001','0.099','NaN','1e3','2.5000'):
                dlg.video_bitrate.setText(text)
                dlg.continue_button.click()
                checked.append(dlg.validation_notice.isVisible() and dlg.selected_settings is None)
            dlg.video_bitrate.setText('12')
            combo=dlg.profile_choice
            combo.setCurrentIndex(combo.findData('prores_422_hq_10bit'))
            checked.append(not dlg.video_bitrate.isEnabled() and dlg.video_bitrate.text() == '12')
            combo.setCurrentIndex(combo.findData('h264_8bit'))
            checked.append(dlg.video_bitrate.isEnabled() and dlg.video_bitrate.text() == '12')
        finally:
            dlg.reject()
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *_:(filenames.append(True) or '', ''))
    QTimer.singleShot(0,choose)
    page.export_button.click()
    assert checked==[True]*8 and not filenames and not page.jobs

    p, engine = page.project, RenderEngine()
    target = tmp_path/'never.mp4'
    try:
        for value in (False, 99, 200001, 200.5, '350'):
            with pytest.raises(RenderError,match='target video bitrate from'):
                engine.render(p,target,video_bitrate_kbps=value)
        for profile in ('h264_hw_8bit','prores_422_hq_10bit'):
            with pytest.raises(RenderError,match='only available for software'):
                engine.render(p,target,export_profile=profile,video_bitrate_kbps=1000)
        with pytest.raises(RenderError,match='only available for software'):
            engine.render(p,target,preview=True,video_bitrate_kbps=1000)
    finally:
        engine.close()
    assert not target.exists() and not list(tmp_path.glob('.lumen-render-*'))

@pytest.mark.parametrize('finish_at', ['prores_422_hq_10bit', '7680x4320'])
def test_disabled_export_drafts_do_not_leak_into_accepted_settings(app,make_editor,tmp_path,finish_at):
    page = make_editor()
    source(page, tmp_path, Fraction(25), 3)
    dlg = ExportProfileDialog(page.project, include_resolution=True)
    try:
        dlg.show()
        app.processEvents()
        rate, codec, size = dlg.output_rate_choice, dlg.profile_choice, dlg.output_size_choice
        rate.setCurrentIndex(rate.findData('60'))
        dlg.optical_flow_choice.click()
        dlg.video_bitrate.setText('invalid-draft')
        assert dlg.optical_flow_choice.isChecked()
        if finish_at == '7680x4320':
            codec.setCurrentIndex(codec.findData('hevc_8bit'))
            size.setCurrentIndex(size.findData(finish_at))
            rate.setCurrentIndex(rate.findData('30'))
            assert '8K landscape' in dlg.profile_limits.text()
        else:
            codec.setCurrentIndex(codec.findData(finish_at))
        assert not dlg.video_bitrate.isEnabled()
        assert not dlg.optical_flow_choice.isEnabled() and not dlg.optical_flow_choice.isChecked()
        dlg.continue_button.click()
        settings = dlg.selected_settings
        assert settings is not None
        assert settings.video_bitrate_kbps is None and settings.optical_flow is False
        if finish_at == '7680x4320':
            assert settings.output_size == (7680, 4320) and settings.profile == 'hevc_8bit'
        else:
            assert settings.output_size is None and settings.profile == finish_at
        dlg.show()
        app.processEvents()
        assert not dlg.video_bitrate.text() and not dlg.optical_flow_choice.isChecked()
    finally:
        dlg.reject()
        dlg.deleteLater()


@pytest.mark.parametrize('locale, hint', [
    ('en', 'choose H.265'), ('zh-CN', '请选 H.265'),
])
def test_blocked_apple_silicon_av1_target_never_silently_drops_the_requested_bitrate(
        app, make_editor, monkeypatch, tmp_path, locale, hint):
    from lumen import color_output
    from lumen.i18n import set_locale
    page = make_editor()
    source(page, tmp_path, Fraction(25), 3)
    monkeypatch.setattr(color_output, 'av1_target_bitrate_blocked', lambda key: key == 'av1_8bit')
    monkeypatch.setattr('lumen.ui_color_export.av1_target_bitrate_blocked',
                        color_output.av1_target_bitrate_blocked)
    set_locale(locale)
    dialog = ExportProfileDialog(page.project, include_resolution=True)
    try:
        dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData('av1_8bit'))
        assert hint in dialog.av1_bitrate_note.text()
        dialog.video_bitrate.setText('1.4')
        dialog.continue_button.click()
        assert dialog.selected_settings is None and hint in dialog.validation_notice.text()
        assert dialog.video_bitrate.text() == '1.4'
        dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData('hevc_8bit'))
        dialog.continue_button.click()
        assert dialog.selected_settings.profile == 'hevc_8bit'
        assert dialog.selected_settings.video_bitrate_kbps == 1400
    finally:
        dialog.close()
        set_locale('en')


def test_blocked_apple_silicon_av1_backend_refuses_before_starting_any_encoder(
        app, make_editor, monkeypatch, tmp_path):
    from lumen import color_output
    page = make_editor()
    source(page, tmp_path, Fraction(25), 3)
    monkeypatch.setattr(color_output, 'av1_target_bitrate_blocked', lambda key: key == 'av1_8bit')
    start = lambda *a, **k: pytest.fail('Must refuse custom AV1 before starting any subprocess')
    monkeypatch.setattr('lumen.render.subprocess.Popen', start)
    output = tmp_path / 'shall-not-exist.mp4'
    engine = RenderEngine()
    try:
        with pytest.raises(RenderError, match='temporarily unavailable on Apple silicon'):
            engine.render(page.project, output, export_profile='av1_8bit', video_bitrate_kbps=1400)
        assert not output.exists()
    finally:
        engine.close()


@pytest.mark.parametrize('platform_name, machine, blocked', [
    ('darwin', 'arm64', True), ('darwin', 'x86_64', False),
    ('win32', 'ARM64', False), ('linux', 'aarch64', False),
])
def test_temporary_av1_target_guard_is_scoped_to_apple_silicon(monkeypatch, platform_name, machine, blocked):
    from types import SimpleNamespace
    from lumen import color_output
    monkeypatch.setattr(color_output, 'sys', SimpleNamespace(platform=platform_name))
    monkeypatch.setattr(color_output, 'platform', SimpleNamespace(machine=lambda: machine))
    assert color_output.av1_target_bitrate_blocked('av1_8bit') is blocked
    for profile in ('h264_8bit', 'hevc_8bit'):
        color_output.validate_video_bitrate(profile, 1400)
    color_output.validate_video_bitrate('av1_8bit', None)
    if blocked:
        with pytest.raises(ValueError, match='temporarily unavailable on Apple silicon'):
            color_output.validate_video_bitrate('av1_8bit', 1400)
    else:
        color_output.validate_video_bitrate('av1_8bit', 1400)
