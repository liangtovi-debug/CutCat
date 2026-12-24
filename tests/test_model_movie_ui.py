import json
from pathlib import Path

import pytest
pytest.importorskip('PySide6')
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox
from lumen import asr, asr_builtin, movie_plan_api, movie_plan_local
from lumen.api_settings import validated_session
from lumen.i18n_widgets import QComboBox, QDialog, QPlainTextEdit, QPushButton
from lumen.movie_model_plan import build_model_movie
from test_ui import app, window, pump_until
from test_quick_movie_ui import opened, video, install_media, launch_sentence


@pytest.mark.parametrize(('mode','automatic','consent'),[
    ('local',False,True), ('local',True,True),
    ('api',False,True), ('api',True,True), ('api',True,False),
])
def test_real_movie_buttons_choose_local_or_api_with_consent(
        app, window, opened, tmp_path, monkeypatch, mode, automatic, consent):
    w = window
    # A true Qt workflow with local media; stub ASR/model boundaries, never send a real API call.
    first = video(tmp_path/'PRIVATE-FILENAME.mp4', 'green')
    first.has_audio = True
    second = video(tmp_path/'other.mp4', 'red')
    second.has_audio = True
    from lumen.model import Media
    audio = Media('selected-audio', str(tmp_path/'music.wav'), 'Music', 2,
                  has_video=False, has_audio=True)
    install_media(w, [first,second,audio])
    for row in range(w.bin.count()):
        if w.bin.item(row).data(Qt.ItemDataRole.UserRole) == audio.id:
            w.bin.setCurrentRow(row)
            break
    assert w.selected_media_ids() == [audio.id]
    w.show()
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData(mode))
    config = asr.ASRConfig('stub-runtime','stub-model')
    monkeypatch.setattr(asr_builtin,'packaged_asr_config',lambda cancel: config)
    def transcribe(path, config, **kwargs):
        seq = 'First spoken words.' if Path(path) == Path(first.path) else 'Second spoken words.'
        return [asr.TranscriptSegment(.3,1.1,seq,'en')]
    monkeypatch.setattr(asr,'transcribe',transcribe)
    api_config = validated_session('Synthetic','https://gateway.example/v1','model-id','synthetic-not-secret')
    record = object()
    w.api_settings_session = api_config
    w.ai_records['subtitle-assistant'] = record
    calls, confirmed = [], []
    def response(prompt, tool=None):
        prefs = json.loads(tool.context if tool else prompt.split('\n',1)[1])
        assert len(prefs['transcript']) == 2
        assert prefs['transcript'][0][4] == 'First spoken words.'
        assert 'PRIVATE-FILENAME' not in prompt and str(tmp_path) not in prompt
        return json.dumps({'segments':[2], 'seconds':30 if automatic else 4,
                           'orientation':'keep' if automatic else 'portrait',
                           'captions': not automatic})
    def local(subject, prompt, *, cancel, routing=False):
        assert subject is record
        if routing:
            assert 'editing_request' in prompt
            return '{"route":"speech"}'
        calls.append(('local',prompt))
        return response(prompt)
    def api(subject, prompt, *, cancel, tool):
        assert subject is api_config
        assert confirmed[-1] == prompt
        if tool.stage=='route':
            assert not tool.context and 'editing_request' not in prompt
            return '{"route":"speech"}'
        calls.append(('api',prompt))
        return response(prompt,tool)
    monkeypatch.setattr(movie_plan_local,'generate_local_movie_plan',local)
    monkeypatch.setattr(movie_plan_api,'generate_movie_plan',api)
    reviewed=[]
    timer=QTimer(w)
    def review():
        if automatic:
            prompt = next((d for d in w.findChildren(QDialog, 'sentenceMovieDialog') if d.isVisible()), None)
            if prompt is not None:
                assert prompt.findChild(QPlainTextEdit, 'sentenceMovieRequest').toPlainText().strip()
                # This test exercises speech review. A visual request routed to
                # speech is now rejected before ASR (test_agent_movie_ui).
                prompt.findChild(QPlainTextEdit, 'sentenceMovieRequest').setPlainText('Pick spoken highlights.')
                # Submission may open a second, nested consent dialog.
                QTimer.singleShot(0, prompt.findChild(QPushButton, 'submitSentenceMovie').click)
                return
        route = next((v for v in w.findChildren(QDialog,'movieIntentConsent') if v.isVisible()),None)
        if route is not None:
            confirmed.append(route.findChild(QPlainTextEdit,'movieApiPayload').toPlainText())
            route.findChild(QPushButton,'confirmMovieApiSend').click()
            return
        d = next((v for v in w.findChildren(QDialog,'movieApiConsent') if v.isVisible()),None)
        if d is None: return
        assert not calls
        payload=d.findChild(QPlainTextEdit,'movieApiPayload').toPlainText()
        assert 'First spoken words.' not in payload
        assert 'First spoken words.' in d.findChild(QPlainTextEdit,'movieCandidateData').toPlainText()
        reviewed.append(payload)
        timer.stop()
        if consent:
            confirmed.append(payload)
            d.findChild(QPushButton,'confirmMovieApiSend').click()
        else:
            d.reject()
    timer.timeout.connect(review)
    timer.start(10)
    before = w.project.to_dict()
    if automatic:
        QTest.mouseClick(w.quick_movie_button,Qt.MouseButton.LeftButton)
    else:
        launch_sentence(w,app,'挑口播高光，剪成4秒竖屏，加字幕')
    pump_until(app,lambda: (opened() if consent else reviewed) or w.test_warnings, timeout=15)
    timer.stop()
    assert not w.test_warnings, w.test_warnings
    if consent:
        draft,=opened()
        assert [x.media_id for x in draft.project.clips] == [second.id]
        assert draft.project.clips[0].source_in == 9
        assert 0 < draft.project.duration_frames < 30
        assert draft.project.captions[0].text == 'Second spoken words.' if not automatic else not draft.project.captions
        assert [x[0] for x in calls] == [mode]
        if mode == 'local':
            assert reviewed == []
    else:
        assert reviewed and not opened() and not calls
    assert w.project.to_dict() == before


@pytest.mark.parametrize('response', ['{"segments":[1,1],"seconds":1,"orientation":"keep","captions":false}',
    '{"segments":[1],"segments":[2],"seconds":1,"orientation":"keep","captions":false}',
    '{"segments":[1],"seconds":true,"orientation":"keep","captions":false}',
    '{"segments":[true],"seconds":1,"orientation":"keep","captions":false}',
    '{"segments":[3],"seconds":1,"orientation":"keep","captions":false}',
    '{"segments":[1],"seconds":1,"orientation":"keep","captions":false,"path":"x"}'])
def test_model_output_validation_does_not_edit_or_accept_untrusted_output(response):
    from types import SimpleNamespace
    with pytest.raises(ValueError,match='invalid edit plan'):
        build_model_movie(SimpleNamespace(candidates=(object(),object())),response)


@pytest.mark.parametrize('automatic', (True,False))
def test_windows_real_whisper_and_packaged_local_planner(app, window, opened, tmp_path, automatic, monkeypatch):
    import os
    if os.environ.get('CUT_CAT_TEST_BUNDLED_MOVIE_MODEL') != '1':
        pytest.skip('Run explicitly with the verified bundled local model')
    from lumen.movie_plan_local import packaged_movie_model_record
    assert packaged_movie_model_record() is not None
    wave = Path(os.environ['CUT_CAT_NATIVE_SPEECH_FIXTURE'])
    assert wave.is_file()
    w = window
    notices = []
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: notices.append(args[2]))
    source = video(tmp_path/'speech-video.mp4', 'purple', wave)
    install_media(w, [source])
    w.show()
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('local'))
    before = w.project.to_dict()
    if automatic:
        # The local one-click action now requires an editable request review.
        # Keep Qt callback assertions in pytest's own frame, outside exec().
        reviewed = []
        def confirm():
            prompt = app.activeModalWidget()
            if not prompt or prompt.objectName() != 'sentenceMovieDialog':
                return
            request = prompt.findChild(QPlainTextEdit, 'sentenceMovieRequest')
            engine = prompt.findChild(QComboBox, 'movieEngineChoice')
            submit = prompt.findChild(QPushButton, 'submitSentenceMovie')
            if not request or not engine or not submit or engine.currentData() != 'local':
                prompt.reject()
                return
            reviewed.append((bool(request.toPlainText().strip()), w.project.to_dict(),
                             bool(w.jobs), bool(opened())))
            request.setPlainText('Pick spoken highlights up to 30 seconds.')
            QTest.mouseClick(submit, Qt.MouseButton.LeftButton)

        watchdog = QTimer(w)
        watchdog.setSingleShot(True)
        def close_stalled_review():
            dialog = app.activeModalWidget()
            if dialog and dialog.objectName() == 'sentenceMovieDialog':
                dialog.reject()
        watchdog.timeout.connect(close_stalled_review)
        watchdog.start(5000)
        QTimer.singleShot(25, w, confirm)
        try:
            QTest.mouseClick(w.quick_movie_button, Qt.MouseButton.LeftButton)
        finally:
            watchdog.stop()
        assert reviewed == [(True, before, False, False)]
    else:
        launch_sentence(w, app, '挑这一段口播高光，剪成30秒横屏，加字幕')
    pump_until(app, lambda: opened() or w.test_warnings or notices, timeout=165)
    assert not notices, notices
    assert not w.test_warnings, w.test_warnings
    result, = opened()
    assert result.project.clips and 0 < result.project.duration_frames <= 30*result.project.fps
    assert all(clip.media_id == source.id for clip in result.project.clips)
    assert w.project.to_dict() == before


def test_ninety_minute_source_has_bounded_nonzero_windows_and_keeps_source_time(tmp_path, monkeypatch):
    from threading import Event
    from lumen.model import Media, Project
    from lumen.movie_model_plan import prepare_model_movie
    path = tmp_path/'long-video.mp4'
    path.write_bytes(b'local placeholder; decoder stubbed')
    source = Project(media=[Media('long',str(path),'Video',5416.25,1920,1080,True,True)])
    before = source.to_dict()
    recorded = []
    config = asr.ASRConfig('runtime','model')
    monkeypatch.setattr(asr_builtin,'packaged_asr_config',lambda _: config)
    def transcribe(path, cfg, *,source_start,source_end,cancel,progress):
        recorded.append((source_start, source_end))
        return [asr.TranscriptSegment(source_start + 1,source_start + 3,'Example dialogue.','en')]
    monkeypatch.setattr(asr,'transcribe',transcribe)
    result = prepare_model_movie(source, ('long',),'Pick highlights.',cancel=Event(),progress=lambda _:None,automatic=True)
    assert len(recorded) == 4 and sum(b-a for a,b in recorded) == 96
    assert 0 < recorded[0][0] < recorded[1][0] < recorded[2][0] < recorded[3][0] < 5416
    assert recorded[3][0] > 4000
    assert len(result.sampled_windows) == 4
    assert 'sampled_source_frame_ranges' in result.prompt
    draft = build_model_movie(result,'{"segments":[4,1],"seconds":30,"orientation":"keep","captions":false}',automatic=True)
    assert draft.clips[0].source_in == (recorded[3][0]+1)*source.fps
    assert draft.duration_frames == 120
    assert source.to_dict() == before


def test_generated_long_video_uses_real_asr_at_late_source_times(tmp_path):
    import os
    import subprocess
    from threading import Event
    from lumen.media import ffmpeg_binary, probe
    from lumen.model import Project
    from lumen.movie_model_plan import prepare_model_movie
    if os.environ.get('CUT_CAT_TEST_LONG_MOVIE') != '1':
        pytest.skip('Opt-in long video and actual Whisper run')
    wave = Path(os.environ['CUT_CAT_NATIVE_SPEECH_FIXTURE'])
    target = tmp_path/'generated-long-speech.mp4'
    subprocess.run([ffmpeg_binary(), '-v','error','-f','lavfi','-i','color=blue:size=64x64:rate=1',
                    '-stream_loop','-1','-i',str(wave),'-t','320','-c:v','libx264',
                    '-threads:v','1','-pix_fmt','yuv420p','-c:a','aac',str(target)],
                   check=True,timeout=70)
    clip = probe(target)
    source = Project(media=[clip])
    plan = prepare_model_movie(source,(clip.id,),'Pick highlights.',cancel=Event(),progress=lambda _:None,automatic=True)
    assert len(plan.sampled_windows) == 4
    late = next(r for r in reversed(plan.candidates) if r.end-r.start < 30*source.fps)
    assert late.start > 240*source.fps
    draft = build_model_movie(plan,json.dumps({'segments':[late.number],'seconds':30,'orientation':'keep','captions':False}),automatic=True)
    assert draft.clips[0].source_in == late.start


@pytest.mark.parametrize('action',('draft','edit','cancel'))
def test_api_unsupported_offers_recovery_without_second_request(
        app,window,opened,tmp_path,monkeypatch,action):
    w = window
    w.show()
    source = video(tmp_path/'speech.mp4','purple')
    source.has_audio = True
    install_media(w,[source])
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session = validated_session('Synthetic','https://gateway.example/v1','text-model','not-a-real-key')
    monkeypatch.setattr(asr_builtin,'packaged_asr_config',lambda _: asr.ASRConfig('runtime','model'))
    monkeypatch.setattr(asr,'transcribe',lambda *a,**k: [asr.TranscriptSegment(.3,1.1,'Example speech.','en')])
    posts=[]
    def api(config,prompt,*,cancel,tool):
        if tool.stage=='route':
            return '{"route":"speech"}'
        posts.append(prompt)
        return '{"unsupported":true}'
    monkeypatch.setattr(movie_plan_api,'generate_movie_plan',api)
    stages=[]
    original='挑出访谈里关于星系形成的口播片段'
    timer=QTimer(w)
    names={'draft':'movieRecoveryDraft','edit':'movieRecoveryEdit','cancel':'movieRecoveryCancel'}
    def act():
        for d in w.findChildren(QDialog):
            if not d.isVisible(): continue
            if d.objectName()=='movieIntentConsent':
                d.findChild(QPushButton,'confirmMovieApiSend').click()
                return
            if d.objectName()=='movieApiConsent':
                stages.append('consent')
                d.findChild(QPushButton,'confirmMovieApiSend').click()
                return
            if d.objectName()=='unsupportedMovieRecovery':
                stages.append('recover')
                d.findChild(QPushButton,names[action]).click()
                if action!='edit':
                    timer.stop()
                return
            if 'recover' in stages and d.objectName()=='sentenceMovieDialog':
                stages.append(d.findChild(QPlainTextEdit,'sentenceMovieRequest').toPlainText())
                timer.stop()
                d.reject()
                return
    timer.timeout.connect(act)
    timer.start(10)
    before=w.project.to_dict()
    launch_sentence(w,app,original)
    pump_until(app,lambda: (not timer.isActive() and not w.jobs and ('recover' in stages)) or w.test_warnings,timeout=15)
    assert not w.test_warnings, w.test_warnings
    assert len(posts) == 1 and stages[:2] == ['consent','recover']
    if action=='draft':
        draft,=opened()
        assert draft.project.clips[0].source_in == 9 and draft.project.duration_frames == 24
        assert draft.project.captions == []
    else:
        assert not opened()
    if action=='edit':
        assert stages[-1] == original
    assert w.project.to_dict() == before



@pytest.mark.parametrize('approve',(True,False))
def test_visual_montage_real_pictures_on_silent_sources(app,window,opened,tmp_path,monkeypatch,approve):
    from PySide6.QtGui import QImage
    w=window
    w.show()
    sources=[video(tmp_path/f'private-{color}.mp4',color) for color in ('red','green','blue')]
    assert all(not m.has_audio for m in sources)
    install_media(w,sources)
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session=validated_session('Synthetic','https://gateway.example/v1','visual-model','not-a-real-key')
    monkeypatch.setattr(asr,'transcribe',lambda *a,**k:pytest.fail('Visual editing must not transcribe.'))
    posts, dialogs, intents=[],[],[]
    def reply(subject,prompt,*,cancel,images=(),tool):
        if not images:
            assert intents==[prompt] and tool.stage=='route' and not tool.context
            assert 'editing_request' not in prompt and 'candidates' not in prompt
            return '{"route":"visual"}'
        assert dialogs and len(images)==6 and all(b.startswith(b'\xff\xd8') for b in images)
        assert 'private-' not in prompt and 'transcript' not in prompt
        assert tool.stage=='visual' and 'candidates' in tool.context and prompt not in tool.context
        colors=[]
        for b in images:
            image=QImage.fromData(b,'JPEG')
            assert not image.isNull()
            colors.append(image.pixelColor(image.width()//2,image.height()//2))
        assert colors[0].red() > 180 and colors[4].blue() > 180
        posts.append(prompt)
        return '{"segments":[3,1],"seconds":3,"orientation":"keep","captions":false}'
    monkeypatch.setattr(movie_plan_api,'generate_movie_plan',reply)
    timer=QTimer(w)
    def view():
        decision=next((d for d in w.findChildren(QDialog,'movieIntentConsent') if d.isVisible()),None)
        if decision is not None:
            assert not intents and not posts
            intents.append(decision.findChild(QPlainTextEdit,'movieApiPayload').toPlainText())
            decision.findChild(QPushButton,'confirmMovieApiSend').click()
            return
        match=next((d for d in w.findChildren(QDialog,'visualMovieConsent') if d.isVisible()),None)
        if match is None:
            return
        timer.stop()
        assert not posts
        dialogs.append(match.findChild(QPlainTextEdit,'visualMoviePayload').toPlainText())
        if approve:
            match.findChild(QPushButton,'confirmVisualMovieSend').click()
        else:
            match.reject()
    timer.timeout.connect(view)
    timer.start(10)
    before=w.project.to_dict()
    launch_sentence(w,app,'让观众从平静到心碎，最后留一点空白，三秒')
    pump_until(app,lambda: bool(opened() if approve else dialogs) or w.test_warnings,timeout=28)
    timer.stop()
    assert not w.test_warnings,w.test_warnings
    if approve:
        result,=opened()
        assert posts==dialogs
        assert [x.media_id for x in result.project.clips]==[sources[2].id,sources[0].id]
        assert result.project.duration_frames==90 and not result.project.captions
        assert [(c.start,c.source_in,c.duration) for c in result.project.clips]==[(0,7,45),(45,7,45)]
        assert result.project.name in ('Visual draft','画面剪辑草稿')
    else:
        assert not posts and not opened()
    assert w.project.to_dict()==before


@pytest.mark.parametrize(('url','protocol'),[
    ('https://gateway.example/v1','openai'),
    ('https://api.anthropic.com','anthropic'),
    ('https://generativelanguage.googleapis.com','gemini'),
])
def test_visual_payload_is_inline_and_only_approved_jpeg(url,protocol):
    from base64 import b64decode
    config=validated_session('Test',url,'vision-model','synthetic-key',protocol=protocol)
    jpg=bytes.fromhex('ffd800ffd9')
    pack=movie_plan_api._prepare(config,'Approved request.',(jpg,))
    data=json.loads(pack.body)
    if protocol=='gemini':
        sent=data['contents'][0]['parts'][1]['inline_data']['data']
    elif protocol=='anthropic':
        sent=data['messages'][0]['content'][1]['source']['data']
    else:
        sent=data['messages'][0]['content'][1]['image_url']['url'].split(',',1)[1]
    assert b64decode(sent)==jpg
    assert b'synthetic-key' not in pack.body
    with pytest.raises(movie_plan_api.MoviePlanApiError):
        movie_plan_api._prepare(config,'Do not include a file reference.',('file:///private.jpg',))

def test_visual_duration_overrun_keeps_model_order_at_fractional_fps(tmp_path):
    from lumen.model import Media,Project
    from lumen.movie_model_plan import Candidate,PlanInput,_fingerprint
    from lumen.movie_visual_plan import VisualMovie,build_visual_movie
    path=tmp_path/'video.mp4'
    path.write_bytes(b'not decoded in this planning test')
    project=Project(fps_num=30000,fps_den=1001,media=[Media('src',str(path),'Source',75,1920,1080,True,True)])
    rows=tuple(Candidate(i+1,0,150*i,150*i+119,'') for i in range(8))
    plan=PlanInput(project,rows,_fingerprint(project.media),'')
    before=project.to_dict()
    seq=[8,1,6,2,3,7,5,4]
    reply=json.dumps({'segments':seq,'seconds':30,'orientation':'keep','captions':False})
    with pytest.raises(ValueError,match='exceed the requested duration'):
        build_model_movie(plan,reply)
    draft=build_visual_movie(VisualMovie(plan,()),reply)
    assert draft.duration_frames==899 and len(draft.clips)==8
    for clip,i in zip(draft.clips,seq):
        row=rows[i-1]
        assert row.start <= clip.source_in < clip.source_out <= row.end
    assert not draft.captions and project.to_dict()==before


@pytest.mark.parametrize('source_kind', ['separate', 'embedded', 'silent'])
def test_music_prompt_montage_uses_native_beat_frames(app,window,opened,tmp_path,monkeypatch,source_kind):
    from lumen.media import probe
    from lumen.media_process import run
    from lumen.media import ffmpeg_binary
    from lumen.movie_tools import normalize_tool_result
    from test_movie_music import pulse_file
    w=window
    w.show()
    sources=[video(tmp_path/f'private-{color}.mp4',color) for color in ('red','blue')]
    audio_path=tmp_path/'private-beat.wav'
    pulse_file(audio_path)
    if source_kind=='separate':
        from lumen.model import Media
        music=Media('music',str(audio_path),'Beat', 6,has_video=False,has_audio=True)
        install_media(w,[*sources,music])
        w.bin.setCurrentRow(next(i for i in range(w.bin.count())
                                if w.bin.item(i).data(Qt.ItemDataRole.UserRole)==music.id))
    elif source_kind=='embedded':
        embedded=tmp_path/'muxed-private.mp4'
        run([ffmpeg_binary(),'-v','error','-y','-stream_loop','2','-i',sources[0].path,'-i',str(audio_path),
             '-map','0:v','-map','1:a','-c:v','copy','-c:a','alac','-shortest',str(embedded)],check=True)
        music=probe(str(embedded))
        assert music.has_audio and music.audio_offset==0
        sources[0]=music
        install_media(w,sources)
    else:
        install_media(w,sources)
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session=validated_session('Synthetic','https://gateway.example/v1','visual-model','not-a-real-key')
    monkeypatch.setattr(asr,'transcribe',lambda *a,**k:pytest.fail('No transcription'))
    calls=[]
    prompt='用素材里的音乐踩点，画面先蓝后红，剪成三秒'
    def reply(subject,request,*,cancel,images=(),tool):
        assert request==prompt
        calls.append(tool.stage)
        if tool.stage=='route':
            return normalize_tool_result(tool,[('plan_music_edit',{})])
        assert len(images)==4 and all(b.startswith(b'\xff\xd8') for b in images)
        assert 'music_sync' in tool.context and 'private-' not in tool.context
        assert 'BPM' not in tool.context and 'wave' not in tool.context
        return '{"segments":[2,1],"seconds":3,"orientation":"keep","captions":false}'
    monkeypatch.setattr(movie_plan_api,'generate_movie_plan',reply)
    timer=QTimer(w)
    def review():
        for name,button in [('movieIntentConsent','confirmMovieApiSend'),('visualMovieConsent','confirmVisualMovieSend')]:
            modal=next((d for d in w.findChildren(QDialog,name) if d.isVisible()),None)
            if modal is not None:
                modal.findChild(QPushButton,button).click()
                return
    timer.timeout.connect(review)
    timer.start(10)
    before=w.project.to_dict()
    launch_sentence(w,app,prompt)
    pump_until(app,lambda:opened() or w.test_warnings,timeout=35)
    timer.stop()
    assert w.project.to_dict()==before
    if source_kind=='silent':
        assert calls==['route']
        assert w.test_warnings and not opened()
        return
    assert not w.test_warnings,w.test_warnings
    assert calls==['route','visual']
    result,=opened()
    first,second,bed=result.project.clips
    assert [first.media_id,second.media_id]==[sources[1].id,sources[0].id]
    assert not first.source_audio_enabled and not second.source_audio_enabled
    assert bed.media_id==music.id and bed.start==0 and bed.source_in==0
    assert bed.source_audio_enabled and bed.end==result.project.duration_frames==90
    assert second.start in {m.start_frame for m in result.project.timeline_markers}
    assert min(abs(second.start-f) for f in range(7,90,15))<=1
    # The real rendered audio remains continuous across the picture cut.
    from copy import deepcopy
    from lumen.audio_export import export_project_audio
    from lumen.movie_music import assess_music, _decode_mono_pcm
    out=tmp_path/'rendered-montage.wav'
    export_project_audio(result.project,out)
    expected=deepcopy(result.project)
    expected.clips=[expected.clips[-1]]
    solo=tmp_path/'expected-continuous-music.wav'
    export_project_audio(expected,solo)
    import wave
    with wave.open(str(out),'rb') as rendered, wave.open(str(solo),'rb') as continuous:
        assert rendered.getnframes()==continuous.getnframes()==144000
        assert rendered.readframes(144000)==continuous.readframes(144000)
    pcm=_decode_mono_pcm(str(out),0,3,local_only=True)
    _,_,beats=assess_music(pcm,30)
    assert min(abs(second.start-f) for f,_ in beats)<=1

    assert not result.project.captions
