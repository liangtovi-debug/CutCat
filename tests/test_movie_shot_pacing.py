
from fractions import Fraction
from pathlib import Path
from statistics import median

from test_ui import app, window
from test_quick_movie_ui import opened

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.media_process import run
from lumen.model import Media, Project
from lumen.movie_music import MusicPulse, fit_music, paced_lengths
from lumen.movie_visual_plan import build_visual_movie, prepare_visual_movie
from lumen.movie_tools import movie_tool_spec, normalize_tool_result


def test_actual_hard_cuts_increase_candidate_capacity_and_preserve_source_ranges(tmp_path):
    fps=30
    rng=np.random.default_rng(101)
    pictures=[]
    durations=[52]*4+[26]*9+[13]*12
    for i, length in enumerate(durations):
        level=32 if i%2==0 else 220
        pixels=np.clip(level+rng.integers(-20,21,(48,64,3)),0,255).astype('uint8').tobytes()
        shot=[pixels]*length
        if i==2:
            shot[16:18]=[bytes([255])*(48*64*3)]*2
        pictures.extend(shot)
    path=tmp_path/'reference-pattern.mp4'
    run([ffmpeg_binary(),'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','64x48','-r','30',
         '-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(path)],
        input=b''.join(pictures),capture_output=True,check=True,timeout=25)
    media=probe(str(path))
    source=Project(media=[media],fps_num=fps,fps_den=1)
    before=source.to_dict()
    raw_prompt='  做成动漫漫剪，先慢后快。  '
    prepared=prepare_visual_movie(source,[media.id],raw_prompt,cancel=None,progress=lambda _:None)
    rows=prepared.plan.candidates
    assert len(rows)==25 and prepared.images_per_candidate==1 and len(prepared.images)==25
    ends=np.cumsum([0,*durations])
    assert [(x.start,x.end) for x in rows]==list(zip(ends[:-1],ends[1:]))
    spec=movie_tool_spec(prepared.plan.prompt,'visual')
    assert 'pacing' in spec.context and raw_prompt.strip() not in spec.context
    args={'segments':list(range(1,26)),'seconds':19,'orientation':'keep','captions':False,'pace':'build'}
    with pytest.raises(ValueError):
        normalize_tool_result(spec,[('create_paced_edit_draft',{**args,'pace':'invent'})])
    answer=normalize_tool_result(spec,[('create_paced_edit_draft',args)])
    draft=build_visual_movie(prepared,answer)
    assert draft.duration_frames==570 and len(draft.clips)==25
    for clip,row in zip(draft.clips,rows):
        assert row.start<=clip.source_in<clip.source_out<=row.end
    lengths=[clip.duration for clip in draft.clips]
    assert median(lengths[:4])>median(lengths[4:13])>median(lengths[13:])
    assert source.to_dict()==before


def test_pacing_matches_real_grid_without_recutting_audio():
    fps=Fraction(30)
    end=585
    lengths=[90]*25
    media=Media('music','unused','Test',30,has_audio=True,has_video=False)
    pulse=MusicPulse(138,.96,tuple((f, .85 if f%52==0 else .45) for f in range(13,900,13)),900,media,())
    got, timed=fit_music([pulse],lengths,end,fps,pace='build')
    assert got is pulse and sum(timed)==end
    assert len(timed)==25
    assert all(f%13==0 for f in np.cumsum(timed[:-1]))
    assert median(timed[:4])>median(timed[5:13])>median(timed[15:])
    relaxed=paced_lengths(lengths,end,'relax')
    assert median(relaxed[:8])<median(relaxed[-5:])


def _launch_reviewed(w, app, opened, prompt, calls, monkeypatch, record_property, *, timeout):
    """Exercise real consent buttons with a separate deadline in each Cocoa modal loop."""
    import json
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QLabel, QPlainTextEdit, QPushButton
    from lumen.i18n_widgets import QDialog
    from test_quick_movie_ui import launch_sentence
    from test_ui import pump_until

    expected = {
        'movieIntentConsent': ('movieApiPayload', 'confirmMovieApiSend', []),
        'visualMovieConsent': ('visualMoviePayload', 'confirmVisualMovieSend', ['route']),
    }
    real_exec = QDialog.exec
    events, failures = [], []
    session = w.api_settings_session

    def review(dialog):
        name = dialog.objectName()
        if name == 'sentenceMovieDialog':
            return real_exec(dialog)
        if name not in expected:
            failures.append(('unexpected dialog', name))
            return QDialog.DialogCode.Rejected
        payload, button, prior = expected[name]
        event = dict(dialog=name, clicks=0, accepted=0)
        events.append(event)
        dialog.accepted.connect(lambda: event.update(accepted=event['accepted'] + 1))

        def fail(reason):
            failures.append((name, reason))
            dialog.reject()

        def click():
            try:
                assert dialog.parentWidget() is w and dialog.isVisible()
                assert app.activeModalWidget() is dialog
                assert [e['dialog'] for e in events] == list(expected)[:len(events)]
                assert calls == prior and w.api_settings_session is session
                text = dialog.findChild(QPlainTextEdit, payload)
                assert text.isReadOnly() and text.toPlainText() == prompt
                labels = [x.text() for x in dialog.findChildren(QLabel)]
                assert any(session.base_url in label and session.model in label for label in labels)
                send = dialog.findChild(QPushButton, button)
                assert send.isVisible() and send.isEnabled()
                send.clicked.connect(lambda: event.update(clicks=event['clicks'] + 1))
                send.click()
            except BaseException as exc:
                # Qt callbacks cannot propagate pytest assertions through exec().
                fail(repr(exc))

        def expire():
            if 'result' not in event:
                fail('Timed out waiting for real consent button and dialog acceptance')

        QTimer.singleShot(0, dialog, click)
        QTimer.singleShot(4000, dialog, expire)
        result = real_exec(dialog)
        event['result'] = 'accepted' if result == QDialog.DialogCode.Accepted else 'rejected'
        if result != QDialog.DialogCode.Accepted or event['clicks'] != 1 or event['accepted'] != 1:
            failures.append((name, 'Missing or duplicate click/acceptance'))
        return result

    try:
        with monkeypatch.context() as consent:
            consent.setattr(QDialog, 'exec', review)
            launch_sentence(w, app, prompt)
            pump_until(app, lambda: opened() or w.test_warnings or failures, timeout=timeout)
    finally:
        record_property('consent_events', json.dumps(dict(events=events, failures=failures)))
    assert not failures, (events, failures)
    assert [e['dialog'] for e in events] == list(expected), events


def test_one_sentence_dense_shot_plan_uses_music_and_original_prompt(window,app,opened,tmp_path,monkeypatch,record_property):
    import json
    import wave
    from PySide6.QtCore import Qt
    from lumen import movie_plan_api
    from lumen.api_settings import validated_session
    from test_quick_movie_ui import install_media

    fps=30
    sr=16000
    # Real editable source: 25 shots spanning a slow opening and short climax.
    lengths=[65]*4+[34]*9+[17]*12
    raw=b''.join(bytes([24 if i%2==0 else 215])*(64*48*3*length)
                 for i,length in enumerate(lengths))
    path=tmp_path/'montage-private.mp4'
    run([ffmpeg_binary(),'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','64x48','-r','30',
         '-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(path)],
        input=raw,capture_output=True,check=True,timeout=25)
    wav_path=tmp_path/'pulse-private.wav'
    pcm=np.zeros(sr*24,dtype=np.float32)
    envelope=.78*np.sin(2*np.pi*84*np.arange(800)/sr)*np.exp(-38*np.arange(800)/sr)
    for index in range(54):
        frame=8+13*index
        a=round(frame*sr/fps)
        pcm[a:a+800]=envelope*(1 if index%4==0 else .6)
    with wave.open(str(wav_path),'wb') as handle:
        handle.setparams((1,2,sr,0,'NONE','not compressed'))
        handle.writeframes((pcm*32767).astype('<i2').tobytes())
    score=probe(str(wav_path))
    media=probe(str(path))
    w=window
    w.show()
    install_media(w,[media,score])
    w.bin.setCurrentRow(next(i for i in range(w.bin.count())
                            if w.bin.item(i).data(Qt.ItemDataRole.UserRole)==score.id))
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session=validated_session('Synthetic','https://gateway.example/v1','local-mock','fake-key')
    original='用素材里的音乐卡点，做一个先慢后快的20秒漫剪'
    calls=[]
    def reply(cfg,text,*,cancel,images=(),tool):
        assert text==original
        calls.append(tool.stage)
        if tool.stage=='route':
            return normalize_tool_result(tool,[('plan_music_edit',{})])
        data=json.loads(tool.context)
        assert data['images_per_candidate']==1 and len(data['candidates'])==len(images)==25
        assert 'private' not in tool.context and 'music_sync' in data and 'pacing' in data
        args=dict(segments=list(range(1,26)),seconds=20,orientation='keep',captions=False,pace='build')
        return normalize_tool_result(tool,[('create_paced_edit_draft',args)])
    monkeypatch.setattr(movie_plan_api,'generate_movie_plan',reply)
    before=w.project.to_dict()
    _launch_reviewed(w, app, opened, original, calls, monkeypatch, record_property, timeout=50)
    assert not w.test_warnings,w.test_warnings
    result,=opened()
    assert result.window() is w.window() and w.project.to_dict()==before
    assert calls==['route','visual']
    shots=result.project.clips[:-1]
    bed=result.project.clips[-1]
    assert len(shots)==25 and bed.media_id==score.id and bed.source_in==bed.start==0
    assert 597<=bed.end==result.project.duration_frames<=600
    assert all(c.start in {m.start_frame for m in result.project.timeline_markers} for c in shots[1:])
    played=[c.duration for c in shots]
    assert median(played[:4])>median(played[5:13])>median(played[15:])
    endpoints=np.cumsum([0,*lengths])
    assert all(a<=c.source_in<c.source_out<=b for c,a,b in zip(shots,endpoints[:-1],endpoints[1:]))


@pytest.mark.parametrize(('strong_phase', 'expected_cuts'), [
    (3, [225, 465, 705]),
    (0, [255, 495, 735]),
    (None, [225, 465, 705]),
])
def test_one_sentence_music_cut_follows_recorded_accents(
        window, app, opened, tmp_path, monkeypatch, record_property, strong_phase, expected_cuts):
    """Only pulse strength changes; the real UI must not fit a plain BPM grid."""
    import json
    import wave

    from PySide6.QtCore import Qt

    from lumen import asr, movie_plan_api
    from lumen.api_settings import validated_session
    from lumen.audio_beat import SAMPLE_RATE
    from test_quick_movie_ui import install_media

    fps = 60
    frames_per_shot = fps * 6
    picture_path = tmp_path / 'picture.mp4'
    pictures = b''.join(bytes([level]) * (64 * 48 * 3 * frames_per_shot)
                        for level in (24, 218, 24, 218))
    run([ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
         '-s', '64x48', '-r', str(fps), '-i', 'pipe:0', '-c:v', 'libx264',
         '-pix_fmt', 'yuv420p', '-threads', '1', str(picture_path)],
        input=pictures, capture_output=True, check=True, timeout=25)
    audio_path = tmp_path / 'music.wav'
    pcm = np.zeros(16 * SAMPLE_RATE, dtype=np.float32)
    t = np.arange(SAMPLE_RATE // 25) / SAMPLE_RATE
    kick = np.sin(2 * np.pi * 82 * t) * np.exp(-35 * t)
    beat_frames = list(range(15, 16 * fps, 30))
    for index, frame in enumerate(beat_frames):
        start = frame * SAMPLE_RATE // fps
        level = .64 if strong_phase is None else (.88 if index % 4 == strong_phase else .55)
        pcm[start:start + len(kick)] = level * kick
    with wave.open(str(audio_path), 'wb') as handle:
        handle.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
        handle.writeframes((pcm * 32767).astype('<i2').tobytes())

    picture, music = probe(str(picture_path)), probe(str(audio_path))
    w = window
    w.project.fps_num, w.project.fps_den = fps, 1
    w.show()
    install_media(w, [picture, music])
    w.bin.setCurrentRow(next(i for i in range(w.bin.count())
                            if w.bin.item(i).data(Qt.ItemDataRole.UserRole) == music.id))
    assert w.selected_media_ids() == [music.id]
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session = validated_session('Fixture', 'https://provider.invalid/v1', 'mock', 'fake-key')
    monkeypatch.setattr(asr, 'transcribe', lambda *a, **kw: pytest.fail('Music montage entered speech'))
    prompt = '\u7528\u7d20\u6750\u91cc\u7684\u97f3\u4e50\u5361\u70b9\uff0c\u526a\u621016\u79d2\u60c5\u7eea\u6f2b\u526a\u3002'
    order = [4, 2, 1, 3]
    calls = []

    def model_reply(config, text, *, cancel, tool, images=()):
        calls.append(tool.stage)
        assert text == prompt
        if tool.stage == 'route':
            return normalize_tool_result(tool, [('plan_music_edit', {})])
        assert tool.stage == 'visual' and len(images) == 8
        assert json.loads(tool.context)['candidates'] == [
            [i + 1, 1, i * frames_per_shot, (i + 1) * frames_per_shot] for i in range(4)]
        return normalize_tool_result(tool, [('create_paced_edit_draft', dict(
            segments=order, seconds=16, orientation='keep', captions=False, pace='steady'))])

    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', model_reply)
    before = w.project.to_dict()
    _launch_reviewed(w, app, opened, prompt, calls, monkeypatch, record_property, timeout=55)
    assert not w.test_warnings, w.test_warnings
    assert calls == ['route', 'visual']
    result, = opened()
    draft = result.project
    assert result.window() is w.window() and w.project.to_dict() == before
    assert len(draft.clips) == 5 and not draft.captions
    *shots, bed = draft.clips
    assert [shot.start for shot in shots] == [0, *expected_cuts]
    assert [shot.end for shot in shots] == [*expected_cuts, 16 * fps]
    for shot, number in zip(shots, order):
        assert shot.media_id == picture.id and not shot.source_audio_enabled
        assert (number - 1) * frames_per_shot <= shot.source_in < shot.source_out <= number * frames_per_shot
    assert bed.media_id == music.id and bed.source_audio_enabled
    assert bed.start == bed.source_in == 0 and bed.end == draft.duration_frames == 16 * fps
    assert [marker.start_frame for marker in draft.timeline_markers] == beat_frames
    assert all(marker.soundtrack_clip_id == bed.id for marker in draft.timeline_markers)
