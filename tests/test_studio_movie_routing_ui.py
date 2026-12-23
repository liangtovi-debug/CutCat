"""Launch the actual movie buttons while substituting only external model calls."""
import json
from threading import Event
from time import monotonic, sleep

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox, QPlainTextEdit, QPushButton

from lumen import movie_plan_api, movie_plan_local
from lumen.api_settings import ApiSettingsSession
from lumen.model import Media
from lumen.movie_tools import normalize_tool_result
from test_studio_playback_integration import app, make_editor

MOOD = '  用素材里的音乐卡点，剪一条情绪漫剪。\n结尾留空镜。  '
SPEECH = '只按访谈对白挑选最有用的回答。'
UNCLEAR = '就那个。'


def setup(w, tmp_path):
    path = tmp_path / 'clip.mp4'
    # Planning is spied downstream; never read actual user media.
    path.write_bytes(b'synthetic placeholder')
    w.editor.add_media(Media('source', str(path), 'Synthetic', 8, 640, 360, True, True))
    w.refresh()


def choose_mode(w, mode):
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData(mode))


def launch(w, button, request, *, accept=True):
    shown = []

    def review():
        dialog = QApplication.activeModalWidget()
        if dialog is None or dialog.objectName() != 'movieIntentConsent':
            return
        payload = dialog.findChild(QPlainTextEdit, 'movieApiPayload')
        shown.append(('review', payload.toPlainText()))
        if accept:
            dialog.findChild(QPushButton, 'confirmMovieApiSend').click()
        else:
            dialog.reject()

    def edit():
        dialog = QApplication.activeModalWidget()
        if dialog is None or dialog.objectName() != 'sentenceMovieDialog':
            return
        field = dialog.findChild(QPlainTextEdit, 'sentenceMovieRequest')
        shown.append(('request', dialog.windowTitle(), field.toPlainText()))
        if request is not None:
            field.setPlainText(request)
        QTimer.singleShot(0, w, review)
        dialog.findChild(QPushButton, 'submitSentenceMovie').click()
        if dialog.isVisible():
            shown.append(('error', 'editor did not submit'))
            dialog.reject()

    QTimer.singleShot(0, w, edit)
    getattr(w, button).click()
    return shown


def wait_until(app, predicate):
    deadline = monotonic() + 4.0
    while not predicate() and monotonic() < deadline:
        app.processEvents()
        sleep(.005)
    assert predicate()


@pytest.mark.parametrize('button,request_text,tool_name,route', [
    ('quick_movie_button', MOOD, 'plan_music_edit', 'music'),
    ('sentence_movie_button', MOOD, 'plan_music_edit', 'music'),
    ('quick_movie_button', '画面从温暖到冷清，不要口播。', 'plan_visual_edit', 'visual'),
    ('quick_movie_button', SPEECH, 'plan_spoken_edit', 'speech'),
    ('quick_movie_button', UNCLEAR, 'unsupported_edit', 'unsupported'),
    ('quick_movie_button', None, 'plan_visual_edit', 'visual'),
])
def test_api_movie_button_routes_original_text_only_after_consent(
        app, make_editor, monkeypatch, tmp_path, button, request_text, tool_name, route):
    w = make_editor()
    setup(w, tmp_path)
    choose_mode(w, 'api')
    config = ApiSettingsSession('Fake', 'https://provider.invalid/v1', 'fixture')
    w.api_settings_session = config
    invoked, planned, notices = [], [], []

    def fake_api(session, prompt, *, cancel, tool):
        assert type(cancel) is Event
        invoked.append((session, prompt, tool.stage, tool.context))
        return normalize_tool_result(tool, [(tool_name, {})])

    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', fake_api)
    monkeypatch.setattr(w, '_begin_visual_movie',
                        lambda _cfg, prompt, *, music_ids: planned.append(('music' if music_ids is not None else 'visual', prompt)))
    monkeypatch.setattr(w, '_begin_model_movie',
                        lambda _mode, _cfg, prompt, **kw: planned.append(('speech', prompt)))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: notices.append(a[2]))
    shown = launch(w, button, request_text)
    assert [row[0] for row in shown] == ['request', 'review']
    original = request_text if request_text is not None else shown[0][2]
    assert shown[0][1] == ('One-click movie' if button == 'quick_movie_button' else 'Edit with one sentence')
    if request_text is None:
        assert 'best total duration' in original and '30 seconds' not in original and 'spoken' not in original
    assert shown[1] == ('review', original)
    wait_until(app, lambda: bool(planned or notices) and not w.jobs)
    assert invoked == [(config, original, 'route', '')]
    if route == 'unsupported':
        assert not planned and 'No speech draft was substituted' in notices[0]
    else:
        assert planned == [(route, original)] and not notices


def test_one_click_api_decline_does_not_contact_model(app, make_editor, monkeypatch, tmp_path):
    w = make_editor()
    setup(w, tmp_path)
    choose_mode(w, 'api')
    w.api_settings_session = ApiSettingsSession('Fake', 'https://provider.invalid/v1', 'fixture')
    calls = []
    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', lambda *a, **k: calls.append(a))
    monkeypatch.setattr(w, '_begin_model_movie', lambda *a, **k: calls.append(a))
    shown = launch(w, 'quick_movie_button', MOOD, accept=False)
    assert shown[-1] == ('review', MOOD)
    app.processEvents()
    assert not calls and not w.jobs


@pytest.mark.parametrize('request_text, prediction', [
    (MOOD, 'visual'),
    ('从对白里挑口播高光，再美颜磨皮。', 'speech'),
    ('按镜头里的人物表情剪辑访谈片段，加字幕。', 'speech'),
    ('Pick spoken highlights and apply a beauty filter to every shot.', 'speech'),
])
def test_one_click_local_visual_does_not_fall_back_to_speech(
        app, make_editor, monkeypatch, tmp_path, request_text, prediction):
    w = make_editor()
    setup(w, tmp_path)
    choose_mode(w, 'local')
    record = object()
    monkeypatch.setattr(w, '_configured_movie_local_model', lambda: record)
    invokes, notices, speech = [], [], []
    def fake_local(model, prompt, *, cancel, routing):
        invokes.append((model, json.loads(prompt.rsplit('\n', 1)[1])['editing_request'], routing))
        return json.dumps({'route': prediction})
    monkeypatch.setattr(movie_plan_local, 'generate_local_movie_plan', fake_local)
    monkeypatch.setattr(w, '_begin_model_movie', lambda *a, **k: speech.append(a))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: notices.append(a[2]))
    shown = launch(w, 'quick_movie_button', request_text)
    assert [row[0] for row in shown] == ['request']
    wait_until(app, lambda: bool(notices) and not w.jobs)
    assert invokes == [(record, request_text, True)]
    assert 'image-capable API model' in notices[0] and not speech


def test_local_default_tracks_mode_without_overwriting_user_edits(
        app, make_editor, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QComboBox
    from lumen.i18n import tr
    from lumen.ui_quick_movie import LOCAL_ONE_CLICK_DEFAULT, ONE_CLICK_DEFAULT
    w = make_editor()
    setup(w, tmp_path)
    choose_mode(w, 'local')
    before = w.project.to_dict()
    shown = []
    def review():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        try:
            field = dialog.findChild(QPlainTextEdit, 'sentenceMovieRequest')
            mode = dialog.findChild(QComboBox, 'movieEngineChoice')
            shown.append(field.toPlainText())
            mode.setCurrentIndex(mode.findData('api'))
            shown.append(field.toPlainText())
            field.setPlainText(SPEECH)
            mode.setCurrentIndex(mode.findData('local'))
            shown.append(field.toPlainText())
        finally:
            dialog.reject()
    QTimer.singleShot(0, w, review)
    w.quick_movie_button.click()
    assert shown == [tr(LOCAL_ONE_CLICK_DEFAULT), tr(ONE_CLICK_DEFAULT), SPEECH]
    assert not w.jobs and w.project.to_dict() == before


def test_one_click_quick_assembly_still_opens_draft_without_prompt(make_editor, monkeypatch):
    w = make_editor()
    choose_mode(w, 'quick')
    calls = []
    draft = object()
    monkeypatch.setattr(w, '_prepare_movie_draft', lambda *a: calls.append(a) or draft)
    monkeypatch.setattr(w, '_publish_movie_draft_when_ready', lambda *a: calls.append(a))
    w.quick_movie_button.click()
    assert calls == [(None, 'keep'), (draft, False)]


@pytest.mark.parametrize('send_images,switch_during_plan', [
    (False, False), (True, False), (True, True),
])
def test_one_click_visual_draft_requires_separate_picture_consent(
        app, make_editor, monkeypatch, tmp_path, request, send_images, switch_during_plan):
    import subprocess
    from lumen.media import ffmpeg_available, ffmpeg_binary, probe

    if not ffmpeg_available():
        pytest.skip('FFmpeg required for actual picture sampling')
    path = tmp_path / 'synthetic.mkv'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                    'color=orange:size=64x48:rate=30:d=2', '-an', '-c:v', 'ffv1',
                    '-color_range', 'tv', '-color_primaries', 'bt709', '-color_trc',
                    'bt709', '-colorspace', 'bt709', str(path)], check=True, timeout=15)
    w = make_editor()
    w.editor.add_media(probe(path))
    w.refresh()
    choose_mode(w, 'api')
    w.api_settings_session = ApiSettingsSession('Fake', 'https://provider.invalid/v1', 'fixture')
    host = w._project_tabs
    before = w.project.to_dict()
    original = '按画面剪一秒，不要字幕。'
    calls = []
    reviewed = []
    entered_plan, release_plan = Event(), Event()

    def fake_api(session, prompt, *, cancel, tool, images=()):
        calls.append((tool.stage, prompt, len(images)))
        if tool.stage == 'route':
            return normalize_tool_result(tool, [('plan_visual_edit', {})])
        if switch_during_plan:
            entered_plan.set()
            if not release_plan.wait(8):
                raise RuntimeError('fixture did not release visual planning')
        first_id = json.loads(tool.context)['candidates'][0][0]
        return normalize_tool_result(tool, [('create_edit_draft', {
            'segments': [first_id], 'seconds': 1, 'orientation': 'keep', 'captions': False,
        })])

    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', fake_api)
    monkeypatch.setattr(w, '_begin_model_movie', lambda *a, **k: pytest.fail('visual task entered speech'))
    timer = QTimer(w)

    def handle_thumbnails():
        dialog = QApplication.activeModalWidget()
        if dialog is None or dialog.objectName() != 'visualMovieConsent':
            return
        timer.stop()
        payload = dialog.findChild(QPlainTextEdit, 'visualMoviePayload')
        reviewed.append((payload.toPlainText(), list(calls)))
        if send_images:
            dialog.findChild(QPushButton, 'confirmVisualMovieSend').click()
        else:
            dialog.reject()

    timer.timeout.connect(handle_thumbnails)
    timer.start(10)
    request.addfinalizer(timer.stop)
    def clean_draft():
        for page in host.pages()[1:]:
            page.dirty = False
    request.addfinalizer(clean_draft)
    shown = launch(w, 'quick_movie_button', original)
    assert shown[-1] == ('review', original)
    if switch_during_plan:
        try:
            wait_until(app, entered_plan.is_set)
            other = type(w)(ui_language='en', workspace_settings=w.workspace_settings,
                            recovery_root=tmp_path / 'other-visual-recovery')
            host.add_draft(other)
        finally:
            release_plan.set()
        wait_until(app, lambda: not w.jobs)
        for _ in range(4):
            app.processEvents()
        assert host.pages() == (w, other) and host.tabs.currentWidget() is other
        assert w.project.to_dict() == before
        assert calls == [('route', original, 0), ('visual', original, 2)]
        return
    wait_until(app, lambda: bool(reviewed) and not w.jobs
               and (not send_images or host.tabs.count() == 2))
    assert reviewed == [(original, [('route', original, 0)])]
    assert w.project.to_dict() == before
    if send_images:
        assert calls == [('route', original, 0), ('visual', original, 2)]
        draft = host.tabs.currentWidget()
        assert draft is not w and draft._project_tabs is host
        assert draft.project.duration_frames == 30 and not draft.project.captions
    else:
        assert calls == [('route', original, 0)]
        assert host.pages() == (w,)


@pytest.mark.parametrize('switch_back', [False, True])
@pytest.mark.parametrize('fail', [False, True])
def test_one_click_route_cannot_interrupt_another_project(
        app, make_editor, monkeypatch, tmp_path, switch_back, fail):
    w = make_editor()
    setup(w, tmp_path)
    choose_mode(w, 'api')
    w.api_settings_session = ApiSettingsSession('Fake', 'https://provider.invalid/v1', 'fixture')
    host = w._project_tabs
    other = type(w)(ui_language='en', workspace_settings=w.workspace_settings,
                    recovery_root=tmp_path / 'other-recovery')
    entered, release = Event(), Event()
    planned, warnings = [], []

    def fake_api(session, prompt, *, cancel, tool):
        entered.set()
        if not release.wait(8):
            raise RuntimeError('fixture did not release')
        if fail:
            raise ValueError('fixture network failure')
        return normalize_tool_result(tool, [('plan_music_edit', {})])

    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', fake_api)
    monkeypatch.setattr(w, '_begin_visual_movie', lambda *a, **k: planned.append(a))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    try:
        assert launch(w, 'quick_movie_button', MOOD)[-1] == ('review', MOOD)
        wait_until(app, entered.is_set)
        host.add_draft(other)
        assert host.tabs.currentWidget() is other
        if switch_back:
            host.tabs.setCurrentWidget(w)
    finally:
        release.set()
    wait_until(app, lambda: not w.jobs)
    for _ in range(4):
        app.processEvents()
    assert host.tabs.currentWidget() is (w if switch_back else other)
    assert not planned and not warnings
    assert w.progress_bar.value() == 0
    assert 'Ready' in w.progress_label.text()


def test_music_montage_exposes_measured_capacity_before_model_selection(
        app, make_editor, monkeypatch, tmp_path, request):
    from fractions import Fraction
    from PySide6.QtCore import QByteArray, QBuffer, QIODevice
    from PySide6.QtGui import QImage
    from lumen import movie_music, movie_visual_plan
    from lumen.movie_model_plan import _fingerprint

    picture = QImage(32, 32, QImage.Format.Format_RGB32)
    picture.fill(0xffaa5511)
    encoded = QByteArray()
    buffer = QBuffer(encoded)
    assert buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert picture.save(buffer, 'JPEG')
    jpeg = bytes(encoded)
    source_path, audio_path = tmp_path / 'sample.mkv', tmp_path / 'pulse.wav'
    source_path.write_bytes(b'synthetic video placeholder')
    audio_path.write_bytes(b'synthetic soundtrack placeholder')
    video = Media('source', str(source_path), 'Synthetic', 72, 640, 360, True, True)
    music = Media('music', str(audio_path), 'Private cue name', 20, has_video=False, has_audio=True)
    beats = tuple((round(Fraction(i*45, 2)), 1.0 if i % 4 == 0 else .6) for i in range(1, 27))
    pulse = movie_music.MusicPulse(80, .95, beats, 600, music, _fingerprint([music])[0])
    w = make_editor()
    assert w.project.fps == 30
    w.editor.add_media(video)
    w.editor.add_media(music)
    w.refresh()
    choose_mode(w, 'api')
    w.api_settings_session = ApiSettingsSession('Fake', 'https://provider.invalid/v1', 'fixture')
    host = w._project_tabs
    before = w.project.to_dict()
    original = '  \u7528\u7d20\u6750\u91cc\u7684\u97f3\u4e50\u5361\u70b9\uff0c\u526a\u621020\u79d2\u60c5\u7eea\u6f2b\u526a\n\u4e0d\u8981\u53e3\u64ad  '
    calls, reviews, warnings = [], [], []

    monkeypatch.setattr(movie_music, 'prepare_music', lambda *a, **kw: (pulse,))
    monkeypatch.setattr(movie_visual_plan, '_shot_windows',
                        lambda _p, _m, number, _last, _cancel:
                        [(number, i * 60, (i + 1) * 60) for i in range(36)])
    monkeypatch.setattr(movie_visual_plan, '_capture', lambda *a: jpeg)
    monkeypatch.setattr(w, '_begin_model_movie', lambda *a, **kw: pytest.fail('music entered speech'))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: warnings.append(a[2]))

    def fake_api(session, prompt, *, cancel, tool, images=()):
        calls.append((tool.stage, prompt, tool.context, len(images)))
        if tool.stage == 'route':
            return normalize_tool_result(tool, [('plan_music_edit', {})])
        context = json.loads(tool.context)
        capacity = dict(context.get('music_shot_limits', []))
        count = next((n for sec, n in reversed(sorted(capacity.items())) if sec <= 20), 36)
        return normalize_tool_result(tool, [('create_paced_edit_draft', {
            'segments': list(range(1, count + 1)), 'seconds': 20,
            'orientation': 'keep', 'captions': False, 'pace': 'build',
        })])

    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', fake_api)
    timer = QTimer(w)

    def review_pictures():
        dialog = QApplication.activeModalWidget()
        if dialog is not None and dialog.objectName() == 'visualMovieConsent':
            timer.stop()
            reviews.append((dialog.findChild(QPlainTextEdit, 'visualMoviePayload').toPlainText(),
                            dialog.findChild(QPlainTextEdit, 'movieCandidateData').toPlainText()))
            dialog.findChild(QPushButton, 'confirmVisualMovieSend').click()

    timer.timeout.connect(review_pictures)
    timer.start(10)
    request.addfinalizer(timer.stop)

    def clean_draft():
        for page in host.pages()[1:]:
            page.dirty = False
    request.addfinalizer(clean_draft)
    assert launch(w, 'sentence_movie_button', original)[-1] == ('review', original)
    wait_until(app, lambda: len(calls) == 2 and not w.jobs and (warnings or host.tabs.count() == 2))
    assert [(stage, prompt, count) for stage, prompt, _, count in calls] == [
        ('route', original, 0), ('visual', original, 36),
    ]
    context_text = calls[1][2]
    assert reviews == [(original, context_text)]
    assert str(audio_path) not in context_text and 'Private cue name' not in context_text
    assert not warnings
    assert w.project.to_dict() == before
    draft = host.tabs.currentWidget()
    assert draft is not w and draft._project_tabs is host
    assert draft.project.duration_frames == 600 and not draft.project.captions
    shots = [c for c in draft.project.clips if c.media_id == 'source']
    assert len(shots) == 27 and all(not c.source_audio_enabled for c in shots)
    assert {c.start for c in shots} == {0, *(f for f, _ in beats)}
    soundtrack, = [c for c in draft.project.clips if c.media_id == 'music']
    assert soundtrack.start == 0
    assert {m.start_frame for m in draft.project.timeline_markers} == {f for f, _ in beats}
