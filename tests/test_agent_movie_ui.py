"""Cocoa-compatible tests using real media bin selection, window and commands."""

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QPlainTextEdit, QPushButton

from lumen import movie_plan_api
from lumen.api_settings import ApiSettingsSession
from lumen.media import probe
from test_movie_music import pulse_file
from test_quick_movie_ui import install_media, video
from test_studio_movie_routing_ui import launch, wait_until
from test_studio_playback_integration import app, make_editor


def sources(w, tmp_path, music=False):
    media = [video(tmp_path / f'{letter}.mp4', color)
             for letter, color in zip('ABCD', ('black', 'white', 'red', 'green'))]
    song = tmp_path / 'calibration.wav'
    pulse_file(song)
    sound = probe(song)
    install_media(w, [*media, sound])
    chosen = [media[0].id, media[1].id]
    if music:
        chosen.append(sound.id)
    for i in range(w.bin.count()):
        row = w.bin.item(i)
        row.setSelected(row.data(Qt.ItemDataRole.UserRole) in chosen)
    assert set(w.selected_media_ids()) == set(chosen)
    return chosen


def cleanup(w):
    for page in w._project_tabs.pages():
        page.dirty = False


@pytest.mark.parametrize('entry', ['mcp', 'agent'])
def test_selection_protected_in_real_tab(make_editor, tmp_path, entry):
    w = make_editor(shortcut_platform='macos')
    ids = sources(w, tmp_path)
    w.agent_vision_toggle.setChecked(False)
    before = w.project.to_dict(), w.editor.revision, w.dirty
    try:
        if entry == 'mcp':
            answer = w.mcp_handler.handle_jsonrpc({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                'params': {'name': 'assemble_movie_draft', 'arguments': {'seconds': 3}}})
            assert not answer['result']['isError']
        else:
            w.agent_prompt_input.setText('剪成3秒')
            w.agent_send_button.click()
        print(entry, 'selected', len(ids), 'used in original after', len(w.project.clips),
              'tabs', len(w._project_tabs.pages()), 'revision delta', w.editor.revision - before[1])
        assert (w.project.to_dict(), w.editor.revision, w.dirty) == before
        original, target = w._project_tabs.pages()
        assert original is w and w._project_tabs.tabs.currentWidget() is target
        assert {m.id for m in target.project.media} == set(ids)
        assert {c.media_id for c in target.project.clips} == set(ids)
        assert target.project.duration_frames == 90
        assert target.dirty and target.project_path is None
    finally:
        cleanup(w)


def test_live_in_place_undo_redo(make_editor, tmp_path):
    w = make_editor(shortcut_platform='macos')
    ids = sources(w, tmp_path)
    w.agent_vision_toggle.setChecked(False)
    before = w.project.to_dict()
    rev = w.editor.revision
    answer = w.send_agent_chat_prompt('剪成3秒竖屏', open_new_tab=False)
    assert answer.changed
    print('selected', len(ids), 'used', len(w.project.clips), 'revision delta', w.editor.revision - rev)
    assert w.editor.revision == rev + 1
    assert len(w._project_tabs.pages()) == 1
    done = w.project.to_dict()
    assert {c.media_id for c in w.project.clips} == set(ids) and w.project.duration_frames == 90
    w.agent_undo_button.click()
    assert w.project.to_dict() == before
    w.redo()
    assert w.project.to_dict() == done


@pytest.mark.parametrize('engine', ['quick', 'local', 'agent', 'sentence'])
def test_quick_button_really_uses_selected_track(make_editor, app, tmp_path, monkeypatch, engine):
    w = make_editor()
    ids = sources(w, tmp_path, music=True)
    mode = 'local' if engine == 'local' else 'quick'
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData(mode))
    assert w.movie_engine_choice.currentData() == mode
    if engine == 'local':
        from lumen.ui_quick_movie import LOCAL_ONE_CLICK_DEFAULT
        from lumen.i18n import tr
        exec_dialog = QDialog.exec

        def review(dialog):
            if dialog.objectName() == 'sentenceMovieDialog':
                assert dialog.findChild(QPlainTextEdit, 'sentenceMovieRequest').toPlainText() == tr(LOCAL_ONE_CLICK_DEFAULT)
                QTimer.singleShot(0, dialog.findChild(QPushButton, 'submitSentenceMovie').click)
                QTimer.singleShot(3000, dialog, dialog.reject)
            return exec_dialog(dialog)

        monkeypatch.setattr(QDialog, 'exec', review)
        monkeypatch.setattr(w, '_begin_model_movie', lambda *a, **kw: pytest.fail('Unexpected speech'))
    before = w.project.to_dict()
    try:
        if engine == 'agent':
            w.send_agent_chat_prompt('用选中的音乐卡点，剪成3秒')
        elif engine == 'sentence':
            from test_quick_movie_ui import launch_sentence
            launch_sentence(w, app, '用选中的音乐卡点，剪成3秒')
        else:
            w.quick_movie_button.click()
        wait_until(app, lambda: len(w._project_tabs.pages()) == 2 and not w.jobs)
        draft = w._project_tabs.pages()[-1].project
        assert w.project.to_dict() == before
        pictures = [c for c in draft.clips if draft.is_video_track(c.track)]
        tracks = [c for c in draft.clips if draft.is_audio_track(c.track)]
        print('quick pictures', len(pictures), 'tracks', len(tracks), 'markers', len(draft.timeline_markers))
        bed, = tracks
        if engine in ('agent', 'sentence'):
            assert draft.duration_frames == 90
        assert bed.media_id == ids[2] and bed.duration == draft.duration_frames
        assert {c.media_id for c in pictures} == set(ids[:2])
        assert all(not c.source_audio_enabled for c in pictures)
        assert pictures[1].start in {m.start_frame for m in draft.timeline_markers}
    finally:
        cleanup(w)


@pytest.mark.parametrize('transfer', [True, False])
def test_unsupported_does_not_submit_or_upload(make_editor, tmp_path, monkeypatch, transfer):
    w = make_editor()
    sources(w, tmp_path)
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('quick'))
    calls = []
    monkeypatch.setattr(w, 'send_agent_chat_prompt', lambda *a: calls.append(a))
    prompt = '  剪成3秒并添加特效  '
    idle = []
    def fill():
        dialog = QApplication.activeModalWidget()
        dialog.findChild(QPlainTextEdit, 'sentenceMovieRequest').setPlainText(prompt)
        dialog.findChild(QPushButton, 'openAgentChatFromMovie' if transfer else 'submitSentenceMovie').click()
        idle.append(dialog.isVisible())
        dialog.reject()
    QTimer.singleShot(0, w, fill)
    w.sentence_movie_button.click()
    assert not calls and idle == [not transfer]
    if transfer:
        assert w.agent_prompt_input.text() == prompt


@pytest.mark.parametrize('button', ['quick_movie_button', 'sentence_movie_button'])
def test_mood_never_opens_transcript(make_editor, app, tmp_path, monkeypatch, button):
    w = make_editor()
    sources(w, tmp_path, music=True)
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session = ApiSettingsSession('Stub', 'https://provider.invalid/v1', 'fake')
    calls, speech, notes = [], [], []
    def offline(_config, request, *, cancel, tool):
        calls.append((tool.stage, request))
        return '{"route":"speech"}'
    monkeypatch.setattr(w, '_begin_model_movie', lambda *a, **k: speech.append(a))
    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', offline)
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: notes.append(a[2]))
    request = '  画面从平静走向心碎，用配乐卡点，剪成3秒情绪混剪。  '
    launch(w, button, request)
    wait_until(app, lambda: not w.jobs and bool(speech or notes))
    assert calls == [('route', request)] and not speech and notes
    assert not w.project.clips and len(w._project_tabs.pages()) == 1


@pytest.mark.parametrize('entry', ['agent-tab', 'agent-replace', 'agent-decline', 'agent-cancel',
                                    'agent-duration', 'sentence_movie_button', 'quick_movie_button'])
def test_exact_review_music_workflow(make_editor, app, tmp_path, monkeypatch, entry):
    from PySide6.QtGui import QImage
    from lumen import asr, cutcat_agent
    from lumen.model import Project
    from lumen.movie_tools import normalize_tool_result

    w = make_editor(shortcut_platform='macos')
    ids = sources(w, tmp_path, music=True)
    w.agent_engine_choice.setCurrentIndex(w.agent_engine_choice.findData('api'))
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('api'))
    w.api_settings_session = ApiSettingsSession('Offline', 'https://provider.invalid/v1', 'stub')
    before, revision = w.project.to_dict(), w.editor.revision
    host = w._project_tabs
    original = '  用选中的音乐卡点，画面先白后黑，剪成三秒情绪混剪。\n不需要口播。  '
    reviews, calls, errors, questions = [], [], [], []

    def forbidden(*args, **kwargs):
        pytest.fail('No speech, generic Agent transport or current frame in the movie workflow')

    def fake(config, prompt, *, cancel, tool, images=()):
        calls.append((tool.stage, prompt, len(images)))
        assert reviews[-1] == (tool.stage, prompt)
        assert prompt == original and str(tmp_path) not in tool.context
        if tool.stage == 'route':
            assert not images and not tool.context
            # A selected soundtrack still has to be honored if the model
            # classifies the request as an ordinary visual montage.
            return normalize_tool_result(tool, [('plan_visual_edit', {})])
        assert tool.stage == 'visual' and len(images) == 4
        assert 'music_sync' in tool.context and 'transcript' not in tool.context
        assert all(m not in tool.context for m in ids)
        levels = [QImage.fromData(img, 'JPEG').pixelColor(1, 1).lightness() for img in images]
        assert max(levels[:2]) < 10 and min(levels[2:]) > 245
        if entry == 'agent-cancel':
            cancel.set()
        return normalize_tool_result(tool, [('create_edit_draft', {
            'segments': [2, 1], 'seconds': 1 if entry == 'agent-duration' else 3,
            'orientation': 'keep', 'captions': False,
        })])

    def confirm(*args):
        questions.append(str(args[2]))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, 'question', confirm)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: errors.append(str(a[2])))
    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', fake)
    monkeypatch.setattr(cutcat_agent, '_plan_with_openai_api', forbidden)
    monkeypatch.setattr(w, '_capture_current_agent_frame_rgb', forbidden)
    monkeypatch.setattr(asr, 'transcribe', forbidden)

    def approve(modal):
        if modal.objectName() == 'movieIntentConsent':
            reviews.append(('route', modal.findChild(QPlainTextEdit, 'movieApiPayload').toPlainText()))
            modal.findChild(QPushButton, 'confirmMovieApiSend').click()
        elif modal.objectName() == 'visualMovieConsent':
            reviews.append(('visual', modal.findChild(QPlainTextEdit, 'visualMoviePayload').toPlainText()))
            if entry == 'agent-decline':
                modal.reject()
            else:
                modal.findChild(QPushButton, 'confirmVisualMovieSend').click()

    from lumen.i18n_widgets import QDialog
    real_exec = QDialog.exec

    def review_when_open(modal):
        # An independent timer per modal also works in nested Cocoa event loops.
        if modal.objectName() in ('movieIntentConsent', 'visualMovieConsent'):
            QTimer.singleShot(0, modal, lambda: approve(modal))
            QTimer.singleShot(4000, modal, modal.reject)
        return real_exec(modal)

    monkeypatch.setattr(QDialog, 'exec', review_when_open)
    replacing = entry in ('agent-replace', 'agent-decline', 'agent-cancel', 'agent-duration')
    try:
        if entry.startswith('agent-'):
            w.agent_replace_timeline.setChecked(replacing)
            w.send_agent_chat_prompt(original)
            assert not w.agent_replace_timeline.isChecked()
        else:
            def fill():
                modal = QApplication.activeModalWidget()
                modal.findChild(QPlainTextEdit, 'sentenceMovieRequest').setPlainText(original)
                modal.findChild(QPushButton, 'submitSentenceMovie').click()
            QTimer.singleShot(0, w, fill)
            getattr(w, entry).click()
        wait_until(app, lambda: not w.jobs and (errors or len(reviews) == 2))
        assert len(questions) == int(replacing)
        assert reviews == [('route', original), ('visual', original)]
        assert calls == [('route', original, 0)] + ([] if entry == 'agent-decline' else [('visual', original, 4)])
        assert bool(errors) == (entry == 'agent-duration')
        assert w.progress_bar.isHidden()
        print(entry, 'reviewed', len(reviews), 'requests', len(calls), 'delta', w.editor.revision - revision)
        if entry in ('agent-decline', 'agent-cancel', 'agent-duration'):
            assert host.pages() == (w,) and before == w.project.to_dict() and revision == w.editor.revision
            return
        if replacing:
            assert host.pages() == (w,) and w.editor.revision == revision + 1
        else:
            assert len(host.pages()) == 2 and w.project.to_dict() == before and w.editor.revision == revision
        target = host.tabs.currentWidget()
        draft = target.project
        assert not draft.captions and draft.duration_frames == 90
        first, second, bed = draft.clips
        assert [first.media_id, second.media_id, bed.media_id] == [ids[1], ids[0], ids[2]]
        assert not first.source_audio_enabled and not second.source_audio_enabled
        assert draft.is_audio_track(bed.track) and bed.duration == 90
        assert second.start in {m.start_frame for m in draft.timeline_markers}
        assert all(m.soundtrack_clip_id == bed.id for m in draft.timeline_markers)
        after = draft.to_dict()
        output = tmp_path / 'reopened.cutcat'
        draft.save(output)
        assert Project.load(output).to_dict() == after
        if replacing:
            w.agent_undo_button.click()
            assert w.project.to_dict() == before
            w.redo()
            assert w.project.to_dict() == after
    finally:
        cleanup(w)


def test_explicit_replace_requires_positive_confirmation(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    sources(w, tmp_path)
    w.agent_replace_timeline.setChecked(True)
    revision = w.editor.revision
    prompts = []
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: prompts.append(a[4]) or QMessageBox.StandardButton.No)
    w.send_agent_chat_prompt('剪成三秒')
    assert prompts == [QMessageBox.StandardButton.No]
    assert not w.agent_replace_timeline.isChecked() and w.editor.revision == revision
    assert not w.jobs and not w.project.clips and w._project_tabs.pages() == (w,)


def test_expired_queued_invocation_never_runs(app):
    from concurrent.futures import ThreadPoolExecutor
    from lumen.ui_ai import _MainThreadInvoker
    invoker = _MainThreadInvoker(app)
    invoker.QUEUE_TIMEOUT = .025
    calls = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(invoker.invoke, lambda: calls.append('stale'))
        with pytest.raises(TimeoutError):
            future.result(timeout=3)
    app.processEvents()
    assert not calls
    invoker.close()
    invoker.deleteLater()


def test_failed_refresh_restores_window_and_history(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    sources(w, tmp_path)
    before = w.project.to_dict(), w.dirty, w.editor.revision, w.editor.can_undo, w.editor.can_redo
    refresh = w.refresh
    calls = []

    def fail_once(*a, **kw):
        refresh(*a, **kw)
        calls.append(w.project.to_dict())
        if len(calls) == 1:
            raise RuntimeError('failed view')

    monkeypatch.setattr(w, 'refresh', fail_once)
    with pytest.raises(RuntimeError, match='failed view'):
        w.mcp_handler.call_tool('assemble_movie_draft', {'seconds': 3, 'open_new_tab': False})
    assert len(calls) == 2 and calls[0] != calls[1] and calls[1] == before[0]
    assert (w.project.to_dict(), w.dirty, w.editor.revision, w.editor.can_undo, w.editor.can_redo) == before


def test_only_soundtrack_still_routes_visual_to_music(make_editor, app, tmp_path, monkeypatch):
    w = make_editor()
    ids = sources(w, tmp_path, music=True)
    for i in range(w.bin.count()):
        item = w.bin.item(i)
        item.setSelected(item.data(Qt.ItemDataRole.UserRole) == ids[2])
    assert list(w.selected_media_ids()) == ids[2:]
    w.agent_engine_choice.setCurrentIndex(w.agent_engine_choice.findData('api'))
    w.api_settings_session = ApiSettingsSession('Offline', 'https://provider.invalid/v1', 'stub')
    before = w.project.to_dict()
    routed = []
    monkeypatch.setattr(w, '_approve_movie_api', lambda *a, **kw: True)
    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', lambda *a, **kw: '{"route":"visual"}')
    monkeypatch.setattr(w, '_begin_visual_movie',
                        lambda *a, **kw: routed.append((len(w._movie_media_ids()), kw)))
    w.send_agent_chat_prompt('剪成3秒')
    wait_until(app, lambda: not w.jobs and routed)
    assert routed == [(4, {'music_ids': (ids[2],)})]
    assert w.project.to_dict() == before


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_agent_action_text_fits_narrow_sidebar(make_editor, app, locale):
    from PySide6.QtWidgets import QScrollArea, QStyle, QStyleOptionButton
    from lumen.i18n import get_locale, set_locale

    original = get_locale()
    w = make_editor(shortcut_platform='macos')
    try:
        set_locale(locale)
        w.open_asset_panel(w.ai_panel)
        w.left_asset_stack.setFixedWidth(320)
        app.processEvents()
        scroll = w.ai_panel if isinstance(w.ai_panel, QScrollArea) else w.ai_panel.findChild(QScrollArea)
        scroll.ensureWidgetVisible(w.agent_replace_timeline, 5, 90)
        app.processEvents()
        assert scroll.horizontalScrollBar().maximum() == 0
        assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert not w.agent_replace_timeline.isChecked()
        assert w.agent_replace_timeline.width() >= w.agent_replace_timeline.sizeHint().width()
        controls = [w.agent_voice_button, w.agent_send_button, w.agent_clear_button, w.agent_undo_button]
        for i, button in enumerate(controls):
            option = QStyleOptionButton()
            button.initStyleOption(option)
            content = button.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, button)
            text_width = button.fontMetrics().horizontalAdvance(button.text())
            print(locale, button.text(), 'text/available', text_width, content.width())
            assert button.isVisible() and text_width <= content.width()
            assert button.parentWidget().rect().contains(button.geometry())
            assert not any(other.geometry().intersects(button.geometry()) for other in controls[:i])
    finally:
        set_locale(original)
