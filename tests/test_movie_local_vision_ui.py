"""Exercise the actual modal dialogs and an isolated, synthetic loopback peer."""
import base64
import json
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QCheckBox, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton

from lumen.i18n_widgets import QDialog
from lumen.model import Project
from test_agent_movie_ui import sources, cleanup
from test_movie_local_vision_transport import vision_server, _read_chart
from test_studio_playback_integration import app, make_editor

REQUEST = '  用选中的音乐卡点，画面先白后黑，剪成三秒情绪漫剪。\n不需要口播。  '


def _pump(app, predicate):
    deadline = monotonic() + 20
    while not predicate() and monotonic() < deadline:
        app.processEvents()
        sleep(.005)
    assert predicate()


@pytest.mark.parametrize('case', [
    'sentence', 'one-click', 'agent', 'replace', 'replace-agent', 'decline', 'stale',
    'challenge-stale', 'cancel', 'late', 'bad-tool', 'no-images', 'duration',
    'lock', 'speech', 'missing-bed', 'bad-url', 'no-bed', 'changed-file', 'prompt-stale', 'beats-agent', 'save-as', 'ambient', 'whole-song', 'negative',
])
def test_native_vision_review(make_editor, tmp_path, app, monkeypatch, case, record_property):
    from lumen import asr, movie_plan_api, movie_plan_local
    w = make_editor(shortcut_platform='macos')
    zh = case in ('one-click', 'replace-agent')
    replacing = case in ('replace', 'replace-agent', 'lock')
    agent = case in ('agent', 'replace-agent', 'beats-agent')
    bed = case not in ('missing-bed', 'no-bed', 'negative')
    ids = sources(w, tmp_path, music=bed)
    if zh:
        w.set_ui_language('zh-CN', persist=False)
    if case == 'lock':
        w.project.track_edit_locks[0] = True
    w.agent_engine_choice.setCurrentIndex(w.agent_engine_choice.findData('local'))
    settings = Path(w._ai_config_path)
    stored = settings.read_bytes() if settings.exists() else None
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('local_vision'))
    assert w.movie_engine_choice.currentData() == 'local_vision'
    assert (settings.read_bytes() if settings.exists() else None) == stored
    before, revision = w.project.to_dict(), w.editor.revision
    host = w._project_tabs
    errors, messages, seen, forwarded, questions = [], [], [], [], []
    ready = Event()
    release = Event()
    prompt = {'negative': '剪成3秒情绪混剪，不要配乐。', 'ambient': '用选中配乐混剪，保留环境声',
              'whole-song': '用完整配乐剪成三秒情绪漫剪', 'beats-agent': '用选中配乐做3秒卡点成片', 'speech': '挑选口播镜头', 'no-bed': '  Make a 3 second emotional montage.  '}.get(case, REQUEST)
    response = 'create_edit_draft', dict(segments=[2, 1], seconds=3, orientation='keep', captions=False)

    def forbidden(*args, **kwargs):
        errors.append('unexpected speech or provider')
        raise AssertionError(errors)
    monkeypatch.setattr(asr, 'transcribe', forbidden)
    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', forbidden)
    monkeypatch.setattr(movie_plan_local, 'generate_local_movie_plan', forbidden)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: messages.append(str(a[2])))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: messages.append(str(a[2])))

    def yes(*args):
        questions.append(args[1])
        return QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, 'question', yes)

    def challenge(data):
        if case in ('challenge-stale', 'cancel', 'save-as'):
            ready.set()
            assert release.wait(12)
        return '{}' if case == 'no-images' else _read_chart(data)

    def handler(data):
        if case == 'late':
            ready.set()
            assert release.wait(12)
        if case == 'bad-tool':
            return 'delete_clips', {}
        if case == 'duration':
            return response[0], dict(response[1], seconds=1)
        return response

    def fill(d):
        try:
            seen.append(d.objectName())
            if d.objectName() == 'sentenceMovieDialog':
                editor = d.findChild(QPlainTextEdit, 'sentenceMovieRequest')
                if agent:
                    assert editor.toPlainText() == prompt
                if case == 'one-click':
                    assert '情绪' in editor.toPlainText()
                editor.setPlainText(prompt)
                url = d.findChild(QLineEdit, 'localVisionUrl')
                model = d.findChild(QLineEdit, 'localVisionModel')
                assert url.isVisible() and model.isVisible() and not url.text() and not model.text()
                url.setText('http://localhost:8888/v1' if case == 'bad-url' else server.url)
                model.setText(server.model)
                checkbox = d.findChild(QCheckBox, 'localVisionReplace')
                assert checkbox.isChecked() == (agent and replacing)
                assert checkbox.isEnabled() != agent
                if replacing and not agent:
                    checkbox.click()
                if case == 'prompt-stale':
                    w.bin.clearSelection()
                d.findChild(QPushButton, 'submitSentenceMovie').click()
                status = d.findChild(QLabel, 'sentenceMovieStatus').text()
                if status:
                    messages.append(status)
                    d.reject()
                return
            assert d.objectName() == 'visualMovieConsent' and not server.requests
            exact = d.findChild(QPlainTextEdit, 'visualMoviePayload')
            forwarded.append(d.findChild(QPlainTextEdit, 'movieCandidateData').toPlainText())
            assert exact.isReadOnly() and exact.toPlainText() == prompt
            labels = '\n'.join(label.text() for label in d.findChildren(QLabel))
            assert server.url in labels and server.model in labels
            assert ('转发' if zh else 'forward') in labels
            confirm = d.findChild(QPushButton, 'confirmVisualMovieSend')
            trust = d.findChild(QCheckBox, 'localVisionTrust')
            assert trust.isVisible() and confirm.isVisible() and not trust.isChecked() and not confirm.isEnabled()
            if replacing:
                assert ('替换' if zh else 'replace') in confirm.text().lower()
            if case == 'decline':
                d.reject()
                return
            trust.click()
            assert confirm.isEnabled()
            if case == 'stale':
                w.bin.clearSelection()
            if case == 'changed-file':
                (tmp_path / 'calibration.wav').rename(tmp_path / 'gone.wav')
            confirm.click()
        except BaseException as exc:
            errors.append(repr(exc))
            d.reject()

    original = QDialog.exec

    def run(d):
        QTimer.singleShot(0, d, lambda: fill(d))
        QTimer.singleShot(6000, d, d.reject)
        return original(d)
    monkeypatch.setattr(QDialog, 'exec', run)
    try:
        with vision_server(handler, challenge=challenge) as server:
            if agent:
                w.agent_replace_timeline.setChecked(replacing)
                w.send_agent_chat_prompt(prompt)
            else:
                (w.quick_movie_button if case == 'one-click' else w.sentence_movie_button).click()
            if case in ('challenge-stale', 'cancel', 'late', 'save-as'):
                _pump(app, lambda: ready.is_set() or not w.jobs)
                assert ready.is_set(), (messages, errors, seen)
                if case == 'save-as':
                    w.project_path = tmp_path / 'other.cutcat'
                elif case == 'cancel':
                    assert w.cancel_button.isVisible()
                    w.cancel_button.click()
                else:
                    row = w.bin.item(0)
                    row.setSelected(False)
                    row.setSelected(True)
                    assert set(w.selected_media_ids()) == set(ids)
                release.set()
            _pump(app, lambda: not w.jobs)
            assert not errors, (errors, seen, messages)
            assert len(questions) == int(agent and replacing)
            n = len(server.requests)
            record_property('vision_ui', json.dumps(dict(platform=app.platformName(), case=case,
                            requests=n, review=bool(forwarded), warnings=len(messages), zh=zh)))
            if case in ('lock', 'missing-bed', 'speech', 'bad-url', 'prompt-stale', 'ambient', 'whole-song'):
                assert n == 0 and messages and seen == ['sentenceMovieDialog']
            else:
                assert seen == ['sentenceMovieDialog', 'visualMovieConsent'], messages
                if case in ('stale', 'decline', 'changed-file'):
                    assert n == 0
                elif case in ('challenge-stale', 'cancel', 'no-images', 'save-as'):
                    assert n == 1 and 'tools' not in server.requests[0]
                else:
                    assert n == 2, messages
                    system, user = server.requests[1]['messages']
                    assert system['content'] == forwarded[0] and ('music_sync' in forwarded[0]) == bed
                    assert str(tmp_path) not in str(server.requests) and all(m not in str(server.requests) for m in ids)
                    assert user['content'][0]['text'] == prompt
                    pictures = [base64.b64decode(x['image_url']['url'].split(',')[1]) for x in user['content'][1:]]
                    values = [QImage.fromData(pic, 'JPEG').pixelColor(1, 1).lightness() for pic in pictures]
                    assert len(values) == 4 and max(values[:2]) < 10 and min(values[2:]) > 245
            if case not in ('sentence', 'one-click', 'agent', 'beats-agent', 'replace', 'replace-agent', 'no-bed', 'negative'):
                assert host.pages() == (w,) and w.project.to_dict() == before and revision == w.editor.revision
                if case in ('duration', 'no-images', 'bad-tool'):
                    assert messages
                return
            assert not messages, messages
            if replacing:
                assert host.pages() == (w,) and w.editor.revision == revision + 1
            else:
                assert len(host.pages()) == 2 and w.editor.revision == revision and w.project.to_dict() == before
            draft = host.tabs.currentWidget().project
            assert draft.duration_frames == 90 and not draft.captions
            assert [c.media_id for c in draft.clips] == [ids[1], ids[0], *ids[2:]]
            if bed:
                assert draft.clips[-1].duration == 90 and draft.is_audio_track(draft.clips[-1].track)
                assert draft.clips[1].start in {m.start_frame for m in draft.timeline_markers}
                assert not any(c.source_audio_enabled for c in draft.clips[:2])
            else:
                assert not draft.timeline_markers
            after = draft.to_dict()
            output = tmp_path / 'movie.cutcat'
            draft.save(output)
            assert Project.load(output).to_dict() == after
            if replacing:
                w.agent_undo_button.click()
                assert w.project.to_dict() == before
                w.redo()
                assert w.project.to_dict() == after
    finally:
        release.set()
        cleanup(w)
        if zh:
            w.set_ui_language('en', persist=False)
