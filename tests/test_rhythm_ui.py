"""Mac beat opt-in. No external modules, media analysis, network or saved preferences."""
import sys
from threading import Event
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QLabel, QPushButton, QPlainTextEdit

from lumen import rhythm_worker, ui_local_vision, ui_quick_movie
from lumen.i18n import tr
from lumen.i18n_widgets import QDialog
from lumen.i18n_catalog_rhythm import ERRORS
from lumen.model import Media
from lumen.ui_rhythm import (INVALID, REVIEW, TITLE, RhythmDialog, rhythm_context, rhythm_error,
                             selected_rhythm, set_rhythm)
from test_studio_playback_integration import app, make_editor

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='Mac optional local rhythm source')


@pytest.fixture
def window(make_editor, monkeypatch, tmp_path):
    w = make_editor(shortcut_platform='macos')
    root = str(tmp_path.resolve() / 'licensed example')
    def verify(folder):
        if folder != root:
            raise ValueError('mock path withheld')
    monkeypatch.setattr(rhythm_worker, 'verify_root', verify)
    # Fake media records are never decoded. Avoid thumbnail generation as well.
    for mid in ('A', 'B', 'C', 'bed'):
        path = tmp_path.resolve() / mid
        path.write_bytes(mid.encode())
        w.project.media.append(Media(mid, str(path), mid, 4., 160, 96,
                                     has_video=mid != 'bed', has_audio=mid == 'bed'))
    monkeypatch.setattr(w, 'selected_media_ids', lambda: ('B', 'A', 'bed'))
    return w, root


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_picker_only_this_editor(window, app, monkeypatch, locale):
    w, root = window
    w.set_ui_language(locale, persist=False)
    app.processEvents()
    assert selected_rhythm(w) is None
    assert w.rhythm_action in w.quick_movie_button.actions()
    assert w.quick_movie_button.contextMenuPolicy() == Qt.ContextMenuPolicy.ActionsContextMenu
    assert w.rhythm_action.text() == tr(TITLE)
    assert ('右键' if locale == 'zh-CN' else 'Right-click') in w.quick_movie_button.toolTip()
    before = w.project.to_dict(), w.workspace_settings.allKeys()
    issues, steps = [], []
    def pick(*args):
        assert args[-1] & QFileDialog.Option.DontResolveSymlinks
        return root
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', pick)
    def choose():
        d = w.findChild(RhythmDialog, 'movieRhythmDialog')
        try:
            assert d and d.isVisible()
            text = ' '.join(x.text() for x in d.findChildren(QLabel))
            for phrase in (('第一条音频流', '当前窗口', '情绪', 'MCP') if locale == 'zh-CN'
                           else ('first audio stream', 'window only', 'emotions', 'MCP')):
                assert phrase in text
            assert '512 MiB' in text and '120' in text
            assert not d.enable.isEnabled()
            d.findChild(QPushButton, 'chooseRhythmFolder').click()
            assert d.folder.text() == root and selected_rhythm(w) is None
            d.findChild(QPushButton, 'enableRhythm').click()
            steps.append(d.result())
        except BaseException as exc:
            issues.append(repr(exc))
            if d:
                d.reject()
    def timeout():
        for d in w.findChildren(RhythmDialog):
            if d.isVisible():
                d.reject()
    QTimer.singleShot(10, w, choose)
    QTimer.singleShot(3000, w, timeout)
    w.rhythm_action.trigger()
    assert not issues and steps == [QDialog.DialogCode.Accepted]
    assert selected_rhythm(w) == root
    assert ('增强' if locale == 'zh-CN' else 'Enhanced') in w.quick_movie_button.toolTip()
    restore = RhythmDialog(w)
    restore.restore.click()
    assert restore.result() == QDialog.DialogCode.Accepted and selected_rhythm(w) is None
    assert before == (w.project.to_dict(), w.workspace_settings.allKeys())
    for source, chinese in ERRORS.items():
        assert rhythm_error(ValueError(source)) == (chinese if locale == 'zh-CN' else source)


@pytest.mark.parametrize('reason', ['invalid', 'cancel', 'empty', 'changed', 'tab'])
def test_failed_selection_never_replaces_setting(window, monkeypatch, reason):
    w, root = window
    set_rhythm(w, root)
    state = rhythm_context(w)
    d = RhythmDialog(w)
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_:
                        '' if reason == 'empty' else root + '/bad' if reason == 'invalid' else root)
    d.choose.click()
    if reason == 'changed':
        set_rhythm(w, None)
        state = rhythm_context(w)
    if reason == 'tab':
        w._preview_tab_epoch += 1
    if reason == 'cancel':
        d.cancel.click()
    else:
        d.enable.click()
    assert d.result() == QDialog.DialogCode.Rejected
    if reason == 'invalid':
        assert d.status.text() == tr(INVALID) and not d.enable.isEnabled()
    assert rhythm_context(w) == state


@pytest.mark.parametrize('case', ['builtin', 'active', 'local-text', 'aba', 'media', 'changed-file', 'stale-modal'])
def test_one_click_snapshot_and_delivery(window, monkeypatch, case):
    from lumen import movie_rhythm
    w, root = window
    checked, opened, calls, jobs = [], [], [], []
    if case != 'builtin':
        set_rhythm(w, root)

    def fake_quick(source, ids, sound, seconds, orientation, cancel, progress, **kw):
        assert source is not w.project and ids == ('B', 'A') and sound == 'bed'
        calls.append(kw)
        return source

    def verify(draft):
        checked.append(draft)
        if case == 'changed-file':
            raise ValueError('The selected track changed. Select it again and regenerate the draft.')

    def start(label, work, show, kind, current):
        assert kind == 'quick_soundtrack'
        jobs.append((work, show, current))
    monkeypatch.setattr(ui_quick_movie, 'quick_soundtrack', fake_quick)
    monkeypatch.setattr(movie_rhythm, 'check_draft_sources', verify)
    monkeypatch.setattr(w, '_start_model_movie_job', start)
    monkeypatch.setattr(w, '_open_movie_draft', lambda draft: opened.append(draft) or w)
    before = w.project.to_dict()
    if case == 'stale-modal':
        action = w._prepare_movie_draft(None, 'keep')
        set_rhythm(w, None)
        w._publish_movie_draft_when_ready(action, False)
        assert not jobs and not opened and not calls
        return
    if case == 'local-text':
        w._publish_movie_draft_when_ready(w._prepare_movie_draft(None, 'keep', quick=False), False)
    else:
        w.quick_movie_button.click()
    (work, show, current), = jobs
    assert current()
    result = work(Event(), lambda _: None)
    enhanced = case not in ('builtin', 'local-text')
    assert calls == [dict(rhythm=root) if enhanced else {}]
    if case == 'aba':
        set_rhythm(w, None)
        set_rhythm(w, root)
    elif case == 'media':
        monkeypatch.setattr(w, 'selected_media_ids', lambda: ('A', 'B', 'bed'))
    assert current() == (case not in ('aba', 'media'))
    if current():
        show(result)
    assert checked == ([result] if current() and enhanced else [])
    assert opened == ([result] if current() and case != 'changed-file' else [])
    assert w.project.to_dict() == before


@pytest.mark.parametrize('music', [True, False])
def test_local_vision_generation_and_scope(window, monkeypatch, music):
    from lumen import final_frame_preview
    w, root = window
    set_rhythm(w, root)
    if not music:
        monkeypatch.setattr(w, 'selected_media_ids', lambda: ('B', 'A'))
    flow = ui_local_vision.LocalVisionFlow(w, '剪成三秒情绪混剪', 'http://127.0.0.1:9001/v1', 'fixture', False)
    flow.bind()
    assert flow.current()
    seen = []
    def prepare(project, ids, request, **kwargs):
        seen.append((ids, kwargs.get('rhythm'), kwargs['music_ids']))
        raise ValueError('stop here')
    monkeypatch.setattr(final_frame_preview, '_self_contained_source', lambda *a: None)
    monkeypatch.setattr(ui_local_vision, 'prepare_visual_movie', prepare)
    with pytest.raises(ValueError, match='stop here'):
        flow.prepare(Event(), lambda _: None)
    assert seen == [(('B', 'A'), root if music else None, ('bed',) if music else None)]
    set_rhythm(w, None)
    set_rhythm(w, root)
    assert not flow.current()


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_missing_soundtrack_blocks_explicit_beats_before_start(window, monkeypatch, locale):
    w, root = window
    w.set_ui_language(locale, persist=False)
    set_rhythm(w, root)
    monkeypatch.setattr(w, 'selected_media_ids', lambda: ('B', 'A'))
    seen = []
    def confirm(d):
        d.findChild(QPlainTextEdit, 'sentenceMovieRequest').setPlainText('按节拍剪成3秒')
        d.findChild(QPushButton, 'submitSentenceMovie').click()
        seen.append(d.findChild(QLabel, 'sentenceMovieStatus').text())
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(QDialog, 'exec', confirm)
    w.open_sentence_movie()
    assert seen == [tr(ui_local_vision.PICK_TRACK)] and not w.jobs
    assert not callable(w._prepare_movie_draft(None, 'keep'))


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_review_discloses_only_local_calculated_values(window, monkeypatch, locale):
    w, root = window
    w.set_ui_language(locale, persist=False)
    set_rhythm(w, root)
    seen = []
    def review(d):
        seen.append(' '.join(x.text() for x in d.findChildren(QLabel)))
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(QDialog, 'exec', review)
    visual = SimpleNamespace(images=(), music=(object(),))
    config = ui_local_vision.validated_local_vision('http://127.0.0.1:9001/v1', 'fixture')
    for payload in ('{}', '{"rhythm_evidence":{}}'):
        tool = SimpleNamespace(context=payload, definitions=())
        assert not w._approve_visual_movie(config, visual, 'test', tool)
    assert tr(REVIEW) not in seen[0] and tr(REVIEW) in seen[1]
    assert all(root not in label for label in seen)


@pytest.mark.parametrize('mid', ['A', 'bed', 'C'])
@pytest.mark.parametrize('when', ['before-worker', 'before-publish'])
def test_click_snapshot_detects_replaced_sources(window, tmp_path, monkeypatch, mid, when):
    from lumen import movie_rhythm
    w, root = window
    set_rhythm(w, root)
    calls, opened, jobs = [], [], []

    def quick(source, *args, **kwargs):
        calls.append(kwargs)
        return source

    def replace():
        stage = tmp_path / 'new'
        stage.write_bytes(b'x' * len(mid))
        stage.replace(tmp_path / mid)

    monkeypatch.setattr(ui_quick_movie, 'quick_soundtrack', quick)
    monkeypatch.setattr(movie_rhythm, 'check_draft_sources', lambda _: None)
    monkeypatch.setattr(w, '_open_movie_draft', lambda draft: opened.append(draft) or w)
    monkeypatch.setattr(w, '_start_model_movie_job', lambda *args: jobs.append(args))
    w.quick_movie_button.click()
    (_, work, show, _, current), = jobs
    if when == 'before-worker':
        replace()
        if mid != 'C':
            with pytest.raises(ValueError, match='selected track changed'):
                work(Event(), lambda _: None)
            assert not calls and not opened
            return
    result = work(Event(), lambda _: None)
    if when == 'before-publish':
        replace()
    assert current()
    show(result)
    assert opened == ([result] if mid == 'C' else [])


def test_invalid_measurements_never_reach_consent(window, monkeypatch):
    w, root = window
    set_rhythm(w, root)
    flow = ui_local_vision.LocalVisionFlow(w, '剪成三秒情绪混剪', 'http://127.0.0.1:9001/v1', 'fixture', False)
    flow.bind()
    monkeypatch.setattr(w, '_approve_visual_movie', lambda *_a, **_k: pytest.fail('malformed evidence'))
    flow.review(SimpleNamespace(plan=SimpleNamespace(prompt='{}')))
    assert 'No pictures were sent' in w.statusBar().currentMessage() and not w.jobs


def test_local_vision_preflights_paths_before_stat_or_decode(window, monkeypatch):
    from lumen import movie_rhythm
    w, root = window
    set_rhythm(w, root)
    checked = []
    def reject(media):
        checked.append(sorted(m.id for m in media))
        raise ValueError(movie_rhythm.CHANGED)
    monkeypatch.setattr(movie_rhythm, 'snapshot', reject)
    monkeypatch.setattr(ui_local_vision, '_files', lambda *_: pytest.fail('premature file access'))
    with pytest.raises(ValueError, match='selected track changed'):
        ui_local_vision.LocalVisionFlow(w, '剪成三秒情绪混剪', 'http://127.0.0.1:9001/v1', 'fixture', False)
    assert checked == [['A', 'B', 'bed']] and not w.jobs
