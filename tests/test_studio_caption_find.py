"""Caption search is navigation, never an edit or a draft discard."""
import time
from threading import Event

import pytest

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from lumen.model import Caption
from test_studio_playback_integration import app, make_editor
from test_studio_export_resolution import project


def test_find_saved_caption_cycles_with_unicode_and_preserves_history(app, project):
    page = project
    page.project.captions.extend([
        Caption('a', 1, 1, 'CAFÉ'),
        Caption('b', 3, 1, '备用字幕'),
        Caption('c', 5, 1, 'café 和字幕'),
    ])
    page.refresh()
    page.seek_frame(0)
    before = page.project.to_dict()
    revision = page.editor.revision
    page.caption_find.setText('  cafe\u0301  ')
    assert page.timeline.playhead == 0
    assert page.caption_find_count.text() == '2 matches'
    page.caption_find.setFocus()
    QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
    assert page.selected_caption().id == 'a'
    assert page.timeline.playhead == 1
    assert page.caption_find_count.text() == '1 / 2'
    page.caption_find_next.click()
    assert page.selected_caption().id == 'c'
    assert page.timeline.playhead == 5
    page.caption_find_next.click()
    assert page.selected_caption().id == 'a'
    page.caption_find_previous.click()
    assert page.selected_caption().id == 'c'
    page.caption_find.setText('备用')
    page.caption_find_next.click()
    assert page.selected_caption().id == 'b'
    assert page.timeline.playhead == 3
    page.caption_find.setText('f1')
    assert page.caption_find_count.text() == '0 matches'
    assert not page.caption_find_next.isEnabled()
    page.caption_find.clear()
    assert not page.caption_find_previous.isEnabled()
    assert page.project.to_dict() == before and page.editor.revision == revision


def test_find_wont_discard_staged_text_or_timing(app, project):
    page = project
    page.project.captions.extend([Caption('a', 1, 1, 'First'), Caption('b', 3, 1, 'Second')])
    page.refresh()
    page.select_caption('a')
    page.seek_frame(0)
    page.caption_text.setPlainText('Not yet saved')
    cursor = page.caption_text.textCursor()
    cursor.setPosition(6)
    page.caption_text.setTextCursor(cursor)
    page.caption_start.setValue(2)
    page.caption_find.setText('Second')
    page.caption_find_next.click()
    assert page.selected_caption().id == 'a'
    assert page.timeline.playhead == 0 and page.caption_start.value() == 2
    assert page.caption_text.textCursor().position() == 6
    assert page.caption_text.toPlainText() == 'Not yet saved'
    assert 'Apply' in page.statusBar().currentMessage()
    page.update_caption()
    assert page.project.captions[0].text == 'Not yet saved'
    page.caption_find_next.click()
    assert page.selected_caption().id == 'b' and page.timeline.playhead == 3



def test_find_chinese_across_one_visual_line_wrap(app, project):
    page = project
    page.project.captions.extend([
        Caption('wrapped', 1, 1, '我们今天\n开始剪辑'),
        Caption('indented', 2, 1, '今天 \n\t开始'),
        Caption('explicit-space', 3, 1, '今天 开始'),
        Caption('blank-line', 4, 1, '今天\n\n开始'),
        Caption('punctuated', 5, 1, '今天，\n开始'),
        Caption('unbroken', 6, 1, '今天开始'),
        Caption('left-only', 7, 1, '今天'),
        Caption('right-only', 8, 1, '开始'),
    ])
    page.refresh()
    page.seek_frame(0)
    before = page.project.to_dict()
    revision = page.editor.revision
    page.caption_find.setText('今天开始')
    assert page.timeline.playhead == 0
    assert page.caption_find_count.text() == '3 matches'
    for cue_id, frame in [('wrapped', 1), ('indented', 2), ('unbroken', 6), ('wrapped', 1)]:
        page.caption_find_next.click()
        assert page.selected_caption().id == cue_id
        assert page.timeline.playhead == frame
    assert page.project.to_dict() == before and page.editor.revision == revision


def test_find_keeps_latin_word_boundaries_and_matches_mixed_wrap(app, project):
    page = project
    page.project.captions.extend([
        Caption('single', 1, 1, '开\n始 Edit'),
        Caption('latin', 2, 1, 'quick\nstart'),
        Caption('mixed-boundary', 3, 1, '今天\nedit'),
    ])
    page.refresh()
    page.caption_find.setText('开始 edit')
    assert page.caption_find_count.text() == '1 matches'
    page.caption_find_next.click()
    assert page.selected_caption().id == 'single'
    for query in ['quickstart', '今天edit']:
        page.caption_find.setText(query)
        assert page.caption_find_count.text() == '0 matches'
    page.caption_find.setText('quick start')
    page.caption_find_next.click()
    assert page.selected_caption().id == 'latin'


def test_long_caption_search_returns_control_before_scanning(app, project):
    page = project
    filler = '需要逐行检查\n下一段字幕 ' * 16
    page.project.captions.extend(
        Caption(f'cue-{i}', i + 1, 1, filler if i != 2999 else '我们今天\n开始剪辑')
        for i in range(3000)
    )
    page.refresh()
    page.seek_frame(0)
    page.caption_find.setText('今天开始')
    assert not page.caption_find_next.isEnabled()
    assert page.caption_find_count.text() == 'Searching…'
    # Change the query before any scan can finish. The old hit must never
    # become navigable; clearing then cancels without repopulating the list.
    page.caption_find.setText('没有这个片段')
    page.caption_find.clear()
    QApplication.processEvents()
    assert page.caption_find_count.text() == ''
    assert not page.caption_find_next.isEnabled()
    assert page.timeline.playhead == 0
    page.caption_find.setText('今天开始')
    deadline = time.monotonic() + 8
    while not page.caption_find_next.isEnabled() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.003)
    assert page.caption_find_count.text() == '1 matches'
    assert page.timeline.playhead == 0
    assert page._caption_find_rows == [2999]


def test_large_text_volume_yields_and_refresh_cancels_old_rows(app, project):
    page = project
    page.project.captions.extend(Caption(f'cue-{i}', i + 1, 1, '字幕' * 5000)
                                 for i in range(501))
    page.refresh()
    page.caption_find.setText('字幕')
    assert page.caption_find_count.text() == 'Searching…'
    assert not page.caption_find_previous.isEnabled()
    assert not page.caption_find_next.isEnabled()
    # A refresh replacing the caption data must start a new search over
    # the new row order, even if the user doesn't edit the query.
    page.project.captions[:] = [Caption('different', 1, 1, '新字幕')]
    page.refresh()
    assert page.caption_find_count.text() == '1 matches'
    QApplication.processEvents()
    page.caption_find_next.click()
    assert page.selected_caption().id == 'different'
    assert page.timeline.playhead == 1


def test_late_abandoned_search_cannot_replace_current_results(app, project, monkeypatch):
    import lumen.ui_captions as captions_ui

    page = project
    page.project.captions.extend(Caption(f'cue-{i}', i + 1, 1,
                                         'target' if i == 149 else 'other')
                                 for i in range(150))
    page.refresh()
    ready, release = Event(), Event()
    original = captions_ui._caption_matching_rows

    def controlled(texts, term, cancel=None):
        if term != 'older':
            return original(texts, term, cancel)
        ready.set()
        # Deliberately simulate work finishing after cancellation.
        assert release.wait(5)
        return [0]

    monkeypatch.setattr(captions_ui, '_caption_matching_rows', controlled)
    try:
        page.caption_find.setText('older')
        assert ready.wait(2)
        cancel, old_future, _, _ = page._caption_find_pending
        page.caption_find.setText('target')
        assert cancel.is_set()
        deadline = time.monotonic() + 5
        while not page.caption_find_next.isEnabled() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(.003)
        assert page._caption_find_rows == [149]
        release.set()
        assert old_future.result(timeout=3) == [0]
        QApplication.processEvents()
        assert page._caption_find_rows == [149]
    finally:
        release.set()


def test_close_cancels_pending_caption_search(app, project, monkeypatch):
    import lumen.ui_captions as captions_ui

    page = project
    page.project.captions.extend(Caption(f'cue-{i}', i + 1, 1, 'text')
                                 for i in range(150))
    page.refresh()
    ready, release = Event(), Event()

    def controlled(texts, term, cancel=None):
        ready.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(captions_ui, '_caption_matching_rows', controlled)
    try:
        page.caption_find.setText('text')
        assert ready.wait(2)
        cancel, future, _, _ = page._caption_find_pending
        assert page.close()
        assert cancel.is_set()
        assert page._caption_find_pending is None
        assert not page._caption_find_timer.isActive()
        release.set()
        assert future.result(timeout=3) == []
    finally:
        release.set()


def _pending_find_editor(page, monkeypatch, query='target'):
    import lumen.ui_captions as captions_ui

    page.project.captions.extend([
        Caption('selected', 0, 1, 'First'),
        Caption('match', 2, 1, 'target'),
        Caption('other-match', 3, 1, 'target'),
    ] + [Caption(f'filler-{i}', i + 5, 1, 'filler') for i in range(130)])
    page.refresh()
    page.select_caption('selected')
    page.seek_frame(0)
    page.open_asset_panel(page.captions_panel)
    page.caption_find.setFocus()
    QApplication.processEvents()
    assert page.caption_find.hasFocus()
    ready, release = Event(), Event()
    original = captions_ui._caption_matching_rows

    def controlled(texts, term, cancel=None):
        ready.set()
        assert release.wait(8)
        return original(texts, term, cancel)

    monkeypatch.setattr(captions_ui, '_caption_matching_rows', controlled)
    page.caption_find.setText(query)
    assert ready.wait(2)
    return release


def _wait_for_find(page):
    deadline = time.monotonic() + 5
    while not page.caption_find_next.isEnabled() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.003)
    assert page.caption_find_next.isEnabled()


def test_enter_during_pending_search_jumps_once_when_results_arrive(app, project, monkeypatch):
    page = project
    release = _pending_find_editor(page, monkeypatch)
    try:
        QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
        QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
        assert page.timeline.playhead == 0
        release.set()
        _wait_for_find(page)
        assert page.selected_caption().id == 'match'
        assert page.timeline.playhead == 2
        assert page.caption_find_count.text() == '1 / 2'
        QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
        assert page.selected_caption().id == 'other-match'
        assert page.timeline.playhead == 3
    finally:
        release.set()


@pytest.mark.parametrize('interrupt', ['same-term', 'focus', 'selection', 'tab', 'refresh', 'draft'])
def test_pending_enter_is_not_replayed_after_context_change(app, project, monkeypatch, interrupt):
    from lumen.ui_project_tabs import project_tab_host

    page = project
    release = _pending_find_editor(page, monkeypatch)
    try:
        QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
        if interrupt == 'same-term':
            page.caption_find.clear()
            page.caption_find.setText('target')
        elif interrupt == 'focus':
            page.caption_text.setFocus()
            QApplication.processEvents()
            assert page.caption_text.hasFocus()
            page.caption_find.setFocus()
        elif interrupt == 'selection':
            page.select_caption('other-match')
        elif interrupt == 'tab':
            host = project_tab_host(page)
            other = type(page)()
            host.add_draft(other)
            assert host.tabs.currentWidget() is other
            host.tabs.setCurrentWidget(page)
            assert host.tabs.currentWidget() is page
            page.caption_find.setFocus()
        elif interrupt == 'refresh':
            page.refresh()
        elif interrupt == 'draft':
            page.caption_text.setPlainText('Unapplied')
        release.set()
        _wait_for_find(page)
        assert page.selected_caption().id == ('other-match' if interrupt == 'selection' else 'selected')
        assert page.timeline.playhead == 0
        if interrupt == 'draft':
            assert page.caption_text.toPlainText() == 'Unapplied'
            assert 'Apply' in page.statusBar().currentMessage()
        else:
            QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
            assert page.selected_caption().id == 'match'
            assert page.timeline.playhead == 2
    finally:
        release.set()

def test_pending_enter_with_no_match_does_not_jump(app, project, monkeypatch):
    page = project
    release = _pending_find_editor(page, monkeypatch, query='missing')
    try:
        QTest.keyClick(page.caption_find, Qt.Key.Key_Return)
        release.set()
        deadline = time.monotonic() + 5
        while page._caption_find_pending is not None and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(.003)
        assert page.caption_find_count.text() == '0 matches'
        assert page.selected_caption().id == 'selected'
        assert page.timeline.playhead == 0
        assert not page.caption_find_next.isEnabled()
    finally:
        release.set()
