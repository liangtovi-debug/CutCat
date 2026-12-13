"""Keyboard activation in the subtitle list locates a cue for review."""
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from lumen.model import Caption
from test_studio_playback_integration import app, make_editor
from test_studio_export_resolution import project


def test_activate_caption_in_list_locates_its_start(app, project):
    page = project
    page.project.captions.append(Caption('locate', 2, 1, 'Cue to review'))
    page.refresh()
    page.seek_frame(0)
    page.select_caption('locate')
    assert page.timeline.playhead == 0
    page.caption_text.setPlainText('Still being corrected')
    before = page.project.to_dict()
    revision = page.editor.revision
    page.caption_list.setFocus()
    QTest.keyClick(page.caption_list, Qt.Key.Key_Return)
    app.processEvents()
    assert page.timeline.playhead == 2
    assert page.caption_text.toPlainText() == 'Still being corrected'
    assert page.editor.revision == revision and page.project.to_dict() == before


@pytest.mark.parametrize('gesture', ['button', 'double-click'])
def test_late_caption_is_revealed_without_moving_draft_or_zoom(app, project, gesture):
    page = project
    for _ in range(6):
        page.editor.add_audio_track()
    page.project.captions.append(Caption('late', 600, 60, 'Late cue'))
    page.refresh()
    page.seek_frame(1)
    page.select_caption('late')
    page.caption_start.setValue(5)
    page.caption_text.setPlainText('In progress')
    cursor = page.caption_text.textCursor()
    cursor.setPosition(4)
    page.caption_text.setTextCursor(cursor)
    page.timeline_scroll.setFixedHeight(104)
    app.processEvents()
    scroll = page.timeline_scroll
    scroll.horizontalScrollBar().setValue(0)
    scroll.verticalScrollBar().setValue(0)
    cue = page.selected_caption()
    rect = page.timeline.caption_rect(cue)
    point = QPoint(round(rect.left()), round(rect.center().y()))
    def visible():
        return scroll.viewport().rect().contains(page.timeline.mapTo(scroll.viewport(), point))
    assert not visible()
    assert page.timeline.playhead == 1
    assert scroll.horizontalScrollBar().maximum() > 0 and scroll.verticalScrollBar().maximum() > 0
    scale, snapshot, revision = page.timeline.scale, page.project.to_dict(), page.editor.revision
    if gesture == 'button':
        page.caption_locate_button.click()
    else:
        item = page.caption_list.currentItem()
        x = page.caption_list.visualItemRect(item).center()
        QTest.mouseClick(page.caption_list.viewport(), Qt.MouseButton.LeftButton, pos=x)
        assert page.timeline.playhead == 1
        QTest.mouseDClick(page.caption_list.viewport(), Qt.MouseButton.LeftButton, pos=x)
    app.processEvents()
    assert page.timeline.playhead == 600 and visible()
    assert scroll.horizontalScrollBar().value() > 0 and scroll.verticalScrollBar().value() > 0
    assert page.timeline.scale == scale
    assert page.caption_text.toPlainText() == 'In progress' and page.caption_start.value() == 5
    assert page.caption_text.textCursor().position() == 4
    assert page.editor.revision == revision and page.project.to_dict() == snapshot
    page.select_clip('v')
    assert not page.caption_locate_button.isEnabled()
    page.locate_selected_caption()
    assert page.timeline.playhead == 600



def test_locate_is_inert_outside_caption_list_or_current_project(app, project, tmp_path):
    page = project
    page.project.captions.append(Caption('locate', 2, 1, 'Cue to review'))
    page.refresh()
    page.seek_frame(0)
    page.select_caption('locate')
    page.caption_text.setFocus()
    QTest.keyClick(page.caption_text, Qt.Key.Key_Return)
    assert chr(10) in page.caption_text.toPlainText()
    assert page.timeline.playhead == 0
    host = page._project_tabs
    other = type(page)(ui_language='en', workspace_settings=page.workspace_settings,
                       shortcut_settings=page.workspace_settings, recovery_root=tmp_path / 'other')
    host.add_draft(other)
    try:
        host.tabs.setCurrentWidget(other)
        app.processEvents()
        assert not page._preview_tab_is_current()
        assert page.selected_caption().id == 'locate'
        page.locate_selected_caption()
        assert page.timeline.playhead == 0 and other.timeline.playhead == 0
    finally:
        host.tabs.setCurrentWidget(page)
        app.processEvents()
