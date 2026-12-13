"""An unrelated appearance edit must not erase unsaved caption corrections."""
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QFileDialog, QPushButton

from lumen.model import Caption
from test_studio_playback_integration import app, make_editor
from test_studio_export_resolution import project


def test_style_change_preserves_caption_draft_and_cursor(app, project):
    page = project
    page.project.captions.append(Caption('draft', 0, 2, 'Original text'))
    page.refresh()
    page.select_caption('draft')
    page.caption_text.setPlainText('Unapplied correction')
    cursor = page.caption_text.textCursor()
    cursor.setPosition(3)
    cursor.setPosition(10, QTextCursor.MoveMode.KeepAnchor)
    page.caption_text.setTextCursor(cursor)
    old_style = page.project.caption_style.font_size
    page.caption_style_preset.setCurrentIndex(page.caption_style_preset.findData('viral_yellow'))
    assert page.project.caption_style.font_size != old_style
    assert page.project.captions[0].text == 'Original text'
    assert page.caption_text.toPlainText() == 'Unapplied correction'
    live = page.caption_text.textCursor()
    assert (live.anchor(), live.position()) == (3, 10)
    draft_update = next(button for button in page.findChildren(QPushButton)
                        if button.text() == 'Update')
    draft_update.click()
    assert page.project.captions[0].text == 'Unapplied correction'
    page.undo()
    assert page.caption_text.toPlainText() == 'Original text'
    page.redo()
    assert page.caption_text.toPlainText() == 'Unapplied correction'


def test_caption_draft_does_not_follow_selection_or_deleted_cue(project):
    page = project
    page.project.captions.extend([Caption('a', 0, 2, 'First'),
                                  Caption('b', 2, 2, 'Second', 'en')])
    page.refresh()
    page.select_caption('a')
    page.caption_text.setPlainText('Do not copy to B')
    page.select_caption('b')
    assert page.caption_text.toPlainText() == 'Second'
    assert page.caption_language.text() == 'en'
    page.caption_text.setPlainText('Do not reuse after deletion')
    page.delete_caption()
    assert page.selected_caption() is None
    assert page.timeline.caption_selection == ''
    assert page.caption_text.toPlainText() == ''
    assert page.caption_start.value() == 0
    assert page.caption_duration.value() == 60
    assert page.caption_language.text() == 'und'
    page.undo()
    page.select_caption('b')
    assert page.caption_text.toPlainText() == 'Second'


def test_opening_another_project_does_not_inherit_same_caption_id(project, tmp_path, monkeypatch):
    page = project
    page.project.captions.append(Caption('same-id', 0, 2, 'Same committed text'))
    page.refresh()
    page.select_caption('same-id')
    page.caption_text.setPlainText('Only from the first project')
    path = tmp_path / 'other.lumen'
    page.project.save(path)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
    page.open_project()
    assert page.project_path == path
    assert page.selected_caption() is None
    assert page.caption_text.toPlainText() == ''
    page.select_caption('same-id')
    assert page.caption_text.toPlainText() == 'Same committed text'


def test_refresh_preserves_unbound_new_caption_fields(project):
    page = project
    page.caption_start.setValue(3)
    page.caption_duration.setValue(2)
    page.caption_text.setPlainText('New cue not applied')
    page.caption_language.setText('zh')
    page.refresh()
    assert page.selected_caption() is None
    assert page.caption_text.toPlainText() == 'New cue not applied'
    assert page.caption_start.value() == 3
    assert page.caption_duration.value() == 2
    assert page.caption_language.text() == 'zh'
    assert not page.project.captions
