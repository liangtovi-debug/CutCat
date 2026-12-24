"""Real caption gallery selections, explicit application and in-session draft isolation."""
from copy import deepcopy

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QColorDialog, QFileDialog, QPushButton

from lumen.i18n import tr
from lumen.model import CAPTION_ANIMATIONS, Caption, Project
from test_ui import app, window


def show_panel(w, app, language='en'):
    w.set_ui_language(language, persist=False)
    w.resize(1440, 930)
    w.show()
    w.open_asset_panel(w.captions_panel)
    w.project.captions.extend([Caption('a', 0, 24, '剪辑测试 ABC', 'zh'),
                               Caption('b', 25, 30, 'Edit ABC ABC', 'en')])
    w.refresh()
    w.select_caption('a')
    app.processEvents()


def click_item(w, app, view, item, *, double=False):
    w.captions_panel.ensureWidgetVisible(view, 4, 6)
    app.processEvents()
    view.scrollToItem(item)
    app.processEvents()
    # The outer inspector is scrollable too. Center on the tile after Qt
    # finishes computing the inner gallery's scroll offset.
    pos = view.viewport().mapTo(w.captions_panel.widget(), view.visualItemRect(item).center())
    w.captions_panel.ensureVisible(pos.x(), pos.y(), 24, 46)
    app.processEvents()
    point = view.visualItemRect(item).center()
    assert view.viewport().visibleRegion().contains(point)
    assert view.itemAt(point) is item
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    if double:
        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    app.processEvents()


def choose(w, app, key, *, double=False):
    g = w.caption_anim_gallery
    item = next(g.item(i) for i in range(g.count()) if g.item(i).data(Qt.ItemDataRole.UserRole) == key)
    click_item(w, app, g, item, double=double)
    assert g.currentItem() is item and item.isSelected()
    assert w.caption_animation.currentData() == key
    assert w.caption_animation_frames.isEnabled() == (key not in ('none', 'karaoke'))


@pytest.mark.parametrize('language', ['en', 'zh-CN'])
def test_every_gallery_tile_selects_and_applies_its_own_model_id(window, app, language):
    w = window
    show_panel(w, app, language)
    g = w.caption_anim_gallery
    keys = tuple(g.item(i).data(Qt.ItemDataRole.UserRole) for i in range(g.count()))
    assert keys == CAPTION_ANIMATIONS == tuple(w.caption_animation.itemData(i)
                                               for i in range(w.caption_animation.count()))
    assert len(set(keys)) == len(keys) and 'karaoke' in keys
    # First switch away from static so that applying it must also change the model.
    for key in (*keys[1:], 'none'):
        before = deepcopy(w.project)
        undo_count = len(w.editor._undo)
        choose(w, app, key)
        assert w.project == before and len(w.editor._undo) == undo_count
        assert w.caption_animation.currentText() in g.currentItem().toolTip()
        choose(w, app, key, double=True)
        before.caption_style.animation = key
        assert w.project == before
        assert len(w.editor._undo) == undo_count + 1
        assert w.caption_karaoke_note.isVisible() == (key == 'karaoke')
        if key == 'karaoke':
            assert g.currentItem().text() == ('Karaoke' if language == 'en' else '逐字高亮')
            note = w.caption_karaoke_note
            assert ('speech' if language == 'en' else '语音') in note.text()
            assert '20' in note.text()
            assert w.caption_style_preview._animation_label == g.currentItem().text()
            w.captions_panel.ensureWidgetVisible(note, 4, 4)
            app.processEvents()
            assert note.visibleRegion().contains(note.rect())
            flags = int(note.alignment()) | int(Qt.TextFlag.TextWordWrap)
            bounds = note.fontMetrics().boundingRect(note.contentsRect(), flags, note.text())
            assert bounds.height() <= note.contentsRect().height()
    assert not w.test_warnings


def test_karaoke_has_its_own_card_and_keeps_timing_across_undo_and_open(window, app, tmp_path, monkeypatch):
    w = window
    show_panel(w, app)
    g = w.caption_anim_gallery
    def icon(key):
        return g.item(CAPTION_ANIMATIONS.index(key)).icon().pixmap(75, 54).toImage()
    assert not icon('karaoke').isNull() and icon('karaoke') != icon('none')
    choose(w, app, 'slide_up')
    w.caption_animation_frames.setValue(19)
    w.apply_caption_style()
    before = deepcopy(w.project)
    choose(w, app, 'karaoke')
    monkeypatch.setattr(QColorDialog, 'getColor', staticmethod(lambda *a, **k: QColor('#42A8BE')))
    w.caption_karaoke_color_btn.click()
    for language, label in (('zh-CN', '逐字高亮'), ('en', 'Karaoke')):
        w.set_ui_language(language, persist=False)
        app.processEvents()
        assert g.currentItem().text() == label == w.caption_style_preview._animation_label
        assert w.caption_animation.currentData() == 'karaoke'
        assert not w.caption_animation_frames.isEnabled()
        assert w.caption_animation_frames.value() == 19
        assert w.caption_karaoke_color_btn.text() == '#42A8BE'
        assert w.project == before
    apply = next(b for b in w.caption_size.parentWidget().findChildren(QPushButton)
                 if b.text() == tr('Apply appearance'))
    w.captions_panel.ensureWidgetVisible(apply)
    app.processEvents()
    QTest.mouseClick(apply, Qt.MouseButton.LeftButton)
    expected = deepcopy(before)
    expected.caption_style.animation = 'karaoke'
    expected.caption_style.karaoke_highlight_color = '#42A8BE'
    assert w.project == expected
    w.undo()
    assert w.project == before and w.caption_animation_frames.isEnabled()
    assert g.currentItem().data(Qt.ItemDataRole.UserRole) == 'slide_up'
    assert w.caption_karaoke_color_btn.text() == before.caption_style.karaoke_highlight_color
    w.redo()
    assert w.project == expected
    path = tmp_path / '逐字测试.lumen'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(path), ''))
    assert w.save_project() and Project.load(path) == expected
    assert w.open_project_path(path)
    assert w.project == expected
    assert g.currentItem().data(Qt.ItemDataRole.UserRole) == w.caption_animation.currentData() == 'karaoke'
    assert w.caption_karaoke_color_btn.text() == '#42A8BE'
    assert not w.caption_animation_frames.isEnabled() and w.caption_animation_frames.value() == 19
    assert not w.test_warnings


def test_switch_roundtrip_restores_only_that_cues_draft_without_applying(window, app):
    w = window
    show_panel(w, app)
    before = deepcopy(w.project)
    w.caption_start.setValue(1)
    w.caption_duration.setValue(20)
    w.caption_layer.setCurrentIndex(2)
    w.caption_easing.setCurrentIndex(2)
    w.caption_language.setText('zh-Hans')
    w.caption_text.setPlainText('新草稿 ABC\nSecond')
    cursor = w.caption_text.textCursor()
    cursor.setPosition(6)
    cursor.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
    w.caption_text.setTextCursor(cursor)
    click_item(w, app, w.caption_list, w.caption_list.item(1))
    assert w.caption_text.toPlainText() == 'Edit ABC ABC'
    assert w.caption_layer.currentIndex() == 0 and w.caption_easing.currentIndex() == 0
    w.caption_text.setPlainText('Draft B')
    w.caption_animation.setCurrentIndex(w.caption_animation.findData('karaoke'))
    w.refresh()
    w.set_ui_language('zh-CN', persist=False)
    click_item(w, app, w.caption_list, w.caption_list.item(0))
    assert w.caption_text.toPlainText() == '新草稿 ABC\nSecond'
    assert w.caption_style_preview._text == '新草稿 ABC\nSecond'
    cursor = w.caption_text.textCursor()
    assert (cursor.anchor(), cursor.position()) == (6, 1)
    assert (w.caption_start.value(), w.caption_duration.value(), w.caption_language.text()) == (1, 20, 'zh-Hans')
    assert w.caption_layer.currentIndex() == 2 and w.caption_easing.currentData() == 'linear'
    assert w.caption_animation.currentData() == 'karaoke'
    assert w.project == before and not w.editor.can_undo
    w.update_caption()
    assert w.project.captions[0].text == '新草稿 ABC\nSecond'
    assert w.project.captions[1].text == 'Edit ABC ABC'
    assert w.project.caption_style == before.caption_style
    w.select_caption('b')
    assert w.caption_text.toPlainText() == 'Draft B'
    w.undo()
    w.select_caption('a')
    assert w.project == before and w.caption_text.toPlainText() == '剪辑测试 ABC'
    w.redo()
    assert w.caption_text.toPlainText() == '新草稿 ABC\nSecond'
    assert not w.test_warnings


@pytest.mark.parametrize('change', ['replace', 'delete_undo', 'same_editor_new_session'])
def test_hidden_draft_invalidated_on_replacement_or_deletion(window, app, change):
    w = window
    show_panel(w, app)
    w.caption_text.setPlainText('Private draft')
    w.select_caption('b')
    if change == 'replace':
        w.edit(lambda: w.editor.update_caption('a', text='New review'))
    elif change == 'delete_undo':
        w.edit(lambda: w.editor.delete_caption('a'))
        w.undo()
    else:
        w.caption_text.setPlainText('Second private draft')
        w.editor.project = deepcopy(w.project)
        w.refresh()
        assert w.selected_caption() is None and not w.caption_text.toPlainText()
    w.select_caption('a')
    assert w.caption_text.toPlainText() == w.project.captions[0].text
    assert not w.test_warnings


def test_new_caption_shortcut_never_copies_another_cues_unapplied_fields(window, app):
    w = window
    show_panel(w, app)
    w.timeline.playhead = 60
    w.caption_text.setPlainText('Only for A')
    w.caption_start.setValue(3)
    w.caption_layer.setCurrentIndex(1)
    click_item(w, app, w.caption_quick_tools, w.caption_quick_tools.item(0))
    assert len(w.project.captions) == 3 and w.selected_caption().text == tr('New subtitle')
    assert w.selected_caption().start == 60 and w.selected_caption().layer == 0
    w.select_caption('a')
    assert w.caption_text.toPlainText() == 'Only for A'
    assert w.caption_start.value() == 3 and w.caption_layer.currentIndex() == 1
    assert not w.test_warnings


def test_return_to_unsaved_new_caption_without_cross_assigning_or_duplicating(window, app):
    w = window
    show_panel(w, app)
    w.caption_list.setCurrentRow(-1)
    w.caption_start.setValue(60)
    w.caption_duration.setValue(25)
    w.caption_text.setPlainText('新字幕 ABC')
    w.caption_language.setText('zh-Hans')
    w.caption_layer.setCurrentIndex(3)
    w.caption_easing.setCurrentIndex(1)
    before = deepcopy(w.project)
    w.select_caption('b')
    assert w.caption_text.toPlainText() == before.captions[1].text
    w.caption_text.setPlainText('Unapplied B')
    w.set_ui_language('zh-CN', persist=False)
    app.processEvents()
    resume = w.caption_resume_new
    assert resume.isVisible() and resume.text() == '继续编辑新字幕'
    w.captions_panel.ensureWidgetVisible(resume)
    app.processEvents()
    QTest.mouseClick(resume, Qt.MouseButton.LeftButton)
    assert not resume.isVisible() and w.selected_caption() is None
    assert w.caption_text.toPlainText() == '新字幕 ABC'
    assert w.caption_language.text() == 'zh-Hans'
    assert w.caption_start.value() == 60 and w.caption_duration.value() == 25
    assert w.caption_layer.currentIndex() == 3 and w.caption_easing.currentIndex() == 1
    assert w.project == before and not w.editor.can_undo
    w.add_caption()
    new = w.selected_caption()
    assert new.text == '新字幕 ABC' and new.start == 60 and new.duration == 25
    assert new.slide_easing == 'ease-in-out' and new.layer == 3
    assert not resume.isVisible()
    w.select_caption('b')
    assert w.caption_text.toPlainText() == 'Unapplied B' and not resume.isVisible()
    w.undo()
    assert w.project == before and w.caption_text.toPlainText() == 'Unapplied B'
    w.caption_list.setCurrentRow(-1)
    assert not resume.isVisible() and not w.caption_text.toPlainText()
    assert not w.test_warnings


def test_blank_or_autofilled_fields_never_create_new_draft(window, app):
    w = window
    show_panel(w, app)
    w.caption_list.setCurrentRow(-1)
    w.timeline.playhead = 60
    click_item(w, app, w.caption_quick_tools, w.caption_quick_tools.item(0))
    assert w.selected_caption().text == tr('New subtitle')
    w.select_caption('a')
    assert w.caption_resume_new.isHidden() and w.caption_draft_note.isHidden()
    w.caption_list.setCurrentRow(-1)
    assert not w.caption_text.toPlainText()
    # A failed insertion over another cue cannot seed a future draft.
    w.timeline.playhead = 0
    w.quick_add_caption_at_playhead()
    assert w.test_warnings and len(w.project.captions) == 3
    assert not w.caption_text.toPlainText()
    w.select_caption('b')
    assert w.caption_resume_new.isHidden() and w.caption_draft_note.isHidden()


@pytest.mark.parametrize('language', ['en', 'zh-CN'])
def test_notes_fit_the_visible_inspector_even_when_other_controls_pan(window, app, language):
    w = window
    show_panel(w, app, language)
    w.set_workspace_mode('simple', persist=False)
    w.resize(1000, 700)
    area = w.captions_panel
    w.open_asset_panel(area)
    app.processEvents()
    choose(w, app, 'karaoke')
    w.caption_text.setPlainText('ABC draft')
    for _ in range(4):
        app.processEvents()
    for note in (w.caption_karaoke_note, w.caption_draft_note):
        bar = area.horizontalScrollBar()
        for value in (0, bar.maximum(), bar.maximum() // 2):
            area.ensureWidgetVisible(note, 2, 5)
            bar.setValue(value)
            for _ in range(3):
                app.processEvents()
            rect = note.contentsRect()
            assert note.isVisible() and rect.isValid()
            assert area.viewport().rect().contains(rect.translated(note.mapTo(area.viewport(), note.rect().topLeft())))
            flags = int(note.alignment()) | int(Qt.TextFlag.TextWordWrap)
            bounds = note.fontMetrics().boundingRect(rect, flags, note.text())
            assert bounds.height() <= rect.height() and bounds.width() <= rect.width()
