"""Check native hit targets and reflow, beyond just the view's IconMode flag."""
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QListWidget

from lumen.ui_asset_gallery import DETAIL, TITLE
from test_ui import app, window, populate, pump_until


def show_panel(w, panel, app):
    w.resize(1440, 930)
    w.show()
    w.side_tabs.setCurrentWidget(panel)
    for _ in range(8):
        app.processEvents()


def click_add(view, row):
    rect = view.visualItemRect(view.item(row))
    point = view.add_rect(rect).center()
    assert view.itemAt(point) == view.item(row)
    QTest.mouseMove(view.viewport(), point)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)


def test_sound_card_toggles_preview_and_plus_inserts_only_once(window, app, monkeypatch):
    w = window
    show_panel(w, w.sounds_panel, app)
    view = w.sound_list
    before = w.revision
    previewed = []

    def preview():
        sid = w.selected_sound().id
        previewed.append(sid)
        w.sound_audition.sound_id = sid
        w.sound_audition.changed.emit(sid)

    monkeypatch.setattr(w, 'preview_sound', preview)
    entry = w.sound_entries[1]
    assert len(entry.waveform) == 32 and entry.waveform != w.sound_entries[0].waveform
    assert view.item(1).text() == entry.name_en
    assert view.item(1).data(DETAIL) == f'{entry.duration:.2f}s'
    center = view.visualItemRect(view.item(1)).center()
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    assert previewed == [entry.id] and view.playing_id == entry.id
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    assert not view.playing_id and w.revision == before
    click_add(view, 0)
    assert previewed == [entry.id]
    assert w.revision == before + 1 and len(w.project.clips) == 1
    assert w.project.media[0].path == str(w.sound_entries[0].path)
    w.undo()
    assert not w.project.clips


def test_sticker_card_preserves_language_selection_and_cancels_drag_out(window, app):
    w = window
    show_panel(w, w.stickers_panel, app)
    view = w.sticker_gallery
    w.sticker_choice.setCurrentIndex(3)
    w.set_ui_language('zh-CN', persist=False)
    assert view.currentRow() == 3 and view.item(3).text() == '糖果爱心'
    assert w.sticker_choice.currentText() == view.item(3).text()
    assert w.overlay_list.isHidden()
    before = w.revision
    point = view.add_rect(view.visualItemRect(view.item(0))).center()
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton,
                       pos=view.visualItemRect(view.item(1)).center())
    assert not w.jobs and w.revision == before
    click_add(view, 3)
    pump_until(app, lambda: not w.jobs)
    assert len(w.project.overlays) == 1 and w.revision == before + 1
    assert w.project.overlays[0].asset_path.endswith('candy_heart.png')
    assert w.overlay_list.item(0).data(TITLE) == '糖果爱心'
    w.set_ui_language('en', persist=False)
    assert w.overlay_list.item(0).data(TITLE) == 'Candy heart'
    assert w.overlay_list.item(0).data(Qt.ItemDataRole.UserRole) == w.project.overlays[0].id
    w.undo()
    assert w.overlay_list.isHidden()


def test_effect_cards_add_by_kind_and_preserve_order(window, app, tmp_path):
    w = window
    populate(w, tmp_path)
    show_panel(w, w.clip_effects_panel, app)
    view = w.effect_gallery
    assert len({view.item(i).text() for i in range(view.count())}) == 9
    before = w.revision
    click_add(view, 1)
    click_add(view, 0)
    assert w.revision == before + 2
    assert [e.kind for e in w.project.clips[0].effects] == ['vignette', 'blur']
    assert w.effect_list.viewMode() == QListWidget.ViewMode.IconMode
    assert w.effect_list.item(1).data(TITLE) == '2. Gaussian blur'
    assert w.effect_list.item(1).data(DETAIL) == '3 px'
    assert w.effect_list.item(0).icon().cacheKey() != w.effect_list.item(1).icon().cacheKey()


def test_reflow_uses_the_last_column_without_clipping(window, app):
    w = window
    w.set_ui_language('zh-CN', persist=False)
    for page, gallery in ((w.stickers_panel, w.sticker_gallery),
                          (w.clip_effects_panel, w.effect_gallery),
                          (w.sounds_panel, w.sound_list)):
        show_panel(w, page, app)
        for width in (600, 320, 420):
            w.main_split.setSizes([260, 1160 - width, width])
            for _ in range(8):
                app.processEvents()
            cells = [gallery.visualItemRect(gallery.item(i)) for i in range(gallery.count())]
            assert gallery.horizontalScrollBar().maximum() == 0
            assert all(r.left() >= 0 and r.right() < gallery.viewport().width() for r in cells)
            assert gallery.viewport().width() - 1 - max(r.right() for r in cells) < 12
            if not gallery.sound and gallery.gridSize().width() * 3 <= gallery.viewport().width():
                assert gallery.verticalScrollBar().maximum() == 0
                assert cells[-1].bottom() < gallery.viewport().height()
