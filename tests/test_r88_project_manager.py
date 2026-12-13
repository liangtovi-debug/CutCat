"""Tests for R88 DaVinci-style Project Manager & Top-Bar Home Icon Button."""
from __future__ import annotations

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication
import pytest

from lumen.i18n import set_locale
from lumen.model import Media
from lumen.project_manager import ProjectLibraryStore
from lumen.ui import MainWindow


@pytest.fixture
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _close_win(win):
    win.cancel_jobs()
    for job in list(getattr(win, 'jobs', ())):
        job.wait(3000)
    QApplication.processEvents()
    win.dirty = False
    win.closing = True
    win.close()
    QApplication.processEvents()


def test_home_icon_positioned_right_of_workspace_switch_and_fits_1000px(qapp, tmp_path):
    for locale in ('zh-CN', 'en'):
        set_locale(locale)
        ws = QSettings(str(tmp_path / f'ws-{locale}.ini'), QSettings.Format.IniFormat)
        win = MainWindow(workspace_settings=ws)
        try:
            win.resize(1480, 900)
            win.show()
            for _ in range(6):
                QApplication.processEvents()

            head = win.top_bar_right.layout()
            widgets = [head.itemAt(i).widget() for i in range(head.count()) if head.itemAt(i).widget() is not None]
            ws_switch = win.findChild(type(widgets[0]), 'workspaceSwitch')
            assert ws_switch is not None
            idx_ws = widgets.index(ws_switch)
            idx_home = widgets.index(win.home_project_button)
            idx_lang = widgets.index(win.language_choice)
            assert idx_home == idx_ws + 1 and idx_home < idx_lang

            # Real painted geometry: Home button sits strictly right of Simple/Pro switch and left of language combo.
            assert win.home_project_button.isVisible()
            assert not win.home_project_button.icon().isNull()
            assert win.home_project_button.x() >= ws_switch.x() + ws_switch.width()
            assert win.home_project_button.x() + win.home_project_button.width() <= win.language_choice.x() + 2

            # At 1000px narrow width, Home button & Export button remain completely inside window bounds.
            win.resize(1000, 720)
            for _ in range(6):
                QApplication.processEvents()
            assert win.rect().contains(win.home_project_button.mapTo(win, win.home_project_button.rect().center()))
            assert win.rect().contains(win.export_button.mapTo(win, win.export_button.rect().center()))
        finally:
            _close_win(win)


def test_project_library_crud_thumbnails_favorites_and_startup_pref(tmp_path):
    store = ProjectLibraryStore(tmp_path / 'cfg')
    assert store.show_on_launch is True
    store.set_show_on_launch(False)
    assert ProjectLibraryStore(tmp_path / 'cfg').show_on_launch is False
    store.set_show_on_launch(True)

    # Create 16:9 and 9:16 projects
    p1 = store.create_project('妮妮竖屏Vlog', width=1080, height=1920, fps_num=30, fps_den=1)
    p2 = store.create_project('漫剪大片 4K', width=3840, height=2160, fps_num=60, fps_den=1)
    assert p1.aspect_label == '9:16'
    assert p2.aspect_label == '16:9'
    assert len(store.list_projects()) == 2

    # Save a live thumbnail image and verify persistence
    thumb = QImage(320, 180, QImage.Format.Format_RGBA8888)
    thumb.fill(QColor('#7c5cff'))
    updated = store.record_project(p1.path, mark_opened=True, thumbnail_image=thumb)
    assert updated is not None and updated.thumbnail_path

    # Star favorite
    assert store.toggle_star(p1.path) is True
    assert any(e.path == p1.path and e.starred for e in store.list_projects())

    # Rename project atomically while preserving star & thumbnail
    renamed = store.rename_project(p1.path, '妮妮花园实拍')
    assert renamed.name == '妮妮花园实拍'
    assert renamed.starred is True
    assert renamed.thumbnail_path

    # Duplicate project
    dup = store.duplicate_project(renamed.path, copy_suffix='副本')
    assert '副本' in dup.name
    assert len(store.list_projects()) == 3

    # Delete duplicate
    assert store.delete_project(dup.path) is True
    assert len(store.list_projects()) == 2


def test_project_manager_dialog_ui_filters_views_and_opens_portrait_project(qapp, tmp_path):
    set_locale('zh-CN')
    ws = QSettings(str(tmp_path / 'pm-ui.ini'), QSettings.Format.IniFormat)
    win = MainWindow(workspace_settings=ws)
    try:
        win.resize(1280, 800)
        win.show()
        QApplication.processEvents()

        # Create 2 projects directly through MainWindow + store
        assert win.create_managed_project('横屏旅行记录', 1920, 1080, 30, 1) is True
        assert (win.project.width, win.project.height) == (1920, 1080)

        # Feed a proxy frame and save so library captures the live thumbnail
        img = QImage(320, 180, QImage.Format.Format_RGBA8888)
        img.fill(QColor('#9c7dff'))
        win.video.set_proxy(img, 0, rendered=True)
        assert win.save_project() is True

        p_vert = win.project_library.create_project('竖屏人像Vlog', width=1080, height=1920, fps_num=30, fps_den=1)
        win.project_library.toggle_star(p_vert.path)

        # Open Project Manager non-modally to inspect cards, search, filter, list view, and double-click open!
        dlg = win.open_project_manager(launch_mode=False, modal=False)
        assert dlg is not None and dlg.isVisible()
        QApplication.processEvents()

        assert len(dlg._cards) == 2
        # Starred filter shows only the starred vertical project
        dlg._set_filter('starred')
        QApplication.processEvents()
        assert len(dlg._cards) == 1
        assert p_vert.path in dlg._cards

        # Switch to list view and back to grid view
        dlg._set_view_mode('list')
        QApplication.processEvents()
        assert dlg.list_tree.topLevelItemCount() == 1
        dlg._set_view_mode('grid')
        dlg._set_filter('all')
        dlg.search_input.setText('竖屏')
        QApplication.processEvents()
        assert len(dlg._cards) == 1

        # Double-clicking / opening the 9:16 project loads it and activates Portrait 9:16 layout!
        dlg._open_path(p_vert.path)
        QApplication.processEvents()
        assert (win.project.width, win.project.height) == (1080, 1920)
        assert win._layout_mode == 'portrait'
        assert win.project_path is not None and win.project_path.name.endswith('.lumen')
    finally:
        _close_win(win)
