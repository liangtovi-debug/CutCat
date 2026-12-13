import pytest
from PySide6.QtCore import Qt
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox, QTabBar

from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize("background", [True, False])
def test_closing_clean_draft_does_not_interrupt_another_tab(
    app, make_editor, monkeypatch, tmp_path, background
):
    original = make_editor()
    host = original._project_tabs
    draft = type(original)(
        ui_language="en", workspace_settings=original.workspace_settings,
        shortcut_settings=original.workspace_settings,
        recovery_root=tmp_path / "draft-recovery",
    )
    host.add_draft(draft)
    host.tabs.setCurrentWidget(original if background else draft)
    app.processEvents()
    pauses = []
    monkeypatch.setattr(QMediaPlayer, "pause", lambda player: pauses.append(player))
    epoch = original._preview_tab_epoch

    bar = host.tabs.tabBar()
    close_button = next(
        button for side in (QTabBar.ButtonPosition.LeftSide, QTabBar.ButtonPosition.RightSide)
        if (button := bar.tabButton(host.tabs.indexOf(draft), side)) is not None
    )
    QTest.mouseClick(close_button, Qt.MouseButton.LeftButton)
    app.processEvents()

    assert host.pages() == (original,)
    assert host.tabs.currentWidget() is original
    assert original.player not in pauses
    assert original._preview_tab_epoch == epoch



def test_dirty_background_draft_still_asks_before_closing(
    app, make_editor, monkeypatch, tmp_path
):
    original = make_editor()
    host = original._project_tabs
    draft = type(original)(
        ui_language="en", workspace_settings=original.workspace_settings,
        shortcut_settings=original.workspace_settings,
        recovery_root=tmp_path / "dirty-recovery",
    )
    draft.dirty = True
    host.add_draft(draft)
    host.tabs.setCurrentWidget(original)
    app.processEvents()
    dialogs = []

    def answer(parent, title, message, buttons):
        dialogs.append((parent, host.tabs.currentWidget(), buttons))
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", answer)
    bar = host.tabs.tabBar()
    close_button = next(
        button for side in (QTabBar.ButtonPosition.LeftSide, QTabBar.ButtonPosition.RightSide)
        if (button := bar.tabButton(host.tabs.indexOf(draft), side)) is not None
    )
    QTest.mouseClick(close_button, Qt.MouseButton.LeftButton)
    app.processEvents()
    try:
        assert host.pages() == (original, draft)
        assert draft.dirty
        assert len(dialogs) == 1
        parent, active, buttons = dialogs[0]
        assert parent is active is draft
        assert buttons & QMessageBox.StandardButton.Save
    finally:
        draft.dirty = False
