import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.model import Media
from lumen.shortcuts import default_bindings
from test_studio_playback_integration import app, make_editor


def setup_clip(w, tmp_path):
    for i in (0, 1):
        file = tmp_path / f"sample-{i}.mp4"
        file.write_bytes(b"not decoded")
        w.editor.add_media(Media(f"m{i}", str(file), f"Fixture {i}", 10, 640, 360, True, False))
    first = w.editor.add_clip("m0", 0, 0)
    w.editor.add_clip("m0", 0, 300)
    w.editor.add_clip("m1", 1, 300)
    w.refresh()
    w.select_clip(first.id)
    w.seek_frame(90)
    return first


def press(app, widget, key):
    widget.setFocus()
    app.processEvents()
    assert app.focusWidget() is widget
    QTest.keyClick(widget, key)
    app.processEvents()


@pytest.mark.parametrize("key", [Qt.Key.Key_Q, Qt.Key.Key_W])
def test_unrelated_button_focus_does_not_ripple_trim(app, make_editor, tmp_path, key):
    w = make_editor()
    setup_clip(w, tmp_path)
    before, revision = w.project.to_dict(), w.revision
    press(app, w.play_button, key)
    assert w.project.to_dict() == before
    assert w.revision == revision


@pytest.mark.parametrize("side,key,end", [("start", Qt.Key.Key_Q, 210), ("end", Qt.Key.Key_W, 90)])
def test_legacy_trim_binding_respects_original_edit_and_undo(app, make_editor, tmp_path, side, key, end):
    w = make_editor()
    first = setup_clip(w, tmp_path)
    history = w.project.to_dict()
    rev = w.revision
    press(app, w.timeline, key)
    clips = {c.id: c for c in w.project.clips}
    assert (clips[first.id].start, clips[first.id].end) == (0, end)
    assert sorted(c.start for c in clips.values() if c.track == 0) == [0, end]
    assert [c.start for c in clips.values() if c.track == 1] == [300]
    assert w.revision == rev + 1
    w.undo()
    assert w.project.to_dict() == history


@pytest.mark.parametrize("case", ["occupied", "available", "unbound", "rebound"])
def test_ripple_shortcut_preferences_and_menu(app, make_editor, tmp_path, case):
    profiles = {p: default_bindings(p) for p in ("windows", "macos")}
    for p in profiles.values():
        p.pop("edit.ripple_trim_start", None)
        p.pop("edit.ripple_trim_end", None)
    if case == "occupied":
        profiles["windows"]["timeline.snapping"] = ("W",)
    if case == "unbound":
        profiles["windows"]["edit.ripple_trim_end"] = ()
    if case == "rebound":
        profiles["windows"]["edit.ripple_trim_end"] = ("J",)
    w = make_editor(profiles)
    first = setup_clip(w, tmp_path)
    before = w.project.to_dict()
    was_snapping = w.timeline.snapping_enabled
    press(app, w.timeline, Qt.Key.Key_W)
    assert (w.timeline.snapping_enabled != was_snapping) == (case == "occupied")
    assert (w.project.to_dict() != before) == (case == "available")
    if case == "rebound":
        press(app, w.timeline, Qt.Key.Key_J)
        assert next(c for c in w.project.clips if c.id == first.id).end == 90
    assert not w.shortcuts.load_warning
    assert w.shortcuts.profiles["macos"]["edit.ripple_trim_end"] == ("W",)
    label = "Ripple trim end to playhead"
    keys = {"available": "W", "rebound": "J"}.get(case)
    assert w.shortcuts.actions["edit.ripple_trim_end"].text() == label + ("\t" + keys if keys else "")


def test_lock_prevents_ripple_trim_from_key_and_menu(app, make_editor, tmp_path):
    w = make_editor()
    first = setup_clip(w, tmp_path)
    w.editor.set_track_edit_lock(first.track, True)
    w.refresh()
    before, revision = w.project.to_dict(), w.revision
    press(app, w.timeline, Qt.Key.Key_W)
    w.shortcuts.actions["edit.ripple_trim_end"].trigger()
    assert w.project.to_dict() == before
    assert w.revision == revision


def test_draft_ripple_changes_only_active_project_and_search_stays_typable(
    app, make_editor, tmp_path, request
):
    main = make_editor()
    setup_clip(main, tmp_path)
    before_main = main.project.to_dict()
    draft = type(main)(ui_language="en", workspace_settings=main.workspace_settings,
                      shortcut_settings=main.workspace_settings, shortcut_platform="windows",
                      recovery_root=tmp_path / "draft-recovery")
    request.addfinalizer(lambda: setattr(draft, "dirty", False))
    main._project_tabs.add_draft(draft)
    first = setup_clip(draft, tmp_path)
    before_draft = draft.project.to_dict()
    press(app, draft.media_search, Qt.Key.Key_Q)
    press(app, draft.media_search, Qt.Key.Key_W)
    assert draft.media_search.text() == "qw"
    assert draft.project.to_dict() == before_draft
    press(app, draft.timeline, Qt.Key.Key_W)
    assert next(c for c in draft.project.clips if c.id == first.id).end == 90
    assert main.project.to_dict() == before_main
    draft.undo()
    assert draft.project.to_dict() == before_draft


def test_menu_tracks_preference_and_locale(app, make_editor, tmp_path):
    w = make_editor()
    first = setup_clip(w, tmp_path)
    command = "edit.ripple_trim_end"
    action = w.shortcuts.actions[command]
    w.shortcuts.set_bindings(command, ("J",))
    try:
        w.set_ui_language("zh-CN", persist=False)
        assert action.text() == "波纹裁剪片尾至播放头\tJ"
        action.trigger()
        assert next(c for c in w.project.clips if c.id == first.id).end == 90
    finally:
        w.set_ui_language("en", persist=False)


def test_keyboard_settings_find_ripple_commands_in_either_language(app, make_editor):
    from lumen.ui_shortcuts import ShortcutDialog

    w = make_editor()
    dialog = ShortcutDialog(w.shortcuts, w)
    try:
        for query in ("波纹裁剪", "ripple trim"):
            dialog.search_edit.setText(query)
            assert {command for command, row in dialog._rows.items()
                    if not dialog.commands_table.isRowHidden(row)} == {
                        "edit.ripple_trim_start", "edit.ripple_trim_end",
                    }
    finally:
        dialog.close()
        dialog.deleteLater()
