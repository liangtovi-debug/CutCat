
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from lumen.model import Media
from lumen.shortcuts import default_bindings
from test_studio_playback_integration import app, make_editor


def populate(w, f, lock=True):
    f.write_bytes(b"not decoded")
    w.editor.add_media(Media("media", str(f), "Fixture", 10, 640, 360, True, True))
    for track in (0, 1, 2):
        w.editor.add_clip("media", track, 0)
    if lock:
        w.editor.set_track_edit_lock(1, True)
    w.refresh()
    w.seek_frame(90)


def cut(widget, key=Qt.Key.Key_K):
    QTest.keyClick(widget, key, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    QApplication.processEvents()


def test_text_focus_does_not_execute_global_cut(app, make_editor, tmp_path):
    w=make_editor()
    populate(w,tmp_path/"one.mp4")
    before=w.project.to_dict()
    w.media_search.setFocus()
    app.processEvents()
    assert app.focusWidget() is w.media_search
    cut(w.media_search)
    assert w.project.to_dict()==before


def test_cut_only_active_unlocked_tracks_and_undo_once(app, make_editor, tmp_path):
    w=make_editor()
    populate(w,tmp_path/"one.mp4")
    saved=w.project.to_dict()
    host=w._project_tabs
    draft=type(w)(ui_language="en", workspace_settings=w.workspace_settings,
                  shortcut_settings=w.workspace_settings, shortcut_platform="windows",
                  recovery_root=tmp_path/"draft-rec")
    host.add_draft(draft)
    populate(draft,tmp_path/"draft.mp4")
    original=draft.project.to_dict()
    rev=draft.revision
    draft.timeline.setFocus()
    app.processEvents()
    cut(draft.timeline)
    spans=lambda x,tid: sorted((c.start,c.end) for c in x.project.clips if c.track==tid)
    assert spans(draft,0)==spans(draft,2)==[(0,90),(90,300)]
    assert spans(draft,1)==[(0,300)]
    assert w.project.to_dict()==saved and draft.revision==rev+1
    draft.undo()
    assert draft.project.to_dict()==original
    draft.dirty=False


@pytest.mark.parametrize("case",["rebind","empty","occupied","available"])
def test_split_all_preferences_and_menu(app, make_editor, tmp_path, case):
    profiles={p:default_bindings(p) for p in ("windows","macos")}
    if case in ("occupied","available"):
        for b in profiles.values():b.pop("edit.split_all",None)
        if case=="occupied":
            profiles["windows"]["timeline.snapping"]=("Ctrl+Shift+K",)
    elif case=="empty":
        profiles["windows"]["edit.split_all"]=()
    else:
        profiles["windows"]["edit.split_all"]=("Ctrl+Shift+J",)
    w=make_editor(profiles)
    populate(w,tmp_path/"one.mp4")
    w.timeline.setFocus()
    app.processEvents()
    before=w.project.to_dict()
    default_key=case=="available"
    assert not w.shortcuts.load_warning
    assert w.shortcuts.profiles["macos"]["edit.split_all"]==("Cmd+Shift+K",)
    shortcut={"available":"Ctrl+Shift+K","rebind":"Ctrl+Shift+J"}.get(case)
    action=w.shortcuts.actions["edit.split_all"]
    assert action.text()==("Split all unlocked tracks at playhead"+("\t"+shortcut if shortcut else ""))
    snapping = w.timeline.snapping_enabled
    cut(w.timeline)
    assert (w.project.to_dict()!=before)==default_key
    assert (w.timeline.snapping_enabled != snapping) == (case == "occupied")
    if case == "occupied":
        assert w.shortcuts.profiles["windows"]["timeline.snapping"] == ("Ctrl+Shift+K",)
    if case=="rebind":
        cut(w.timeline,Qt.Key.Key_J)
        assert len(w.project.clips)==5


def test_no_eligible_clip_reports_in_status_and_keeps_history(app, make_editor, tmp_path):
    w=make_editor()
    populate(w,tmp_path/"one.mp4")
    w.seek_frame(0)
    before=w.project.to_dict()
    rev=w.revision
    w.timeline.setFocus()
    app.processEvents()
    cut(w.timeline)
    assert w.statusBar().currentMessage()=="No eligible unlocked clips span the playhead."
    assert w.project.to_dict()==before and w.revision==rev

