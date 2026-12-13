from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.model import Caption, Media
from lumen.shortcuts import default_bindings
from test_studio_playback_integration import app, make_editor


def clips(w, tmp_path):
    video, audio = tmp_path / "video.mp4", tmp_path / "audio.wav"
    video.write_bytes(b"placeholder video")
    audio.write_bytes(b"placeholder audio")
    w.editor.add_media(Media("v", str(video), "Visual", 60, 640, 360, True, False))
    w.editor.add_media(Media("a", str(audio), "Sound", 10, 0, 0, False, True))
    first = w.editor.add_clip("v", 0, 0)
    w.editor.trim_clip(first.id, 0, 90)
    w.editor.add_clip("v", 0, 480)
    w.editor.add_clip("a", 2, 90)
    w.editor.set_track_edit_lock(2, True)
    w.refresh()
    w.select_clip(first.id)
    return first


def key(app, widget, k):
    widget.setFocus()
    app.processEvents()
    assert app.focusWidget() is widget
    QTest.keyClick(widget, k)
    app.processEvents()


def test_keyboard_finds_strict_adjacent_clip_edges_across_tracks(app, make_editor, tmp_path):
    w = make_editor()
    first = clips(w, tmp_path)
    w.project.captions.append(Caption("caption", 120, 30, "Not a clip edge"))
    w.refresh()
    w.seek_frame(0)
    before, rev = w.project.to_dict(), w.revision
    for target in (90, 390, 480, w.project.duration_frames - 1, w.project.duration_frames - 1):
        key(app, w.timeline, Qt.Key.Key_Down)
        assert w.timeline.playhead == target
    for target in (480, 390, 90, 0, 0):
        key(app, w.timeline, Qt.Key.Key_Up)
        assert w.timeline.playhead == target
    assert w.project.to_dict() == before and w.revision == rev
    assert w.selected_clip().id == first.id


def test_navigation_reveals_offscreen_clip_edge_and_stays_out_of_search(app, make_editor, tmp_path):
    w = make_editor()
    clips(w, tmp_path)
    w.seek_frame(390)
    bar = w.timeline_scroll.horizontalScrollBar()
    bar.setValue(0)
    key(app, w.media_search, Qt.Key.Key_Down)
    assert w.timeline.playhead == 390 and bar.value() == 0
    key(app, w.timeline, Qt.Key.Key_Down)
    assert w.timeline.playhead == 480
    x = 88 + w.timeline.playhead * w.timeline.scale
    assert bar.value() <= x < bar.value() + w.timeline_scroll.viewport().width()


def test_saved_arrow_binding_keeps_owner_and_other_direction_is_added(app, make_editor, tmp_path):
    prefs = {p: default_bindings(p) for p in ("windows", "macos")}
    for commands in prefs.values():
        commands.pop("timeline.previous_edit", None)
        commands.pop("timeline.next_edit", None)
    prefs["windows"]["timeline.snapping"] = ("Down",)
    w = make_editor(prefs)
    clips(w, tmp_path)
    w.seek_frame(120)
    snapping = w.timeline.snapping_enabled
    key(app, w.timeline, Qt.Key.Key_Down)
    assert w.timeline.playhead == 120 and w.timeline.snapping_enabled != snapping
    key(app, w.timeline, Qt.Key.Key_Up)
    assert w.timeline.playhead == 90
    assert w.shortcuts.actions["timeline.next_edit"].text() == "Next clip edit"
    assert w.shortcuts.actions["timeline.previous_edit"].text() == "Previous clip edit\tUp"
