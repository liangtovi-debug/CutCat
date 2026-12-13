import subprocess

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.media import ffmpeg_binary, probe
from lumen.model import Media
from lumen.shortcuts import default_bindings
from lumen.ui_preview_selection import selection
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


COMMAND = "timeline.preview_mark_clip"


def add_clip(w, tmp_path, start=12, duration=14, track=0):
    path = tmp_path / "fixture.mp4"
    path.write_bytes(b"unused media fixture")
    if not w.project.media:
        w.editor.add_media(Media("v", str(path), "Clip", 35, 640, 360, True, False))
    clip = w.editor.add_clip("v", track, start)
    w.editor.trim_clip(clip.id, 0, duration)
    w.refresh()
    w.select_clip(clip.id)
    return w.selected_clip()


def key(app, widget):
    widget.setFocus()
    app.processEvents()
    assert app.focusWidget() is widget
    QTest.keyClick(widget, Qt.Key.Key_X)
    app.processEvents()


def test_x_marks_selected_exact_timeline_bounds_without_editing(app, make_editor, tmp_path):
    w = make_editor()
    clip = add_clip(w, tmp_path)
    w.seek_frame(3)
    w.set_preview_mark("in")
    w.set_preview_mark("out")
    before, revision = w.project.to_dict(), (w.revision, w.editor.revision)
    key(app, w.timeline)
    assert selection(w) == w.timeline.preview_selection == (12, 26)
    assert "Out 25 (inclusive)" in w.statusBar().currentMessage()
    assert w.timeline.playhead == 3 and w.selected_clip().id == clip.id
    assert w.project.to_dict() == before and (w.revision, w.editor.revision) == revision


def test_mark_command_discoverable_in_viewer_menu_and_marks_one_frame(make_editor, tmp_path):
    w = make_editor()
    add_clip(w, tmp_path, start=12, duration=1)
    action = w.shortcuts.actions[COMMAND]
    assert action in w.range_preview_button.menu().actions() and action.isEnabled()
    action.trigger()
    assert selection(w) == (12, 13)
    assert "Out 12 (inclusive)" in w.statusBar().currentMessage()


def test_mark_shortcut_keeps_older_custom_owner_and_ignores_text_focus(app, make_editor, tmp_path):
    prefs = {p: default_bindings(p) for p in ("windows", "macos")}
    for binding in prefs.values():
        binding.pop(COMMAND, None)
    prefs["windows"]["timeline.snapping"] = ("X",)
    w = make_editor(prefs)
    add_clip(w, tmp_path)
    assert w.shortcuts.bindings[COMMAND] == ()
    snapping = w.timeline.snapping_enabled
    key(app, w.timeline)
    assert w.timeline.snapping_enabled != snapping and selection(w) == (None, None)
    w = make_editor()
    add_clip(w, tmp_path)
    assert w.shortcuts.bindings[COMMAND] == ("X",)
    key(app, w.media_search)
    assert selection(w) == (None, None)


def test_locked_clip_is_allowed_but_multiple_or_oversize_never_replace_marks(app, make_editor, tmp_path):
    w = make_editor()
    clip = add_clip(w, tmp_path)
    other = add_clip(w, tmp_path, start=40, duration=301, track=1)
    w.edit(lambda: w.editor.set_track_edit_lock(0, True))
    w.select_clip(clip.id)
    key(app, w.timeline)
    assert selection(w) == (12, 26)
    w.select_clip(other.id)
    key(app, w.timeline)
    assert selection(w) == (12, 26)
    assert "at most 10 seconds" in w.statusBar().currentMessage()
    w.toggle_clip_selection(clip.id)
    assert not w.shortcuts.actions[COMMAND].isEnabled()
    key(app, w.timeline)
    assert selection(w) == (12, 26)


def test_selected_trimmed_clip_renders_exact_frames_from_range_menu(monkeypatch, tmp_path, app, make_editor):
    w = make_editor()
    w.project.width, w.project.height = 160, 90
    source = tmp_path / "color.mp4"
    size = 64 * 48
    rgb = bytes([235, 0, 0]) * size * 5 + bytes([0, 220, 0]) * size * 5 + bytes([0, 0, 235]) * size * 5
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "rawvideo", "-pixel_format",
                    "rgb24", "-video_size", "64x48", "-framerate", "30", "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "1",
                    "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries",
                    "bt709", "-color_range", "tv", str(source)], input=rgb, check=True, timeout=15)
    m = w.editor.add_media(probe(source))
    clip = w.editor.add_clip(m.id, 0, 12)
    w.editor.trim_clip(clip.id, 5, 5)
    # Trimming here sets the source In without moving the timeline clip start.
    w.refresh()
    w.select_clip(clip.id)
    w.shortcuts.actions[COMMAND].trigger()
    assert selection(w) == (12, 17)
    from lumen.ui_range_preview import RangePreviewDialog
    real_build = RangePreviewDialog.build_range
    monkeypatch.setattr(RangePreviewDialog, "build_range",
                        lambda self, *, autoplay: real_build(self, autoplay=False))
    w.shortcuts.actions["timeline.preview_selection"].trigger()
    dialog = w.range_preview_dialog
    try:
        pump(app, lambda: dialog.state in ("ready", "unsupported") and not w.jobs,
             "Selected clip render did not finish", timeout=35)
        assert dialog.state == "ready", dialog.status.text()
        snapshot = dialog.snapshot
        assert (snapshot.identity.start_frame, snapshot.identity.end_frame) == (12, 17)
        frames = subprocess.check_output([ffmpeg_binary(), "-v", "error", "-i", str(snapshot.path),
                                          "-an", "-vf", "crop=2:2", "-f", "rawvideo",
                                          "-pix_fmt", "rgb24", "pipe:1"], timeout=15)
        assert len(frames) == 5 * 12
        assert all(g > 165 and r < 50 and b < 50 for r, g, b in zip(frames[::3], frames[1::3], frames[2::3])), list(frames)
    finally:
        dialog.reject()
        pump(app, lambda: not w.jobs, "Range not cleaned up", timeout=15)

