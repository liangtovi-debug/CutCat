import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent

from lumen.model import Media
from test_studio_playback_integration import app, make_editor


def seed(window, tmp_path):
    mp4 = tmp_path / "synthetic.mp4"
    wav = tmp_path / "synthetic.wav"
    mp4.touch()
    wav.touch()
    window.editor.add_media(Media("picture", str(mp4), "Picture", 2., 640, 360, True, False))
    window.editor.add_media(Media("sound", str(wav), "Sound", 1., 0, 0, False, True))
    clip = window.editor.add_clip("picture", 0, 120)
    window.refresh()
    window.select_clip(clip.id)
    return clip


def drop(window, media_id, track, frame, *, x=None, y=None):
    timeline = window.timeline
    mime = QMimeData()
    mime.setData("application/x-cutcat-media-id", media_id.encode())
    if x is None:
        x = 88 + frame * timeline.scale
    if y is None:
        y = 34 + 53 * window.project.track_row_index(track) + 12
    event = QDropEvent(QPointF(x, y), Qt.DropAction.CopyAction, mime,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    timeline.dropEvent(event)
    return event.isAccepted()


def test_occupied_drop_does_not_append_elsewhere(make_editor, tmp_path):
    w = make_editor()
    existing = seed(w, tmp_path)
    before, revision = w.project.to_dict(), w.editor.revision
    accepted = drop(w, "picture", 0, 110)
    assert w.project.to_dict() == before, "overlapping drop silently appended to track end"
    assert not accepted
    assert w.editor.revision == revision and w.selected_clip().id == existing.id
    assert "overlap" in w.statusBar().currentMessage().lower()


@pytest.mark.parametrize("media_id,track,frame", [("picture", 0, 60), ("sound", 3, 41)])
def test_legal_drop_uses_exact_track_and_frame_and_is_undoable(make_editor, tmp_path, media_id, track, frame):
    w = make_editor()
    seed(w, tmp_path)
    before, revision = w.project.to_dict(), w.editor.revision
    assert drop(w, media_id, track, frame)
    clip = w.selected_clip()
    assert (clip.media_id, clip.track, clip.start) == (media_id, track, frame)
    assert w.editor.revision == revision + 1
    w.undo()
    assert w.project.to_dict() == before
    w.redo()
    assert [(c.track, c.start) for c in w.project.clips if c.id == clip.id] == [(track, frame)]


@pytest.mark.parametrize("case", ["wrong_track_audio", "wrong_track_video", "locked", "ruler", "heading", "below"])
def test_invalid_drop_retains_project_and_selection(make_editor, tmp_path, case):
    w = make_editor()
    existing = seed(w, tmp_path)
    args = {
        "wrong_track_audio": ("sound", 0, 40, {}),
        "wrong_track_video": ("picture", 2, 40, {}),
        "locked": ("picture", 1, 40, {}),
        "ruler": ("picture", 0, 40, {"y": 15}),
        "heading": ("picture", 0, 40, {"x": 25}),
        "below": ("sound", 3, 40, {"y": 34 + 53 * w.project.track_count + 2}),
    }
    if case == "locked":
        w.editor.set_track_edit_lock(1, True)
        w.refresh()
    before, revision = w.project.to_dict(), w.editor.revision
    media_id, track, frame, kw = args[case]
    assert not drop(w, media_id, track, frame, **kw)
    assert w.project.to_dict() == before and w.editor.revision == revision
    assert w.selected_clip().id == existing.id

