import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QWheelEvent

from lumen.model import Media
from test_studio_playback_integration import app, make_editor


def open_long_timeline(w, tmp_path, seconds):
    source = tmp_path / "synthetic-timing.mp4"
    source.write_bytes(b"no media decoder needed for view geometry")
    w.editor.add_media(Media("fixture", str(source), "Timeline fixture", seconds, 640, 360, True, False))
    clip = w.editor.add_clip("fixture", 0, 0)
    w.refresh()
    w.select_clip(clip.id)
    return clip


def fit_action(w):
    timeline = next(action.menu() for action in w.menuBar().actions() if action.text() == "Timeline")
    tracks = next(action.menu() for action in timeline.actions() if action.text() == "Tracks (Unlimited)")
    return next(action for action in tracks.actions() if action.text() == "Fit timeline to window")


@pytest.mark.parametrize("seconds", [17, 7200])
def test_fit_shows_last_clip_without_changing_edit_or_playhead(app, make_editor, tmp_path, seconds):
    w = make_editor()
    app.processEvents()
    clip = open_long_timeline(w, tmp_path, seconds)
    w.display_playhead(31)
    before, rev = w.project.to_dict(), w.revision
    bar = w.timeline_scroll.horizontalScrollBar()
    bar.setValue(bar.maximum())
    fit_action(w).trigger()
    app.processEvents()
    assert bar.value() == 0
    view_width = w.timeline_scroll.viewport().width()
    assert w.timeline.rect_for(clip).right() < view_width
    assert w.timeline.rect_for(clip).right() >= view_width * .65
    assert w.timeline.playhead == 31 and w.selected_clip().id == clip.id
    assert w.project.to_dict() == before and w.revision == rev


def test_fit_scale_can_zoom_in_with_control_wheel_without_seeking(app, make_editor, tmp_path):
    from PySide6.QtCore import QPoint, QPointF
    w = make_editor()
    open_long_timeline(w, tmp_path, 7200)
    w.display_playhead(10000)
    fit_action(w).trigger()
    app.processEvents()
    scale = w.timeline.scale
    assert 0 < scale < 1
    p = QPoint(200, 100)
    event = QWheelEvent(QPointF(p), QPointF(w.timeline.mapToGlobal(p)), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    app.sendEvent(w.timeline, event)
    app.processEvents()
    assert w.timeline.scale > scale
    assert w.timeline.playhead == 10000


def test_zoomed_out_ruler_reaches_the_end_and_only_requests_visible_ticks(app, make_editor, tmp_path):
    w = make_editor()
    clip = open_long_timeline(w, tmp_path, 7200)
    fit_action(w).trigger()
    app.processEvents()
    timeline = w.timeline
    right = int(timeline.rect_for(clip).right())
    step, ticks = timeline.ruler_ticks(right - 190, right)
    assert 0 < len(ticks) <= 5
    assert ticks[-1] <= 7200 < ticks[-1] + step
    assert ticks[-1] >= 6700
