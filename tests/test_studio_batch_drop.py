import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

from lumen.model import Media
from test_studio_playback_integration import app, make_editor


def setup(w, tmp_path, *, grid, incumbent=None, mixed=False):
    for key, seconds, av in [("two", 1., (True, False)),
                             ("one", 2., (not mixed, mixed)),
                             ("keep", 2., (True, False))]:
        p = tmp_path / f"{key}.mp4"
        p.touch()
        w.editor.add_media(Media(key, str(p), key, seconds, 640 if av[0] else 0,
                                 360 if av[0] else 0, *av))
    if incumbent is not None:
        stable = w.editor.add_clip("keep", 0, incumbent)
    else:
        stable = None
    w.refresh()
    if grid != w._media_grid_mode:
        w.toggle_media_view_mode()
    rows = [w.bin.item(i) for i in range(w.bin.count()) if w.bin.item(i).data(Qt.ItemDataRole.UserRole) in ("one", "two")]
    assert len(rows) == 2
    for item in reversed(rows):
        item.setSelected(True)
    assert len(w.bin.selectedItems()) == 2
    expected = tuple(item.data(Qt.ItemDataRole.UserRole) for item in rows)
    return w.bin.mimeData(w.bin.selectedItems()), expected, stable


def drop(app, w, mime, frame=20, track=0):
    t = w.timeline
    pos = QPoint(round(88 + frame * t.scale), t.video_tracks_top() + 12 + w.project.track_row_index(track) * 53)
    action = Qt.DropAction.CopyAction
    mouse = Qt.MouseButton.LeftButton
    modifiers = Qt.KeyboardModifier.NoModifier
    app.sendEvent(t, QDragEnterEvent(pos, action, mime, mouse, modifiers))
    event = QDropEvent(QPointF(pos), action, mime, mouse, modifiers)
    app.sendEvent(t, event)
    return event.isAccepted()


@pytest.mark.parametrize("grid", [False, True])
def test_batch_drop_uses_visible_order_as_one_edit(app, make_editor, tmp_path, grid):
    w = make_editor()
    mime, order, _ = setup(w, tmp_path, grid=grid, incumbent=110)
    before, rev = w.project.to_dict(), w.editor.revision
    assert drop(app, w, mime)
    added = sorted((c for c in w.project.clips if c.media_id != "keep"), key=lambda c: c.start)
    assert tuple(c.media_id for c in added) == order, "the bin silently omitted selected media"
    assert added[0].start == 20 and added[0].end == added[1].start and added[1].end == 110
    assert all(c.track == 0 for c in added) and w.editor.revision == rev + 1
    assert tuple(w.selected_clip_ids) == tuple(c.id for c in added)
    after = w.project.to_dict()
    w.undo()
    assert w.project.to_dict() == before
    w.redo()
    assert w.project.to_dict() == after


@pytest.mark.parametrize("scenario", ["second-overlap", "incompatible", "missing"])
def test_batch_rejects_all_instead_of_partial_drop(app, make_editor, tmp_path, scenario):
    w = make_editor()
    mime, _, stable = setup(w, tmp_path, grid=False, incumbent=95, mixed=scenario == "incompatible")
    if scenario == "missing":
        w.editor.remove_unused_media(("one",))
        w.refresh()
    w.select_clip(stable.id)
    before, rev = w.project.to_dict(), w.editor.revision
    project = w.project
    assert not drop(app, w, mime)
    assert w.project is project
    assert w.project.to_dict() == before and w.editor.revision == rev
    assert w.selected_clip().id == stable.id




def test_hover_rejects_batch_collision_and_recovers_in_the_same_drag(app, make_editor, tmp_path):
    w = make_editor()
    mime, ids, _ = setup(w, tmp_path, grid=True, incumbent=95)
    before, revision = w.project.to_dict(), w.editor.revision
    timeline = w.timeline
    pos = lambda frame, y=None: QPoint(
        round(88 + frame * timeline.scale),
        (timeline.video_tracks_top() + 12 + 53 * w.project.track_row_index(0)) if y is None else y,
    )
    action = Qt.DropAction.CopyAction
    mouse = Qt.MouseButton.LeftButton
    keys = Qt.KeyboardModifier.NoModifier
    entry = QDragEnterEvent(pos(20), action, mime, mouse, keys)
    app.sendEvent(timeline, entry)
    assert entry.isAccepted(), "track the drag so it can move from invalid to valid"

    for point, expected in [(pos(20), False), (pos(5), True),
                            (pos(5, y=15), False), (pos(5), True)]:
        move = QDragMoveEvent(point, action, mime, mouse, keys)
        app.sendEvent(timeline, move)
        assert move.isAccepted() == expected, (point, expected)
        assert w.project.to_dict() == before and w.editor.revision == revision

    event = QDropEvent(QPointF(pos(5)), action, mime, mouse, keys)
    app.sendEvent(timeline, event)
    assert event.isAccepted() and w.editor.revision == revision + 1
    placed = sorted((c for c in w.project.clips if c.media_id in ids), key=lambda c: c.start)
    assert tuple(c.media_id for c in placed) == ids
    assert placed[0].start == 5 and placed[-1].end == 95


@pytest.mark.parametrize("changed", ["locked", "missing", "incompatible"])
def test_hover_and_drop_share_live_legality(app, make_editor, tmp_path, changed):
    w = make_editor()
    mime, _, _ = setup(w, tmp_path, grid=False, mixed=changed == "incompatible")
    timeline = w.timeline
    pos = QPoint(round(88 + 16 * timeline.scale), timeline.video_tracks_top() + 12 + 53*w.project.track_row_index(0))
    action = Qt.DropAction.CopyAction
    mouse = Qt.MouseButton.LeftButton
    keys = Qt.KeyboardModifier.NoModifier
    app.sendEvent(timeline, QDragEnterEvent(pos, action, mime, mouse, keys))
    move = QDragMoveEvent(pos, action, mime, mouse, keys)
    app.sendEvent(timeline, move)
    assert move.isAccepted() == (changed != "incompatible")

    if changed == "locked":
        w.editor.set_track_edit_lock(0, True)
    elif changed == "missing":
        w.editor.remove_unused_media(("one",))
    w.refresh()
    before, revision = w.project.to_dict(), w.editor.revision
    move = QDragMoveEvent(pos, action, mime, mouse, keys)
    app.sendEvent(timeline, move)
    assert not move.isAccepted()
    event = QDropEvent(QPointF(pos), action, mime, mouse, keys)
    app.sendEvent(timeline, event)
    assert not event.isAccepted()
    assert w.project.to_dict() == before and w.editor.revision == revision


def test_real_bin_drag_paints_each_legal_slot_without_editing(app, make_editor, tmp_path):
    from PySide6.QtGui import QDragLeaveEvent

    w = make_editor()
    mime, _, _ = setup(w, tmp_path, grid=False, incumbent=95)
    t = w.timeline
    assert t.isVisible()
    pos = lambda frame: QPoint(round(88 + frame * t.scale), t.video_tracks_top() + 12 + 53*w.project.track_row_index(0))
    copy, mouse, keys = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    before, revision = w.project.to_dict(), w.editor.revision
    sample = [QPoint(pos(frame).x(), pos(frame).y()+24) for frame in (22, 59)]
    pixels = lambda: [t.grab().toImage().pixelColor(point).rgba() for point in sample]
    empty = pixels()

    enter = QDragEnterEvent(pos(5), copy, mime, mouse, keys)
    app.sendEvent(t, enter)
    move = QDragMoveEvent(pos(5), copy, mime, mouse, keys)
    app.sendEvent(t, move)
    assert move.isAccepted()
    paint = pixels()
    assert all(a != b for a, b in zip(paint, empty)), (paint, empty)
    rects = t.media_drop_preview_rects()
    assert [(round((r.x() - 88) / t.scale), round(r.width() / t.scale)) for r in rects] == [(5, 30), (35, 60)]
    assert (w.project.to_dict(), w.editor.revision) == (before, revision)

    blocked = QDragMoveEvent(pos(20), copy, mime, mouse, keys)
    app.sendEvent(t, blocked)
    assert not blocked.isAccepted()
    assert t.media_drop_preview_rects() == () and pixels() == empty

    move = QDragMoveEvent(pos(5), copy, mime, mouse, keys)
    app.sendEvent(t, move)
    assert move.isAccepted() and t.media_drop_preview_rects()
    app.sendEvent(t, QDragLeaveEvent())
    assert t.media_drop_preview_rects() == () and pixels() == empty
    assert (w.project.to_dict(), w.editor.revision) == (before, revision)
