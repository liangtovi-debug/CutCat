"""Exercise the Studio media bin payload and the real timeline drop handlers."""

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from PySide6.QtWidgets import QAbstractItemView, QListView, QListWidget

from lumen.model import Media
from lumen.ui_media_bins import MEDIA_BATCH_MIME, MEDIA_MIME
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize("view_mode", [QListView.ViewMode.ListMode, QListView.ViewMode.IconMode])
@pytest.mark.parametrize("blocked", [False, True], ids=["whole-run", "second-clip-collision"])
def test_media_bin_batch_preview_drop_and_one_undo(make_editor, tmp_path, view_mode, blocked):
    w = make_editor()
    w.project.fps_num, w.project.fps_den = 30, 1
    for media_id, duration in (("first", 1), ("second", 2), ("obstacle", 1)):
        # Only metadata is necessary: neither drag preparation nor drop decodes sources.
        w.editor.add_media(Media(media_id, str(tmp_path / (media_id + ".mp4")),
                                 media_id, duration, 640, 360, True, False))
    existing = w.editor.add_clip("obstacle", 0, 50 if blocked else 120)
    w.refresh()
    w.select_clip(existing.id)
    if w.bin.viewMode() != view_mode:
        w.toggle_media_view_mode()
    assert w.bin.viewMode() == view_mode
    assert w.bin.dragDropMode() == QAbstractItemView.DragDropMode.DragOnly
    assert w.bin.dragEnabled() and not w.bin.acceptDrops()
    assert w.bin.defaultDropAction() == Qt.DropAction.CopyAction
    assert w.bin.count() == 3
    # Select later row first. Drop order is screen order, not click order.
    w.bin.clearSelection()
    w.bin.item(1).setSelected(True)
    w.bin.item(0).setSelected(True)
    # The view's native startDrag asks its model for the MIME payload.
    mime = w.bin.model().mimeData(w.bin.selectedIndexes())
    assert mime.hasFormat(MEDIA_BATCH_MIME) and not mime.hasFormat(MEDIA_MIME)
    before, revision = w.project.to_dict(), w.editor.revision
    timeline = w.timeline
    start = 10
    # Drop on the same visible V1 row as the obstacle. V2 is above V1.
    y = round(timeline.rect_for(existing).top()) + 12
    assert w.project.track_at_row((y - timeline.video_tracks_top())//53) == existing.track == 0
    pos = QPoint(round(88 + start * timeline.scale), y)
    actions = (Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
               Qt.KeyboardModifier.NoModifier)
    enter = QDragEnterEvent(pos, *actions)
    move = QDragMoveEvent(pos, *actions)
    drop = QDropEvent(QPointF(pos), *actions)
    timeline.dragEnterEvent(enter)
    timeline.dragMoveEvent(move)
    assert enter.isAccepted()
    assert move.isAccepted() is not blocked
    preview = timeline.media_drop_preview_rects()
    if blocked:
        assert preview == ()
    else:
        assert [((rect.x() - 88) / timeline.scale, rect.width() / timeline.scale)
                for rect in preview] == [(10, 30), (40, 60)]
    assert w.project.to_dict() == before and w.editor.revision == revision

    timeline.dropEvent(drop)

    assert drop.isAccepted() is not blocked
    assert timeline.media_drop_preview_rects() == ()
    if blocked:
        assert w.project.to_dict() == before and w.editor.revision == revision
        assert w.selected_clip().id == existing.id
        assert "overlap" in w.statusBar().currentMessage().lower()
    else:
        added = sorted((clip for clip in w.project.clips if clip.id != existing.id),
                       key=lambda clip: clip.start)
        assert [(c.media_id, c.track, c.start, c.duration) for c in added] == [
            ("first", 0, 10, 30), ("second", 0, 40, 60)]
        assert set(w.selected_clip_ids) == {c.id for c in added}
        assert w.editor.revision == revision + 1
        after = w.project.to_dict()
        w.undo()
        assert w.project.to_dict() == before
        w.redo()
        assert w.project.to_dict() == after




def test_media_bin_stays_copy_only_when_switching_views(make_editor, monkeypatch):
    w = make_editor()
    actions = []
    monkeypatch.setattr(QListWidget, "startDrag", lambda _, supported: actions.append(supported))
    copy, move = Qt.DropAction.CopyAction, Qt.DropAction.MoveAction
    for mode in (QListView.ViewMode.ListMode, QListView.ViewMode.IconMode,
                 QListView.ViewMode.ListMode):
        if w.bin.viewMode() != mode:
            w.toggle_media_view_mode()
        assert w.bin.viewMode() == mode and w.bin.dragEnabled()
        w.bin.startDrag(copy | move)
        w.bin.startDrag(move)
    assert actions == [copy, copy, copy]
