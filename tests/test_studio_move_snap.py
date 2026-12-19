import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from test_studio_playback_integration import app, make_editor
from test_studio_trim_marker_snap import populate, snap_guide_visible, spans


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("snapping,expected", [(True, 26), (False, 25)])
def test_move_drop_matches_preview_when_playhead_advances(app, make_editor, tmp_path, snapping, expected, linked):
    w = make_editor()
    populate(w, tmp_path / "clip.mov", 50, linked=linked)
    if not snapping:
        w.toggle_snapping()
    w.seek_frame(26)
    t = w.timeline
    t.scale = 2
    before = spans(w)
    revision = w.revision
    press = t.rect_for(w.project.clips[0]).center().toPoint()
    end = press + QPoint(10, 0)
    QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(t, end)
    assert {c.id:c.start for c in t.drag.candidates} == {cid:expected for cid in before}
    w.display_playhead(28)
    assert t.playhead == 28
    assert snap_guide_visible(t, 26, w.project.video_tracks[1]) is snapping
    QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=end)
    after = {cid:(expected, expected + 80, *span[2:]) for cid,span in before.items()}
    assert spans(w) == after
    assert w.revision == revision + 1
    w.undo()
    assert spans(w) == before
    w.redo()
    assert spans(w) == after


@pytest.mark.parametrize("raw,playhead,expected", [(6, 28, 6), (6, 27, 7), (9, 28, None)])
def test_group_move_falls_back_to_valid_pointer_position(app, make_editor, tmp_path, raw, playhead, expected):
    from lumen.model import Clip

    w = make_editor()
    project = populate(w, tmp_path / "source.mov", 50)
    second_track = project.video_tracks[1]
    project.clips.extend([
        Clip("group-member", "src", second_track, 121, 0, 40),
        Clip("stationary", "src", second_track, 168, 0, 40),
    ])
    w.editor.group_clips(("v", "group-member"))
    w.refresh()
    w.seek_frame(playhead)
    t = w.timeline
    t.scale = 2
    before, revision = spans(w), w.revision
    anchor = next(c for c in project.clips if c.id == "v")
    press = t.rect_for(anchor).center().toPoint()
    end = press + QPoint(raw * 2, 0)
    QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(t, end)
    assert set(t.drag.clip_ids) == {"v", "group-member"}
    error, chosen = t.drag.error, t.drag.delta
    assert snap_guide_visible(t, playhead, project.audio_tracks[0]) == (expected == 7)
    preview = {c.id: (c.start, c.end, c.source_in, c.source_out)
               for c in t.drag.candidates}
    QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=end)
    if expected is None:
        assert error and chosen == raw and spans(w) == before and w.revision == revision
    else:
        assert not error and chosen == expected
        after = {cid: (start + expected, end + expected, src_in, src_out)
                 if cid != "stationary" else (start, end, src_in, src_out)
                 for cid, (start, end, src_in, src_out) in before.items()}
        assert preview == {cid: span for cid, span in after.items() if cid != "stationary"}
        assert spans(w) == after and w.revision == revision + 1
        w.undo()
        assert spans(w) == before
        w.redo()
        assert spans(w) == after


@pytest.mark.parametrize("blocked_by", [None, "lock", "overlap"])
@pytest.mark.parametrize("pointer_drift", [0, 2])
def test_vertical_move_keeps_time_and_validates_destination(
        app, make_editor, tmp_path, blocked_by, pointer_drift):
    from dataclasses import replace

    from lumen.model import Clip

    w = make_editor()
    project = populate(w, tmp_path / "source.mov", 22)
    clip = project.clips[0]
    original_track, target_track = project.video_tracks[:2]
    if blocked_by == "lock":
        w.editor.set_track_edit_lock(target_track, True)
    elif blocked_by == "overlap":
        project.clips.append(Clip("stationary", "src", target_track, 40, 0, 30))
    project.validate()
    w.refresh()
    # The playhead and a marker are within snap distance, but a purely
    # vertical drag must not move the clip on the time axis.
    w.seek_frame(23)
    t = w.timeline
    t.scale = 2
    before, revision = spans(w), w.revision
    press = t.rect_for(clip).center().toPoint()
    end = t.rect_for(replace(clip, track=target_track)).center().toPoint()
    assert press.x() == end.x() and press.y() != end.y()
    end += QPoint(pointer_drift, 0)
    QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(t, end)
    assert t.drag.dragged
    assert t.drag.delta == 0
    assert [(c.start, c.track) for c in t.drag.candidates] == [(20, target_track)]
    assert bool(t.drag.error) == bool(blocked_by)
    assert not snap_guide_visible(t, 22, original_track)
    QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=end)
    assert spans(w) == before
    assert w.project.clips[0].track == (original_track if blocked_by else target_track)
    assert w.revision == revision + (0 if blocked_by else 1)
    if not blocked_by:
        w.undo()
        assert w.project.clips[0].track == original_track
        w.redo()
        assert w.project.clips[0].track == target_track
        assert spans(w) == before


def test_dragging_outside_track_stack_does_not_clamp_to_first_lane(app, make_editor, tmp_path):
    w = make_editor()
    project = populate(w, tmp_path / "outside-track.mov", 22)
    clip = project.clips[0]
    t = w.timeline
    t.scale = 2
    press = t.rect_for(clip).center().toPoint()
    # The old clamp mapped this pointer to the first track. It now preserves
    # the source lane until the pointer re-enters the track stack.
    end = QPoint(press.x() + 10, 0)
    QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(t, end)
    assert t.drag is not None and t.drag.target_track == clip.track
    assert all(candidate.track == clip.track for candidate in t.drag.candidates)
    QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=end)
    assert project.clips[0].track == clip.track


@pytest.mark.parametrize("target,edge_offset", [(26, 0), (106, 80)])
def test_move_snap_guide_paints_only_while_aligned(app, make_editor, tmp_path, target, edge_offset):
    w = make_editor()
    project = populate(w, tmp_path / "source.mov", target)
    w.seek_frame(180)
    t = w.timeline
    t.scale = 2
    clip = project.clips[0]
    empty_track = project.video_tracks[1]
    press = t.rect_for(clip).center().toPoint()
    near = press + QPoint(10, 0)
    far = press + QPoint(24, 0)
    revision = w.revision

    assert not snap_guide_visible(t, target, empty_track)
    QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(t, near)
    assert t.drag.candidates[0].start + edge_offset == target
    assert snap_guide_visible(t, target, empty_track)
    QTest.mouseMove(t, far)
    assert not snap_guide_visible(t, target, empty_track)
    QTest.mouseMove(t, near)
    assert snap_guide_visible(t, target, empty_track)
    QTest.keyClick(t, Qt.Key.Key_Escape)
    QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=near)
    assert not snap_guide_visible(t, target, empty_track)
    assert w.revision == revision

    QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(t, near)
    assert snap_guide_visible(t, target, empty_track)
    QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=near)
    assert not snap_guide_visible(t, target, empty_track)
    assert w.project.clips[0].start + edge_offset == target
    assert w.revision == revision + 1


@pytest.mark.parametrize("marker,raw,snapping,accepted", [
    (27, 9, True, True),
    (27, 8, True, True),   # Nearest snap is exactly the raw pointer.
    (24, 9, True, False),  # Valid marker just outside the eight-pixel radius.
    (27, 9, False, False),
])
def test_group_move_uses_valid_marker_when_nearest_and_pointer_collide(
        app, make_editor, tmp_path, marker, raw, snapping, accepted):
    from lumen.model import Clip

    w = make_editor()
    project = populate(w, tmp_path / "source.mov", marker)
    second_track = project.video_tracks[1]
    project.clips.extend([
        Clip("group-member", "src", second_track, 121, 0, 40),
        Clip("stationary", "src", second_track, 168, 0, 40),
    ])
    w.editor.group_clips(("v", "group-member"))
    w.refresh()
    w.seek_frame(28)
    if not snapping:
        w.toggle_snapping()
    timeline = w.timeline
    timeline.scale = 2
    before, revision = spans(w), w.revision
    anchor = next(clip for clip in project.clips if clip.id == "v")
    press = timeline.rect_for(anchor).center().toPoint()
    end = press + QPoint(raw * 2, 0)
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=press)
    QTest.mouseMove(timeline, end)
    gesture = timeline.drag
    assert gesture is not None
    observed = gesture.error, gesture.delta, gesture.snap_frame
    guide = snap_guide_visible(timeline, marker, project.audio_tracks[0])
    preview = {c.id: (c.start, c.end, c.source_in, c.source_out) for c in gesture.candidates}
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=end)
    if not accepted:
        error, delta, snap_frame = observed
        assert error and delta == raw and snap_frame is None
        assert not guide and spans(w) == before and w.revision == revision
        return
    assert observed == ("", 7, marker)
    assert guide
    after = spans(w)
    assert after == {**preview, "stationary": before["stationary"]}
    assert after["v"][0] == 27 and after["group-member"][1] == 168
    assert w.revision == revision + 1
    w.undo()
    assert spans(w) == before
    w.redo()
    assert spans(w) == after
