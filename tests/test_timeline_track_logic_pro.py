"""Regression tests for upgraded NLE timeline track logic:
- Vertical clip drag auto-creating V3+/A3+ in 1 atomic Undo step
- Auto-pruning vacated extra tracks (>= 4) on move/delete while keeping manual empty tracks
- Direct mouse drag, layer auto-stacking, and edge trim for Captions and Stickers
- Multi-row visual auto-stacking for overlapping Stickers
- FX clip auto-stacking when moved onto an occupied FX track span
- Main Track V1 Magnetic toolbar button sync
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from lumen.model import ClipEffect, Media, Overlay
from lumen.ui import MainWindow

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _make_window(qapp) -> MainWindow:
    w = MainWindow()
    w.resize(1320, 820)
    w.timeline.scale = 4.0
    return w


def _sample_video(path: Path, mid: str = 'mv1') -> Media:
    return Media(
        id=mid, name=path.name, path=str(path), duration=5.0,
        width=1920, height=1080, has_video=True, has_audio=True,
    )


def _sample_audio(path: Path, mid: str = 'ma1') -> Media:
    return Media(
        id=mid, name=path.name, path=str(path), duration=5.0,
        width=0, height=0, has_video=False, has_audio=True,
    )


def _make_sticker_png(path: Path) -> tuple[str, str]:
    from PySide6.QtGui import QColor, QImage
    img = QImage(32, 32, QImage.Format.Format_RGBA8888)
    img.fill(QColor(255, 120, 200, 255))
    assert img.save(str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return str(path), digest


def test_vertical_drag_video_clip_auto_creates_new_track_and_prunes_on_return(qapp, tmp_path):
    w = _make_window(qapp)
    try:
        mv = w.editor.add_media(_sample_video(tmp_path / 'v.mp4'))
        c = w.editor.add_clip(mv.id, track=1, start=10)  # V2 (topmost default video lane)
        w.editor.update_clip(c.id, duration=40)
        w.refresh()
        t = w.timeline
        t.scale = 4.0

        assert w.project.video_tracks == [0, 1]
        rev0 = w.revision
        press = t.rect_for(w.project.clips[0]).center().toPoint()
        # Drag straight up into the spacious open upper blank drop zone [34, video_tracks_top)
        drop_up = QPoint(press.x() + 16, max(40, t.video_tracks_top() - 24))
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
        QTest.mouseMove(t, drop_up)
        assert t.drag is not None and t.drag.dragged
        assert t.drag.create_new_track == 'video'
        assert not t.drag.error
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=drop_up)

        assert len(w.project.video_tracks) == 3
        v3_id = w.project.video_tracks[-1]
        assert v3_id >= 4
        assert w.project.clips[0].track == v3_id
        assert w.project.clips[0].start == 14
        assert w.revision == rev0 + 1

        # Single Undo reverts BOTH clip move and V3 creation
        w.undo()
        assert w.project.video_tracks == [0, 1]
        assert w.project.clips[0].track == 1
        assert w.project.clips[0].start == 10

        # Redo brings clip & V3 back
        w.redo()
        assert w.project.video_tracks == [0, 1, v3_id]
        assert w.project.clips[0].track == v3_id

        # Drag clip from V3 back down onto V2 -> V3 auto-prunes in 1 Undo!
        rev_before_return = w.revision
        press_v3 = t.rect_for(w.project.clips[0]).center().toPoint()
        v2_y = t.video_tracks_top() + w.project.track_row_index(1) * t.track_stride + 20
        drop_v2 = QPoint(press_v3.x(), int(v2_y))
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press_v3)
        QTest.mouseMove(t, drop_v2)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=drop_v2)

        assert w.project.video_tracks == [0, 1]
        assert w.project.clips[0].track == 1
        assert w.revision == rev_before_return + 1

        # Undo restores V3 and clip on V3 in 1 step
        w.undo()
        assert w.project.video_tracks == [0, 1, v3_id]
        assert w.project.clips[0].track == v3_id
    finally:
        w.dirty = False
        w.close()


def test_vertical_drag_audio_clip_auto_creates_new_track_and_delete_prunes(qapp, tmp_path):
    w = _make_window(qapp)
    try:
        ma = w.editor.add_media(_sample_audio(tmp_path / 'a.wav'))
        c = w.editor.add_clip(ma.id, track=3, start=8)  # A2 (bottom default audio lane)
        w.editor.update_clip(c.id, duration=40)
        w.refresh()
        t = w.timeline
        t.scale = 4.0

        assert w.project.audio_tracks == [2, 3]
        rect_a = t.rect_for(w.project.clips[0])
        # Press on the audio clip title bar (clear of the waveform volume gain line)
        press = QPoint(int(rect_a.center().x()), int(rect_a.top() + 9))
        tracks_bottom = t.video_tracks_top() + w.project.track_count * t.track_stride
        drop_down = QPoint(press.x(), tracks_bottom + 20)
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=press)
        QTest.mouseMove(t, drop_down)
        assert t.drag is not None and t.drag.create_new_track == 'audio'
        assert not t.drag.error
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=drop_down)

        assert len(w.project.audio_tracks) == 3
        a3_id = w.project.audio_tracks[-1]
        assert w.project.clips[0].track == a3_id

        # Manually create an empty V3 track; deleting the clip on A3 must prune A3 ONLY, never manual V3!
        w.add_video_track_ui()
        assert len(w.project.video_tracks) == 3
        w.select_clip(w.project.clips[0].id)
        rev_before_del = w.revision
        w.delete_selected()

        assert w.project.clips == []
        assert w.project.audio_tracks == [2, 3]
        assert len(w.project.video_tracks) == 3
        assert w.revision == rev_before_del + 1

        # Single Undo restores both the deleted audio clip and A3
        w.undo()
        assert len(w.project.clips) == 1
        assert a3_id in w.project.audio_tracks
    finally:
        w.dirty = False
        w.close()


def test_caption_direct_drag_layer_stack_edge_trim_and_click_safety(qapp):
    w = _make_window(qapp)
    try:
        c1 = w.editor.add_caption(0, 30, 'First subtitle')
        c2 = w.editor.add_caption(50, 30, 'Second subtitle')
        w.refresh()
        t = w.timeline
        t.scale = 4.0

        # 1) Pure click selects without mutating project revision
        rev0 = w.revision
        center1 = t.caption_rect(c1).center().toPoint()
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=center1)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=center1)
        assert w.timeline.caption_selection == c1.id
        assert w.revision == rev0

        # 2) Drag caption 1 horizontally by +10 frames (+40px)
        drag_end = center1 + QPoint(40, 0)
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=center1)
        QTest.mouseMove(t, drag_end)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=drag_end)
        cap1 = next(c for c in w.project.captions if c.id == c1.id)
        assert (cap1.start, cap1.duration, cap1.layer) == (10, 30, 0)
        assert w.revision == rev0 + 1

        # 3) Drag caption 1 onto caption 2's span -> auto-stacks onto Title Layer 1 cleanly!
        c1_now = next(c for c in w.project.captions if c.id == c1.id)
        c2_now = next(c for c in w.project.captions if c.id == c2.id)
        p_from = t.caption_rect(c1_now).center().toPoint()
        p_to = t.caption_rect(c2_now).center().toPoint()
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=p_from)
        QTest.mouseMove(t, p_to)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=p_to)
        cap1 = next(c for c in w.project.captions if c.id == c1.id)
        assert cap1.layer == 1
        assert cap1.start == 50

        # 4) Right-edge trim stretches caption 1 by +15 frames (+60px) in 1 Undo
        rev_trim = w.revision
        r1 = t.caption_rect(cap1)
        right_edge = QPoint(int(r1.right() - 2), int(r1.center().y()))
        stretch_to = right_edge + QPoint(60, 0)
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=right_edge)
        QTest.mouseMove(t, stretch_to)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=stretch_to)
        cap1 = next(c for c in w.project.captions if c.id == c1.id)
        assert cap1.duration == 45
        assert w.revision == rev_trim + 1

        w.undo()
        cap1 = next(c for c in w.project.captions if c.id == c1.id)
        assert cap1.duration == 30
    finally:
        w.dirty = False
        w.close()


def test_sticker_direct_drag_edge_trim_and_overlapping_auto_stack_rows(qapp, tmp_path):
    w = _make_window(qapp)
    try:
        png, digest = _make_sticker_png(tmp_path / 'star.png')
        ov1 = w.editor.add_overlay(Overlay('ov1', png, digest, 0, 50))
        ov2 = w.editor.add_overlay(Overlay('ov2', png, digest, 20, 50))
        w.refresh()
        t = w.timeline
        t.scale = 4.0

        # Overlapping stickers auto-stack onto separate unified upper lanes above V1
        r1 = t.overlay_rect(ov1)
        r2 = t.overlay_rect(ov2)
        assert r1.bottom() <= t.main_track_y() and r2.bottom() <= t.main_track_y()
        assert abs(r2.y() - r1.y()) == t.track_stride

        # Pure click does not mutate revision
        rev0 = w.revision
        c1 = r1.center().toPoint()
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=c1)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=c1)
        assert w.timeline.overlay_selection == 'ov1'
        assert w.revision == rev0

        # Drag sticker 1 right by +10 frames (+40px)
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=c1)
        QTest.mouseMove(t, c1 + QPoint(40, 0))
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=c1 + QPoint(40, 0))
        ov1_now = next(o for o in w.project.overlays if o.id == 'ov1')
        assert ov1_now.start == 10 and ov1_now.duration == 50
        assert w.revision == rev0 + 1

        # Drag right edge of sticker 1 by +12 frames (+48px -> raw end 72, within 8px of ov2.end=70 -> snaps to 70!)
        r1_now = t.overlay_rect(ov1_now)
        edge_pt = QPoint(int(r1_now.right() - 2), int(r1_now.center().y()))
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=edge_pt)
        QTest.mouseMove(t, edge_pt + QPoint(48, 0))
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=edge_pt + QPoint(48, 0))
        ov1_snapped = next(o for o in w.project.overlays if o.id == 'ov1')
        assert ov1_snapped.duration == 60  # snapped cleanly to ov2.end (70 - 10)
        assert w.revision == rev0 + 2

        # Drag right edge of sticker 1 by +15 frames (+60px -> end 85, outside snap radius -> duration 75)
        r1_snap = t.overlay_rect(ov1_snapped)
        edge_pt2 = QPoint(int(r1_snap.right() - 2), int(r1_snap.center().y()))
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=edge_pt2)
        QTest.mouseMove(t, edge_pt2 + QPoint(60, 0))
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=edge_pt2 + QPoint(60, 0))
        ov1_after = next(o for o in w.project.overlays if o.id == 'ov1')
        assert ov1_after.duration == 75
        assert w.revision == rev0 + 3

        w.undo()
        assert next(o for o in w.project.overlays if o.id == 'ov1').duration == 60
    finally:
        w.dirty = False
        w.close()


def test_fx_clip_drag_auto_stacks_onto_free_fx_track(qapp):
    w = _make_window(qapp)
    try:
        fx1 = w.editor.add_effect_clip([ClipEffect('e1', 'blur', 0.4)], start=0, duration=40, track=0, name='Blur A')
        fx2 = w.editor.add_effect_clip([ClipEffect('e2', 'vignette', 0.5)], start=50, duration=40, track=0, name='Vignette B')
        w.refresh()
        t = w.timeline
        t.scale = 4.0

        # Drag fx2 left into fx1's occupied range on track 0 -> auto-stacks to FX track 1!
        r2 = t.effect_clip_rect(fx2)
        p_from = r2.center().toPoint()
        p_to = QPoint(p_from.x() - 160, p_from.y())  # -40 frames -> start 10
        QTest.mousePress(t, Qt.MouseButton.LeftButton, pos=p_from)
        QTest.mouseMove(t, p_to)
        QTest.mouseRelease(t, Qt.MouseButton.LeftButton, pos=p_to)

        fx2_after = next(item for item in w.project.effect_clips if item.id == fx2.id)
        assert fx2_after.start == 10
        assert fx2_after.track == 1
    finally:
        w.dirty = False
        w.close()


def test_magnetic_toolbar_button_sync_and_toolbar_contract(qapp):
    w = _make_window(qapp)
    try:
        assert hasattr(w, 'magnetic_button')
        assert w.magnetic_button not in w.timeline_tools.buttons
        assert not w.magnetic_button.isChecked()
        assert not w.timeline.magnetic_enabled

        w.magnetic_button.click()
        assert w.magnetic_button.isChecked()
        assert w.magnetic_action.isChecked()
        assert w.timeline.magnetic_enabled

        w.magnetic_action.setChecked(False)
        assert not w.magnetic_button.isChecked()
        assert not w.timeline.magnetic_enabled
    finally:
        w.dirty = False
        w.close()


def test_center_anchored_main_track_with_open_upper_and_lower_blank_drop_zones(qapp):
    w = _make_window(qapp)
    try:
        w.show()
        qapp.processEvents()
        t = w.timeline
        v1_y = t.main_track_y()
        utop = t.upper_tracks_top()
        tbot = t.tracks_bottom()
        # Generous open blank drop space exists BOTH above the upper tracks AND below the audio tracks
        assert utop >= 34 + 68
        assert t.timeline_content_bottom() >= tbot + 72
        # Main track V1 sits below the upper overlay lane and above the audio lanes
        assert utop < v1_y < tbot
    finally:
        w.dirty = False
        w.close()


def test_unified_co_track_subtitles_stickers_fx_share_lanes_with_video_above_v1(qapp, tmp_path):
    w = _make_window(qapp)
    try:
        mv = w.editor.add_media(_sample_video(tmp_path / 'pip.mp4'))
        # Place non-overlapping PiP video (V2), Subtitle, Sticker, and FX clip sequentially in time:
        # ALL FOUR share upper lane 0 right above V1 without creating redundant empty lanes!
        pip = w.editor.add_clip(mv.id, track=1, start=0)
        w.editor.update_clip(pip.id, duration=25)
        cap = w.editor.add_caption(30, 25, 'Co-track subtitle')
        png, digest = _make_sticker_png(tmp_path / 'co_star.png')
        ov = w.editor.add_overlay(Overlay('ov_co', png, digest, 60, 25))
        fx = w.editor.add_effect_clip([ClipEffect('ef1', 'vignette', 0.4)], start=90, duration=25, track=0, name='Vignette')
        w.refresh()
        t = w.timeline

        assert t.upper_lane_count() == 1
        v1_y = t.main_track_y()
        lane0_top = t.upper_lane_y(0)
        lane0_bot = lane0_top + t.track_stride
        for r in (t.rect_for(w.project.clips[0]), t.caption_rect(cap), t.overlay_rect(ov), t.effect_clip_rect(fx)):
            assert lane0_top <= r.top() < r.bottom() <= lane0_bot <= v1_y

        # Now move Subtitle, Sticker, and FX into [0, 25) overlapping PiP video -> cleanly auto-stacks upward!
        w.editor.update_caption(cap.id, start=0)
        w.editor.update_overlay(ov.id, start=0)
        w.editor.move_effect_clip(fx.id, 0, 0)
        w.refresh()

        assert t.upper_lane_count() == 4
        rects = [
            t.rect_for(w.project.clips[0]),
            t.caption_rect(next(c for c in w.project.captions if c.id == cap.id)),
            t.overlay_rect(next(o for o in w.project.overlays if o.id == ov.id)),
            t.effect_clip_rect(next(e for e in w.project.effect_clips if e.id == fx.id)),
        ]
        # Zero vertical overlap and every single item stays cleanly above V1!
        for i, ra in enumerate(rects):
            assert ra.bottom() <= t.main_track_y()
            for rb in rects[i + 1:]:
                assert not ra.intersects(rb)
    finally:
        w.dirty = False
        w.close()


def test_drop_media_into_upper_and_lower_blank_zones_auto_creates_tracks(qapp, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF
    from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

    w = _make_window(qapp)
    try:
        mv = w.editor.add_media(_sample_video(tmp_path / 'v_blank.mp4', mid='mv_b'))
        ma = w.editor.add_media(_sample_audio(tmp_path / 'a_blank.wav', mid='ma_b'))
        w.refresh()
        t = w.timeline
        t.scale = 4.0

        # 1) Drop video media directly into the OPEN UPPER BLANK SPACE above V2 -> auto-creates V3!
        assert w.project.video_tracks == [0, 1]
        vmime = QMimeData()
        vmime.setData('application/x-cutcat-media-id', mv.id.encode('utf-8'))
        upper_pt = QPoint(140, max(40, t.upper_tracks_top() - 20))
        actions = (Qt.DropAction.CopyAction, vmime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        t.dragEnterEvent(QDragEnterEvent(upper_pt, *actions))
        mv_ev = QDragMoveEvent(upper_pt, *actions)
        t.dragMoveEvent(mv_ev)
        assert mv_ev.isAccepted()
        dp_ev = QDropEvent(QPointF(upper_pt), *actions)
        t.dropEvent(dp_ev)
        assert dp_ev.isAccepted()
        assert len(w.project.video_tracks) == 3

        # 2) Drop audio media directly into the OPEN LOWER BLANK SPACE below A2 -> auto-creates A3!
        assert w.project.audio_tracks == [2, 3]
        amime = QMimeData()
        amime.setData('application/x-cutcat-media-id', ma.id.encode('utf-8'))
        lower_pt = QPoint(140, t.tracks_bottom() + 24)
        a_actions = (Qt.DropAction.CopyAction, amime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        t.dragEnterEvent(QDragEnterEvent(lower_pt, *a_actions))
        amv_ev = QDragMoveEvent(lower_pt, *a_actions)
        t.dragMoveEvent(amv_ev)
        assert amv_ev.isAccepted()
        adp_ev = QDropEvent(QPointF(lower_pt), *a_actions)
        t.dropEvent(adp_ev)
        assert adp_ev.isAccepted()
        assert len(w.project.audio_tracks) == 3

        # Undo cleanly reverts A3 creation
        w.undo()
        assert w.project.audio_tracks == [2, 3]
    finally:
        w.dirty = False
        w.close()
