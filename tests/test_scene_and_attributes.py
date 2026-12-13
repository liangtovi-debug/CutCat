"""Tests for offline scene cut detection, Copy/Paste Attributes, and unused media cleanup."""
import os
import pytest

from lumen.scene_detect import parse_showinfo_pts_times
from lumen.model import Editor, Media, Grade, ClipTransform
from lumen.clip_motion import ClipMotionKeyframe


def _dummy_video(mid='m1', path='v.mp4', duration=10.0):
    return Media(id=mid, name=path, path=path, duration=duration,
                 width=1920, height=1080, has_video=True, has_audio=True)


def test_parse_showinfo_pts_times():
    sample = (
        "[Parsed_showinfo_1 @ 0x0] n:0 pts:100 pts_time:0.033 ...\n"
        "[Parsed_showinfo_1 @ 0x0] n:1 pts:2400 pts_time:2.400 ...\n"
        "[Parsed_showinfo_1 @ 0x0] n:2 pts:5100 pts_time:5.100 ...\n"
        "[Parsed_showinfo_1 @ 0x0] n:3 pts:5100 pts_time:5.100 ...\n"
    )
    assert parse_showinfo_pts_times(sample) == [2.4, 5.1]


def test_remove_unused_media_atomic_and_undoable():
    ed = Editor()
    m1 = ed.add_media(_dummy_video('m1', 'used.mp4'))
    m2 = ed.add_media(_dummy_video('m2', 'unused1.mp4'))
    m3 = ed.add_media(_dummy_video('m3', 'unused2.mp4'))
    ed.add_clip(m1.id, track=0, start=0)

    removed = ed.remove_all_unused_media()
    assert removed == 2
    assert [m.id for m in ed.project.media] == [m1.id]
    assert ed.undo()
    assert len(ed.project.media) == 3


def test_copy_and_paste_attributes_across_multiple_clips():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = w.editor.add_media(_dummy_video())
        c = w.editor.add_clip(m.id, track=0, start=0)
        w.editor.update_clip(c.id, duration=90)
        pieces = w.editor.split_clip_at_frames(c.id, [30, 60])
        w.editor.update_clip(
            pieces[0].id,
            grade=Grade(enabled=True, contrast=1.25, saturation=1.4),
            transform=ClipTransform(scale=1.15, x=20.0),
            motion_keyframes=[
                ClipMotionKeyframe(frame=0, scale=1.2, interpolation='ease_out'),
                ClipMotionKeyframe(frame=10, scale=1.0, interpolation='hold'),
            ],
        )
        w.changed()
        w.select_clip(pieces[0].id)
        w.copy_selected_clip_attributes()

        # Select the other 2 clips and paste attributes in one atomic step!
        w.set_selected_clip_ids((pieces[1].id, pieces[2].id), anchor=pieces[1].id)
        w.paste_clip_attributes()
        for cid in (pieces[1].id, pieces[2].id):
            clip = next(x for x in w.project.clips if x.id == cid)
            assert clip.grade.contrast == 1.25
            assert clip.grade.saturation == 1.4
            assert clip.transform.scale == 1.15
            assert len(clip.motion_keyframes) == 2

        # Single Undo reverts BOTH target clips!
        w.undo()
        for cid in (pieces[1].id, pieces[2].id):
            clip = next(x for x in w.project.clips if x.id == cid)
            assert clip.grade.contrast == 1.0
            assert clip.motion_keyframes == []

        # Batch audio fade in/out (0.5s = 15 frames at 30fps, clamped to duration // 2 = 15)
        w.apply_audio_fades_selected(0.5)
        for cid in (pieces[1].id, pieces[2].id):
            clip = next(x for x in w.project.clips if x.id == cid)
            assert clip.fade_in == 15 and clip.fade_out == 15
        w.undo()
        assert next(x for x in w.project.clips if x.id == pieces[1].id).fade_in == 0

        # Fit timeline to window
        w.fit_timeline_to_window()
        assert w.zoom_slider.minimum() <= w.zoom_slider.value() <= w.zoom_slider.maximum()
    finally:
        w.dirty = False
        w.close()


def test_insert_freeze_frame_clip_atomic_and_undoable():
    ed = Editor()
    m = ed.add_media(_dummy_video('m1', 'main.mp4', duration=10.0))
    c1 = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c1.id, duration=60)
    c2 = ed.add_clip(m.id, track=0, start=60)
    ed.update_clip(c2.id, duration=30)

    freeze_media = _dummy_video('mf', 'freeze.mp4', duration=2.0)
    fc = ed.insert_freeze_frame_clip(c1.id, playhead=30, freeze_media=freeze_media, freeze_frames=60)
    ordered = sorted(ed.project.clips, key=lambda c: c.start)
    assert [(c.start, c.duration) for c in ordered] == [(0, 30), (30, 60), (90, 30), (120, 30)]
    assert ordered[1].id == fc.id

    # Single Undo restores original 2 clips!
    assert ed.undo()
    assert len(ed.project.clips) == 2
    assert [(c.start, c.duration) for c in ed.project.clips] == [(0, 60), (60, 30)]
