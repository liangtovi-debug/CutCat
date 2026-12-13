"""Tests for unlimited dynamic video & audio tracks (V1..Vn, A1..An)."""
import os
import pytest

from lumen.model import Editor, Media, Project, Grade, ClipTransform


def _vid(mid='m1', path='v.mp4', dur=5.0):
    return Media(id=mid, name=path, path=path, duration=dur, width=1920, height=1080, has_video=True, has_audio=True)


def _aud(mid='m2', path='a.wav', dur=5.0):
    return Media(id=mid, name=path, path=path, duration=dur, width=0, height=0, has_video=False, has_audio=True)


def test_default_project_json_backward_compatible():
    ed = Editor()
    data = ed.project.to_dict()
    assert 'video_tracks' not in data
    assert 'audio_tracks' not in data
    assert len(data['track_edit_locks']) == 4
    reloaded = Project.from_dict(data)
    assert reloaded.video_tracks == [0, 1]
    assert reloaded.audio_tracks == [2, 3]


def test_unlimited_video_and_audio_tracks_model_roundtrip_and_undo():
    ed = Editor()
    mv = ed.add_media(_vid())
    ma = ed.add_media(_aud())

    v3 = ed.add_video_track()
    v4 = ed.add_video_track()
    a3 = ed.add_audio_track()
    a4 = ed.add_audio_track()
    assert ed.project.video_tracks == [0, 1, v3, v4]
    assert ed.project.audio_tracks == [2, 3, a3, a4]
    assert ed.project.track_count == 8

    # Add clips on V3, V4, A3, A4 with video grading/transforms on V3/V4!
    c_v3 = ed.add_clip(mv.id, track=v3, start=0)
    ed.update_clip(c_v3.id, duration=30, grade=Grade(enabled=True, saturation=1.3), transform=ClipTransform(scale=0.5))
    c_v4 = ed.add_clip(mv.id, track=v4, start=10)
    ed.update_clip(c_v4.id, duration=30)
    c_a3 = ed.add_clip(ma.id, track=a3, start=0)
    ed.update_clip(c_a3.id, duration=40)
    c_a4 = ed.add_clip(ma.id, track=a4, start=5)
    ed.update_clip(c_a4.id, duration=40)

    # Lock V4 and verify lock guard works on dynamic track IDs
    ed.set_track_edit_lock(v4, True)
    assert ed.project.is_track_edit_locked(v4)
    with pytest.raises(ValueError, match='locked'):
        ed.move_clip(c_v4.id, 15)
    ed.set_track_edit_lock(v4, False)

    # JSON round-trip preserves all 8 tracks & clips!
    data = ed.project.to_dict()
    assert data['video_tracks'] == [0, 1, v3, v4]
    assert data['audio_tracks'] == [2, 3, a3, a4]
    reloaded = Project.from_dict(data)
    assert reloaded.track_count == 8
    assert len(reloaded.clips) == 4

    # Remove empty extra track works & rejects non-empty
    with pytest.raises(ValueError, match='Remove clips'):
        ed.remove_empty_track(a4)
    ed.delete_clip(c_a4.id)
    ed.remove_empty_track(a4)
    assert a4 not in ed.project.audio_tracks
    assert ed.undo()
    assert a4 in ed.project.audio_tracks


def test_unlimited_tracks_timeline_ui_dynamic_height_and_buttons():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        h0 = w.timeline.minimumHeight()
        w.add_video_track_ui()
        w.add_audio_track_ui()
        w.add_video_track_ui()
        assert w.project.track_count == 7
        assert w.timeline.minimumHeight() > h0
        assert len(w.timeline.track_lock_buttons) >= 7
        assert w.track_choice.count() == 7

        # Remove all 3 empty extra tracks in one click
        w.remove_empty_extra_tracks_ui()
        assert w.project.track_count == 4
        assert w.track_choice.count() == 4
    finally:
        w.dirty = False
        w.close()


def test_solo_track_toggle_and_undo():
    ed = Editor()
    mv = ed.add_media(_vid())
    ma = ed.add_media(_aud())
    v3 = ed.add_video_track()
    a3 = ed.add_audio_track()
    c1 = ed.add_clip(mv.id, track=0, start=0)
    c2 = ed.add_clip(mv.id, track=v3, start=0)
    c3 = ed.add_clip(ma.id, track=a3, start=0)

    assert ed.solo_track(a3) is True
    assert next(c for c in ed.project.clips if c.id == c1.id).muted is True
    assert next(c for c in ed.project.clips if c.id == c2.id).muted is True
    assert next(c for c in ed.project.clips if c.id == c3.id).muted is False

    # Toggling Solo again unmutes everything!
    assert ed.solo_track(a3) is False
    assert not any(c.muted for c in ed.project.clips)

    # Undo restores solo state in 1 step!
    assert ed.undo()
    assert next(c for c in ed.project.clips if c.id == c1.id).muted is True
    assert next(c for c in ed.project.clips if c.id == c3.id).muted is False
