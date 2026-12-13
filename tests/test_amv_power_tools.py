"""Tests for AMV power tools: beat-marker auto-split, 1-click motion presets, PNG still export."""
import os
import tempfile
import pytest

from lumen.model import Editor, Media
from lumen.clip_motion import evaluate_clip_motion


def _dummy_video(path='v.mp4', duration=10.0):
    return Media(id='m1', name='v.mp4', path=path, duration=duration,
                 width=1920, height=1080, has_video=True, has_audio=True)


def test_split_clip_at_frames_atomic_and_undoable():
    ed = Editor()
    m = ed.add_media(_dummy_video())
    c = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c.id, duration=120)
    pieces = ed.split_clip_at_frames(c.id, [30, 60, 90, 90, 0, 120, 150])
    assert len(pieces) == 4
    assert [(p.start, p.duration) for p in pieces] == [(0, 30), (30, 30), (60, 30), (90, 30)]
    assert len(ed.project.clips) == 4
    # Single Undo restores the original unsplit 120-frame clip!
    assert ed.undo()
    assert len(ed.project.clips) == 1
    assert ed.project.clips[0].duration == 120


def test_split_clip_at_frames_rejects_no_interior_cuts():
    ed = Editor()
    m = ed.add_media(_dummy_video())
    c = ed.add_clip(m.id, track=0, start=10)
    ed.update_clip(c.id, duration=60)
    with pytest.raises(ValueError, match='No split points'):
        ed.split_clip_at_frames(c.id, [0, 10, 70, 100])


def test_motion_presets_in_main_window():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = w.editor.add_media(_dummy_video())
        c = w.editor.add_clip(m.id, track=0, start=0)
        w.editor.update_clip(c.id, duration=60)
        w.changed()
        w.select_clip(c.id)

        w.apply_motion_preset('beat_punch')
        keys = w.selected_clip().motion_keyframes
        assert len(keys) == 2
        assert evaluate_clip_motion(keys, 0)[2] == pytest.approx(1.22)
        assert evaluate_clip_motion(keys, 10)[2] == pytest.approx(1.0)

        w.apply_motion_preset('zoom_in')
        keys = w.selected_clip().motion_keyframes
        assert evaluate_clip_motion(keys, 0)[2] == pytest.approx(1.0)
        assert evaluate_clip_motion(keys, 59)[2] == pytest.approx(1.15)

        w.apply_motion_preset('pan_right')
        keys = w.selected_clip().motion_keyframes
        assert evaluate_clip_motion(keys, 0)[0] < 0 < evaluate_clip_motion(keys, 59)[0]

        w.apply_motion_preset('fade_in_out')
        keys = w.selected_clip().motion_keyframes
        assert evaluate_clip_motion(keys, 0)[3] == pytest.approx(0.0)
        assert evaluate_clip_motion(keys, 30)[3] == pytest.approx(1.0)
        assert evaluate_clip_motion(keys, 59)[3] == pytest.approx(0.0)

        w.apply_motion_preset('clear')
        assert w.selected_clip().motion_keyframes == []
    finally:
        w.dirty = False
        w.close()


def test_track_mute_and_batch_update_atomic():
    ed = Editor()
    m = ed.add_media(_dummy_video())
    c1 = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c1.id, duration=30)
    c2 = ed.add_clip(m.id, track=0, start=30)
    ed.update_clip(c2.id, duration=30)
    assert ed.set_track_muted(0, True) == 2
    assert all(c.muted for c in ed.project.clips)
    assert ed.undo()
    assert not any(c.muted for c in ed.project.clips)


def test_auto_duck_music_under_dialogue():
    from lumen.audio_gain import evaluate_audio_gain_offset
    ed = Editor()
    m_v = ed.add_media(_dummy_video('dlg.mp4', duration=10.0))
    m_a = ed.add_media(Media(id='m2', name='bgm.wav', path='bgm.wav', duration=10.0,
                             width=0, height=0, has_video=False, has_audio=True))
    # Dialogue on Track 0 from frame 60..120 (2.0s..4.0s at 30fps)
    dlg = ed.add_clip(m_v.id, track=0, start=60)
    ed.update_clip(dlg.id, duration=60)
    # Music on Track 2 from frame 0..180 (0.0s..6.0s)
    bgm = ed.add_clip(m_a.id, track=2, start=0)
    ed.update_clip(bgm.id, duration=180)

    keys = ed.auto_duck_music(bgm.id, duck_db=-8.0, fade_seconds=0.25)
    assert len(keys) == 4
    # Before dialogue (0.5s = 24000 samples): 0 dB
    assert evaluate_audio_gain_offset(keys, 24000) == pytest.approx(0.0)
    # During dialogue (3.0s = 144000 samples): -8 dB
    assert evaluate_audio_gain_offset(keys, 144000) == pytest.approx(-8.0)
    # After dialogue (5.5s = 264000 samples): 0 dB
    assert evaluate_audio_gain_offset(keys, 264000) == pytest.approx(0.0)
    # Undo clears ducking keyframes in one step
    assert ed.undo()
    assert ed.project.clips[1].audio_gain_keyframes == []


def test_multi_clip_batch_motion_and_color_look_in_main_window():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = w.editor.add_media(_dummy_video())
        c = w.editor.add_clip(m.id, track=0, start=0)
        w.editor.update_clip(c.id, duration=90)
        w.editor.split_clip_at_frames(c.id, [30, 60])
        w.changed()
        w.select_all_on_track(0)
        assert len(w.selected_clip_ids) == 3

        w.apply_motion_preset('beat_punch')
        assert all(len(x.motion_keyframes) == 2 for x in w.project.clips if x.track == 0)

        idx = w.color_preset_choice.findData('anime_vibrant')
        w.color_preset_choice.setCurrentIndex(idx)
        assert all(x.grade.saturation == 1.32 for x in w.project.clips if x.track == 0)

        # Single Undo reverts all 3 clips' color look at once!
        w.undo()
        assert all(x.grade.saturation == 1.0 for x in w.project.clips if x.track == 0)
    finally:
        w.dirty = False
        w.close()
