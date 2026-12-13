"""Tests for ★★★★★ pro editing suite: Q/W ripple trim, split all tracks, duplicate & marker snapping."""
import pytest
from lumen.model import Editor, Media


def _vid(mid='m1', path='v.mp4', dur=10.0):
    return Media(id=mid, name=path, path=path, duration=dur, width=1920, height=1080, has_video=True, has_audio=True)


def _aud(mid='m2', path='a.wav', dur=10.0):
    return Media(id=mid, name=path, path=path, duration=dur, width=0, height=0, has_video=False, has_audio=True)


def test_q_ripple_trim_start_to_playhead_and_undo():
    ed = Editor()
    m = ed.add_media(_vid())
    c1 = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c1.id, source_in=10, duration=90)
    c2 = ed.add_clip(m.id, track=0, start=90)
    ed.update_clip(c2.id, duration=30)

    # Q at playhead=30 trims 30 frames from start of c1 (source_in 10->40, dur 90->60) & pulls c2 left to 60!
    ed.ripple_trim_start_to_playhead(c1.id, 30)
    c1_now = next(c for c in ed.project.clips if c.id == c1.id)
    c2_now = next(c for c in ed.project.clips if c.id == c2.id)
    assert (c1_now.start, c1_now.duration, int(c1_now.source_in)) == (0, 60, 40)
    assert c2_now.start == 60

    assert ed.undo()
    assert next(c for c in ed.project.clips if c.id == c1.id).duration == 90
    assert next(c for c in ed.project.clips if c.id == c2.id).start == 90


def test_w_ripple_trim_end_to_playhead_and_undo():
    ed = Editor()
    m = ed.add_media(_vid())
    c1 = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c1.id, duration=90)
    c2 = ed.add_clip(m.id, track=0, start=90)
    ed.update_clip(c2.id, duration=30)

    # W at playhead=50 trims end of c1 to 50 (dur=50) and pulls c2 left to 50!
    ed.ripple_trim_end_to_playhead(c1.id, 50)
    assert next(c for c in ed.project.clips if c.id == c1.id).duration == 50
    assert next(c for c in ed.project.clips if c.id == c2.id).start == 50

    assert ed.undo()
    assert next(c for c in ed.project.clips if c.id == c1.id).duration == 90
    assert next(c for c in ed.project.clips if c.id == c2.id).start == 90


def test_split_all_unlocked_tracks_respects_locks_and_unlimited_tracks():
    ed = Editor()
    mv = ed.add_media(_vid())
    ma = ed.add_media(_aud())
    v3 = ed.add_video_track()
    a3 = ed.add_audio_track()
    c1 = ed.add_clip(mv.id, track=0, start=0); ed.update_clip(c1.id, duration=100)
    c3 = ed.add_clip(mv.id, track=v3, start=0); ed.update_clip(c3.id, duration=100)
    ca = ed.add_clip(ma.id, track=a3, start=0); ed.update_clip(ca.id, duration=100)
    # Lock V3 so only V1 and A3 should split!
    ed.set_track_edit_lock(v3, True)

    created = ed.split_all_unlocked_at_frame(40)
    assert len(created) == 2
    assert len([c for c in ed.project.clips if c.track == 0]) == 2
    assert len([c for c in ed.project.clips if c.track == a3]) == 2
    assert len([c for c in ed.project.clips if c.track == v3]) == 1

    assert ed.undo()
    assert len(ed.project.clips) == 3


def test_duplicate_clip_ripple_and_undo():
    ed = Editor()
    m = ed.add_media(_vid())
    c1 = ed.add_clip(m.id, track=0, start=0); ed.update_clip(c1.id, duration=30)
    c2 = ed.add_clip(m.id, track=0, start=30); ed.update_clip(c2.id, duration=20)

    dup = ed.duplicate_clip_ripple(c1.id)
    ordered = sorted(ed.project.clips, key=lambda c: c.start)
    assert [(c.start, c.duration) for c in ordered] == [(0, 30), (30, 30), (60, 20)]
    assert ordered[1].id == dup.id

    assert ed.undo()
    assert len(ed.project.clips) == 2
