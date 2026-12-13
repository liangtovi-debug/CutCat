"""Tests for offline silence removal, close-all-gaps, and EBU R128 loudness measurement."""
import math
import numpy as np
import pytest

from lumen.audio_silence import detect_active_spans_from_pcm, SAMPLE_RATE
from lumen.model import Editor, Media


def _dummy_video(path='v.mp4', duration=10.0):
    return Media(id='m1', name='v.mp4', path=path, duration=duration,
                 width=1920, height=1080, has_video=True, has_audio=True)


def test_detect_active_spans_removes_middle_silence():
    sr = SAMPLE_RATE
    # 1.0s tone -> 1.5s silence -> 1.0s tone
    t1 = np.arange(sr, dtype=np.float32) / sr
    tone = 0.5 * np.sin(2 * math.pi * 440.0 * t1)
    silence = np.zeros(int(1.5 * sr), dtype=np.float32)
    pcm = np.concatenate([tone, silence, tone])
    spans = detect_active_spans_from_pcm(pcm, sr, threshold_db=-34.0, min_silence_sec=0.45, padding_sec=0.05)
    assert len(spans) == 2
    assert spans[0][0] == pytest.approx(0.0, abs=0.05)
    assert spans[0][1] == pytest.approx(1.05, abs=0.08)
    assert spans[1][0] == pytest.approx(2.45, abs=0.08)
    assert spans[1][1] == pytest.approx(3.5, abs=0.05)


def test_keep_clip_segments_ripple_and_undo():
    ed = Editor()
    m = ed.add_media(_dummy_video())
    c1 = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c1.id, duration=120)
    c2 = ed.add_clip(m.id, track=0, start=120)
    ed.update_clip(c2.id, duration=30)

    # Keep [0, 30) and [60, 90) -> removes 60 frames total and ripples c2 left to frame 60!
    pieces = ed.keep_clip_segments_ripple(c1.id, [(0, 30), (60, 90)])
    assert len(pieces) == 2
    assert [(p.start, p.duration) for p in pieces] == [(0, 30), (30, 30)]
    c2_now = next(c for c in ed.project.clips if c.id == c2.id)
    assert c2_now.start == 60

    # Single Undo restores original c1 (120 frames) and c2 (start 120)!
    assert ed.undo()
    assert len(ed.project.clips) == 2
    assert ed.project.clips[0].duration == 120
    assert ed.project.clips[1].start == 120


def test_close_all_gaps_on_track_atomic_and_undoable():
    ed = Editor()
    m = ed.add_media(_dummy_video())
    c1 = ed.add_clip(m.id, track=0, start=10)
    ed.update_clip(c1.id, duration=20)
    c2 = ed.add_clip(m.id, track=0, start=50)
    ed.update_clip(c2.id, duration=30)
    c3 = ed.add_clip(m.id, track=0, start=100)
    ed.update_clip(c3.id, duration=25)

    closed = ed.close_all_gaps_on_track(0)
    assert closed == 2
    starts = [(c.start, c.duration) for c in sorted(ed.project.clips, key=lambda x: x.start)]
    assert starts == [(10, 20), (30, 30), (60, 25)]
    assert ed.undo()
    assert [c.start for c in sorted(ed.project.clips, key=lambda x: x.start)] == [10, 50, 100]
