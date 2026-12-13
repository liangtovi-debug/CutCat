"""Tests for offline beat detection, beat markers, RGB16 wipes, and 1-click presets."""
import math
import tempfile
from pathlib import Path
import numpy as np
import pytest

from lumen.audio_beat import detect_beats_from_pcm, SAMPLE_RATE
from lumen.model import Editor
from lumen.video_transition import TRANSITION_KINDS, VideoTransition
from lumen.video_transition_render import blend_filter
from lumen.media import ffmpeg_binary
from lumen import media_process as subprocess


def _synthetic_kick_track(bpm=120.0, duration=6.0, sr=SAMPLE_RATE):
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    y = np.zeros(n, dtype=np.float32)
    step = 60.0 / bpm
    pos = 0.25
    while pos < duration - 0.1:
        idx = int(round(pos * sr))
        env_len = min(int(0.08 * sr), n - idx)
        if env_len > 0:
            lt = np.arange(env_len, dtype=np.float32) / sr
            y[idx:idx + env_len] += np.sin(2 * math.pi * 80.0 * lt) * np.exp(-lt * 35.0)
        pos += step
    return y


def test_detect_beats_from_synthetic_120bpm():
    pcm = _synthetic_kick_track(bpm=120.0, duration=6.0)
    bpm, beats = detect_beats_from_pcm(pcm, SAMPLE_RATE)
    assert 112.0 <= bpm <= 128.0
    assert 9 <= len(beats) <= 13


def test_detect_beats_silence():
    bpm, beats = detect_beats_from_pcm(np.zeros(SAMPLE_RATE * 3, dtype=np.float32), SAMPLE_RATE)
    assert bpm == 0.0
    assert beats == []


def test_editor_beat_markers_atomic_and_undoable():
    ed = Editor()
    user_m = ed.add_timeline_marker('Intro', 10, color='yellow')
    added = ed.add_beat_markers([30, 60, 90], 120.0, clip_start=0, clip_end=120)
    assert len(added) == 3
    assert len(ed.project.timeline_markers) == 4
    assert all(m.color == 'cyan' for m in added)

    # Re-running replaces previous auto-beat markers in span without touching user marker.
    added2 = ed.add_beat_markers([45, 75], 128.0, clip_start=0, clip_end=120)
    assert len(added2) == 2
    assert len(ed.project.timeline_markers) == 3
    assert any(m.id == user_m.id for m in ed.project.timeline_markers)

    # Undo restores previous 4 markers in one step.
    assert ed.undo()
    assert len(ed.project.timeline_markers) == 4

    # Clear removes only auto-beat markers.
    removed = ed.clear_beat_markers()
    assert removed == 3
    assert [m.id for m in ed.project.timeline_markers] == [user_m.id]


@pytest.mark.parametrize('kind', ['wipe_left', 'wipe_right', 'wipe_up', 'wipe_down'])
def test_rgb16_wipe_transitions_exact(kind):
    assert kind in TRANSITION_KINDS
    tr = VideoTransition('t1', 'c1', 'c2', 5, kind=kind)
    assert tr.kind == kind

    w, h, dur = 16, 16, 5
    left = np.full((dur, 3, h, w), 10000, dtype=np.uint16)
    right = np.full((dur, 3, h, w), 50000, dtype=np.uint16)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'l.raw').write_bytes(left.astype('<u2').tobytes())
        (root / 'r.raw').write_bytes(right.astype('<u2').tobytes())
        out = root / 'o.raw'
        cmd = [
            ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-noauto_conversion_filters',
            '-filter_complex_threads', '1',
            '-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', f'{w}x{h}', '-r', '30', '-i', str(root / 'l.raw'),
            '-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', f'{w}x{h}', '-r', '30', '-i', str(root / 'r.raw'),
            '-filter_complex', '[0:v][1:v]' + blend_filter(dur, kind) + '[out]',
            '-map', '[out]', '-an', '-fps_mode', 'passthrough', '-threads', '1',
            '-pix_fmt', 'gbrp16le', '-f', 'rawvideo', str(out),
        ]
        res = subprocess.run(cmd, capture_output=True)
        assert res.returncode == 0, res.stderr.decode(errors='replace')
        got = np.frombuffer(out.read_bytes(), dtype='<u2').reshape((dur, 3, h, w))
        # Exact endpoints preserved!
        assert np.array_equal(got[0], left[0])
        assert np.array_equal(got[-1], right[-1])
        # Mid-frame (index 2, N=3, (N-1)/d = 0.5) must contain both A and B halves.
        mid = got[2, 0]
        assert np.any(mid == 10000) and np.any(mid == 50000)
        if kind == 'wipe_left':
            assert mid[0, 0] == 10000 and mid[0, -1] == 50000
        elif kind == 'wipe_right':
            assert mid[0, 0] == 50000 and mid[0, -1] == 10000
        elif kind == 'wipe_up':
            assert mid[0, 0] == 10000 and mid[-1, 0] == 50000
        elif kind == 'wipe_down':
            assert mid[0, 0] == 50000 and mid[-1, 0] == 10000
