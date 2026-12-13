"""Pixel-accurate RGB16, high-bit, and UI tests for AMV motion transitions."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from lumen import media_process as subprocess
from lumen.media import ffmpeg_binary
from lumen.model import Clip, Editor, Media, Project
from lumen.video_transition import TRANSITION_KINDS, VideoTransition
from lumen.video_transition_render import transition_filter_graph


AMV_KINDS = (
    'flash_cut', 'flash_zoom', 'zoom_in', 'zoom_out',
    'whip_left', 'whip_right', 'whip_up', 'whip_down',
    'glitch_cut',
)


def _run_rgb16_graph(left: np.ndarray, right: np.ndarray, kind: str) -> np.ndarray:
    dur, _c, h, w = left.shape
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'l.raw').write_bytes(left.astype('<u2').tobytes())
        (root / 'r.raw').write_bytes(right.astype('<u2').tobytes())
        out = root / 'o.raw'
        stages = transition_filter_graph(dur, w, h, kind, left_label='0:v', right_label='1:v', out_label='out')
        cmd = [
            ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-noauto_conversion_filters',
            '-filter_complex_threads', '1',
            '-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', f'{w}x{h}', '-r', '30', '-i', str(root / 'l.raw'),
            '-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', f'{w}x{h}', '-r', '30', '-i', str(root / 'r.raw'),
            '-filter_complex', ';'.join(stages),
            '-map', '[out]', '-an', '-fps_mode', 'passthrough', '-threads', '1',
            '-pix_fmt', 'gbrp16le', '-f', 'rawvideo', str(out),
        ]
        res = subprocess.run(cmd, capture_output=True)
        assert res.returncode == 0, f'{kind} failed: {res.stderr.decode(errors="replace")}'
        raw = out.read_bytes()
        assert len(raw) == left.nbytes, f'{kind} frame count mismatch'
        return np.frombuffer(raw, dtype='<u2').reshape((dur, 3, h, w))


@pytest.mark.parametrize('kind', AMV_KINDS)
def test_amv_transitions_rgb16_endpoints_and_semantics(kind):
    assert kind in TRANSITION_KINDS
    VideoTransition('t1', 'c1', 'c2', 9, kind=kind)

    w, h, dur = 64, 36, 9
    # Left clip: horizontal gradient in G, distinct left/right halves in B
    x_ramp = (np.arange(w, dtype=np.uint16) * 800) + 4000
    left = np.full((dur, 3, h, w), 12000, dtype=np.uint16)
    left[:, 0, :, :] = x_ramp
    left[:, 1, :, :w // 2] = 16000
    left[:, 1, :, w // 2:] = 36000
    left[:, 2, :h // 2, :] = 14000
    left[:, 2, h // 2:, :] = 28000

    # Right clip: distinctly bright in B/R
    right = np.full((dur, 3, h, w), 52000, dtype=np.uint16)
    right[:, 0, :, :] = 46000
    right[:, 1, :, :w // 2] = 56000
    right[:, 1, :, w // 2:] = 24000
    right[:, 2, :h // 2, :] = 48000
    right[:, 2, h // 2:, :] = 60000

    got = _run_rgb16_graph(left, right, kind)

    # Bit-exact frame 0 == left[0] and frame -1 == right[-1] across all 9 kinds!
    assert np.array_equal(got[0], left[0]), f'{kind}: frame 0 altered'
    assert np.array_equal(got[-1], right[-1]), f'{kind}: last frame altered'

    mid = got[dur // 2]
    if kind in ('flash_cut', 'flash_zoom'):
        # Peak white flash at midpoint
        assert int(mid.min()) == 65535 and int(mid.max()) == 65535
        # Frame 2 (quarter-way) should be brighter than left[2] (flash build-up)
        assert float(got[2].mean()) > float(left[2].mean())
    elif kind == 'whip_left':
        # At midpoint (x = W/2), left half of output is right half of left clip (B=36000),
        # right half of output is left half of right clip (B=56000) — true spatial slide!
        assert int(mid[1, h // 2, w // 4]) == 36000
        assert int(mid[1, h // 2, 3 * w // 4]) == 56000
    elif kind == 'whip_right':
        # Clip B slides in from the left; left half of mid is right half of B (24000),
        # right half of mid is left half of A (16000).
        assert int(mid[1, h // 2, w // 4]) == 24000
        assert int(mid[1, h // 2, 3 * w // 4]) == 16000
    elif kind == 'whip_up':
        # Top half of mid is bottom half of A (R=28000), bottom half is top half of B (R=48000).
        assert int(mid[2, h // 4, w // 2]) == 28000
        assert int(mid[2, 3 * h // 4, w // 2]) == 48000
    elif kind == 'whip_down':
        # Top half of mid is bottom half of B (R=60000), bottom half is top half of A (R=14000).
        assert int(mid[2, h // 4, w // 2]) == 60000
        assert int(mid[2, 3 * h // 4, w // 2]) == 14000
    elif kind == 'zoom_in':
        # Frame 2 zooms into center of left clip -> outer edge G pixel rises above original x=0 (4000)
        assert int(got[2, 0, h // 2, 0]) > int(left[2, 0, h // 2, 0]) + 500
    elif kind == 'zoom_out':
        # Outer corners reveal clip B (G≈46000) while center retains blended A+B (< 46000)
        assert int(mid[0, 0, 0]) == 46000
        assert int(mid[0, h // 2, w // 2]) < 45000
    elif kind == 'glitch_cut':
        # Authentic chromatic RGB split: G, B, R planes do not all pick the same source at every band
        from_a_g = (mid[0] == left[dur // 2, 0])
        from_a_b = (mid[1] == left[dur // 2, 1])
        from_a_r = (mid[2] == left[dur // 2, 2])
        assert not np.array_equal(from_a_g, from_a_b) or not np.array_equal(from_a_g, from_a_r)


def test_amv_transitions_minimum_duration_two_frames():
    """Duration=2 (the minimum valid transition duration) must succeed cleanly."""
    w, h, dur = 32, 32, 2
    left = np.full((dur, 3, h, w), 10000, dtype=np.uint16)
    right = np.full((dur, 3, h, w), 50000, dtype=np.uint16)
    for kind in ('flash_zoom', 'whip_left', 'zoom_out', 'glitch_cut'):
        got = _run_rgb16_graph(left, right, kind)
        assert np.array_equal(got[0], left[0])
        assert np.array_equal(got[1], right[1])


def test_transition_dialog_lists_all_kinds_and_duration_chips(monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.ui_video_transition import VideoTransitionDialog
    import lumen.video_transition_render as tr_render
    import lumen.video_transition_sources as tr_sources

    monkeypatch.setattr(tr_render, 'validate_transition_sources', lambda *_: None)
    monkeypatch.setattr(tr_sources, 'prepare_transition_source_certificate', lambda *a, **k: ())
    monkeypatch.setattr(tr_sources, 'verify_transition_source_identities', lambda *_: None)

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = Media('m', 'sample.mp4', 'Sample', 20.0, 1280, 720, True, True)
        w.editor = Editor(Project(media=[m], clips=[
            Clip('left', 'm', 0, 0, 30, 60),
            Clip('right', 'm', 0, 60, 120, 60),
        ]))
        w.refresh()
        w.select_clip('left')
        w.toggle_clip_selection('right')

        dialog = VideoTransitionDialog(w)
        try:
            listed = [dialog.kind_choice.itemData(i) for i in range(dialog.kind_choice.count())]
            assert set(listed) == set(TRANSITION_KINDS)
            assert len(listed) == len(TRANSITION_KINDS) == 19
            # Quick duration chips update spinbox cleanly
            assert len(dialog._duration_chips) == 4
            dialog._duration_chips[0].click()
            assert dialog.duration.value() == 6
            dialog._duration_chips[2].click()
            assert dialog.duration.value() == 18
            # Select Flash Zoom and commit through model roundtrip
            idx = dialog.kind_choice.findData('flash_zoom')
            assert idx >= 0
            dialog.kind_choice.setCurrentIndex(idx)
            app.processEvents()
            assert dialog.apply_button.isEnabled()
        finally:
            dialog.reject()

        t = w.editor.add_video_transition('left', 'right', 12, kind='flash_zoom')
        assert t.kind == 'flash_zoom'
        roundtrip = Project.from_dict(w.editor.project.to_dict())
        assert roundtrip.video_transitions[0].kind == 'flash_zoom'
        assert w.editor.undo()
        assert not w.editor.project.video_transitions
        assert w.editor.redo()
        assert w.editor.project.video_transitions[0].kind == 'flash_zoom'
    finally:
        w.dirty = False
        w.close()
