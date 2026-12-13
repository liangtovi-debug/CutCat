"""Tests for 10 RGB16 transitions (iris/barn-door), AMV camera shake & 1-click subtitle tools."""
import os
import tempfile
from pathlib import Path
import numpy as np
import pytest

from lumen.video_transition import TRANSITION_KINDS, VideoTransition
from lumen.video_transition_render import blend_filter
from lumen.media import ffmpeg_binary
from lumen import media_process as subprocess
from lumen.model import Editor


@pytest.mark.parametrize('kind', ['iris_open', 'iris_close', 'barn_door_open'])
def test_rgb16_cinematic_transitions_exact(kind):
    assert kind in TRANSITION_KINDS
    assert len(TRANSITION_KINDS) == 19
    VideoTransition('t1', 'c1', 'c2', 5, kind=kind)

    w, h, dur = 32, 32, 5
    left = np.full((dur, 3, h, w), 12000, dtype=np.uint16)
    right = np.full((dur, 3, h, w), 52000, dtype=np.uint16)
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
        assert np.array_equal(got[0], left[0])
        assert np.array_equal(got[-1], right[-1])
        mid = got[2, 0]
        assert np.any(mid == 12000) and np.any(mid == 52000)


def test_auto_split_long_captions_and_undo():
    ed = Editor()
    ed.add_caption(0, 120, '云之彼端约定的地方是一部非常经典的青春科幻动画电影作品', language='zh')
    ed.add_caption(120, 60, '短字幕不拆', language='zh')

    count = ed.auto_split_long_captions(max_chars=12)
    assert count == 1
    assert len(ed.project.captions) >= 3
    assert ed.project.captions[-1].text == '短字幕不拆'
    assert ed.undo()
    assert len(ed.project.captions) == 2


def test_subtitle_style_preset_and_camera_shake_in_ui():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.model import Media
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        idx = w.caption_style_preset.findData('viral_yellow')
        w.caption_style_preset.setCurrentIndex(idx)
        assert w.project.caption_style.color == '#FFE600'
        assert w.project.caption_style.outline_width == 4

        m = w.editor.add_media(Media(id='m1', name='v.mp4', path='v.mp4', duration=5.0,
                                     width=1920, height=1080, has_video=True, has_audio=True))
        c = w.editor.add_clip(m.id, track=0, start=0)
        w.editor.update_clip(c.id, duration=60)
        w.changed()
        w.select_clip(c.id)
        w.apply_motion_preset('camera_shake')
        assert len(w.selected_clip().motion_keyframes) == 6
    finally:
        w.dirty = False
        w.close()
