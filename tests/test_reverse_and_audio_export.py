"""Tests for track-header Mute buttons, 1-click Reverse Clip, and Mixed Audio Export."""
import os
import tempfile
from pathlib import Path
import pytest

from lumen.model import Editor, Media


def _vid(mid='m1', path='v.mp4', dur=5.0):
    return Media(id=mid, name=path, path=path, duration=dur, width=1920, height=1080, has_video=True, has_audio=True)


def test_replace_clip_with_reversed_media_atomic_and_undoable():
    ed = Editor()
    m1 = ed.add_media(_vid('m1', 'orig.mp4', dur=10.0))
    c = ed.add_clip(m1.id, track=0, start=10)
    ed.update_clip(c.id, source_in=60, duration=45)

    m_rev = _vid('m2', 'rev.mp4', dur=1.5)
    ed.replace_clip_with_reversed_media(c.id, m_rev)
    c_now = ed.project.clips[0]
    assert c_now.media_id == m_rev.id
    assert c_now.start == 10
    assert c_now.source_in == 0
    assert c_now.duration == 45

    assert ed.undo()
    c_old = ed.project.clips[0]
    assert c_old.media_id == m1.id
    assert c_old.source_in == 60


def test_track_header_mute_buttons_scale_with_unlimited_tracks():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = w.editor.add_media(_vid())
        v3 = w.editor.add_video_track()
        c = w.editor.add_clip(m.id, track=v3, start=0)
        w.changed()
        assert v3 in w.timeline._track_mute_map
        mbtn = w.timeline._track_mute_map[v3]
        assert mbtn.isVisible() or not w.isVisible()
        assert not mbtn.isChecked()

        # Click track-header M button to mute V3
        mbtn.click()
        assert next(x for x in w.project.clips if x.id == c.id).muted is True
        assert w.timeline._track_mute_map[v3].isChecked() is True
    finally:
        w.dirty = False
        w.close()
