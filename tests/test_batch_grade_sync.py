"""Tests for one-click track-wide and timeline-wide batch grade sync."""
from __future__ import annotations

import os
from copy import deepcopy

import pytest

from lumen.model import Clip, Editor, Grade, Media, Project


def _multi_track_project() -> Project:
    m = Media('m1', 'clip.mp4', 'Clip', 20.0, 1280, 720, True, True)
    return Project(
        media=[m],
        clips=[
            Clip('v1_a', 'm1', 0, 0, 0, 60, grade=Grade(enabled=True, linear_exposure=0.5, contrast=1.25, saturation=1.15)),
            Clip('v1_b', 'm1', 0, 60, 60, 60, grade=Grade(input_encoding='apple_log_bt2020')),
            Clip('v2_a', 'm1', 1, 0, 0, 60),
            Clip('a1_a', 'm1', 2, 0, 0, 60),
        ],
    )


def test_apply_grade_to_track_preserves_input_encoding_and_single_undo():
    ed = Editor(_multi_track_project())
    before = deepcopy(ed.project.to_dict())

    count = ed.apply_grade_to_clips('v1_a', scope='track')
    assert count == 1
    assert ed.revision == 1
    assert len(ed._undo) == 1

    v1_b = next(c for c in ed.project.clips if c.id == 'v1_b')
    v2_a = next(c for c in ed.project.clips if c.id == 'v2_a')
    # Target on same track receives creative grade while keeping its own input_encoding!
    assert v1_b.grade.enabled is True
    assert v1_b.grade.linear_exposure == pytest.approx(0.5)
    assert v1_b.grade.contrast == pytest.approx(1.25)
    assert v1_b.grade.input_encoding == 'apple_log_bt2020'
    # Other video track untouched
    assert v2_a.grade.contrast == pytest.approx(1.0)

    # Single Undo restores exact prior state
    assert ed.undo()
    assert ed.project.to_dict() == before


def test_apply_grade_to_all_video_skips_locked_tracks_and_audio():
    ed = Editor(_multi_track_project())
    ed.set_track_edit_lock(1, True)
    count = ed.apply_grade_to_clips('v1_a', scope='all_video')
    assert count == 1
    v2_a = next(c for c in ed.project.clips if c.id == 'v2_a')
    assert v2_a.grade.contrast == pytest.approx(1.0)

    # Unlock V2 -> now syncs V2 too
    ed.set_track_edit_lock(1, False)
    count2 = ed.apply_grade_to_clips('v1_a', scope='all_video')
    assert count2 == 1
    v2_a = next(c for c in ed.project.clips if c.id == 'v2_a')
    assert v2_a.grade.contrast == pytest.approx(1.25)

    # Already synced -> no-op error, zero extra undo step
    rev = ed.revision
    with pytest.raises(ValueError, match='No other unlocked picture clips'):
        ed.apply_grade_to_clips('v1_a', scope='all_video')
    assert ed.revision == rev


def test_batch_grade_sync_ui_buttons_and_undo():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        w.editor = Editor(_multi_track_project())
        w.refresh()
        w.select_clip('v1_a')
        assert w.apply_grade_track_button.isEnabled()
        assert w.apply_grade_all_button.isEnabled()

        w.apply_grade_all_button.click()
        app.processEvents()
        v1_b = next(c for c in w.project.clips if c.id == 'v1_b')
        v2_a = next(c for c in w.project.clips if c.id == 'v2_a')
        assert v1_b.grade.contrast == pytest.approx(1.25)
        assert v2_a.grade.contrast == pytest.approx(1.25)
        assert w.editor.undo()
        v2_a = next(c for c in w.project.clips if c.id == 'v2_a')
        assert v2_a.grade.contrast == pytest.approx(1.0)
    finally:
        w.dirty = False
        w.close()
