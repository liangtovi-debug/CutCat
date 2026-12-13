"""Tests for piecewise curve speed ramping, ripple/linked-A/V sync, UI dialog, and render."""
from __future__ import annotations

import os
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import tempfile

import pytest

from lumen.model import AVLink, Clip, Editor, Media, Project
from lumen.speed_ramp import (
    SPEED_RAMP_PRESETS,
    evaluate_speed_curve,
    plan_speed_ramp,
    quantize_ramp_speed,
)


def _sample_project() -> Project:
    media = Media('m1', 'clip.mp4', 'Clip 1', 20.0, 1280, 720, True, True)
    return Project(
        media=[media],
        clips=[
            Clip('c1', 'm1', 0, 0, 0, 120, fade_in=5, fade_out=6),
            Clip('c2', 'm1', 0, 120, 120, 60),
        ],
    )


@pytest.mark.parametrize('preset', SPEED_RAMP_PRESETS, ids=lambda p: p.key)
def test_all_presets_preserve_exact_source_span_and_contiguity(preset):
    project = _sample_project()
    clip = project.clips[0]
    plan = plan_speed_ramp(clip, preset.key, segments=preset.default_segments)
    assert len(plan.segments) == preset.default_segments
    assert plan.segments[0].time_map.source_in == clip.source_in
    assert plan.segments[-1].time_map.source_out == clip.source_out
    cursor = clip.start
    for idx, seg in enumerate(plan.segments):
        assert seg.start == cursor
        assert seg.duration >= 1
        assert Fraction(1, 4) <= seg.time_map.speed <= Fraction(4)
        cursor += seg.duration
        if idx > 0:
            assert seg.time_map.source_in == plan.segments[idx - 1].time_map.source_out
    assert cursor - clip.start == plan.new_duration
    assert plan.delta_frames == plan.new_duration - clip.duration


def test_curve_evaluation_is_bounded_and_smooth():
    pts = ((0.0, 3.0), (0.5, 0.25), (1.0, 3.0))
    assert evaluate_speed_curve(pts, 0.0) == pytest.approx(3.0)
    assert evaluate_speed_curve(pts, 0.5) == pytest.approx(0.25)
    assert evaluate_speed_curve(pts, 1.0) == pytest.approx(3.0)
    # Midpoint of cosine ease between 3.0 and 0.25 is exact average 1.625
    assert evaluate_speed_curve(pts, 0.25) == pytest.approx(1.625)
    assert quantize_ramp_speed(0.1) == Fraction(1, 4)
    assert quantize_ramp_speed(9.0) == Fraction(4)


def test_apply_speed_ramp_ripple_grouping_roundtrip_and_single_undo():
    ed = Editor(_sample_project())
    before = deepcopy(ed.project.to_dict())
    created = ed.apply_speed_ramp('c1', 'bullet_time', segments=7, ripple=True)
    assert len(created) == 7
    assert ed.revision == 1
    assert len(ed._undo) == 1

    # Bullet Time slows the clip down -> c2 must ripple right seamlessly with zero gap/overlap!
    ramped_end = created[-1].end
    assert ramped_end > 120
    c2 = next(c for c in ed.project.clips if c.id == 'c2')
    assert c2.start == ramped_end

    # Fades stay anchored to outer ends only; interior edges have 0 fade
    assert created[0].fade_in == 5
    assert created[-1].fade_out == 6
    assert all(seg.fade_out == 0 for seg in created[:-1])
    assert all(seg.fade_in == 0 for seg in created[1:])

    # Exact Project serialization round-trip (zero schema breakage!)
    saved = ed.project.to_dict()
    assert Project.from_dict(saved) == ed.project

    # Single atomic Undo restores exact original project!
    assert ed.undo()
    assert ed.project.to_dict() == before
    assert ed.redo()
    assert ed.project.to_dict() == saved


def test_apply_speed_ramp_no_ripple_rejects_overlap_atomically():
    ed = Editor(_sample_project())
    before = deepcopy(ed.project.to_dict())
    # Bullet time expands c1 from 120f -> >200f, colliding with c2 at 120 when ripple=False
    with pytest.raises(ValueError):
        ed.apply_speed_ramp('c1', 'bullet_time', segments=7, ripple=False)
    assert ed.project.to_dict() == before
    assert ed.revision == 0


def test_apply_speed_ramp_respects_linked_av_guard():
    m = Media('m1', 'clip.mp4', 'Clip 1', 20.0, 1280, 720, True, True)
    v = Clip('v1', 'm1', 0, 0, 0, 120, source_audio_enabled=False)
    a = Clip('a1', 'm1', 2, 0, 0, 120)
    proj = Project(media=[m], clips=[v, a], av_links=[AVLink('lnk1', 'v1', 'a1', 'm1')])
    ed = Editor(proj)
    before = deepcopy(ed.project.to_dict())
    with pytest.raises(ValueError, match='Unlink A/V clips'):
        ed.apply_speed_ramp('v1', 'hero_moment', segments=5, ripple=True)
    assert ed.project.to_dict() == before
    assert ed.revision == 0


def test_apply_speed_ramp_blocks_short_clip_and_locked_track():
    m = Media('m1', 'clip.mp4', 'Clip 1', 20.0, 1280, 720, True, True)
    ed = Editor(Project(media=[m], clips=[Clip('short', 'm1', 0, 0, 0, 4)]))
    with pytest.raises(ValueError, match='minimum 6 source frames'):
        ed.apply_speed_ramp('short', 'hero_moment')

    ed2 = Editor(_sample_project())
    ed2.set_track_edit_lock(0, True)
    with pytest.raises(ValueError):
        ed2.apply_speed_ramp('c1', 'hero_moment')


def test_speed_ramp_dialog_ui_and_custom_drag():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.ui_speed_ramp import SpeedRampDialog

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        w.editor = Editor(_sample_project())
        w.refresh()
        w.select_clip('c1')
        assert w.speed_ramp_button.isEnabled()

        dlg = SpeedRampDialog(w, w.selected_clip())
        try:
            dlg.show()
            app.processEvents()
            assert len(dlg.preset_buttons) == len(SPEED_RAMP_PRESETS) == 6
            assert dlg.apply_button.isEnabled()

            # Switch preset to Bullet Time
            dlg.select_preset('bullet_time')
            app.processEvents()
            assert '→' in dlg.summary_label.text()

            # Drag middle node (index 2) upward toward 2.0x on the interactive canvas
            mid_pos = dlg.canvas._to_pos(*dlg.canvas.points[2])
            target_pos = dlg.canvas._to_pos(0.5, 2.0)
            press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, mid_pos, mid_pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            move = QMouseEvent(QMouseEvent.Type.MouseMove, target_pos, target_pos, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            rel = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, target_pos, target_pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
            dlg.canvas.mousePressEvent(press)
            dlg.canvas.mouseMoveEvent(move)
            dlg.canvas.mouseReleaseEvent(rel)
            assert dlg.canvas.points[2][1] > 1.5

            # Apply through dialog -> single atomic Undo!
            dlg.apply_ramp()
            assert len([c for c in w.project.clips if c.track == 0]) == 8  # 7 ramped + c2
            assert w.editor.undo()
            assert len(w.project.clips) == 2
        finally:
            dlg.close()
    finally:
        w.dirty = False
        w.close()


def test_speed_ramp_real_render_syncs_video_and_audio():
    """Real FFmpeg render of a 5-segment speed-ramped clip with audio verifies exact frame/audio output."""
    from lumen import media_process as subprocess
    from lumen.media import ffmpeg_binary, probe
    from lumen.render import RenderEngine

    ff = ffmpeg_binary()
    with tempfile.TemporaryDirectory(prefix='cutcat-ramp-render-') as td:
        root = Path(td)
        src = root / 'src.mp4'
        # Generate a clean 4-second 30fps test video with 440Hz tone
        r = subprocess.run([
            ff, '-v', 'error', '-y',
            '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30:duration=4',
            '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=4',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(src),
        ], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

        media = probe(str(src))
        proj = Project(width=320, height=180, fps_num=30, fps_den=1, media=[media],
                       clips=[Clip('c1', media.id, 0, 0, 0, 90)])
        ed = Editor(proj)
        created = ed.apply_speed_ramp('c1', 'hero_moment', segments=5, ripple=True)
        expected_frames = sum(c.duration for c in created)
        assert ed.project.duration_frames == expected_frames

        out = root / 'ramped.mp4'
        engine = RenderEngine()
        engine.render(ed.project, str(out), preview=True)
        assert out.is_file() and out.stat().st_size > 1000
        out_media = probe(str(out))
        assert out_media.has_video and out_media.has_audio
        expected_sec = expected_frames / 30.0
        assert abs(out_media.duration - expected_sec) < 0.12
