"""Tests for Cubic-Bezier motion easing, FFmpeg expression compilation, and interactive UI."""
from __future__ import annotations

import math
import pytest

from lumen.clip_motion import (
    BEZIER_PRESETS, ClipMotionKeyframe, cubic_bezier_ease, evaluate_clip_motion,
    format_bezier_interpolation, parse_bezier_interpolation,
)
from lumen.clip_motion_render import motion_expression
from lumen.model import Media


def test_cubic_bezier_endpoints_and_monotonic_presets():
    for name, (x1, y1, x2, y2) in BEZIER_PRESETS.items():
        assert cubic_bezier_ease(x1, y1, x2, y2, 0.0) == 0.0
        assert cubic_bezier_ease(x1, y1, x2, y2, 1.0) == 1.0
        mid = cubic_bezier_ease(x1, y1, x2, y2, 0.5)
        if name == 'linear':
            assert mid == pytest.approx(0.5, abs=1e-5)
        elif name == 'ease_in':
            assert mid < 0.45
        elif name == 'ease_out':
            assert mid > 0.75
        elif name == 'elastic_overshoot':
            assert max(cubic_bezier_ease(x1, y1, x2, y2, i / 20) for i in range(21)) > 1.0


def test_bezier_keyframe_serialization_preserves_exact_6_field_schema():
    linear_key = ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear')
    assert set(linear_key.to_dict()) == {'frame', 'x', 'y', 'scale', 'opacity', 'interpolation'}
    assert ClipMotionKeyframe.from_dict(linear_key.to_dict()) == linear_key

    mode = format_bezier_interpolation(0.34, 1.35, 0.64, 1.0)
    bez = ClipMotionKeyframe(frame=0, scale=1.0, interpolation=mode)
    d = bez.to_dict()
    assert set(d) == {'frame', 'x', 'y', 'scale', 'opacity', 'interpolation'}
    assert parse_bezier_interpolation(d['interpolation']) == (0.34, 1.35, 0.64, 1.0)
    assert ClipMotionKeyframe.from_dict(d) == bez

    with pytest.raises(ValueError):
        ClipMotionKeyframe(frame=0, interpolation='bezier(-0.1,0.5,0.5,1.0)')
    with pytest.raises(ValueError):
        ClipMotionKeyframe(frame=0, interpolation='bezier(0.2,2.0,0.8,0.8)')


def test_bezier_evaluation_clamps_overshoot_to_legal_field_bounds():
    mode = format_bezier_interpolation(*BEZIER_PRESETS['elastic_overshoot'])
    keys = [
        ClipMotionKeyframe(frame=0, scale=1.0, opacity=0.0, interpolation=mode),
        ClipMotionKeyframe(frame=30, scale=2.0, opacity=1.0, interpolation='linear'),
    ]
    scales = [evaluate_clip_motion(keys, f)[2] for f in range(31)]
    opacities = [evaluate_clip_motion(keys, f)[3] for f in range(31)]
    assert max(scales) > 2.0 and max(scales) <= 4.0
    assert max(opacities) <= 1.0 and min(opacities) >= 0.0


def test_bezier_ffmpeg_expression_matches_python_evaluation():
    mode = format_bezier_interpolation(*BEZIER_PRESETS['expo_whip'])
    keys = [
        ClipMotionKeyframe(frame=0, x=0.0, scale=1.0, interpolation=mode),
        ClipMotionKeyframe(frame=60, x=300.0, scale=1.5, interpolation='linear'),
    ]
    expr = motion_expression(keys, 'x')
    assert 'if(lt(' in expr and 'clip(' in expr

    def eval_ffmpeg_expr(s: str, n_val: int) -> float:
        def _if(cond, a, b): return a if cond else b
        def _lt(a, b): return 1.0 if a < b else 0.0
        def _clip(v, lo, hi): return min(hi, max(lo, v))
        env = {'N': float(n_val), 'if': _if, 'lt': _lt, 'clip': _clip, 'pow': math.pow}
        return float(eval(s.replace('if(', '_if('), {'__builtins__': {}, '_if': _if, **env}))

    for f in (0, 5, 15, 30, 45, 55, 60):
        py_x = evaluate_clip_motion(keys, f)[0]
        ff_x = eval_ffmpeg_expr(expr, f)
        assert abs(py_x - ff_x) < 1.2, f'Mismatch at frame {f}: py={py_x}, ff={ff_x}'


def test_bezier_curve_editor_and_clip_motion_dialog_ui(tmp_path):
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.ui_clip_motion import ClipMotionDialog

    app = QApplication.instance() or QApplication([])
    w = MainWindow(ui_language='zh-CN')
    media = Media('m1', str(tmp_path / 'dummy.mp4'), 'dummy.mp4', 5.0, width=1280, height=720, has_video=True, has_audio=False)
    w.editor.add_media(media)
    clip = w.editor.add_clip(media.id, 0, 0)
    w.changed()
    w.select_clip(clip.id)

    dlg = ClipMotionDialog(w)
    dlg.bezier_editor.apply_preset('expo_whip')
    assert dlg.interpolation.currentData() == 'bezier'
    assert dlg.bezier_editor.bezier == BEZIER_PRESETS['expo_whip']
    dlg.add_key()
    assert len(dlg.keys) == 1
    assert parse_bezier_interpolation(dlg.keys[0].interpolation) == BEZIER_PRESETS['expo_whip']

    dlg.frame_spin.setValue(30)
    dlg.controls['scale'].setValue(1.4)
    dlg.add_key()
    dlg.apply_settings()
    updated = w.project.clips[0]
    assert len(updated.motion_keyframes) == 2
    assert parse_bezier_interpolation(updated.motion_keyframes[0].interpolation) == BEZIER_PRESETS['expo_whip']

    dlg.close()
    w.dirty = False
    w.close()
    app.processEvents()
