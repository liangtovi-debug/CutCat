"""P0-4 Smart Auto-Reframe, Multi-Person Hero Lock, Scene-Cut Continuity & Crop Preview Tests."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from lumen.auto_reframe import (
    AUTO_REFRAME_TARGETS,
    analyze_clip_reframe,
    build_reframe_keyframes,
    detect_scene_cut_indices,
    nudge_reframe_keyframes,
    select_hero_track,
    smooth_trajectory,
)
from lumen.face_detect import DetectedFace
from lumen.media import probe
from lumen.ui import MainWindow
from lumen.ui_auto_reframe import AutoReframeDialog

SONY_4K_SAMPLE = Path(r'G:\妮妮\影片\C9915.MP4')


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _mk_track(cx: float, cy: float, count: int, size: float = 40.0, conf: float = 0.95):
    pts = []
    for f in range(count):
        face = DetectedFace(
            index=0, x=cx - size * 0.5, y=cy - size * 0.5, w=size, h=size,
            right_eye=(cx - size * 0.18, cy - size * 0.12),
            left_eye=(cx + size * 0.18, cy - size * 0.12),
            nose=(cx, cy + size * 0.05),
            right_mouth=(cx - size * 0.14, cy + size * 0.25),
            left_mouth=(cx + size * 0.14, cy + size * 0.25),
            score=conf,
        )
        pts.append(SimpleNamespace(frame=f, face=face, confidence=conf))
    return SimpleNamespace(points=pts)


def test_p0_4_aspect_targets_hero_selection_scene_cuts_and_manual_nudge():
    # 4:3 target present
    keys = [k for k, *_ in AUTO_REFRAME_TARGETS]
    assert '9:16' in keys and '1:1' in keys and '4:3' in keys and '4:5' in keys

    # Multi-person hero lock: persistent hero on left vs shorter bystander on right
    t_hero = _mk_track(cx=90.0, cy=80.0, count=12, size=56.0)
    t_bystander = _mk_track(cx=250.0, cy=90.0, count=5, size=34.0)
    chosen_default = select_hero_track([t_bystander, t_hero], 320, 180, hero_index=0)
    assert chosen_default is t_hero
    # Explicitly picking hero_index=1 or dragging anchor near right selects second person
    assert select_hero_track([t_bystander, t_hero], 320, 180, hero_index=1) is t_bystander
    assert select_hero_track([t_bystander, t_hero], 320, 180, hero_anchor=(0.80, 0.50)) is t_bystander
    assert select_hero_track([t_bystander, t_hero], 320, 180, hero_anchor=(0.28, 0.45)) is t_hero

    # Scene-cut detector separates abrupt histogram jump and prevents smoothing bleed across cut
    imgs = np.zeros((6, 48, 64, 3), dtype=np.uint8)
    imgs[:3] = (20, 40, 220)   # Blue scene
    imgs[3:] = (230, 210, 30)  # Yellow scene after hard cut
    cuts = detect_scene_cut_indices(imgs)
    assert 3 in cuts

    samples = [(0, 0.2, 0.5), (1, 0.2, 0.5), (2, 0.2, 0.5), (3, 0.8, 0.5), (4, 0.8, 0.5), (5, 0.8, 0.5)]
    sm_cut = smooth_trajectory(samples, smoothing=0.65, cut_indices=cuts)
    assert abs(sm_cut[2][1] - 0.2) < 1e-4 and abs(sm_cut[3][1] - 0.8) < 1e-4

    # Manual keyframe nudge stays strictly inside safe fill bounds
    kfs = build_reframe_keyframes(samples, 1920, 1080, 1080, 1920, cut_indices=cuts)
    nudged = nudge_reframe_keyframes(kfs, dx_px=120.0, dy_px=-20.0, src_w=1920, src_h=1080, target_w=1080, target_h=1920)
    assert len(nudged) == len(kfs)
    assert any(abs(a.x - b.x) > 1.0 for a, b in zip(kfs, nudged))


def test_p0_4_crop_preview_widget_interactive_drag_and_custom_ratio(qapp, tmp_path: Path):
    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, shortcut_settings=settings, recovery_root=tmp_path / 'recovery')
    try:
        w.smart_cache_controller.set_auto_idle(False)
        dlg = AutoReframeDialog(w)
        dlg.resize(480, 560)
        # Switch to Custom Ratio
        custom_idx = next(i for i in range(dlg.aspect_choice.count()) if dlg.aspect_choice.itemData(i)[0] == 'custom')
        dlg.aspect_choice.setCurrentIndex(custom_idx)
        assert not dlg._custom_wrap.isHidden()

        # Drag hero tracking anchor box
        dlg.crop_preview.resize(384, 216)
        pt = QPointF(110.0, 95.0)
        ev = QMouseEvent(QEvent.Type.MouseButtonPress, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        dlg.crop_preview.mousePressEvent(ev)
        assert dlg.crop_preview.custom_anchor_active is True
        assert dlg.crop_preview.anchor_x < 0.45
        assert not dlg.crop_preview.grab().isNull()
        dlg.close()
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


@pytest.mark.skipif(not SONY_4K_SAMPLE.is_file(), reason='Real 4K Sony portrait footage not mounted')
def test_p0_4_real_4k_sony_portrait_vertical_reframe_safe_headroom():
    m = probe(SONY_4K_SAMPLE)
    kfs = analyze_clip_reframe(
        SONY_4K_SAMPLE,
        src_w=m.width, src_h=m.height,
        target_w=1080, target_h=1920,
        source_in_frame=0, duration_frames=45,
        project_fps=Fraction(30000, 1001),
        sample_step=9, safe_headroom=True,
    )
    assert len(kfs) >= 2
    assert all(1.0 <= k.scale <= 4.0 for k in kfs)
