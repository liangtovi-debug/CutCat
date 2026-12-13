"""Tests for direct on-canvas Transform Gizmo geometry, snapping, live preview, and Undo."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QEvent, QPointF, QRectF, QSettings, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from lumen.clip_motion import ClipMotionKeyframe
from lumen.clip_transform import ClipTransform
from lumen.model import Clip, Media
from lumen.ui import MainWindow
from lumen.ui_canvas_gizmo import compute_drag_transform, compute_gizmo_geometry, hit_test_gizmo
from lumen.ui_command_palette import collect_palette_actions


def test_gizmo_geometry_and_hit_testing():
    target = QRectF(100.0, 50.0, 640.0, 360.0)
    tr = ClipTransform(x=64.0, y=-36.0, scale=0.5, rotation=0.0)
    geom = compute_gizmo_geometry(tr, target, 1280, 720)

    # 640/1280 = 0.5 widget px per project px -> center = (100+320+32, 50+180-18) = (452, 212)
    assert geom.center.x() == pytest.approx(452.0)
    assert geom.center.y() == pytest.approx(212.0)
    # 0.5 scale -> half-width=160, half-height=90
    assert geom.corners[0].x() == pytest.approx(292.0)
    assert geom.corners[0].y() == pytest.approx(122.0)
    assert geom.corners[2].x() == pytest.approx(612.0)
    assert geom.corners[2].y() == pytest.approx(302.0)

    assert hit_test_gizmo(geom.rotate_handle, geom) == 'rotate'
    assert hit_test_gizmo(geom.corners[0], geom) == 'scale_tl'
    assert hit_test_gizmo(geom.corners[2], geom) == 'scale_br'
    assert hit_test_gizmo(geom.center, geom) == 'move'
    assert hit_test_gizmo(QPointF(10.0, 10.0), geom) is None
    # When move/scale is locked (motion keyframes), only rotate hits
    assert hit_test_gizmo(geom.center, geom, allow_move_scale=False) is None
    assert hit_test_gizmo(geom.rotate_handle, geom, allow_move_scale=False) == 'rotate'


def test_gizmo_drag_move_scale_rotate_and_snapping():
    target = QRectF(0.0, 0.0, 640.0, 360.0)
    base = ClipTransform(x=100.0, y=50.0, scale=0.5, rotation=0.0)
    geom = compute_gizmo_geometry(base, target, 1280, 720)

    # Move near center snaps X and Y to 0.0 and emits center snap guides
    res_snap = compute_drag_transform(
        'move', base, geom.center,
        QPointF(geom.center.x() - 48.0, geom.center.y() - 24.0),  # -96px, -48px -> x=4, y=2 -> snap!
        geom, snap_enabled=True,
    )
    assert res_snap.transform.x == 0.0
    assert res_snap.transform.y == 0.0
    assert 'v_center' in res_snap.snap_guides and 'h_center' in res_snap.snap_guides

    # Alt bypasses center snapping
    res_free = compute_drag_transform(
        'move', base, geom.center,
        QPointF(geom.center.x() - 48.0, geom.center.y() - 24.0),
        geom, snap_enabled=False,
    )
    assert res_free.transform.x == pytest.approx(4.0)
    assert res_free.transform.y == pytest.approx(2.0)
    assert res_free.snap_guides == ()

    # Corner scale doubling distance doubles scale (0.5 -> 1.0 + scale_100 snap)
    c_br = geom.corners[2]
    far_br = QPointF(geom.center.x() + (c_br.x() - geom.center.x()) * 2.0,
                     geom.center.y() + (c_br.y() - geom.center.y()) * 2.0)
    res_scale = compute_drag_transform('scale_br', base, c_br, far_br, geom, snap_enabled=True)
    assert res_scale.transform.scale == pytest.approx(1.0)
    assert 'scale_100' in res_scale.snap_guides

    # Rotate 90 degrees clockwise from top rotate handle to right side
    right_pt = QPointF(geom.center.x() + 120.0, geom.center.y())
    res_rot = compute_drag_transform('rotate', base, geom.rotate_handle, right_pt, geom, snap_enabled=True)
    assert res_rot.transform.rotation == pytest.approx(90.0)
    assert 'rot_snap' in res_rot.snap_guides


def _send_mouse(widget, ev_type, pos: QPointF, button=Qt.MouseButton.LeftButton,
                buttons=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.NoModifier):
    ev = QMouseEvent(ev_type, pos, pos, button, buttons, modifiers)
    QApplication.sendEvent(widget, ev)


def test_mainwindow_canvas_gizmo_drag_escape_reset_and_undo(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        actions = collect_palette_actions(w)
        assert any('变换框' in kw for _, kw, _ in actions)

        media = Media('m1', str(tmp_path / 'a.mp4'), 'Clip A', 5.0, 1280, 720, True, False)
        w.editor.add_media(media)
        clip = w.editor.add_clip(media.id, 0, start=0)
        w.changed()
        w.select_clip(clip.id)

        img = QImage(640, 360, QImage.Format.Format_RGB888)
        img.fill(QColor('#305080'))
        w.video.resize(640, 360)
        w.video.set_image(img)
        w.resize(1366, 768)
        w.show()
        for _ in range(6):
            app.processEvents()

        # Default OFF so raw monitor pixel tests stay untouched
        assert not w.canvas_gizmo_button.isChecked()
        assert not w.video._gizmo_visible()

        # Toggle ON via button
        w.canvas_gizmo_button.click()
        app.processEvents()
        assert w.video._gizmo_visible()
        geom = w.video._gizmo_geometry()
        assert geom is not None

        # 1. Drag move inside box -> live inspector spinbox preview + single Undo commit
        start_pt = geom.center
        end_pt = QPointF(start_pt.x() + 60.0, start_pt.y() + 30.0)
        _send_mouse(w.video, QEvent.Type.MouseButtonPress, start_pt)
        _send_mouse(w.video, QEvent.Type.MouseMove, end_pt)
        assert w.transform_spins['x'].value() > 50.0
        _send_mouse(w.video, QEvent.Type.MouseButtonRelease, end_pt, buttons=Qt.MouseButton.NoButton)
        app.processEvents()

        moved = w.selected_clip().transform
        assert moved.x > 50.0 and moved.y > 20.0

        # 2. Mid-drag Escape cancels without mutating project
        geom2 = w.video._gizmo_geometry()
        _send_mouse(w.video, QEvent.Type.MouseButtonPress, geom2.center)
        _send_mouse(w.video, QEvent.Type.MouseMove, QPointF(geom2.center.x() + 80.0, geom2.center.y()))
        QApplication.sendEvent(w.video, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        app.processEvents()
        assert w.selected_clip().transform == moved

        # 3. Single Undo reverts the entire move drag
        w.undo()
        app.processEvents()
        assert w.selected_clip().transform.is_identity()

        # 4. Double-click resets a non-identity transform
        w.editor.update_clip(clip.id, transform=ClipTransform(x=120.0, y=-40.0, scale=0.6, rotation=15.0))
        w.changed()
        geom3 = w.video._gizmo_geometry()
        _send_mouse(w.video, QEvent.Type.MouseButtonDblClick, geom3.center)
        app.processEvents()
        assert w.selected_clip().transform.is_identity()

        # 5. Motion keyframes lock move/scale while keeping rotate active
        w.editor.update_clip(clip.id, motion_keyframes=[
            ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.0, opacity=1.0),
            ClipMotionKeyframe(frame=10, x=50.0, y=0.0, scale=1.2, opacity=1.0),
        ])
        w.changed()
        assert w.video._gizmo_allow_move_scale is False
    finally:
        w.dirty = False
        w.close()
        app.processEvents()
