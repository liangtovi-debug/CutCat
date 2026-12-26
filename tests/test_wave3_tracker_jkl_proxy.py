"""Wave 3 tests: General Arbitrary Object Tracker + J/K/L Multi-Speed Shuttle + One-Click Proxy Pill."""
from __future__ import annotations

import subprocess
import pytest
from PIL import Image
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.sticker_assets import load_sticker
from lumen.overlay_render import evaluate_overlay
from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, Clip, Overlay, Project
from lumen.object_tracking import (
    ObjectTrackResult, bind_track_to_caption, bind_track_to_mask,
    bind_track_to_overlay, track_arbitrary_region,
)
from lumen.ui import MainWindow


def _synthetic_moving_object_frames(n_frames=12, w=160, h=120):
    frames = []
    for i in range(n_frames):
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        cx = 40 + i * 5
        cy = 50 + i * 2
        # Textured square object (checkerboard + bright border)
        for dy in range(-12, 12):
            for dx in range(-12, 12):
                val = 230 if ((dx // 4 + dy // 4) % 2 == 0) else 60
                img[cy + dy, cx + dx] = (val, 180 if val > 100 else 40, 220)
        frames.append(img)
    return frames


def test_arbitrary_object_tracker_follows_moving_box_and_binds(tmp_path):
    frames = _synthetic_moving_object_frames(12, 160, 120)
    pts, lost = track_arbitrary_region(frames, (40 / 160.0, 50 / 120.0, 24 / 160.0, 24 / 120.0))
    assert len(pts) == 12
    assert lost == 0
    # Final tracked center matches exact final object position (40+55=95, 50+22=72)
    assert abs(pts[-1].cx - 95 / 160.0) < 0.03
    assert abs(pts[-1].cy - 72 / 120.0) < 0.03

    clip = Clip(id='v1', media_id='m1', track=0, start=10, duration=30, source_in=0)
    res = ObjectTrackResult(clip_id='v1', start_frame=10, points=tuple(pts), lost_frames=0)

    # An incomplete track cannot safely be extrapolated to a 30-frame clip.
    with pytest.raises(ValueError, match="entire target"):
        bind_track_to_mask(clip, res)
    clip.duration = len(pts)
    mask = bind_track_to_mask(clip, res)
    assert mask.is_active() and len(mask.center_keys) >= 2

    cap = Caption(id='c1', start=10, duration=len(pts), text='Car')
    bound_cap = bind_track_to_caption(cap, clip, res)
    assert len(bound_cap.tracking_keyframes) >= 2

    asset = tmp_path / 'real-sticker.png'
    Image.new('RGBA', (16, 12), (255, 0, 0, 255)).save(asset)
    ov = Overlay(id='o1', asset_path=str(asset), asset_sha256=load_sticker(asset).digest,
                 start=10, duration=len(pts))
    bound_ov = bind_track_to_overlay(ov, clip, res, canvas_size=(160, 120))
    assert len(bound_ov.keyframes) >= 2
    for point in pts:
        pose = evaluate_overlay(bound_ov, 10 + point.frame)
        assert (pose.x + 8 * pose.scale) / 160 == pytest.approx(point.cx, abs=.002)
        assert (pose.y + 6 * pose.scale) / 120 == pytest.approx(point.cy, abs=.002)


def test_jkl_shuttle_and_proxy_pill_in_main_window(tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / 'settings'))
    app = QApplication.instance() or QApplication([])

    src = tmp_path / 'clip.mp4'
    subprocess.run([
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', 'color=c=#203040:s=320x180:r=24:d=2.0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(src),
    ], check=True)
    w = MainWindow()
    try:
        m = probe(src)
        w.edit(lambda: w.editor.import_media_batch([m]))
        w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))
        app.processEvents()

        # J/K/L multi-speed shuttle ladder: L -> +1x -> +2x -> +4x, J slows -> +2x, K stops -> 0
        w.shuttle_forward()
        assert w._shuttle_speed == 1
        w.shuttle_forward()
        assert w._shuttle_speed == 2
        w.shuttle_forward()
        assert w._shuttle_speed == 4
        w.shuttle_reverse()
        assert w._shuttle_speed == 2
        w.shuttle_stop()
        assert w._shuttle_speed == 0
        w.shuttle_reverse()
        assert w._shuttle_speed == -1
        w.shuttle_stop()
        assert w._shuttle_speed == 0

        # Proxy preview 1-click pill toggles workspace setting cleanly
        before = w.proxy_mode_pill.isChecked()
        w.proxy_mode_pill.click()
        app.processEvents()
        assert w.proxy_mode_pill.isChecked() != before
        assert str(w.workspace_settings.value('proxy/enabled')).lower() == str(w.proxy_mode_pill.isChecked()).lower()
    finally:
        w.shuttle_stop()
        w.dirty = False
        w.close()
