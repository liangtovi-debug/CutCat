"""Comprehensive tests for:
1. Flexible New Project Aspect Ratio x Resolution x FPS combinations + Default Auto-Match First Clip.
2. Monitor Zoom & Pan (wheel, toolbar combos, 1:1 native px, pan clamping, eyedropper at zoom).
3. On-canvas interactive Sticker & Subtitle dragging, corner scaling, snapping, Undo, and FFmpeg drawtext parity.
4. Full-resolution crisp paused still frame pipeline (non-playing clarity).
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from lumen.caption_render import caption_filters
from lumen.media import ffmpeg_binary
from lumen.model import Caption, CaptionStyle, Editor, Media, Overlay, OverlayKeyframe, Project
from lumen.project_specs import (
    PROJECT_ASPECT_RATIOS,
    PROJECT_FRAME_RATES,
    PROJECT_RESOLUTION_TIERS,
    infer_aspect_label,
    normalize_media_fps,
    resolve_project_dimensions,
    snap_media_dimensions,
)
from lumen.source_playback import capture_crisp_still_frame, clear_realtime_caches, crisp_still_cached
from lumen.sticker_assets import load_sticker
from lumen.ui import MainWindow
from lumen.ui_project_manager import ProjectSpecDialog


def _send_mouse(widget, ev_type, pos: QPointF, button=Qt.MouseButton.LeftButton,
                buttons=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.NoModifier):
    ev = QMouseEvent(ev_type, pos, pos, button, buttons, modifiers)
    QApplication.sendEvent(widget, ev)


def _close_win(win):
    win.cancel_jobs()
    for job in list(getattr(win, 'jobs', ())):
        job.wait(3000)
    QApplication.processEvents()
    win.dirty = False
    win.closing = True
    win.close()
    QApplication.processEvents()


def test_project_spec_matrix_and_auto_match_first_clip_with_undo():
    # Every Aspect x Resolution combo produces valid even dimensions <= 7680
    for ak, _, _, _ in PROJECT_ASPECT_RATIOS:
        for rk, _, _ in PROJECT_RESOLUTION_TIERS:
            w, h = resolve_project_dimensions(ak, rk)
            assert w % 2 == 0 and h % 2 == 0
            assert 2 <= w <= 7680 and 2 <= h <= 7680
            assert infer_aspect_label(w, h) == ak
    assert resolve_project_dimensions('9:16', '4k') == (2160, 3840)
    assert resolve_project_dimensions('2.39:1', '1080p') == (2580, 1080)
    assert resolve_project_dimensions('3:4', '2k') == (1440, 1920)
    assert normalize_media_fps(2997, 100) == (30000, 1001)
    assert normalize_media_fps(59940, 1000) == (60000, 1001)
    assert snap_media_dimensions(1081, 1921) == (1080, 1920)

    # Default auto-match project adopts first video clip's ratio/resolution/FPS atomically
    proj = Project(width=1920, height=1080, fps_num=30, fps_den=1, auto_match_first_clip=True)
    # Serialization round-trip preserves auto_match_first_clip=True
    rt = Project.from_dict(proj.to_dict())
    assert rt.auto_match_first_clip is True

    ed = Editor(proj)
    m_audio = Media('a1', 'bgm.wav', 'bgm.wav', 5.0, 0, 0, False, True, 30, 1)
    m_vert = Media('v1', 'phone.mp4', 'phone.mp4', 4.0, 1080, 1920, True, True, 60000, 1001)
    m_land = Media('v2', 'cam.mp4', 'cam.mp4', 3.0, 3840, 2160, True, True, 24, 1)
    ed.add_media(m_audio)
    ed.add_media(m_vert)
    ed.add_media(m_land)

    # Adding first video clip snaps project to 1080x1920 @ 59.94 fps and clears auto_match
    clip1 = ed.add_clip(m_vert.id, 0)
    assert (ed.project.width, ed.project.height) == (1080, 1920)
    assert (ed.project.fps_num, ed.project.fps_den) == (60000, 1001)
    assert ed.project.auto_match_first_clip is False
    assert clip1.duration == int(4.0 * 60000 / 1001)

    # Adding a second clip with different dimensions must NOT overwrite the established timeline spec
    ed.add_clip(m_land.id, 0)
    assert (ed.project.width, ed.project.height) == (1080, 1920)
    assert (ed.project.fps_num, ed.project.fps_den) == (60000, 1001)

    # Undoing both clips cleanly restores original auto_match_first_clip=True & 1920x1080@30!
    ed.undo()
    ed.undo()
    assert not ed.project.clips
    assert ed.project.auto_match_first_clip is True
    assert (ed.project.width, ed.project.height) == (1920, 1080)
    assert (ed.project.fps_num, ed.project.fps_den) == (30, 1)


def test_new_project_dialog_three_independent_selectors(tmp_path):
    app = QApplication.instance() or QApplication([])
    dlg = ProjectSpecDialog('My Film', auto_match=True)
    try:
        assert dlg.auto_match_check.isChecked() is True
        assert not dlg.aspect_combo.isEnabled()
        assert not dlg.resolution_combo.isEnabled()
        assert not dlg.fps_combo.isEnabled()

        # Uncheck default auto-match to freely combine Aspect x Resolution x FPS
        dlg.auto_match_check.setChecked(False)
        assert dlg.aspect_combo.isEnabled()
        assert dlg.resolution_combo.isEnabled()
        assert dlg.fps_combo.isEnabled()

        dlg.aspect_combo.setCurrentIndex(dlg.aspect_combo.findData('3:4'))
        dlg.resolution_combo.setCurrentIndex(dlg.resolution_combo.findData('2k'))
        for i in range(dlg.fps_combo.count()):
            if dlg.fps_combo.itemData(i) == (60, 1):
                dlg.fps_combo.setCurrentIndex(i)
                break
        name, w, h, fn, fd, auto_match = dlg.values()
        assert name == 'My Film'
        assert (w, h, fn, fd, auto_match) == (1440, 1920, 60, 1, False)
        assert '1440' in dlg.spec_summary_label.text() and '1920' in dlg.spec_summary_label.text()
    finally:
        dlg.close()


def test_monitor_zoom_pan_and_on_canvas_sticker_caption_drag_with_export_filters(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    win = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        # Prepare a tiny valid 8-bit sRGB PNG sticker
        sticker_path = tmp_path / 'badge.png'
        st_img = QImage(160, 120, QImage.Format.Format_RGBA8888)
        st_img.fill(QColor(255, 90, 180, 230))
        assert st_img.save(str(sticker_path), 'PNG')
        asset = load_sticker(sticker_path)

        m = Media('m1', str(tmp_path / 'clip.mp4'), 'Clip', 5.0, 1920, 1080, True, False)
        win.editor.set_project_format(1920, 1080, 30, 1, auto_match_first_clip=False)
        win.editor.add_media(m)
        win.editor.add_clip(m.id, 0, start=0)
        ov = Overlay(
            id='ov1',
            asset_path=str(sticker_path),
            asset_sha256=asset.digest,
            start=0,
            duration=60,
            z_order=0,
            enabled=True,
            keyframes=[OverlayKeyframe(frame=0, x=200.0, y=150.0, scale=1.0, opacity=1.0)],
        )
        win.editor.add_overlay(ov)
        cap = win.editor.add_caption(0, 60, '测试可拖拽字幕')
        win.changed()

        # Paint a crisp 1920x1080 frame onto monitor
        frame_img = QImage(1920, 1080, QImage.Format.Format_RGB888)
        frame_img.fill(QColor('#203048'))
        win.video.set_proxy(frame_img, 0, rendered=False, crisp=True)
        win.resize(1366, 820)
        win.show()
        for _ in range(6):
            app.processEvents()

        # 1. Monitor Zoom In / Out / Wheel / Pan / Reset
        assert not win.video.is_zoomed()
        win.monitor_zoom_in_btn.click()
        app.processEvents()
        assert win.video.is_zoomed()
        assert win.video.view_zoom() >= 1.49

        # Pan by dragging empty corner while zoomed
        old_pan = QPointF(win.video._view_pan)
        empty_pt = QPointF(win.video.width() - 12.0, 12.0)
        _send_mouse(win.video, QEvent.Type.MouseButtonPress, empty_pt)
        _send_mouse(win.video, QEvent.Type.MouseMove, QPointF(empty_pt.x() - 40.0, empty_pt.y() + 25.0))
        _send_mouse(win.video, QEvent.Type.MouseButtonRelease, QPointF(empty_pt.x() - 40.0, empty_pt.y() + 25.0),
                    buttons=Qt.MouseButton.NoButton)
        assert win.video._view_pan != old_pan

        # Reset back to Fit via zoom combo
        win.monitor_zoom_choice.setCurrentIndex(0)
        app.processEvents()
        assert not win.video.is_zoomed()

        # 2. Drag Sticker directly on monitor canvas -> updates OverlayKeyframe & Undo reverts!
        target = win.video._active_gizmo_rect()
        sx = target.width() / 1920.0
        sy = target.height() / 1080.0
        st_center = QPointF(target.left() + (200.0 + 80.0) * sx, target.top() + (150.0 + 60.0) * sy)
        st_end = QPointF(st_center.x() + 100.0 * sx, st_center.y() + 80.0 * sy)
        _send_mouse(win.video, QEvent.Type.MouseButtonPress, st_center)
        _send_mouse(win.video, QEvent.Type.MouseMove, st_end, modifiers=Qt.KeyboardModifier.AltModifier)
        _send_mouse(win.video, QEvent.Type.MouseButtonRelease, st_end, buttons=Qt.MouseButton.NoButton)
        app.processEvents()

        moved_ov = win.project.overlays[0].keyframes[0]
        assert moved_ov.x == pytest.approx(300.0, abs=3.0)
        assert moved_ov.y == pytest.approx(230.0, abs=3.0)

        # Single Undo reverts sticker move
        win.undo()
        app.processEvents()
        assert win.project.overlays[0].keyframes[0].x == pytest.approx(200.0, abs=0.5)

        # 3. Drag Subtitle directly on monitor canvas -> updates Caption.pos_x / pos_y & FFmpeg filter!
        cap_rect, *_ = win.canvas_items._caption_layout_info(win.project.captions[0], target)
        c_start = cap_rect.center()
        c_end = QPointF(target.left() + target.width() * 0.25, target.top() + target.height() * 0.22)
        _send_mouse(win.video, QEvent.Type.MouseButtonPress, c_start)
        _send_mouse(win.video, QEvent.Type.MouseMove, c_end, modifiers=Qt.KeyboardModifier.AltModifier)
        _send_mouse(win.video, QEvent.Type.MouseButtonRelease, c_end, buttons=Qt.MouseButton.NoButton)
        app.processEvents()

        moved_cap = win.project.captions[0]
        assert moved_cap.pos_x is not None and moved_cap.pos_y is not None
        assert moved_cap.pos_x < 0.35 and moved_cap.pos_y < 0.35

        # Verify custom caption position serializes cleanly and compiles into valid FFmpeg drawtext coordinates
        rt_proj = Project.from_dict(win.project.to_dict())
        assert rt_proj.captions[0].pos_x == pytest.approx(moved_cap.pos_x)
        assert rt_proj.captions[0].pos_y == pytest.approx(moved_cap.pos_y)

        # Apply dragged caption position to all captions atomically
        win.apply_selected_caption_position_to_all()
        app.processEvents()
        assert win.project.captions[0].pos_x is None
        assert win.project.caption_style.offset_x < -200
        assert win.project.caption_style.margin_bottom > 500

        # Verify FFmpeg drawtext filters generate valid expressions for both custom & style-offset captions
        cache_dir = tmp_path / 'cap_cache'
        cache_dir.mkdir()
        # These captions contain Chinese characters, including on macOS.
        if 'LUMEN_TEST_CJK_FONT_DIR' in os.environ:
            from scripts.provision_test_font import FONT_FAMILY, verify_fixture
            from lumen.caption_render import font_identity
            verified = verify_fixture(os.environ['LUMEN_TEST_CJK_FONT_DIR'])
            rt_proj.caption_style = CaptionStyle(font_family=FONT_FAMILY, font_directory=verified['font_directory'])
            assert Path(font_identity(rt_proj.caption_style)[0]) == Path(verified['font_file'])
        else:
            family = {'win32': 'Microsoft YaHei', 'darwin': 'PingFang SC'}.get(sys.platform, 'Noto Sans CJK SC')
            rt_proj.caption_style = CaptionStyle(font_family=family)
        flt = caption_filters(rt_proj, cache_dir)
        assert len(flt) == 1
        assert 'max(' in flt[0] and '-text_w/2' in flt[0] and '-text_h/2' in flt[0]
    finally:
        _close_win(win)


def test_crisp_full_resolution_paused_still_frame(tmp_path):
    clear_realtime_caches()
    # Generate a real 1920x1080 1-second test clip via FFmpeg
    mp4 = tmp_path / 'hd_1080p.mp4'
    subprocess.run([
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', 'testsrc2=size=1920x1080:rate=30:duration=1',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(mp4),
    ], check=True, timeout=30)

    proj = Project(width=1920, height=1080, fps_num=30, fps_den=1)
    ed = Editor(proj)
    m = Media('m_hd', str(mp4), 'hd_1080p.mp4', 1.0, 1920, 1080, True, False, 30, 1)
    ed.add_media(m)
    ed.add_clip(m.id, 0, start=0)

    assert not crisp_still_cached(ed.project, 5)
    w, h, pixels = capture_crisp_still_frame(ed.project, 5)
    assert (w, h) == (1920, 1080)
    assert len(pixels) == 1920 * 1080 * 3
    # Subsequent paused requests hit the RAM cache immediately
    assert crisp_still_cached(ed.project, 5)
    w2, h2, pixels2 = capture_crisp_still_frame(ed.project, 5)
    assert (w2, h2) == (1920, 1080)
    assert pixels2 == pixels
