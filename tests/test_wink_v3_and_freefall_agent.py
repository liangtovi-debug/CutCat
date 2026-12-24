"""Comprehensive verification for Wink v3 Beauty Studio & Freefall Plan A (Voice + Vision Agent)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from lumen.beauty import (
    BEAUTY_FIELDS, BeautySettings, WINK_BEAUTY_PRESETS, apply_beauty_rgb,
    delete_custom_beauty_recipe, load_custom_beauty_recipes, save_custom_beauty_recipe,
)
from lumen.cutcat_agent import (
    CutCatAgent, FREEFALL_PROVIDER_PRESETS, analyze_frame_vision,
    encode_frame_jpeg_data_url, plan_with_builtin_agent,
)
from lumen.face_detect import DetectedFace, FaceTrackSmoother, face_detector_available
from lumen.mcp_server import CutCatMCPHandler
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Media, Project
from lumen.source_playback import capture_scrub_frame, clear_realtime_caches
from lumen.ui import MainWindow
from lumen.ui_api_settings import ApiSettingsDialog
from lumen.voice_capture import VoiceCaptureError, transcribe_voice_command


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_face_detector_bundled_and_ema_tracker_coasting():
    assert face_detector_available()
    trk = FaceTrackSmoother(alpha=0.60, hold_frames=3)
    f1 = DetectedFace(0, 100.0, 80.0, 60.0, 72.0, (118.0, 106.0), (142.0, 106.0),
                      (130.0, 120.0), (120.0, 134.0), (140.0, 134.0), 0.92)
    f2 = DetectedFace(0, 110.0, 80.0, 60.0, 72.0, (128.0, 106.0), (152.0, 106.0),
                      (140.0, 120.0), (130.0, 134.0), (150.0, 134.0), 0.90)
    out1 = trk.update((f1,))
    assert len(out1) == 1 and out1[0].x == pytest.approx(100.0)
    out2 = trk.update((f2,))
    # EMA alpha=0.60 -> 0.6*110 + 0.4*100 = 106.0
    assert out2[0].x == pytest.approx(106.0)
    # 3 missed frames coast smoothly; 4th clears
    for _ in range(3):
        assert len(trk.update(())) == 1
    assert trk.update(()) == ()


def test_wink_v3_backward_compat_master_strength_recipes_and_person_isolation(tmp_path):
    # Legacy 15-field dict deserializes cleanly with v3 defaults
    legacy = {
        'enabled': True, 'smooth': 0.5, 'whiten': 0.3, 'rosy': 0.2, 'even_tone': 0.2,
        'clarity': 0.2, 'contour': 0.0, 'slim_face': 0.2, 'big_eyes': 0.1,
        'bright_eyes': 0.2, 'whiten_teeth': 0.0, 'dark_circles': 0.1, 'lip_tint': 0.2,
        'hd_sharpen': 0.1, 'denoise': 0.0, 'glow': 0.2,
    }
    restored = BeautySettings.from_dict(legacy)
    assert restored.master_strength == 1.0
    assert restored.distinguish_faces is True
    assert restored.target_face_index == -1
    assert restored.relight == 0.0 and restored.slim_cheekbone == 0.0

    # Master strength 0.0 turns active beauty off cleanly
    zeroed = BeautySettings(enabled=True, smooth=0.8, whiten=0.8, master_strength=0.0)
    assert not zeroed.is_active()

    # Custom recipes CRUD persistence
    rpath = tmp_path / 'recipes.json'
    saved = save_custom_beauty_recipe('晚风温柔妆', BeautySettings(**WINK_BEAUTY_PRESETS['pure_allure']), path=rpath)
    loaded = load_custom_beauty_recipes(rpath)
    assert len(loaded) == 1 and loaded[0]['name'] == '晚风温柔妆' and loaded[0]['id'] == saved['id']
    assert delete_custom_beauty_recipe(saved['id'], path=rpath) is True
    assert load_custom_beauty_recipes(rpath) == []

    # Two-face person isolation: target_face_index=0 modifies ONLY left person, leaves right person untouched!
    h, w = 240, 420
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:] = (0.10, 0.26, 0.12)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    face_l_mask = (((x - 105) / 48) ** 2 + ((y - 120) / 60) ** 2) <= 1.0
    face_r_mask = (((x - 315) / 48) ** 2 + ((y - 120) / 60) ** 2) <= 1.0
    img[face_l_mask] = (0.72, 0.54, 0.44)
    img[face_r_mask] = (0.72, 0.54, 0.44)
    f_left = DetectedFace(0, 57, 60, 96, 120, (86, 102), (124, 102), (105, 124), (88, 146), (122, 146), 0.95)
    f_right = DetectedFace(1, 267, 60, 96, 120, (296, 102), (334, 102), (315, 124), (298, 146), (332, 146), 0.95)
    st_only_0 = BeautySettings(enabled=True, whiten=0.85, relight=0.80, distinguish_faces=True, target_face_index=0)
    out = apply_beauty_rgb(img, st_only_0, faces=(f_left, f_right))
    diff_left = float((np.abs(out - img)[face_l_mask] * 255.0).mean())
    diff_right = float((np.abs(out - img)[face_r_mask] * 255.0).mean())
    assert diff_left > 20.0, f'Expected strong beauty on target face #1, got {diff_left:.2f}'
    assert diff_right < 0.8, f'Expected face #2 untouched, got {diff_right:.2f}'


def test_freefall_vision_agent_and_provider_presets(app, tmp_path):
    # 1. Local vision analyzer + JPEG data URL encoder
    h, w = 240, 180
    dark_portrait = np.full((h, w, 3), 180, dtype=np.uint8)  # bright backlit sky
    dark_portrait[70:170, 50:130] = (75, 58, 48)  # dim backlit face area
    info = analyze_frame_vision(dark_portrait)
    assert info['orientation'] == 'portrait' and info['width'] == w and info['height'] == h
    data_url = encode_frame_jpeg_data_url(dark_portrait, max_side=320)
    assert data_url.startswith('data:image/jpeg;base64,') and len(data_url) > 120

    # 2. Offline vision-guided auto-optimization triggers relight + beauty on backlit face!
    m = Media('m1', str(tmp_path / 'clip.mp4'), 'clip.mp4', 4.0, 1080, 1920, True, True)
    ed = Editor(Project(width=1080, height=1920, fps_num=30, media=[m], clips=[Clip('c1', 'm1', 0, 0, 0, 90)]))
    mcp = CutCatMCPHandler(lambda: ed)
    agent = CutCatAgent(mcp)
    fake_vision = {'width': 360, 'height': 640, 'orientation': 'portrait', 'mean_luma': 0.56,
                   'saturation': 0.30, 'color_cast': 'warm', 'face_count': 1,
                   'primary_face_luma': 0.34, 'is_backlit_face': True}
    calls = plan_with_builtin_agent('看下画面自动优化一下', mcp.call_tool('get_project_state', {}), vision_info=fake_vision)
    assert any(c.name == 'apply_beauty' and c.arguments.get('relight', 0) >= 0.5 for c in calls)

    # 3. Wink v3 Agent prompt ("纯欲氛围美颜 + 补光灯 + 瘦颧骨 + 只美颜人像1") executes via MCP & undoes cleanly
    res = agent.run_prompt('给当前片段用纯欲氛围美颜，加面部补光灯和瘦颧骨，只美颜人像1')
    assert res.changed
    b = ed.project.clips[0].beauty
    assert b.is_active() and b.relight >= 0.5 and b.slim_cheekbone >= 0.4 and b.target_face_index == 0
    ed.undo()
    assert not ed.project.clips[0].beauty.is_active()

    # 4. Freefall multi-provider presets work in ApiSettingsDialog
    assert len(FREEFALL_PROVIDER_PRESETS) >= 6
    dlg = ApiSettingsDialog()
    try:
        assert dlg.provider_preset_combo.count() == len(FREEFALL_PROVIDER_PRESETS) + 1
        # Select Local Ollama preset
        ollama_idx = next(
            i for i in range(1, dlg.provider_preset_combo.count())
            if dlg.provider_preset_combo.itemData(i)['id'] == 'ollama'
        )
        dlg._apply_provider_preset(ollama_idx)
        assert '11434' in dlg.fields['base_url'].text()
        assert dlg.fields['model'].text()
    finally:
        dlg.close()

    # 5. Voice capture handles tiny/empty WAV safely
    tiny = tmp_path / 'empty.wav'
    tiny.write_bytes(b'RIFF')
    with pytest.raises(VoiceCaptureError):
        transcribe_voice_command(tiny)


def test_ui_wink_v3_hold_compare_face_boxes_and_agent_controls(app, tmp_path, monkeypatch):
    clear_realtime_caches()
    # This MP4 is a flat colour plate, not a detectable face. Supply the
    # authored close-up geometry for the compare-button test only; a real
    # detector miss must not turn a warm wall into a person's face.
    face = DetectedFace(0, 79, 1, 162, 178, (127, 63), (193, 63),
                        (160, 96), (136, 132), (184, 132), .99)
    monkeypatch.setattr('lumen.beauty.detect_faces_rgb_u8',
                        lambda rgb, **kw: (face.scaled(rgb.shape[1]/320, rgb.shape[0]/180),))

    mp4 = tmp_path / 'p.mp4'
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', 'color=c=0xc89678:s=320x180:r=24:d=0.4',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '10',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(mp4),
    ]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    media = probe(mp4)
    proj = Project(width=320, height=180, fps_num=24, media=[media], clips=[Clip('c1', media.id, 0, 0, 0, 8)])
    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, ui_language='zh-CN',
                   recovery_root=tmp_path / 'recovery', initial_project=proj)
    try:
        w.resize(1280, 800)
        w.show()
        w.select_clip('c1')
        w.side_tabs.setCurrentWidget(w.beauty_panel)
        app.processEvents()

        # Warm scrub frame + apply Pure Allure recipe
        capture_scrub_frame(w.project, 0)
        assert w.quick_monitor.refresh_live_frame(0)
        assert w.apply_beauty_preset('pure_allure')
        assert w.beauty_compare_button.isEnabled()

        def proxy_mean():
            img = w.video.proxy_image.convertToFormat(QImage.Format.Format_RGB888)
            buf = bytes(img.constBits())
            rows = np.frombuffer(buf, dtype=np.uint8).reshape(img.height(), img.bytesPerLine())
            return float(rows[:, :img.width() * 3].mean())

        m_beauty = proxy_mean()
        # Hold-to-Compare instantly restores raw frame; release restores beauty!
        w._on_beauty_compare_pressed()
        m_before = proxy_mean()
        w._on_beauty_compare_released()
        m_after = proxy_mean()
        assert abs(m_beauty - m_before) > 5.0
        assert abs(m_after - m_beauty) < 0.5

        # Monitor face lock boxes paint & click callback works cleanly
        clicked = []
        w.video.set_beauty_face_boxes([(0, 0.30, 0.20, 0.40, 0.50, True)], on_click=clicked.append)
        w.video.repaint()
        assert not w.video.grab().isNull()
        QTest.mouseClick(w.video, Qt.MouseButton.LeftButton, pos=w.video.rect().center())
        assert clicked == [0]

        # Switching away from Beauty tab clears monitor face boxes automatically!
        w.side_tabs.setCurrentWidget(w.inspector)
        app.processEvents()
        assert w.video._beauty_face_boxes == ()
        # Freefall Plan A controls visible & narrow-320px safe on Left Asset Hub
        w.open_asset_panel(w.ai_panel)
        w.left_asset_stack.setFixedWidth(320)
        app.processEvents()
        assert w.agent_vision_toggle.isChecked()
        assert w.agent_voice_button.isVisible()
        assert w.ai_panel.horizontalScrollBar().maximum() == 0
    finally:
        w.dirty = False
        w.close()
        app.processEvents()
