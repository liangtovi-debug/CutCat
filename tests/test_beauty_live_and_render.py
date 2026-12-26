"""End-to-end verification that Wink portrait beauty works visibly across ALL paths:
1. Live scrub monitor (instant click preset, live slider drag, Before/After toggle)
2. Final composite still preview & PNG frame export
3. Range playback preview (Spacebar local render)
4. Full RenderEngine MP4 export & cache fingerprint isolation
5. Every single one of the 35 Wink beauty sliders independently produces a real visual effect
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

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from lumen.beauty import (
    BEAUTY_FIELDS, BeautySettings, WINK_BEAUTY_PRESETS, apply_beauty_rgb, apply_beauty_rgb24,
)
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from lumen.source_playback import capture_scrub_frame, clear_realtime_caches
from lumen.ui import MainWindow


@pytest.fixture(autouse=True)
def synthetic_landmarks(monkeypatch):
    # The procedural ellipse has no detected face. Give it the authored
    # landmarks, rather than relying on a skin-colour guess. The no-face
    # contract is tested separately with the real detector.
    from lumen.face_detect import DetectedFace
    f = DetectedFace(0, 104, 18, 112, 126, (142, 72), (178, 72),
                     (160, 86), (146, 103), (174, 103), .99)
    monkeypatch.setattr('lumen.beauty.detect_faces_rgb_u8',
                       lambda pixels, **kw: (f.scaled(pixels.shape[1]/320, pixels.shape[0]/180),))


def _synthetic_portrait_frame(width: int = 320, height: int = 180) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Deterministic noisy portrait on green outdoor background with eyes, teeth & red lips."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * 0.5, height * 0.45
    rx, ry = width * 0.16, height * 0.32
    face = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) <= 1.0
    bg = ~face
    rng = np.random.default_rng(1234)
    img = np.zeros((height, width, 3), dtype=np.float32)
    # Green foliage background + pure black bar on left edge
    img[..., 0] = 0.09
    img[..., 1] = 0.28
    img[..., 2] = 0.11
    img[:, :20] = 0.0
    # Warm human skin with realistic pore/blemish texture
    noise = rng.normal(0.0, 0.055, (height, width))
    img[face, 0] = np.clip(0.74 + noise[face], 0.0, 1.0)
    img[face, 1] = np.clip(0.56 + noise[face] * 0.85, 0.0, 1.0)
    img[face, 2] = np.clip(0.45 + noise[face] * 0.75, 0.0, 1.0)
    # Slightly darker under-eye shadows
    undereye = (
        (((x - (cx - rx * 0.36)) / (rx * 0.24)) ** 2 + ((y - (cy - ry * 0.02)) / (ry * 0.10)) ** 2 <= 1.0)
        | (((x - (cx + rx * 0.36)) / (rx * 0.24)) ** 2 + ((y - (cy - ry * 0.02)) / (ry * 0.10)) ** 2 <= 1.0)
    )
    img[undereye] *= 0.82
    # Crisp dark eyes with bright catchlights
    eyes = np.zeros((height, width), dtype=bool)
    for side in (-1.0, 1.0):
        ex = cx + side * rx * 0.36
        ey = cy - ry * 0.16
        e = (((x - ex) / (rx * 0.15)) ** 2 + ((y - ey) / (ry * 0.08)) ** 2) <= 1.0
        eyes |= e
        img[e] = [0.10, 0.08, 0.08]
        spot = (((x - (ex + 2.0)) / 2.2) ** 2 + ((y - (ey - 1.0)) / 2.2) ** 2) <= 1.0
        img[spot] = [0.85, 0.85, 0.88]
    # Red lips + slightly warm teeth band inside mouth
    lips = (((x - cx) / (rx * 0.28)) ** 2 + ((y - (cy + ry * 0.38)) / (ry * 0.10)) ** 2) <= 1.0
    img[lips] = [0.70, 0.32, 0.32]
    teeth = (((x - cx) / (rx * 0.16)) ** 2 + ((y - (cy + ry * 0.38)) / (ry * 0.045)) ** 2) <= 1.0
    img[teeth] = [0.82, 0.79, 0.66]

    pure_skin = face & ~eyes & ~lips & ~teeth & ~undereye
    return img, {'face': face, 'skin': pure_skin, 'bg': bg, 'black': x < 18, 'lips': lips, 'eyes': eyes}


def _write_portrait_mp4(path: Path, frame_f32: np.ndarray, frames: int = 8) -> Path:
    h, w = frame_f32.shape[:2]
    u8 = np.clip(np.rint(frame_f32 * 255.0), 0, 255).astype(np.uint8)
    raw = u8.tobytes() * frames
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '24', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '10',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(path),
    ]
    res = subprocess.run(cmd, input=raw, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def _decode_first_frame(path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error',
        '-i', str(path), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape(height, width, 3)


def test_every_wink_beauty_slider_and_preset_has_visible_skin_aware_effect():
    src, masks = _synthetic_portrait_frame(320, 180)
    # 1. Every individual slider at 0.8 must produce a genuine measurable effect on the portrait
    localized_sliders = {
        'bright_eyes', 'big_eyes', 'slim_nose', 'whiten_teeth', 'lip_tint',
        'eye_height', 'eye_length', 'eye_distance', 'brow_high', 'nose_shrink',
        'nose_bridge', 'nose_mountain', 'mouth_width', 'lip_plump', 'eyebrow',
        'eyeliner', 'eyeshadow', 'eyelash', 'eye_pupil', 'hair_volume',
    }
    soft_detail_sliders = {'nose_bridge', 'nose_mountain', 'brow_high', 'eyebrow', 'eyeliner', 'eyeshadow', 'eyelash', 'eye_pupil', 'hair_volume'}
    for field_name in BEAUTY_FIELDS:
        st = BeautySettings(enabled=True, **{field_name: 0.8})
        out = apply_beauty_rgb(src, st)
        assert out.shape == src.shape and out.dtype == np.float32
        assert np.isfinite(out).all()
        diff_u8 = np.abs(out - src) * 255.0
        if field_name in localized_sliders:
            # Localized feature sliders (eyes/nose/lips/teeth) target their exact anatomical zone strongly without polluting cheeks!
            assert float(diff_u8[masks['face']].max()) > (2.0 if field_name in soft_detail_sliders else 10.0), f'Localized slider {field_name} peak too weak'
            assert float(diff_u8[masks['face']].mean()) > 0.05, f'Localized slider {field_name} mean too weak'
        else:
            assert diff_u8[masks['face']].mean() > 1.2, f'Slider {field_name} had too weak effect on face'
        # Pure black border must NEVER be grayed out
        assert float(out[masks['black']].max()) < 0.04, f'Slider {field_name} polluted pure black bar'

    # 2. Skin smoothing strongly reduces pure-skin pore noise while keeping dark eyes crisp
    smoothed = apply_beauty_rgb(src, BeautySettings(enabled=True, smooth=0.85))
    raw_std = float((src[masks['skin'], 0] * 255.0).std())
    sm_std = float((smoothed[masks['skin'], 0] * 255.0).std())
    assert sm_std < raw_std * 0.58, f'Expected strong skin smoothing: {raw_std:.2f} -> {sm_std:.2f}'
    # Eyes stay crisp dark (not washed out by skin blur)
    eye_shift = abs(float(smoothed[masks['eyes'], 0].mean()) - float(src[masks['eyes'], 0].mean()))
    assert eye_shift < 0.08, f'Eyes washed out too much: shift={eye_shift:.3f}'
    # Background green stays virtually untouched by skin smoothing & rosy blush
    rosy = apply_beauty_rgb(src, BeautySettings(enabled=True, rosy=0.9))
    assert float((np.abs(rosy - src)[masks['bg']] * 255.0).mean()) < 1.0
    assert float((np.abs(rosy - src)[masks['skin']] * 255.0).mean()) > 5.0
    assert float((np.abs(rosy - src)[masks['skin']] * 255.0).max()) > 12.0

    # 3. slim_face + big_eyes work independently and do not cancel each other out
    both = apply_beauty_rgb(src, BeautySettings(enabled=True, slim_face=0.8, big_eyes=0.8))
    assert float((np.abs(both - src)[masks['face']] * 255.0).mean()) > 10.0

    # 4. All 5 active Wink presets produce unmistakable, clean portrait enhancement
    for preset_name, spec in WINK_BEAUTY_PRESETS.items():
        if preset_name == 'reset':
            continue
        out = apply_beauty_rgb(src, BeautySettings(**spec))
        diff_face = float((np.abs(out - src)[masks['face']] * 255.0).mean())
        assert diff_face > 12.0, f'Preset {preset_name} face diff too small: {diff_face:.2f}'


def test_beauty_wysiwyg_across_scrub_still_range_and_export(tmp_path):
    clear_realtime_caches()
    src, masks = _synthetic_portrait_frame(320, 180)
    mp4 = _write_portrait_mp4(tmp_path / 'portrait.mp4', src, frames=10)
    media = probe(mp4)
    beauty = BeautySettings(**WINK_BEAUTY_PRESETS['korean_cool'])

    proj_raw = Project(width=320, height=180, fps_num=24, media=[media],
                       clips=[Clip('c1', media.id, 0, 0, 0, 10)])
    proj_beauty = Project(width=320, height=180, fps_num=24, media=[media],
                          clips=[Clip('c1', media.id, 0, 0, 0, 10, beauty=beauty)])

    # 1. Live scrub frame reflects beauty immediately AND bypass/override work cleanly
    w0, h0, raw_px = capture_scrub_frame(proj_raw, 2)
    w1, h1, bt_px = capture_scrub_frame(proj_beauty, 2)
    w2, h2, byp_px = capture_scrub_frame(proj_beauty, 2, bypass_adjustments=True)
    w3, h3, ov_px = capture_scrub_frame(proj_raw, 2, beauty_override=beauty, beauty_clip_id='c1')
    w4, h4, wrong_ov_px = capture_scrub_frame(proj_raw, 2, beauty_override=beauty, beauty_clip_id='other_clip')

    assert (w0, h0) == (w1, h1) == (320, 180)
    raw_arr = np.frombuffer(raw_px, dtype=np.uint8).reshape(h0, w0, 3).astype(np.float32)
    bt_arr = np.frombuffer(bt_px, dtype=np.uint8).reshape(h1, w1, 3).astype(np.float32)
    byp_arr = np.frombuffer(byp_px, dtype=np.uint8).reshape(h2, w2, 3).astype(np.float32)
    ov_arr = np.frombuffer(ov_px, dtype=np.uint8).reshape(h3, w3, 3).astype(np.float32)
    wrong_arr = np.frombuffer(wrong_ov_px, dtype=np.uint8).reshape(h4, w4, 3).astype(np.float32)

    assert np.abs(bt_arr - raw_arr)[masks['face']].mean() > 15.0
    assert np.abs(byp_arr - raw_arr).max() == 0.0
    assert np.abs(ov_arr - bt_arr).max() == 0.0
    assert np.abs(wrong_arr - raw_arr).max() == 0.0

    # 2. Final composite still preview reflects beauty cleanly
    still_raw = capture_final_frame_preview(proj_raw, 2)
    still_bt = capture_final_frame_preview(proj_beauty, 2)
    s_raw = np.frombuffer(still_raw.rgb_bytes, dtype=np.uint8).reshape(180, 320, 3).astype(np.float32)
    s_bt = np.frombuffer(still_bt.rgb_bytes, dtype=np.uint8).reshape(180, 320, 3).astype(np.float32)
    assert np.abs(s_bt - s_raw)[masks['face']].mean() > 15.0

    # 3. Range playback preview reflects beauty
    rng_snap = capture_range_preview(proj_beauty, 0, 6)
    try:
        rng_frame = _decode_first_frame(rng_snap.path, 320, 180).astype(np.float32)
        assert np.abs(rng_frame - s_raw)[masks['face']].mean() > 15.0
        # Range preview matches Final Still preview tightly (WYSIWYG!)
        assert np.abs(rng_frame - s_bt).mean() < 5.0
    finally:
        rng_snap.close()

    # 4. Full RenderEngine MP4 export matches Final Still and differs cleanly from raw export
    engine = RenderEngine(timeout=45)
    try:
        out_raw = engine.render(proj_raw, tmp_path / 'out_raw.mp4')
        out_bt = engine.render(proj_beauty, tmp_path / 'out_bt.mp4')
        exp_raw = _decode_first_frame(out_raw, 320, 180).astype(np.float32)
        exp_bt = _decode_first_frame(out_bt, 320, 180).astype(np.float32)
        assert np.abs(exp_bt - exp_raw)[masks['face']].mean() > 15.0
        assert np.abs(exp_bt - s_bt).mean() < 5.0
    finally:
        engine.close()


def test_ui_beauty_preset_and_slider_drag_update_live_monitor_immediately(tmp_path):
    clear_realtime_caches()
    app = QApplication.instance() or QApplication([])
    src, masks = _synthetic_portrait_frame(320, 180)
    mp4 = _write_portrait_mp4(tmp_path / 'ui_portrait.mp4', src, frames=10)
    media = probe(mp4)
    proj = Project(width=320, height=180, fps_num=24, media=[media],
                   clips=[Clip('c1', media.id, 0, 0, 0, 10)])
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

        # Warm the raw scrub frame cache & display baseline image
        capture_scrub_frame(w.project, 0)
        assert w.quick_monitor.refresh_live_frame(0)

        def current_proxy_arr() -> np.ndarray:
            img = w.video.proxy_image.convertToFormat(QImage.Format.Format_RGB888)
            buf = bytes(img.constBits())
            stride = img.bytesPerLine()
            rows = np.frombuffer(buf, dtype=np.uint8).reshape(img.height(), stride)
            return rows[:, :img.width() * 3].reshape(img.height(), img.width(), 3).astype(np.float32)

        baseline = current_proxy_arr()

        # 1. Live slider drag BEFORE mouse release must visibly brighten the monitor!
        w._beauty_live_preview_ts = 0.0
        w._on_beauty_slider_previewed('whiten', 1.0)
        dragged = current_proxy_arr()
        assert np.abs(dragged - baseline)[masks['face']].mean() > 20.0
        # Model has NOT mutated yet (no premature undo step)
        assert not w.project.clips[0].beauty.is_active()

        # 2. Clicking a Wink preset updates the monitor immediately!
        assert w.apply_beauty_preset('korean_cool')
        preset_img = current_proxy_arr()
        assert np.abs(preset_img - baseline)[masks['face']].mean() > 15.0

        # 3. Unchecking "Enable portrait beauty" immediately restores original picture!
        w.beauty_enabled.setChecked(False)
        app.processEvents()
        restored = current_proxy_arr()
        assert np.abs(restored - baseline).mean() < 0.5
    finally:
        w.dirty = False
        w.close()
        app.processEvents()
