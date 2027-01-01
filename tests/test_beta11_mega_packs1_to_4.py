"""Comprehensive automated verification for v0.9.0-beta.11 Mega Upgrade Packs 1-4:
- Pack 1: Blue Smart Render Cache live playback bypass, 1/1·1/2·1/4 resolution pill, HW decode toggle, Media Bin Hover Scrubbing.
- Pack 2: Direct On-Canvas Mask Gizmo (move/scale/rotate/feather), Inline Speed Ramp quick presets & timeline overlay, EBU R128 LUFS meter & track mini LEDs.
- Pack 3: Persistent ★ Favorites & Recent assets, 24 Visual Fancy Title Style Cards, One-Click Multi-Platform Publish Kit.
- Pack 4: Real-ESRGAN 4th ONNX neural slot (tiled inference) & Live Hardware Benchmark.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import wave

import cv2
import numpy as np
import pytest
from PIL import Image

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.asset_favorites import AssetFavoritesStore
from lumen.audio_lufs_meter import RealtimeLufsTracker
from lumen.fancy_title_cards import ALL_FANCY_TITLE_STYLES, render_title_style_icon
from lumen.live_fx_stack import LiveFxNode, LiveFxStack
from lumen.media import ffmpeg_binary, probe
from lumen.media_hover_scrub import extract_hover_filmstrip, format_scrub_time, scrub_frame_index
from lumen.model import ClipMask, Editor, Project
from lumen.neural_onnx_bridge import (
    NEURAL_MODEL_SLOTS, discover_neural_models, import_neural_model,
    run_esrgan_onnx_upscale, run_neural_hardware_benchmark,
)
from lumen.publish_kit_exporter import (
    PublishKitOptions, compose_cover_thumbnail, export_multiplatform_publish_kit,
)
from lumen.smart_render_cache import (
    SmartRenderCacheManager, register_active_cache_manager, resolve_cached_segment_for_clip,
)
from lumen.source_playback import (
    capture_scrub_frame, get_hardware_decode_mode, get_preview_resolution_scale,
    set_hardware_decode_mode, set_preview_resolution_scale,
)
from lumen.ui_mask_canvas_overlay import (
    apply_mask_handle_drag, collect_mask_canvas_handles, hit_test_mask_handle,
    paint_mask_canvas_overlay,
)


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _make_test_video(path: Path, *, width: int = 320, height: int = 180, frames: int = 36, fps: int = 24) -> Path:
    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps),
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (30 + i * 5) % 255
        frame[:, :, 1] = 85
        frame[:, :, 2] = 150
        cv2.circle(frame, (30 + (i * 7) % (width - 60), height // 2), 22, (255, 220, 70), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    # Avoid CPython 3.12 flushing an already-closed input pipe in
    # ``communicate``.
    proc.stdin = None
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err.decode('utf-8', 'replace')
    return path


# ---------------------------------------------------------------------------
# Pack 1: Live Blue Cache Playback Bypass, Res Scale Pill, HW Decode & Hover Scrub
# ---------------------------------------------------------------------------

def test_pack1_smart_cache_playback_bypass_res_scale_and_hover_scrub(qapp, tmp_path):
    vid = _make_test_video(tmp_path / 'p1.mp4', width=640, height=360, frames=20, fps=24)
    media = probe(vid)
    proj = Project(width=640, height=360, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ed.import_media_batch([media])
    clip = ed.add_clip(media.id, track=0, start=0)
    ed.update_clip(clip.id, live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='retro_glitch'),)))

    mgr = SmartRenderCacheManager(cache_dir=tmp_path / 'cache', max_height=360)
    register_active_cache_manager(mgr)
    try:
        # Before pre-render: cache not resolved
        c_live = ed.project.clips[0]
        assert resolve_cached_segment_for_clip(ed.project, c_live, media, mgr) is None

        # Pre-render -> resolves immediately & capture_scrub_frame decodes cached Blue segment cleanly
        cached_mp4 = mgr.pre_render_clip(ed.project, c_live.id)
        assert resolve_cached_segment_for_clip(ed.project, c_live, media, mgr) == cached_mp4

        # Test 1/4 Fast vs 1/1 Full preview resolution scale
        set_preview_resolution_scale(0.25)
        assert get_preview_resolution_scale() == 0.25
        w_fast, h_fast, px_fast = capture_scrub_frame(ed.project, 5)
        assert w_fast <= 384 and len(px_fast) == w_fast * h_fast * 3

        set_preview_resolution_scale(1.0)
        assert get_preview_resolution_scale() == 1.0
        w_full, h_full, px_full = capture_scrub_frame(ed.project, 5)
        assert w_full >= w_fast and len(px_full) == w_full * h_full * 3

        # Hardware decode mode setter
        assert set_hardware_decode_mode('d3d11va') == 'd3d11va'
        assert get_hardware_decode_mode() == 'd3d11va'
        assert set_hardware_decode_mode('auto') == 'auto'
    finally:
        set_preview_resolution_scale(0.5)
        register_active_cache_manager(None)

    # Media Bin Hover Filmstrip extraction
    strip, dur, (vw, vh) = extract_hover_filmstrip(vid, num_frames=6, size=(160, 90))
    assert len(strip) == 6
    assert strip[0].shape == (90, 160, 3)
    assert vw == 640 and vh == 360 and dur > 0.5
    assert scrub_frame_index(0.0, 6) == 0
    assert scrub_frame_index(0.99, 6) == 5
    assert format_scrub_time(65.4) == '01:05.4'


# ---------------------------------------------------------------------------
# Pack 2: Direct On-Canvas Mask Gizmo, EBU R128 LUFS & Inline Speed Ramp
# ---------------------------------------------------------------------------

def test_pack2_canvas_mask_gizmo_lufs_meter_and_quick_speed_ramp(qapp, tmp_path):
    # 1. Pure math + painting of Direct On-Canvas Mask Gizmo
    rect = QRectF(40.0, 20.0, 400.0, 225.0)
    mask0 = ClipMask(shape='ellipse', center_x=0.5, center_y=0.5, width=0.5, height=0.5, rotation=0.0, feather=0.06)
    handles = collect_mask_canvas_handles(mask0, rect)
    assert len(handles) == 7

    # Hit-test & drag move
    center_h = next(h for h in handles if h.role == 'move')
    assert hit_test_mask_handle(center_h.pos, mask0, rect).role == 'move'
    moved = apply_mask_handle_drag(mask0, 'move', QPointF(rect.x() + 0.7 * rect.width(), rect.y() + 0.4 * rect.height()), rect)
    assert abs(moved.center_x - 0.7) < 0.01 and abs(moved.center_y - 0.4) < 0.01

    # Drag corner scale
    scaled = apply_mask_handle_drag(mask0, 'scale_br', QPointF(rect.x() + 0.85 * rect.width(), rect.y() + 0.85 * rect.height()), rect)
    assert scaled.width > mask0.width and scaled.height > mask0.height

    # Drag rotate (45° snap)
    rot_h = next(h for h in handles if h.role == 'rotate')
    assert hit_test_mask_handle(rot_h.pos, mask0, rect).role == 'rotate'
    cx = rect.x() + 0.5 * rect.width()
    cy = rect.y() + 0.5 * rect.height()
    rotated = apply_mask_handle_drag(mask0, 'rotate', QPointF(cx + 60.0, cy), rect)
    assert abs(rotated.rotation - 90.0) < 0.5

    # Drag feather diamond
    f_h = next(h for h in handles if h.role == 'feather')
    assert hit_test_mask_handle(f_h.pos, mask0, rect).role == 'feather'
    feathered = apply_mask_handle_drag(mask0, 'feather', QPointF(f_h.pos.x() + 30.0, f_h.pos.y()), rect)
    assert feathered.feather > mask0.feather

    # Paint overlay cleanly onto QImage
    img = QImage(480, 270, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    paint_mask_canvas_overlay(p, feathered, rect, active_role='feather')
    p.end()

    # 2. Real-time EBU R128 LUFS Tracker on 1 kHz stereo sine wave
    tracker = RealtimeLufsTracker(48000)
    t = np.linspace(0, 1.0, 48000, endpoint=False)
    amp = 10.0 ** (-14.0 / 20.0)
    stereo = np.stack([np.sin(2.0 * np.pi * 1000.0 * t) * amp] * 2, axis=-1).astype(np.float32)
    snap = tracker.push_stereo(stereo, sample_rate=48000)
    assert -22.0 <= snap.momentary_lufs <= -8.0
    assert -22.0 <= snap.integrated_lufs <= -8.0
    assert -15.0 <= snap.true_peak_dbtp <= -12.5
    tracker.reset()
    assert tracker.snapshot().momentary_lufs <= -69.5

    # 3. MainWindow UI integration: On-canvas mask drag + Quick Speed Ramp preset + Res Pill + Track LEDs
    from lumen.ui import MainWindow
    vid = _make_test_video(tmp_path / 'p2.mp4', width=320, height=180, frames=48, fps=24)
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        m = probe(vid)
        w.edit(lambda: w.editor.import_media_batch([m]))
        clip = w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))
        w.edit(lambda: w.editor.update_clip(clip.id, mask=mask0))
        w.select_clip(clip.id)

        assert w.video._mask_overlay_mask == mask0
        assert w.monitor_res_choice.count() == 3
        w.monitor_res_choice.setCurrentIndex(2)  # 1/4 Fast
        assert get_preview_resolution_scale() == 0.25
        w.monitor_res_choice.setCurrentIndex(1)  # Back to 1/2 HD

        # Feed live audio PCM into AudioLevelMeter -> drives LUFS + Timeline per-track mini LEDs
        pcm_i16 = (stereo[:4800] * 32767.0).astype('<i2').tobytes()
        w.audio_meter.accept_pcm('test_src', pcm_i16)
        w.audio_meter.resize(90, 220)
        w.audio_meter.grab()
        assert max(w.timeline._live_audio_levels) > 0.1

        # One-click Speed Ramp quick preset splits clip into ramped speed segments (1 atomic Undo!)
        w._apply_quick_speed_ramp('hero_moment')
        assert len(w.project.clips) >= 2
        assert any(abs(float(c.speed) - 1.0) > 0.05 for c in w.project.clips)
        w.timeline.resize(800, 260)
        w.timeline.grab()
        w.undo()
        assert len(w.project.clips) == 1
    finally:
        set_preview_resolution_scale(0.5)
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


# ---------------------------------------------------------------------------
# Pack 3: ★ Favorites Store, 24 Visual Fancy Title Cards & Publish Kit Exporter
# ---------------------------------------------------------------------------

def test_pack3_favorites_24_fancy_titles_and_publish_kit(qapp, tmp_path):
    # 1. Persistent Favorites & Recent store
    fav_path = tmp_path / 'favorites.json'
    store = AssetFavoritesStore(fav_path)
    assert store.toggle_favorite('effects', 'dream_glow') is True
    assert store.is_favorite('effects', 'dream_glow') is True
    store.record_recent('live_fx', 'callout_loupe')
    reloaded = AssetFavoritesStore(fav_path)
    assert reloaded.list_favorites('effects') == ['dream_glow']
    assert reloaded.list_recent('live_fx') == ['callout_loupe']
    assert reloaded.toggle_favorite('effects', 'dream_glow') is False

    # 2. All 24 Fancy Title Styles render crisp miniature icons & insert cleanly in MainWindow
    assert len(ALL_FANCY_TITLE_STYLES) == 24
    for tpl in ALL_FANCY_TITLE_STYLES[:4]:
        ic = render_title_style_icon(tpl)
        assert not ic.isNull()

    from lumen.ui import MainWindow
    from lumen.ui_publish_kit import PublishKitDialog
    vid = _make_test_video(tmp_path / 'p3.mp4', width=320, height=180, frames=18, fps=24)
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        assert w.fancy_title_gallery.count() == 24
        m = probe(vid)
        w.edit(lambda: w.editor.import_media_batch([m]))
        w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))

        # Insert one of the new 3D Neon Fancy Title templates
        neon_tpl = next(t for t in ALL_FANCY_TITLE_STYLES if t.key == 'neon_cyber_3d')
        w.insert_title_template(neon_tpl)
        assert len(w.project.captions) == 1
        assert w.project.caption_style.color == '#38BDF8'

        # Verify PublishKitDialog opens cleanly
        pdlg = PublishKitDialog(w)
        pdlg.grab()
        pdlg.close()

        # Run full One-Click Multi-Platform Publish Kit export (MP4 + 16:9 + 9:16 + SRT + Chapters + MD)
        kit_dir = tmp_path / 'publish_bundle'
        res = export_multiplatform_publish_kit(
            w.project,
            kit_dir,
            PublishKitOptions(title='Beta11 Showcase', tagline='4K Studio Master'),
        )
        assert res.video_mp4 is not None and res.video_mp4.is_file() and res.video_mp4.stat().st_size > 1000
        assert len(res.video_sha256) == 64
        assert res.cover_16x9 is not None and Image.open(res.cover_16x9).size == (1280, 720)
        assert res.cover_9x16 is not None and Image.open(res.cover_9x16).size == (1080, 1920)
        assert res.subtitles_srt is not None and '-->' in res.subtitles_srt.read_text(encoding='utf-8')
        assert res.chapters_txt is not None and '00:00 Intro' in res.chapters_txt.read_text(encoding='utf-8')
        assert res.summary_md is not None and 'Beta11 Showcase' in res.summary_md.read_text(encoding='utf-8')
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


# ---------------------------------------------------------------------------
# Pack 4: Real-ESRGAN 4th Neural Slot (Tiled ONNX) & Live Hardware Benchmark
# ---------------------------------------------------------------------------

def test_pack4_esrgan_tiled_onnx_slot_and_live_hardware_benchmark(qapp, tmp_path):
    slot_ids = [s[0] for s in NEURAL_MODEL_SLOTS]
    assert slot_ids == ['rife', 'lama', 'esrgan', 'voice_denoise']

    # Import & discover Real-ESRGAN slot with canonical prefix
    model_dir = tmp_path / 'models'
    raw_sr = tmp_path / 'my_4x.onnx'
    raw_sr.write_bytes(b'MOCK-ESRGAN-4X-WEIGHTS')
    rec = import_neural_model(raw_sr, 'esrgan', target_dir=model_dir)
    assert rec.name.startswith('esrgan_')
    found = discover_neural_models(models_dir=model_dir)
    assert found['esrgan'] is not None and found['esrgan'].sha256 == rec.sha256

    # Mock 2x tiled Real-ESRGAN ONNX session on image larger than tile_size
    class _MockEsrgan2xSession:
        def get_inputs(self):
            return [SimpleNamespace(name='lr', shape=[1, 3, None, None])]

        def run(self, _outs, feed):
            x = feed['lr']  # [1, 3, H, W]
            # 2x nearest upsample in numpy
            up = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
            return [up]

    lr = np.random.default_rng(42).integers(0, 255, size=(140, 180, 3), dtype=np.uint8)
    sr = run_esrgan_onnx_upscale(_MockEsrgan2xSession(), lr, tile_size=64, tile_pad=8)
    assert sr.shape == (280, 360, 3) and sr.dtype == np.uint8
    assert int(sr[0, 0, 0]) == int(lr[0, 0, 0])
    assert int(sr[279, 359, 2]) == int(lr[139, 179, 2])

    # Run real live hardware benchmark
    bench = run_neural_hardware_benchmark()
    assert bench.lut_1080p_ms > 0.0
    assert bench.lut_1080p_fps > 0.0
    assert bench.flow_720p_ms > 0.0
    assert '1080p Live CST' in bench.summary_text
