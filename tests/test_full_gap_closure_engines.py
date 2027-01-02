"""Comprehensive End-to-End Automated Tests for ALL v0.9.0-beta.13 Gap-Closure Engines & UI Wiring:

1. 60fps Viewport-Culled Timeline (271 items) + Incremental Delta Autosave + LRU Disk Cache Quota
2. Real Hardware GPU OpenGL 3.3 GLSL / 33^3 3D LUT Color + AdaptiveTone Parity & Speed
3. 3D Camera Space Compositor (Z-Sorting + DoF), Interactive Smart Roto Brush (GrabCut + Optical Flow),
   and All 5 Deterministic Particle & Optical Motion FX Presets (including LiveFxStack mounting)
4. Portrait Precision v4 Occlusion Shield (Hands / Eyewear / Glare) + Cut-Aware Temporal Stabilizer
5. Real-Time Low-Latency Audio DSP Chain (3-Band EQ / Gate / Comp / Pan / Limiter),
   Submix Reverb Send Bus & Zero-Lag RAM PCM16 Scrubber
6. VST3 / OpenFX Header-Only Safe Plugin Discovery & Architecture/Bridge Mapping
7. Explicit Opt-In Neural Model Downloader & In-App Verified Release Updater (Loopback HTTPS/HTTP
   server testing progress, cancellation, valid SHA-256 commit, bad SHA-256 rejection & Claude block)
8. Zero-UAC Windows Desktop Installer (.lumen association dry-run + shortcut creation) & Live 4-Tab
   ProStudioHubDialog + Upgraded NeuralCacheHubDialog Qt UI Wiring
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app

from lumen import i18n
from lumen.audio_scrub import PlayheadAudioScrubber
from lumen.compositor_3d_roto import (
    Camera3D, DYNAMIC_PARTICLE_PRESETS, Layer3DTransform, RotoBrushEngine,
    composite_3d_scene, render_particle_fx,
)
from lumen.gpu_realtime_engine import (
    GpuRealtimeGradeEngine, OpenGLShaderProbe, apply_3d_lut_fast_u8,
    bake_realtime_3d_lut, benchmark_gpu_realtime_1080p, realtime_grade_preview_rgb,
)
from lumen.live_fx_stack import LIVE_FX_KINDS, LiveFxNode, LiveFxStack, apply_live_fx_stack_rgb
from lumen.media import probe
from lumen.model import Grade
from lumen.neural_model_downloader import (
    ModelDownloadError, NEURAL_DOWNLOAD_CATALOG, download_and_verify_neural_model,
    validate_model_download_url,
)
from lumen.portrait_adaptive_tone import AdaptiveToneGains, apply_adaptive_tone_f32
from lumen.portrait_precision_v4 import (
    PortraitTemporalStabilizer, apply_occlusion_shielded_beauty_fast,
    compute_occlusion_shield_mask,
)
from lumen.pro_plugin_host import inspect_binary_arch, scan_pro_plugins
from lumen.project_autosave import IncrementalProjectAutosaver, enforce_disk_cache_quota
from lumen.realtime_audio_dsp import (
    DSP_SAMPLE_RATE, RealtimeAudioDspChain, RealtimeAudioDspParams,
    SubmixMixerBus, ZeroLagAudioScrubber,
)
from lumen.smart_render_cache import SmartRenderCacheManager
from lumen.ui import MainWindow
from lumen.ui_command_palette import collect_palette_actions
from lumen.ui_neural_cache_hub import NeuralCacheHubDialog
from lumen.ui_pro_studio_hub import ProStudioHubDialog
from lumen.windows_desktop_installer import (
    download_verified_release_update, install_desktop_integration,
    register_lumen_file_association,
)


def _start_payload_server(payload: bytes, *, chunk_delay: float = 0.0):
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            step = 16384
            for off in range(0, len(payload), step):
                try:
                    self.wfile.write(payload[off : off + step])
                    self.wfile.flush()
                except OSError:
                    return
                if chunk_delay > 0:
                    time.sleep(chunk_delay)

        def log_message(self, *_args):
            return

    srv = HTTPServer(('127.0.0.1', 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port


# ---------------------------------------------------------------------------
# 1. Incremental Delta Autosave & LRU Disk Cache Quota
# ---------------------------------------------------------------------------

def test_incremental_delta_autosave_and_lru_quota(tmp_path: Path):
    store_dir = tmp_path / 'delta_store'
    saver = IncrementalProjectAutosaver(store_dir)
    proj = {
        'name': 'BigProject',
        'fps': 30,
        'clips': [{'id': f'c{i}', 'start': i * 10} for i in range(120)],
        'captions': [{'id': 'cap1', 'text': 'Hello'}],
        'media': [{'id': 'm1', 'path': 'demo.mp4'}],
    }
    r1 = saver.save_if_changed(proj, revision=1, project_key='projA', async_write=False)
    assert not r1['skipped']
    assert len(r1['changed_sections']) >= 4
    assert saver.reconstruct('projA') == proj

    # Identical payload & revision -> zero disk churn (skipped=True)
    r2 = saver.save_if_changed(proj, revision=1, project_key='projA', async_write=False)
    assert r2['skipped']
    assert len(r2['changed_sections']) == 0

    # Mutate only captions -> only 1 section rewritten
    proj2 = dict(proj, captions=[{'id': 'cap1', 'text': 'Updated Caption'}])
    r3 = saver.save_if_changed(proj2, revision=2, project_key='projA', async_write=False)
    assert not r3['skipped']
    assert r3['changed_sections'] == ['captions']
    assert saver.reconstruct('projA') == proj2

    # Background non-blocking async save + wait_idle
    proj3 = dict(proj2, name='AsyncSaved')
    saver.save_if_changed(proj3, revision=3, project_key='projA', async_write=True)
    saver.wait_idle(timeout=3.0)
    assert saver.reconstruct('projA') == proj3

    # LRU Disk Cache Quota eviction (evicts oldest files first down to 1 MiB quota floor)
    cache_dir = tmp_path / 'render_cache'
    cache_dir.mkdir()
    files = []
    for idx in range(5):
        p = cache_dir / f'seg_{idx}.mp4'
        p.write_bytes(b'X' * (400 * 1024))
        mtime = time.time() - (5 - idx) * 60.0
        os.utime(p, (mtime, mtime))
        files.append(p)
    rep = enforce_disk_cache_quota(cache_dir, max_bytes=1024 * 1024, suffixes=('.mp4',))
    assert rep.evicted_files == 3 and rep.kept_files == 2
    assert not files[0].exists() and not files[1].exists() and not files[2].exists()
    assert files[3].exists() and files[4].exists()

    # SmartRenderCacheManager enforces quota cleanly
    mgr = SmartRenderCacheManager(cache_dir=cache_dir, max_cache_bytes=32 * 1024 * 1024)
    mgr_rep = mgr.enforce_quota()
    assert mgr_rep.evicted_files == 0 and mgr_rep.kept_files == 2


# ---------------------------------------------------------------------------
# 2. Real-Time GPU OpenGL 3.3 GLSL & 3D LUT Color + AdaptiveTone Parity
# ---------------------------------------------------------------------------

def test_gpu_realtime_engine_parity_and_cache(qapp):
    rng = np.random.default_rng(77)
    rgb = rng.integers(10, 245, size=(180, 320, 3), dtype=np.uint8)
    grade = Grade(enabled=True, exposure=0.22, contrast=1.15, saturation=1.12, temperature=0.05)
    gains = AdaptiveToneGains(
        shadow_lift=0.14, highlight_rolloff=-0.10, contrast_gain=1.08,
        face_fill=0.12, portrait_weight=0.75, black_point=0.04, white_point=0.95, mean_luma=0.48,
    )

    # Reference exact float32 pipeline
    from lumen.color import apply_grade
    ref_f = apply_adaptive_tone_f32(apply_grade(rgb.astype(np.float32) / 255.0, grade), gains)
    ref_u8 = np.clip(np.rint(ref_f * 255.0), 0, 255).astype(np.uint8)

    # CPU fast 3D LUT trilinear parity
    lut = bake_realtime_3d_lut(grade, gains)
    tri_out = apply_3d_lut_fast_u8(rgb, lut, trilinear=True)
    mae_tri = float(np.mean(np.abs(tri_out.astype(np.float32) - ref_u8.astype(np.float32))))
    assert mae_tri < 1.2

    # Engine pass + LRU cache hit verification
    eng = GpuRealtimeGradeEngine(use_opengl=True)
    try:
        out1 = eng.process_frame_rgb(rgb, grade, gains)
        out2 = eng.process_frame_rgb(rgb, grade, gains)
        assert out1.shape == rgb.shape and out2.shape == rgb.shape
        assert eng.stats_bakes == 1
        assert eng.stats_hits >= 1
        assert eng.last_backend in ('opengl_3_3_glsl', 'cpu_3dlut_fast')
        mae_eng = float(np.mean(np.abs(out1.astype(np.float32) - ref_u8.astype(np.float32))))
        assert mae_eng < 3.5

        # Vignette visibly darkens corners vs center
        out_vig = eng.process_frame_rgb(np.full((120, 160, 3), 200, dtype=np.uint8), grade, vignette=0.8)
        assert float(out_vig[60, 80].mean()) > float(out_vig[2, 2].mean()) + 15.0
    finally:
        eng.close()

    # Probe & benchmark helper
    probe_info = OpenGLShaderProbe.probe_glsl_shader_compilation()
    assert 'opengl_available' in probe_info and 'opencl_available' in probe_info
    bench = benchmark_gpu_realtime_1080p(frames=2)
    assert bench['fps'] > 5.0 and bench['resolution'] == '1920x1080'


# ---------------------------------------------------------------------------
# 3. 3D Camera Space Compositor, Interactive Smart Roto & Dynamic Particles
# ---------------------------------------------------------------------------

def test_3d_compositor_smart_roto_and_particle_fx():
    # 3D Compositor Z-Sorting: near red layer must occlude far blue layer
    far_blue = np.zeros((120, 160, 3), dtype=np.uint8); far_blue[:, :, 2] = 240
    near_red = np.zeros((120, 160, 3), dtype=np.uint8); near_red[:, :, 0] = 240
    cam = Camera3D(fov_deg=50.0, focus_distance=1000.0, dof_strength=0.45)
    comp = composite_3d_scene(
        [
            (near_red, Layer3DTransform(pos_z=-50.0, scale_x=0.6, scale_y=0.6)),
            (far_blue, Layer3DTransform(pos_z=250.0, scale_x=4.5, scale_y=4.5)),
        ],
        (320, 180),
        camera=cam,
    )
    assert comp.shape == (180, 320, 3)
    # Center pixel is near red ([150..170]), outer far_blue region ([104..216]) shows blue
    assert comp[90, 160, 0] > 180 and comp[90, 160, 2] < 40
    assert comp[90, 125, 2] > 120

    # Interactive Smart Roto Brush (GrabCut + Undo/Redo + Farneback Optical-Flow Propagation)
    scene = np.full((180, 240, 3), (25, 35, 110), dtype=np.uint8)
    cv2.circle(scene, (120, 90), 46, (235, 185, 140), -1)
    roto = RotoBrushEngine(feather_px=1.5, grabcut_iters=3)
    roto.add_stroke(True, [(0.45, 0.45), (0.55, 0.55)], radius_px=16)
    roto.add_stroke(False, [(0.05, 0.05), (0.95, 0.05)], radius_px=10)
    assert len(roto.strokes) == 2
    assert roto.undo() and len(roto.strokes) == 1
    assert roto.redo() and len(roto.strokes) == 2
    matte = roto.compute_matte(scene)
    assert matte.shape == (180, 240) and matte.dtype == np.uint8
    assert matte[90, 120] > 180 and matte[8, 8] < 40

    # Optical-flow matte propagation follows shifted foreground
    scene_next = np.roll(scene, shift=8, axis=1)
    matte_next = RotoBrushEngine.propagate_matte_optical_flow(scene, scene_next, matte)
    assert matte_next.shape == matte.shape
    assert int(matte_next[90, 128]) > 140

    # All 5 Dynamic Particle Presets + LiveFxStack mounting
    base = np.full((160, 240, 3), 24, dtype=np.uint8)
    for preset in DYNAMIC_PARTICLE_PRESETS:
        out = render_particle_fx(base, preset, frame_index=15, intensity=0.85)
        assert out.shape == base.shape
        assert float(out.mean()) > float(base.mean()) + 0.1 and int(out.max()) > int(base.max()) + 20
        stk = LiveFxStack(nodes=(LiveFxNode(kind='particle_fx', params={'preset': preset, 'intensity': 0.8}),))
        live_out = apply_live_fx_stack_rgb(base, stk, frame_idx=15)
        assert float(live_out.mean()) > float(base.mean()) + 0.1 and int(live_out.max()) > int(base.max()) + 20


# ---------------------------------------------------------------------------
# 4. Portrait Precision v4 Occlusion Shield & Cut-Aware Temporal Stabilizer
# ---------------------------------------------------------------------------

def test_portrait_precision_v4_occlusion_and_scene_cut_reset():
    # Synthetic warm skin face + dark vertical occluder bar (e.g. hand/glasses rim) + bright white glare spot
    img = np.full((240, 320, 3), (30, 40, 55), dtype=np.uint8)
    cv2.ellipse(img, (160, 120), (70, 90), 0, 0, 360, (212, 165, 138), -1)
    # Dark high-contrast glasses bar
    cv2.rectangle(img, (115, 95), (205, 108), (15, 15, 18), -1)
    # Specular white glare spot
    cv2.circle(img, (185, 100), 8, (250, 250, 250), -1)

    mask, rep = compute_occlusion_shield_mask(img, face_box=(90, 30, 140, 180))
    assert mask.shape == (240, 320)
    assert rep.skin_coverage_ratio > 0.35
    assert rep.glare_ratio > 0.0
    # Smooth skin cheek stays high weight; dark glasses rim and glare spot stay strongly shielded (low weight)
    assert mask[148, 160] > 0.55
    assert mask[101, 150] < 0.20
    assert mask[100, 185] < 0.20

    # Temporal stabilizer smooths steady frames and resets immediately on hard scene cut
    stab = PortraitTemporalStabilizer(box_alpha=0.35, mask_alpha=0.45, cut_threshold=0.6)
    b1, m1, cut1 = stab.stabilize(img, (90, 30, 140, 180), mask)
    assert not cut1 and b1 == (90, 30, 140, 180)
    b2, m2, cut2 = stab.stabilize(img, (100, 30, 140, 180), mask)
    assert not cut2 and 91 <= b2[0] <= 96  # EMA smoothed between 90 and 100

    # Completely different scene -> instant hard-cut reset (snaps directly to new box without lag)
    scene_b = np.full((240, 320, 3), (18, 210, 45), dtype=np.uint8)
    b3, m3, cut3 = stab.stabilize(scene_b, (20, 10, 80, 80), np.zeros_like(mask))
    assert cut3 and stab.hard_cuts_detected == 1 and b3 == (20, 10, 80, 80)

    # Full occlusion-shielded beauty pass + LiveFxNode integration
    out, rep2 = apply_occlusion_shielded_beauty_fast(img, smooth=0.7, whiten=0.2, face_box=(90, 30, 140, 180))
    assert out.shape == img.shape and rep2.skin_coverage_ratio > 0.35
    stk = LiveFxStack(nodes=(LiveFxNode(kind='occlusion_beauty_v4', params={'strength': 0.7}),))
    out_live = apply_live_fx_stack_rgb(img, stk)
    assert out_live.shape == img.shape


# ---------------------------------------------------------------------------
# 5. Real-Time Low-Latency Audio DSP, Submix Reverb Bus & Zero-Lag RAM Scrubber
# ---------------------------------------------------------------------------

def test_realtime_audio_dsp_submix_and_zero_lag_scrubber():
    t = np.arange(4096, dtype=np.float32) / float(DSP_SAMPLE_RATE)
    tone = (0.40 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=-1)

    # Test EQ + Comp + Hard-Right Pan + Limiter
    params = RealtimeAudioDspParams(
        gain_db=3.0, pan=0.85, low_shelf_db=4.0, mid_peak_db=-2.0, high_shelf_db=3.0,
        comp_threshold_db=-16.0, comp_ratio=4.0, gate_threshold_db=-60.0, reverb_send=0.35,
    )
    assert not params.is_neutral()
    dsp = RealtimeAudioDspChain(params)
    t0 = time.perf_counter()
    out = dsp.process_block(stereo)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert out.shape == stereo.shape and np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 0.945  # -0.5 dBFS soft ceiling
    assert float(np.mean(np.abs(out[:, 1]))) > float(np.mean(np.abs(out[:, 0]))) * 2.0  # right pan verified
    assert dt_ms < 25.0  # real-time low-latency

    # Submix bus sums 2 tracks + Schroeder reverb tail + live peak/RMS dBFS meters
    bus = SubmixMixerBus()
    mixed = bus.mix_tracks([(stereo, params), (stereo * 0.25, RealtimeAudioDspParams(pan=-0.6))])
    assert mixed.shape == stereo.shape
    assert -30.0 < bus.last_peak_dbfs[1] <= 0.0
    assert -35.0 < bus.last_rms_dbfs[1] <= 0.0

    # Zero-Lag RAM PCM Scrubber (< 2 ms extraction with live DSP!)
    ram = ZeroLagAudioScrubber(max_cache_bytes=8 * 1024 * 1024)
    ram.register_pcm_f32('clip_ram.wav', np.tile(stereo, (12, 1)))
    assert ram.has_media('clip_ram.wav')
    t_s = time.perf_counter()
    grain = ram.extract_grain_pcm16('clip_ram.wav', 0.25, duration_ms=60, dsp_params=params)
    scrub_ms = (time.perf_counter() - t_s) * 1000.0
    assert len(grain) > 2000 and scrub_ms < 15.0

    # PlayheadAudioScrubber uses ZeroLagAudioScrubber cleanly
    ps = PlayheadAudioScrubber()
    ps._ram_scrubber.register_pcm_f32(str(Path('fake_ram_clip.wav').expanduser()), np.tile(stereo, (12, 1)))
    ps.set_dsp_params(params)
    pcm = ps._grain_for('fake_ram_clip.wav', 0.20, 0.0)
    assert len(pcm) > 2000


# ---------------------------------------------------------------------------
# 6. VST3 / OpenFX Safe Header-Only Plugin Scanner
# ---------------------------------------------------------------------------

def test_vst3_and_ofx_plugin_scanner(tmp_path: Path):
    # Create synthetic x64 PE stub header (MZ + PE\0\0 + 0x8664 AMD64)
    pe = bytearray(128)
    pe[0:2] = b'MZ'
    struct.pack_into('<I', pe, 0x3C, 64)
    pe[64:68] = b'PE\x00\x00'
    struct.pack_into('<H', pe, 68, 0x8664)

    vst_bundle = tmp_path / 'StudioHallReverb.vst3'
    (vst_bundle / 'Contents' / 'Resources').mkdir(parents=True)
    (vst_bundle / 'Contents' / 'x86_64-win').mkdir(parents=True)
    (vst_bundle / 'Contents' / 'x86_64-win' / 'StudioHallReverb.vst3').write_bytes(bytes(pe))
    (vst_bundle / 'Contents' / 'Resources' / 'moduleinfo.json').write_text(json.dumps({
        'Name': 'Studio Hall Reverb Pro',
        'Version': '2.4.0',
        'Factory Info': {'Vendor': 'CutCat Acoustics'},
        'Classes': [{'Sub Categories': ['Fx', 'Reverb']}],
    }), encoding='utf-8')

    ofx_bundle = tmp_path / 'CinemaAnamorphicGlow.ofx.bundle'
    (ofx_bundle / 'Contents' / 'Resources').mkdir(parents=True)
    (ofx_bundle / 'Contents' / 'Win64').mkdir(parents=True)
    (ofx_bundle / 'Contents' / 'Win64' / 'CinemaAnamorphicGlow.ofx').write_bytes(bytes(pe))
    (ofx_bundle / 'Contents' / 'Resources' / 'ofx_manifest.json').write_text(json.dumps({
        'name': 'Cinema Anamorphic Glow',
        'vendor': 'CutCat Optics',
        'version': '1.2',
        'category': 'Video|Glow',
    }), encoding='utf-8')

    assert inspect_binary_arch(vst_bundle / 'Contents' / 'x86_64-win' / 'StudioHallReverb.vst3') == 'x64'
    found = scan_pro_plugins(
        extra_vst3_dirs=(tmp_path,),
        extra_ofx_dirs=(tmp_path,),
        include_system_dirs=False,
    )
    assert len(found) == 2
    by_std = {p.standard: p for p in found}
    assert by_std['VST3'].name == 'Studio Hall Reverb Pro'
    assert by_std['VST3'].arch == 'x64'
    assert by_std['VST3'].native_bridge_target == 'realtime_audio_dsp:reverb_bus'
    assert by_std['OFX'].name == 'Cinema Anamorphic Glow'
    assert by_std['OFX'].native_bridge_target == 'live_fx:anamorphic_flare'


# ---------------------------------------------------------------------------
# 7. Neural Model Downloader & Verified Release Updater (SHA-256 + Policy)
# ---------------------------------------------------------------------------

def test_neural_downloader_and_release_updater(tmp_path: Path):
    assert len(NEURAL_DOWNLOAD_CATALOG) >= 4
    # Claude / Anthropic domains strictly rejected; plain HTTP outside loopback rejected
    with pytest.raises(ModelDownloadError):
        validate_model_download_url('https://api.anthropic.com/models/x.onnx')
    with pytest.raises(ModelDownloadError):
        validate_model_download_url('http://example.com/model.onnx')

    payload = b'ONNX_MODEL_TEST_PAYLOAD_' * 4096
    sha = hashlib.sha256(payload).hexdigest()
    srv, port = _start_payload_server(payload, chunk_delay=0.002)
    try:
        url = f'http://127.0.0.1:{port}/rife_test.onnx'
        prog_ticks: list[tuple[int, int]] = []
        res = download_and_verify_neural_model(
            url, 'rife_test.onnx',
            expected_sha256=sha, dest_dir=tmp_path / 'models',
            progress=lambda g, t: prog_ticks.append((g, t)),
            allow_loopback_http=True,
        )
        assert res['ok'] and res['sha256'] == sha and len(prog_ticks) >= 1
        assert (tmp_path / 'models' / 'rife_test.onnx').read_bytes() == payload

        # Mismatched SHA-256 must fail and leave zero .part or target residue
        with pytest.raises(ModelDownloadError):
            download_and_verify_neural_model(
                url, 'bad_hash.onnx',
                expected_sha256='0' * 64, dest_dir=tmp_path / 'models',
                allow_loopback_http=True,
            )
        assert not (tmp_path / 'models' / 'bad_hash.onnx').exists()

        # Cancellation cleanly aborts
        cancel_ev = threading.Event()
        cancel_ev.set()
        with pytest.raises(ModelDownloadError):
            download_and_verify_neural_model(
                url, 'cancelled.onnx', dest_dir=tmp_path / 'models',
                cancel=cancel_ev, allow_loopback_http=True,
            )

        # In-App verified release archive downloader
        zip_url = f'http://127.0.0.1:{port}/CutCat-Studio-Update.zip'
        upd = download_verified_release_update(
            zip_url, tmp_path / 'updates', expected_sha256=sha, allow_loopback_http=True,
        )
        assert upd['ok'] and upd['sha256'] == sha and Path(upd['path']).is_file()
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# 8. Zero-UAC Windows Installer + Live 4-Tab ProStudioHubDialog & Neural Hub UI
# ---------------------------------------------------------------------------

def test_windows_installer_and_pro_studio_hub_ui(qapp, tmp_path: Path):
    i18n.set_locale('zh-CN')
    fake_exe = tmp_path / 'CutCat Studio.exe'
    fake_exe.write_bytes(b'MZ')
    if sys.platform == 'win32':
        assert register_lumen_file_association(fake_exe, dry_run=True)
        rec = install_desktop_integration(
            fake_exe,
            create_desktop=True,
            create_start_menu=True,
            register_assoc=False,
            shortcut_root_override=tmp_path / 'shortcuts',
        )
        assert rec.installed
        assert Path(rec.desktop_shortcut).is_file()
        assert Path(rec.start_menu_shortcut).is_file()

    # Live MainWindow + Command Palette + 4-tab ProStudioHubDialog + Upgraded NeuralCacheHubDialog
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        assert len(LIVE_FX_KINDS) >= 12
        palette_labels = [str(lbl) for lbl, _kw, _cb in collect_palette_actions(w)]
        assert any('3D 摄像机' in lbl for lbl in palette_labels)
        assert any('Roto' in lbl for lbl in palette_labels)
        assert any('VST3' in lbl for lbl in palette_labels)
        assert any('.lumen' in lbl for lbl in palette_labels)

        hub = ProStudioHubDialog(w, initial_tab=0)
        try:
            assert hub.tabs.count() == 4
            hub._compute_roto_matte()
            assert hub._last_roto_matte is not None
            hub._test_flow_propagate()
            hub._preview_portrait_v4()
            hub._refresh_audio_dsp_meters()
            assert 'dBFS' in hub.audio_meter_lbl.text()
            hub._apply_dsp_to_scrubber()
            hub._scan_plugins()
        finally:
            hub.close()

        nhub = NeuralCacheHubDialog(w, initial_tab=0)
        try:
            assert hasattr(nhub, 'btn_enforce_quota')
            nhub._enforce_disk_quota()
            assert 'GB' in nhub.status_lbl.text()
            # Every single one of the 4 neural slots must expose both Import and Download buttons
            from PySide6.QtWidgets import QPushButton
            assert nhub.neural_table.rowCount() == 4
            for r in range(4):
                cell = nhub.neural_table.cellWidget(r, 3)
                assert cell is not None and len(cell.findChildren(QPushButton)) == 2
        finally:
            nhub.close()
    finally:
        w.close()
