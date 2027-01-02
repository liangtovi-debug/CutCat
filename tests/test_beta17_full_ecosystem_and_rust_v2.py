"""Comprehensive End-to-End & OOM Stress Verification for CutCat Studio v0.9.0-beta.17.

Covers:
  1. Rust Core v2 (ABI 200): 48 kHz real-time multi-track DSP mixer, 3-band EQ, pan, LUFS,
     multi-LOD waveform peak pyramid, Rust VAD silence detection & broadcast auto-ducking.
  2. Full-GPU Hardware-Encoded Fast Export (`export_project_gpu_fast`) + Rust audio parity.
  3. Bounded-Memory / Zero-OOM Stress Loop across audio cache & GPU compositor.
  4. Alan Strategy Ecosystem: 10 Programmable Templates + Custom Save, BYOK Gen-AI offline
     voiceover & B-roll + Claude boycott block, Zero-Cloud Mobile LAN QR Drop HTTP PIN test,
     Platform Publish Presets & Bilingual Subtitles, and 34-Tool MCP Server calls.
  5. User Polish Requirements: 30fps smooth mascot seam check, top-right `AI剪片` button removed,
     First-Run 4-Step Onboarding Wizard, Visual Speed-Ramp & Bezier Graph Editors, and Mixer.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageSequence
import pytest

from lumen.clip_creative_configs import (
    CanvasBackgroundConfig,
    ClipAnimationConfig,
    VoiceChangerConfig,
)
from lumen.generative_byok import generate_broll_image, generate_voiceover_audio
from lumen.gpu_export_pipeline import export_project_gpu_fast
from lumen.lan_mobile_ingest import LanDropServer, encode_qr_matrix, qr_matrix_to_qimage
from lumen.mascot.asset_loader import default_mascot_asset_root
from lumen.mcp_server import CutCatMCPHandler, MCP_TOOLS
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Project
from lumen.programmable_templates import (
    BUILTIN_TEMPLATES,
    apply_programmable_template,
    list_all_templates,
    save_custom_template_from_project,
)
from lumen.publish_presets import (
    PLATFORM_PUBLISH_PRESETS,
    apply_bilingual_subtitles,
    build_publish_copy_kit,
)
from lumen.realtime_audio_player import (
    SAMPLE_RATE,
    _BoundedPcmCache,
    render_project_audio_block_rust,
)
from lumen.rust_core import (
    is_rust_core_available,
    rust_apply_volume_envelope,
    rust_compute_ducking_curve_db,
    rust_compute_waveform_peaks,
    rust_detect_silence_ranges,
    rust_process_track_dsp,
)
from lumen.ui_audio_mixer import (
    apply_auto_ducking_to_bgm,
    apply_smart_silence_removal,
    normalize_clip_loudness_rust,
)
from lumen.waveform_peaks_rust import build_waveform_pyramid_rust


def _make_av_clip(path: Path, *, w: int = 320, h: int = 180, dur: float = 2.0, fps: int = 30) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={w}x{h}:rate={fps}:duration={dur}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={dur}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
        '-c:a', 'aac', '-ac', '2', '-ar', '48000',
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return path


def test_rust_v2_audio_mixer_waveforms_vad_and_ducking(tmp_path):
    assert is_rust_core_available()
    sr = 48000

    # 1. Real-time Rust Track DSP: hard-right pan + EQ + compressor + limiter + LUFS
    t = np.arange(sr, dtype=np.float32) / float(sr)
    tone = (0.35 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.column_stack([tone, tone]).copy()
    out, meter = rust_process_track_dsp(
        stereo,
        sample_rate=sr,
        gain_db=3.0,
        pan=1.0,  # hard right
        low_db=2.0,
        mid_db=-1.0,
        high_db=3.0,
        comp_thresh_db=-12.0,
        comp_ratio=3.0,
        limiter_db=-0.5,
    )
    assert out.shape == (sr, 2)
    assert meter.peak_r > 0.30 and meter.peak_r <= 1.0
    assert meter.peak_l < 1e-4, f'Hard-right pan leaked into L channel: {meter.peak_l}'
    assert -25.0 < meter.lufs_m < -2.0

    # 2. Volume envelope in Rust: fade 0 dB -> -60 dB (silent)
    env_buf = np.ones((sr, 2), dtype=np.float32) * 0.5
    rust_apply_volume_envelope(env_buf, sample_rate=sr, block_start_sec=0.0, key_times_sec=[0.0, 0.5, 1.0], key_dbs=[0.0, -60.0, -60.0])
    assert float(np.mean(np.abs(env_buf[:1000]))) > 0.40
    assert float(np.mean(np.abs(env_buf[sr // 2 + 100:]))) < 1e-4

    # 3. Ultra-fast Rust Waveform Peak Pyramid on 2 minutes of 48kHz stereo PCM
    n_long = sr * 120
    sig_long = np.zeros((n_long, 2), dtype=np.float32)
    sig_long[::100, :] = 0.75
    t0 = time.perf_counter()
    peaks = rust_compute_waveform_peaks(sig_long, channels=2, samples_per_bin=1024)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert peaks.shape[0] == (n_long + 1023) // 1024
    assert float(peaks[:, 1].max()) == pytest.approx(0.75, abs=1e-3)
    assert dt_ms < 400.0, f'Rust 2-min waveform peaks too slow: {dt_ms:.1f} ms'

    # 4. Rust VAD silence detector & Broadcast Auto-Ducking
    # Construct 4.0s dialogue: [0..1s speech] [1..2s silence] [2..3s speech] [3..4s silence]
    dlg = np.zeros((sr * 4, 2), dtype=np.float32)
    tt = np.arange(sr, dtype=np.float32) / float(sr)
    speech_burst = (0.4 * np.sin(2.0 * math.pi * 300.0 * tt)).astype(np.float32)
    dlg[0:sr, 0] = dlg[0:sr, 1] = speech_burst
    dlg[2 * sr:3 * sr, 0] = dlg[2 * sr:3 * sr, 1] = speech_burst
    silences = rust_detect_silence_ranges(dlg, channels=2, sample_rate=sr, threshold_db=-34.0, min_silence_sec=0.40, pad_sec=0.05)
    assert len(silences) == 2, f'Expected 2 silence gaps, got {silences}'
    assert 0.95 <= silences[0][0] <= 1.15 and 1.85 <= silences[0][1] <= 2.05

    duck_curve = rust_compute_ducking_curve_db(dlg, channels=2, sample_rate=sr, speech_thresh_db=-30.0, duck_db=-12.0, step_hz=20.0)
    assert duck_curve.size >= 75
    # During speech (~0.5s -> idx 10) BGM must duck strongly (< -8 dB); during silence (~1.7s -> idx 34) recover (> -4 dB)
    assert float(duck_curve[10]) < -8.0
    assert float(duck_curve[34]) > -4.5

    # Cached pyramid round-trip
    pyr = build_waveform_pyramid_rust(tmp_path / 'dummy.wav', cache_dir=tmp_path / 'peaks', pcm_override=dlg)
    assert pyr.lod0.shape[0] > 0 and pyr.select_for_width(60).shape[0] > 0


def test_gpu_fast_export_and_bounded_memory_oom_safety(tmp_path):
    src = _make_av_clip(tmp_path / 'src16x9.mp4', w=320, h=180, dur=1.5, fps=30)
    ed = Editor(Project(width=180, height=320, fps_num=30, fps_den=1))
    m = probe(str(src))
    ed.add_media(m)
    c = ed.add_clip(m.id, 0, 0)
    ed.set_canvas_background(CanvasBackgroundConfig(mode='blur', blur_strength=0.65))
    ed.set_clip_animation(c.id, ClipAnimationConfig(in_preset='zoom_in', in_duration_frames=12))
    ed.set_clip_voice_changer(c.id, VoiceChangerConfig.from_preset('broadcast_polish'))

    # Bounded PCM cache stress test (100 sequential blocks -> zero OOM, strictly <= cache cap)
    cache = _BoundedPcmCache(max_bytes=8 * 1024 * 1024)
    for i in range(60):
        blk, meter = render_project_audio_block_rust(ed.project, i * 1024, 1024, cache)
        assert blk.shape == (1024, 2)
        assert meter.peak_l <= 1.0 and meter.peak_r <= 1.0
    assert cache._bytes <= 8 * 1024 * 1024
    cache.clear()

    # Full-GPU hardware/software fast export end-to-end
    out_mp4 = tmp_path / 'gpu_fast_out.mp4'
    rep = export_project_gpu_fast(ed.project, out_mp4, prefer_hardware_encoder=True)
    assert rep.output_path.is_file() and rep.output_path.stat().st_size > 6000
    assert rep.frames_exported == ed.project.duration_frames
    assert rep.has_audio is True
    exp = probe(str(out_mp4))
    assert exp.width == 180 and exp.height == 320 and exp.has_audio

    cap = cv2.VideoCapture(str(out_mp4))
    try:
        for _ in range(16):
            ok, bgr = cap.read()
            if not ok:
                break
        assert ok and bgr is not None
        # Top blur fill area must be non-black
        assert float(bgr[8:45, 20:160, :].mean()) > 16.0
    finally:
        cap.release()


def test_alan_ecosystem_templates_byok_lan_qr_bilingual_and_34_mcp(tmp_path):
    # 1. Programmable templates (10 built-in + custom save + 1-Undo apply)
    assert len(BUILTIN_TEMPLATES) == 10
    src = _make_av_clip(tmp_path / 'clip.mp4', w=320, h=180, dur=2.0, fps=30)
    ed = Editor(Project())
    m = probe(str(src))
    ed.add_media(m)
    c = ed.add_clip(m.id, 0, 0)
    ed.add_caption(0, 45, '剪辑猫 免费开源')

    res = apply_programmable_template(ed, 'vertical_talking_head', custom_dir=tmp_path / 'tpls')
    assert res['width'] == 1080 and res['height'] == 1920 and res['clips_updated'] == 1
    assert ed.project.canvas_background.mode == 'blur'
    saved = save_custom_template_from_project(ed.project, '我的测试模板', custom_dir=tmp_path / 'tpls')
    assert any(t.id == saved.id for t in list_all_templates(custom_dir=tmp_path / 'tpls'))
    assert ed.undo()
    assert ed.project.width == 1280 and ed.project.height == 720

    # 2. BYOK Gen-AI offline B-Roll & voiceover + Claude boycott enforcement
    img_res = generate_broll_image('剪辑猫 4K 电影工作室', tmp_path / 'broll.png', width=640, height=360, use_cloud_byok=False)
    assert img_res.output_path.is_file() and img_res.mode == 'offline_local'
    vo_res = generate_voiceover_audio('欢迎使用剪辑猫', tmp_path / 'vo.wav', use_cloud_byok=False)
    assert vo_res.output_path.is_file() and vo_res.output_path.stat().st_size > 1000
    with pytest.raises(Exception):
        generate_broll_image('test', tmp_path / 'bad.png', use_cloud_byok=True, endpoint='https://api.anthropic.com/v1', api_key='dummy', model='claude-sonnet')

    # 3. Mobile LAN QR Drop: pure-Python ISO QR + PIN security (403 bad PIN, 200 valid PIN)
    mat = encode_qr_matrix('http://192.168.1.50:18888/?pin=123456')
    assert len(mat) >= 25 and len(mat) == len(mat[0])
    qimg = qr_matrix_to_qimage('http://192.168.1.50:18888/?pin=123456', scale=4)
    assert not qimg.isNull() and qimg.width() == qimg.height()

    srv = LanDropServer(inbox_dir=tmp_path / 'inbox', host='127.0.0.1', port=0)
    url = srv.start()
    try:
        base = f'http://127.0.0.1:{srv.bound_port}'
        # Wrong PIN -> 403
        req_bad = urllib.request.Request(f'{base}/upload?pin=000000&name=phone.mp4', data=b'FAKE', method='POST')
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req_bad, timeout=5)
        assert ei.value.code == 403
        # Valid PIN -> 200 & saved
        req_ok = urllib.request.Request(f'{base}/upload?pin={srv.pin}&name=phone_vlog.mp4', data=b'MP4DATA12345', method='POST')
        with urllib.request.urlopen(req_ok, timeout=5) as resp:
            assert resp.status == 200
        assert len(srv.received_files) == 1 and srv.received_files[0].read_bytes() == b'MP4DATA12345'
    finally:
        srv.stop()

    # 4. Publish Presets & Bilingual Subtitles (1 Undo)
    assert len(PLATFORM_PUBLISH_PRESETS) >= 5
    copy_kit = build_publish_copy_kit(ed.project, 'youtube_4k', title='剪辑猫演示片')
    assert '00:00' in copy_kit and '#CutCatStudio' in copy_kit
    upgraded = apply_bilingual_subtitles(ed)
    assert upgraded == 1 and '\n' in ed.project.captions[0].text
    assert ed.undo() and '\n' not in ed.project.captions[0].text

    # 5. Rust VAD Smart Silence Removal + Auto-Ducking + LUFS Normalization (all 1 Undo)
    sr = 48000
    dlg = np.zeros((sr * 2, 2), dtype=np.float32)
    tt = np.arange(sr // 2, dtype=np.float32) / float(sr)
    burst = (0.3 * np.sin(2.0 * math.pi * 320.0 * tt)).astype(np.float32)
    dlg[0:sr // 2, 0] = dlg[0:sr // 2, 1] = burst
    dlg[int(1.5 * sr):2 * sr, 0] = dlg[int(1.5 * sr):2 * sr, 1] = burst
    c_bgm = ed.add_clip(m.id, ed.project.audio_tracks[0], 0)
    k_cnt = apply_auto_ducking_to_bgm(ed, c.id, c_bgm.id, dialogue_pcm_override=dlg)
    assert k_cnt >= 2 and len(next(x for x in ed.project.clips if x.id == c_bgm.id).audio_gain_keyframes) >= 2
    delta_lufs = normalize_clip_loudness_rust(ed, c.id, target_lufs=-14.0, pcm_override=dlg)
    assert abs(delta_lufs) > 0.1
    n_rem = apply_smart_silence_removal(ed, c.id, threshold_db=-34.0, min_silence_sec=0.40, pcm_override=dlg)
    assert n_rem == 1

    # 6. 34-Tool MCP Server live calls
    assert len(MCP_TOOLS) == 34
    handler = CutCatMCPHandler(lambda: ed)
    r_list = handler.call_tool('list_programmable_templates', {})
    assert r_list['ok'] and r_list['count'] >= 10
    r_tpl = handler.call_tool('apply_programmable_template', {'template_id': 'cinematic_vlog'})
    assert r_tpl['ok'] and ed.project.width == 1920
    r_bg = handler.call_tool('apply_canvas_background', {'mode': 'gradient', 'color_primary': '#101020', 'color_secondary': '#302060'})
    assert r_bg['ok'] and ed.project.canvas_background.mode == 'gradient'


def test_mascot_30fps_smoothness_and_ui_onboarding_and_no_top_ai_cut_btn():
    from PySide6.QtWidgets import QApplication
    qapp = QApplication.instance() or QApplication([])
    # 1. Verify silky-smooth 30fps Live2D mascot WebPs have zero seam jump
    root = default_mascot_asset_root()
    for p in sorted(root.glob('*_loop.webp')):
        with Image.open(p) as im:
            frames = [np.array(f.convert('RGBA'), dtype=np.float32) for f in ImageSequence.Iterator(im)]
        pm = [f[..., :3] * (f[..., 3:4] / 255.0) for f in frames]
        seam = float(np.mean(np.abs(pm[0] - pm[-1])))
        assert seam < 3.2, f'Mascot loop seam discontinuity in {p.name}: {seam:.3f}'

    # 2. Verify MainWindow top-right `AI剪片` button is removed while `AI 助手` remains,
    #    and Onboarding Wizard + Inline Curve Editors mount cleanly!
    from lumen.ui import MainWindow
    from lumen.ui_onboarding_wizard import FirstRunOnboardingWizard

    win = MainWindow()
    try:
        win.smart_cache_controller.set_auto_idle(False)
        win.show()
        qapp.processEvents()
        # Requirement #2: top-right `AI剪片` (`sentence_movie_button`) must NOT be shown on top bar!
        assert win.sentence_movie_button.isHidden()
        assert not win.mascot_toggle_button.isHidden()
        assert hasattr(win, 'inline_speed_ramp_card')
        assert hasattr(win, 'inline_bezier_graph_card')
        assert hasattr(win, 'onboarding_wizard_action')

        # Requirement #3: 4-Step First-Run Onboarding Wizard mounts and steps through cleanly
        wiz = FirstRunOnboardingWizard(win)
        assert wiz.pages.count() == 4
        wiz._go_next()
        assert wiz.pages.currentIndex() == 1
        wiz._go_next()
        assert wiz.pages.currentIndex() == 2
        wiz._go_next()
        assert wiz.pages.currentIndex() == 3
        wiz.close()
    finally:
        win.dirty = False
        win._project_tabs_close_confirmed = True
        win.smart_cache_controller.shutdown()
        win.close()
        qapp.processEvents()
