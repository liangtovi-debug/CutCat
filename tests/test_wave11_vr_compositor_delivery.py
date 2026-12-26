"""Wave 11 Comprehensive Verification: 360 VR Reframe, 4-Point Screen Replace, Ghost Clone Trail, Batch Shot Color Match, CVD Accessibility & 4-Up Sheet, Rolling End Credits & Social CTA, Vinyl Tape-Stop & 3D Auto-Pan, Podcast Auto-Mix, Target-MB 2-Pass Compressor & Watch-Folder Auto-Ingest."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.audio_creative_fx import render_binaural_autopan_wav, render_vinyl_tape_stop_wav
from lumen.batch_color_match import (
    batch_match_sequence_color, compute_matched_grade_deltas, measure_shot_color_stats,
)
from lumen.color_accessibility_sheet import (
    CVD_MODES, render_quad_look_comparison_png, simulate_color_vision_rgb,
)
from lumen.credits_and_cta import render_rolling_credits_video, render_social_cta_frame_rgb
from lumen.ghost_clone_vfx import render_ghost_clone_trail_video
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Project
from lumen.podcast_automix import render_podcast_automix_wav
from lumen.screen_replace_vfx import composite_screen_replace_rgb, render_screen_replace_video
from lumen.target_size_export import compress_video_to_target_mb, compute_target_bitrate_plan
from lumen.vr360_reframe import VR360_PROJECTIONS, preview_vr360_reframe_rgb, render_vr360_reframe_video
from lumen.watch_folder_ingest import process_watch_folder_once


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _make_video_clip(
    path: Path,
    *,
    duration_sec: float = 1.0,
    width: int = 320,
    height: int = 180,
    fps: int = 20,
    color_filter: str | None = None,
    freq_hz: float = 440.0,
) -> Path:
    vf = f'testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}'
    if color_filter:
        vf = f'{vf},{color_filter}'
    res = subprocess.run([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', vf,
        '-f', 'lavfi', '-i', f"aevalsrc='0.35*sin(2*PI*{freq_hz}*t)|0.35*sin(2*PI*{freq_hz}*t+0.2)':s=48000:d={duration_sec}",
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and path.is_file(), res.stderr
    return path


def _make_moving_subject_clip(path: Path, *, width: int = 240, height: int = 160, fps: int = 20, frames: int = 22) -> Path:
    """Create a deterministic moving bright square over dark textured background for Ghost Clone testing."""
    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps),
        '-i', 'pipe:0', '-f', 'lavfi', '-t', f'{frames / fps:.3f}', '-i', 'anullsrc=r=48000:cl=stereo',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '96k', '-shortest', str(path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    bg = np.full((height, width, 3), (24, 30, 42), dtype=np.uint8)
    for idx in range(frames):
        frame = bg.copy()
        x0 = 16 + int((width - 64) * (idx / max(1, frames - 1)))
        y0 = height // 2 - 20
        frame[y0:y0 + 40, x0:x0 + 36] = (245, 195, 60)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0 and path.is_file(), err.decode('utf-8', 'replace')
    return path


def test_vr360_screen_replace_and_ghost_clone_vfx(tmp_path):
    src = _make_video_clip(tmp_path / 'equirect.mp4', duration_sec=0.8, width=320, height=160)

    # 1) 360° VR Reframe live preview (all 3 projections) + FFmpeg v360 render
    sample = np.zeros((160, 320, 3), dtype=np.uint8)
    sample[:80, :] = (60, 140, 230)
    sample[80:, :] = (50, 170, 90)
    cv2.circle(sample, (160, 80), 28, (240, 210, 60), -1)
    for proj_key, _lbl in VR360_PROJECTIONS:
        prev = preview_vr360_reframe_rgb(sample, projection=proj_key, yaw_deg=25.0, pitch_deg=-15.0, fov_deg=100.0, out_width=240, out_height=136)
        assert prev.shape == (136, 240, 3) and int(prev.std()) > 5
    vr_mp4 = render_vr360_reframe_video(src, tmp_path / 'vr_tiny_planet.mp4', projection='sg', yaw_deg=15.0, pitch_deg=-40.0, out_width=320, out_height=180)
    assert vr_mp4.is_file() and vr_mp4.stat().st_size > 2000
    vr_meta = probe(vr_mp4)
    assert vr_meta.width == 320 and vr_meta.height == 180 and vr_meta.has_audio

    # 2) 4-Point Perspective Screen Replacement (RGB composite + still image & video inserts)
    quad = ((0.22, 0.16), (0.78, 0.22), (0.74, 0.80), (0.26, 0.76))
    insert_img = np.full((120, 200, 3), (235, 65, 95), dtype=np.uint8)
    comp_rgb = composite_screen_replace_rgb(sample, insert_img, quad, feather_px=1.5, glass_glare=0.16)
    assert comp_rgb.shape == sample.shape
    # Center pixel inside quad must reflect bright reddish insert
    assert int(comp_rgb[80, 160, 0]) > 200 and int(comp_rgb[80, 160, 1]) < 140

    ins_png = tmp_path / 'insert_logo.png'
    cv2.imwrite(str(ins_png), cv2.cvtColor(insert_img, cv2.COLOR_RGB2BGR))
    scr_still_mp4 = render_screen_replace_video(src, ins_png, tmp_path / 'scr_still.mp4', quad, max_frames=8)
    assert scr_still_mp4.is_file() and scr_still_mp4.stat().st_size > 2000

    ins_vid = _make_video_clip(tmp_path / 'insert_vid.mp4', duration_sec=0.5, width=160, height=90)
    scr_vid_mp4 = render_screen_replace_video(src, ins_vid, tmp_path / 'scr_vid.mp4', quad, max_frames=8)
    assert scr_vid_mp4.is_file() and scr_vid_mp4.stat().st_size > 2000

    # 3) Action Ghost Clone Trail VFX on moving subject clip
    moving = _make_moving_subject_clip(tmp_path / 'moving.mp4', frames=20)
    ghost_mp4 = render_ghost_clone_trail_video(moving, tmp_path / 'ghost.mp4', clone_interval=4, max_clones=4, clone_opacity=0.6, motion_threshold=15.0, max_frames=20)
    assert ghost_mp4.is_file() and ghost_mp4.stat().st_size > 2000


def test_batch_color_match_cvd_look_sheet_and_credits_cta(tmp_path):
    # 4) Batch Sequence Color Consistency Matcher + 1 Undo verification
    hero_src = _make_video_clip(tmp_path / 'hero_warm.mp4', duration_sec=0.7, color_filter='eq=brightness=0.16:saturation=1.25')
    cold_src = _make_video_clip(tmp_path / 'cold_dark.mp4', duration_sec=0.7, color_filter='eq=brightness=-0.18:saturation=0.70')
    m_hero, m_cold = probe(hero_src), probe(cold_src)

    proj = Project(name='MatchTest', width=320, height=180, fps_num=20, fps_den=1)
    ed = Editor(proj)
    ed.add_media(m_hero); ed.add_media(m_cold)
    c_hero = ed.add_clip(m_hero.id, track=0, start=0)
    c_cold = ed.add_clip(m_cold.id, track=0, start=c_hero.duration)

    # Pure math sanity check
    warm_arr = np.full((64, 64, 3), (210, 175, 130), dtype=np.uint8)
    dark_arr = np.full((64, 64, 3), (70, 85, 115), dtype=np.uint8)
    deltas = compute_matched_grade_deltas(measure_shot_color_stats(warm_arr), measure_shot_color_stats(dark_arr), strength=0.8)
    assert deltas['exposure'] > 0.2 and deltas['temperature'] > 0.1

    orig_exp = c_cold.grade.exposure
    matched_n = batch_match_sequence_color(ed, c_hero.id, scope='track', strength=0.8)
    assert matched_n == 1
    updated_cold = next(c for c in ed.project.clips if c.id == c_cold.id)
    assert updated_cold.grade.exposure > orig_exp + 0.15

    # Verify single Undo restores sibling clip cleanly
    assert ed.undo()
    reverted_cold = next(c for c in ed.project.clips if c.id == c_cold.id)
    assert abs(reverted_cold.grade.exposure - orig_exp) < 1e-6

    # 5) Color-Blindness Accessibility Proofing & 4-Up Director Look Comparison Sheet
    chart = np.zeros((180, 320, 3), dtype=np.uint8)
    chart[:, :106] = (230, 40, 40)
    chart[:, 106:212] = (40, 210, 50)
    chart[:, 212:] = (45, 90, 235)
    for mode_key, _lbl in CVD_MODES:
        sim = simulate_color_vision_rgb(chart, mode_key)
        assert sim.shape == chart.shape
        if mode_key == 'achromatopsia':
            assert int(np.max(np.abs(sim[:, :, 0].astype(int) - sim[:, :, 2].astype(int)))) <= 1
        elif mode_key != 'normal':
            assert not np.array_equal(sim, chart)

    sheet_png = render_quad_look_comparison_png(chart, tmp_path / 'director_4up.png', cell_width=320, cell_height=180)
    assert sheet_png.is_file()
    sheet_bgr = cv2.imread(str(sheet_png))
    assert sheet_bgr is not None and sheet_bgr.shape == (180 * 2 + 6, 320 * 2 + 6, 3)

    # 6) Rolling End Credits MP4 (Chinese + English) & Social CTA Banner Frame
    credits_mp4 = render_rolling_credits_video(
        '# 演职员表 CAST & CREW\n导演 | 林视觉\n调色师 | CutCat Studio\n\n# 特别鸣谢\n感谢观看',
        tmp_path / 'credits.mp4', width=320, height=180, fps=15, duration_sec=2.0,
    )
    assert credits_mp4.is_file() and credits_mp4.stat().st_size > 2000
    cta_mid = render_social_cta_frame_rgb(chart, 0.5, channel_name='剪辑猫官方', cta_text='关注 + 点赞')
    assert cta_mid.shape == chart.shape and not np.array_equal(cta_mid, chart)
    assert np.array_equal(render_social_cta_frame_rgb(chart, 0.0), chart)


def test_audio_fx_podcast_target_mb_and_watch_folder(tmp_path):
    voice_src = _make_video_clip(tmp_path / 'voice.mp4', duration_sec=1.5, freq_hz=260.0)
    bgm_src = _make_video_clip(tmp_path / 'bgm.mp4', duration_sec=1.5, freq_hz=520.0)

    # 7) Vinyl Tape-Stop Brake, Reverse Spin-Up & 3D Binaural Auto-Pan Orbit
    brake_wav = render_vinyl_tape_stop_wav(voice_src, tmp_path / 'vinyl_brake.wav', brake_sec=0.6, mode='brake')
    spin_wav = render_vinyl_tape_stop_wav(voice_src, tmp_path / 'vinyl_spinup.wav', brake_sec=0.5, mode='spin_up')
    pan_wav = render_binaural_autopan_wav(voice_src, tmp_path / 'autopan_3d.wav', orbit_hz=0.5, depth=0.85)
    for w in (brake_wav, spin_wav, pan_wav):
        assert w.is_file() and w.stat().st_size > 40_000

    # 8) One-Click Broadcast Podcast Auto-Mix Master (Voice-only + Voice+BGM Sidechain Ducking)
    pod_vox = render_podcast_automix_wav(voice_src, tmp_path / 'podcast_vox.wav', target_lufs=-16.0)
    pod_mix = render_podcast_automix_wav(voice_src, tmp_path / 'podcast_mix.wav', bgm_path=bgm_src, bgm_level_db=-16.0, target_lufs=-16.0)
    assert pod_vox.is_file() and pod_vox.stat().st_size > 40_000
    assert pod_mix.is_file() and pod_mix.stat().st_size > 40_000

    # 9) Smart Target File-Size 2-Pass Video Compressor (MB)
    plan = compute_target_bitrate_plan(60.0, 25.0, audio_kbps=128)
    assert plan.video_kbps > 2500 and plan.audio_kbps == 128 and plan.estimated_mb <= 25.5
    shrunk_mp4, real_plan = compress_video_to_target_mb(voice_src, tmp_path / 'target_1mb.mp4', target_mb=1.0, max_width=320, audio_kbps=96)
    assert shrunk_mp4.is_file() and real_plan.video_kbps >= 120
    assert shrunk_mp4.stat().st_size < 1.2 * 1024 * 1024  # comfortably under target budget

    # 10) Automated Watch-Folder Ingest & Transcode Queue (Idempotent Manifest)
    watch_in = tmp_path / 'watch_in'
    watch_out = tmp_path / 'watch_out'
    watch_in.mkdir()
    _make_video_clip(watch_in / 'cam_001.mp4', duration_sec=0.6)

    s1 = process_watch_folder_once(watch_in, watch_out, preset_key='proxy_720p')
    assert s1.scanned_files == 1 and s1.newly_processed == 1 and s1.skipped_existing == 0 and len(s1.outputs) == 1
    assert s1.outputs[0].is_file() and (watch_out / '.cutcat_watch_state.json').is_file()

    # Second scan with no new files must skip cleanly (0 re-encodes!)
    s2 = process_watch_folder_once(watch_in, watch_out, preset_key='proxy_720p')
    assert s2.scanned_files == 1 and s2.newly_processed == 0 and s2.skipped_existing == 1 and len(s2.outputs) == 0


def test_wave11_mainwindow_command_palette_and_all_three_dialogs(app, tmp_path):
    from lumen.ui import MainWindow
    from lumen.ui_audio_fx_and_delivery import AudioFxDeliveryDialog
    from lumen.ui_color_qa_and_credits import ColorQaCreditsDialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_vr_and_compositor import VrCompositorDialog

    set_locale('zh-CN')
    settings = QSettings(str(tmp_path / 'wave11.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    settings.setValue('language', 'zh-CN')
    win = MainWindow(workspace_settings=settings)
    try:
        labels = [str(lbl) for lbl, _kw, _cb in collect_palette_actions(win)]
        assert any('360°' in s for s in labels)
        assert any('四点透视' in s for s in labels)
        assert any('残影' in s for s in labels)
        assert any('色盲' in s for s in labels)
        assert any('播客' in s for s in labels)
        assert any('监控文件夹' in s for s in labels)

        for dlg in (
            VrCompositorDialog(win),
            ColorQaCreditsDialog(win),
            AudioFxDeliveryDialog(win),
        ):
            dlg.show()
            app.processEvents()
            assert not dlg.grab().isNull()
            dlg.close()
            dlg.deleteLater()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
