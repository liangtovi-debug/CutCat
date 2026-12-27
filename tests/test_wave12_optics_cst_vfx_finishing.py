"""Wave 12 automated test suite: Lens Undistort/Anamorphic, Offline CST/3D LUT, Hyperlapse/Time-Lapse,
Camera Shake, RGB Glitch/VHS/CRT, Magnifier Loupe/Callout, Watermark Studio, Subtitle Pro Toolbox,
Broadcast Slate/SMPTE Bars/Loudness QC, Sharpest Keyframes & MediaInfo Contact Sheet + UI Dialogs."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
import pytest

from lumen.broadcast_slate_loudness import (
    BroadcastSlateConfig,
    conform_media_loudness,
    measure_media_loudness,
    render_broadcast_slate_mp4,
    render_clapperboard_frame_rgb,
    render_smpte_bars_rgb,
)
from lumen.callout_loupe_vfx import (
    CALLOUT_STYLES,
    CalloutLoupeConfig,
    apply_callout_loupe_rgb,
    render_callout_loupe_video,
)
from lumen.camera_shake_vfx import (
    SHAKE_PRESETS,
    CameraShakeConfig,
    apply_camera_shake_rgb,
    evaluate_shake_transform,
    render_camera_shake_video,
)
from lumen.color_space_cst import (
    COLOR_GAMUTS,
    CSTConfig,
    INPUT_GAMMAS,
    apply_cst_f32,
    apply_cst_rgb,
    bake_cst_to_cube,
    decode_to_linear,
    encode_from_linear,
    gamut_transform_matrix,
    render_cst_video,
)
from lumen.keyframe_contact_sheet import (
    extract_smart_keyframes,
    render_mediainfo_contact_sheet,
    score_frame_quality,
)
from lumen.lens_distortion import (
    LENS_PRESETS,
    LensDistortionConfig,
    apply_lens_distortion_rgb,
    lens_preset_config,
    output_dimensions_for_lens,
    render_lens_distortion_video,
)
from lumen.media import ffmpeg_binary, probe
from lumen.retro_glitch_vfx import (
    RETRO_GLITCH_MODES,
    RetroGlitchConfig,
    apply_retro_glitch_rgb,
    render_retro_glitch_video,
)
from lumen.subtitle_toolbox import (
    audit_subtitle_qc,
    auto_repair_subtitles,
    convert_subtitle_file,
    format_subtitles,
    parse_subtitles,
    shift_and_retime_cues,
)
from lumen.timelapse_hyperlapse import (
    render_photo_timelapse,
    render_video_hyperlapse,
    smooth_exposure_gains,
)
from lumen.watermark_studio import (
    WATERMARK_MODES,
    WatermarkConfig,
    apply_watermark_rgb,
    render_watermark_video,
)


def _make_sample_video(path: Path, *, width: int = 320, height: int = 180, duration: float = 1.5, fps: int = 24) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate={fps}:duration={duration}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def _make_grid_rgb(w: int = 320, h: int = 180) -> np.ndarray:
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    for x in range(0, w, 24):
        cv2.line(img, (x, 0), (x, h - 1), (180, 210, 255), 2)
    for y in range(0, h, 24):
        cv2.line(img, (0, y), (w - 1, y), (255, 190, 120), 2)
    cv2.circle(img, (w // 2, h // 2), 36, (124, 92, 255), -1)
    return img


# 1. Lens Distortion & Anamorphic Desqueeze
def test_lens_distortion_presets_and_video(tmp_path: Path):
    src_rgb = _make_grid_rgb(320, 180)
    assert len(LENS_PRESETS) >= 8
    cfg_defish = lens_preset_config('action_superwide')
    out_defish = apply_lens_distortion_rgb(src_rgb, cfg_defish)
    assert out_defish.shape == src_rgb.shape
    assert np.mean(np.abs(out_defish.astype(np.float32) - src_rgb.astype(np.float32))) > 4.0
    # Auto-crop guarantees no dead-black border corners
    assert out_defish[0, 0].sum() > 0

    cfg_ana = lens_preset_config('anamorphic_150')
    out_ana = apply_lens_distortion_rgb(src_rgb, cfg_ana)
    assert out_ana.shape[:2] == (180, output_dimensions_for_lens(320, 180, 1.50)[0])
    assert out_ana.shape[1] == 480

    vid = _make_sample_video(tmp_path / 'src.mp4', duration=0.8)
    out_mp4 = render_lens_distortion_video(vid, tmp_path / 'ana.mp4', cfg_ana, max_frames=16)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio
    assert info.width == 480 and info.height == 180


# 2. Offline Mathematical Color Space Transform (CST) & 33^3 .cube LUT
def test_color_space_cst_math_cube_and_video(tmp_path: Path):
    # Verify round-trip Rec.709 & sRGB linear <-> encoded
    ramp = np.linspace(0.05, 0.95, 32, dtype=np.float32)
    for g in ('rec709', 'srgb', 'linear'):
        rt = encode_from_linear(decode_to_linear(ramp, g), g)
        assert np.allclose(rt, ramp, atol=1e-3), f'Round-trip failed for {g}'

    # All camera log curves produce monotonic valid linear values & valid gamut matrices
    for gk, _ in INPUT_GAMMAS:
        lin = decode_to_linear(np.array([0.15, 0.45, 0.75], dtype=np.float32), gk)
        assert lin[0] < lin[1] < lin[2]
    for gm, _ in COLOR_GAMUTS:
        M = gamut_transform_matrix(gm, 'rec709')
        assert M.shape == (3, 3) and np.isfinite(M).all()
        # D65 neutral white (1, 1, 1) maps cleanly to (1, 1, 1)
        assert np.allclose(M @ np.ones(3, dtype=np.float32), np.ones(3, dtype=np.float32), atol=1e-3)

    cfg = CSTConfig(input_gamma='slog3', input_gamut='sgamut3_cine', output_gamma='rec709', output_gamut='rec709', exposure_ev=0.35, saturation=1.1, highlight_rolloff=True)
    log_frame = np.full((64, 96, 3), 115, dtype=np.uint8)
    out_rgb = apply_cst_rgb(log_frame, cfg)
    assert out_rgb.shape == log_frame.shape
    assert float(out_rgb.mean()) > 40.0

    cube_p = bake_cst_to_cube(cfg, tmp_path / 'slog3_to_709.cube', size=17)
    lines = [ln for ln in cube_p.read_text(encoding='utf-8').splitlines() if ln and not ln.startswith(('TITLE', 'LUT_3D_SIZE', 'DOMAIN_'))]
    assert len(lines) == 17 ** 3

    vid = _make_sample_video(tmp_path / 'log.mp4', duration=0.8)
    out_mp4 = render_cst_video(vid, tmp_path / 'graded.mp4', cfg, max_frames=16)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# 3. Motion-Blurred Video Hyperlapse & Photo Time-Lapse Compiler
def test_timelapse_and_hyperlapse_compilers(tmp_path: Path):
    gains = smooth_exposure_gains([0.50, 0.50, 0.30, 0.50, 0.50, 0.50, 0.50], strength=0.8)
    assert gains[2] > 1.15  # lifts dipped dark flicker frame cleanly

    vid = _make_sample_video(tmp_path / 'long.mp4', width=240, height=136, duration=1.5, fps=24)
    res_h = render_video_hyperlapse(vid, tmp_path / 'hyper.mp4', speed_factor=4.0, motion_blur_frames=3, deflicker=0.5, target_fps=24.0)
    assert res_h.output_mp4.is_file() and res_h.output_frames_written >= 6
    assert probe(res_h.output_mp4).has_video

    pdir = tmp_path / 'photos'
    pdir.mkdir()
    for i in range(6):
        val = 120 + i * 10 + (35 if i == 3 else 0)
        img = np.full((180, 320, 3), min(255, val), dtype=np.uint8)
        cv2.putText(img, f'IMG {i}', (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(pdir / f'DSC_{i:04d}.jpg'), img)
    res_p = render_photo_timelapse(pdir, tmp_path / 'photo_tl.mp4', fps=24.0, width=320, height=180, deflicker=0.6, pan_zoom_amount=0.08)
    assert res_p.output_frames_written == 6
    assert probe(res_p.output_mp4).has_video


# 4. Procedural Camera Shake Synthesizer
def test_camera_shake_presets_and_video(tmp_path: Path):
    rgb = _make_grid_rgb(320, 180)
    for key, _lbl in SHAKE_PRESETS:
        cfg = CameraShakeConfig(preset=key, intensity=0.7, motion_blur=0.4)
        t1 = evaluate_shake_transform(5, 30.0, cfg)
        t2 = evaluate_shake_transform(5, 30.0, cfg)
        assert t1 == t2  # deterministic seed
        out = apply_camera_shake_rgb(rgb, 5, 30.0, cfg)
        assert out.shape == rgb.shape
        assert out[0, 0].sum() > 0  # overscan prevents dead black edges

    vid = _make_sample_video(tmp_path / 'shake_src.mp4', duration=0.7)
    out_mp4 = render_camera_shake_video(vid, tmp_path / 'shake.mp4', CameraShakeConfig(preset='earthquake', intensity=0.8), max_frames=14)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# 5. RGB Glitch, VHS Tape & CRT Scanline VFX
def test_retro_glitch_modes_and_video(tmp_path: Path):
    rgb = _make_grid_rgb(320, 180)
    for mode, _lbl in RETRO_GLITCH_MODES:
        cfg = RetroGlitchConfig(mode=mode, intensity=0.75, show_vhs_timestamp=(mode == 'vhs_tape'))
        out = apply_retro_glitch_rgb(rgb, frame_idx=9, fps=30.0, cfg=cfg)
        assert out.shape == rgb.shape
        assert np.mean(np.abs(out.astype(np.float32) - rgb.astype(np.float32))) > 3.0

    vid = _make_sample_video(tmp_path / 'glitch_src.mp4', duration=0.7)
    out_mp4 = render_retro_glitch_video(vid, tmp_path / 'vhs.mp4', RetroGlitchConfig(mode='vhs_tape', show_vhs_timestamp=True), max_frames=14)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# 6. Dynamic Magnifier Zoom Loupe, Spotlight & Arrow Callout
def test_callout_loupe_styles_and_video(tmp_path: Path):
    rgb = _make_grid_rgb(320, 180)
    for style, _lbl in CALLOUT_STYLES:
        cfg = CalloutLoupeConfig(style=style, target_x=0.5, target_y=0.5, label_text='细节聚焦', start_sec=0.0, duration_sec=2.0)
        out = apply_callout_loupe_rgb(rgb, frame_idx=20, fps=30.0, cfg=cfg)
        assert out.shape == rgb.shape
        assert np.mean(np.abs(out.astype(np.float32) - rgb.astype(np.float32))) > 2.5

    vid = _make_sample_video(tmp_path / 'callout_src.mp4', duration=0.7)
    out_mp4 = render_callout_loupe_video(vid, tmp_path / 'loupe.mp4', CalloutLoupeConfig(style='magnifier_loupe', start_sec=0.0, duration_sec=1.5), max_frames=14)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# 7. Visual Watermark & Anti-Leak Proofing
def test_watermark_studio_modes_logo_and_video(tmp_path: Path):
    rgb = _make_grid_rgb(320, 180)
    logo_path = tmp_path / 'logo.png'
    logo = Image.new('RGBA', (64, 64), (124, 92, 255, 220))
    logo.save(logo_path)

    for mode, _lbl in WATERMARK_MODES:
        cfg = WatermarkConfig(mode=mode, text='CONFIDENTIAL · 审片样片', logo_path=str(logo_path) if mode == 'corner_bug' else '')
        out = apply_watermark_rgb(rgb, frame_idx=15, fps=30.0, cfg=cfg)
        assert out.shape == rgb.shape
        assert np.mean(np.abs(out.astype(np.float32) - rgb.astype(np.float32))) > 0.5

    vid = _make_sample_video(tmp_path / 'wm_src.mp4', duration=0.7)
    out_mp4 = render_watermark_video(vid, tmp_path / 'wm.mp4', WatermarkConfig(mode='diagonal_tiled', text='DRAFT'), max_frames=14)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# 8. Subtitle Pro Toolbox (SRT / WebVTT / ASS / Shift / FPS / QC Auto-Repair)
def test_subtitle_pro_toolbox_convert_retime_and_qc(tmp_path: Path):
    messy_srt = (
        "1\n00:00:01,000 --> 00:00:03,000\n这是一段很长的中文测试字幕用来验证自动换行和广电质检修复能力是否正常工作\n\n"
        "2\n00:00:02,500 --> 00:00:02,800\n重叠且过短字幕\n"
    )
    cues = parse_subtitles(messy_srt, fmt_hint='srt')
    assert len(cues) == 2
    issues = audit_subtitle_qc(cues)
    kinds = {i.kind for i in issues}
    assert {'overlap', 'too_short', 'long_line'}.issubset(kinds)

    repaired = auto_repair_subtitles(cues)
    assert repaired[1].start_ms >= repaired[0].end_ms + 40
    assert (repaired[1].end_ms - repaired[1].start_ms) >= 700
    assert '\n' in repaired[0].text

    shifted = shift_and_retime_cues(repaired, offset_ms=500, source_fps=24.0, target_fps=25.0)
    assert shifted[0].start_ms != repaired[0].start_ms

    # Round-trip SRT -> VTT -> ASS -> TXT
    vtt_txt = format_subtitles(repaired, 'vtt')
    assert vtt_txt.startswith('WEBVTT')
    assert len(parse_subtitles(vtt_txt, 'vtt')) == 2

    ass_txt = format_subtitles(repaired, 'ass')
    assert '[Events]' in ass_txt and 'Dialogue:' in ass_txt
    assert len(parse_subtitles(ass_txt, 'ass')) == 2

    src_file = tmp_path / 'in.srt'
    src_file.write_text(messy_srt, encoding='utf-8')
    out_ass, n_cues, n_before = convert_subtitle_file(src_file, tmp_path / 'out.ass', offset_ms=250, auto_repair=True)
    assert out_ass.is_file() and n_cues == 2 and n_before >= 3


# 9. Broadcast SMPTE Bars, Clapperboard Slate + 2-Pop & Loudness QC/Conform
def test_broadcast_slate_and_loudness_audit_conform(tmp_path: Path):
    bars = render_smpte_bars_rgb(320, 180)
    assert bars.shape == (180, 320, 3) and bars.max() >= 191

    for mode in ('clapper_2pop', 'smpte_bars', 'countdown_leader'):
        cfg = BroadcastSlateConfig(mode=mode, width=320, height=180, fps=24.0, duration_sec=2.0)
        fr = render_clapperboard_frame_rgb(cfg, frame_idx=6)
        assert fr.shape == (180, 320, 3)

    slate_mp4 = render_broadcast_slate_mp4(
        BroadcastSlateConfig(mode='clapper_2pop', width=320, height=180, fps=24.0, duration_sec=2.5),
        tmp_path / 'slate.mp4',
    )
    sinfo = probe(slate_mp4)
    assert sinfo.has_video and sinfo.has_audio and sinfo.duration >= 2.3

    vid = _make_sample_video(tmp_path / 'loud_src.mp4', duration=1.5)
    audit = measure_media_loudness(vid, target_lufs=-14.0, max_tp_dbtp=-1.0)
    assert audit.integrated_lufs > -60.0

    conformed = conform_media_loudness(vid, tmp_path / 'conformed.mp4', target_lufs=-16.0, max_tp_dbtp=-1.0)
    assert conformed.is_file()
    audit_after = measure_media_loudness(conformed, target_lufs=-16.0, max_tp_dbtp=-1.0)
    assert abs(audit_after.integrated_lufs - (-16.0)) <= 3.0


# 10. Smart Sharpest-Keyframe Extractor & Technical MediaInfo Contact Sheet
def test_smart_keyframe_extractor_and_contact_sheet(tmp_path: Path):
    sharp = _make_grid_rgb(320, 180)
    blurry = cv2.GaussianBlur(sharp, (25, 25), 8.0)
    sh1, _, _, tot1 = score_frame_quality(sharp, detect_faces=False)
    sh2, _, _, tot2 = score_frame_quality(blurry, detect_faces=False)
    assert sh1 > sh2 and tot1 > tot2

    vid = _make_sample_video(tmp_path / 'kf_src.mp4', width=320, height=180, duration=1.2, fps=24)
    kfs = extract_smart_keyframes(vid, tmp_path / 'stills', top_k=4, sample_count=12, detect_faces=False)
    assert len(kfs) == 4
    assert all(k.output_path is not None and k.output_path.is_file() for k in kfs)

    sheet = render_mediainfo_contact_sheet(vid, tmp_path / 'sheet.png', cols=3, rows=2, tile_width=240)
    assert sheet.is_file()
    im = Image.open(sheet)
    assert im.width >= 3 * 240 and im.height >= 2 * 135 + 100


# 11. Wave 12 UI Studio Dialogs & Command Palette Smoke
def test_wave12_ui_dialogs_and_palette_smoke(tmp_path: Path):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_finishing_toolbox import FinishingToolboxDialog
    from lumen.ui_optics_cst_studio import OpticsCstStudioDialog
    from lumen.ui_vfx_callout_studio import VfxCalloutStudioDialog

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        actions = collect_palette_actions(win)
        corpus = ' | '.join(f'{lbl} {kw}' for lbl, kw, _ in actions).lower()
        for token in ('lens distortion', 'color space transform', 'camera shake', 'magnifier', 'subtitle', 'smpte', 'contact sheet'):
            assert token in corpus, f'Missing Wave 12 palette entry for {token}'

        for dlg_cls, tab_cnt in ((OpticsCstStudioDialog, 3), (VfxCalloutStudioDialog, 4), (FinishingToolboxDialog, 3)):
            dlg = dlg_cls(win, initial_tab=0)
            assert dlg.tabs.count() == tab_cnt
            for t in range(tab_cnt):
                dlg.tabs.setCurrentIndex(t)
                app.processEvents()
            dlg.close()
    finally:
        win.close()
