"""Comprehensive tests for CutCat Studio v0.9.0-beta.11 Clean-Room Pro Engine Upgrades:
1. Continuous Analytical Piecewise-Linear Curve Speed & Beat Auto-Curve + STFT Audio
2. 27 Industry-Standard W3C Compositing Blend Modes
3. Pro Color Science (Dark-Channel Dehaze, Backlight Rescue, Clarity, 8-Band HSL, Curves, Dual-Luma Grain)
4. Interactive 2D Brush Liquefy (Push / Pinch / Bloat / Swirl / Reconstruct + Live FX)
5. Full 9-Entity Studio Digital Portrait Makeup (Eyebrow / Eyeliner / Contacts / Contour / Aegyo-Sal / Foundation)
6. Pro Formant Voice Changer, Musical Scale Auto-Tune, Exciter & DJ Vinyl Scratch
7. 4-Tab ProUpgradeStudioDialog, MainWindow Menus, Command Palette & 10-Card Live FX Gallery
"""
from __future__ import annotations

import math
from pathlib import Path
import wave

import cv2
import numpy as np
import pytest

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from lumen import i18n
from lumen.blend_modes_27 import BLEND_MODES_27, blend_rgb_f32, blend_rgb_u8
from lumen.brush_liquefy_engine import (
    LIQUEFY_TOOLS,
    LiquefySession,
    LiquefyStroke,
    apply_brush_liquefy_rgb,
    build_displacement_field,
)
from lumen.color_science_pro import (
    HSL_BANDS_8,
    ProColorScienceConfig,
    apply_pro_color_science_rgb,
)
from lumen.curve_speed_engine import (
    CURVE_SPEED_PROFILES,
    CurveSpeedPoint,
    curve_average_speed,
    curve_output_duration,
    evaluate_piecewise_speed,
    generate_beat_speed_curve,
    map_output_to_source_time,
    map_source_to_output_time,
    piece_duration_sec,
    render_continuous_curve_speed_video,
    split_curve_speed,
    stretch_audio_variable_curve,
)
from lumen.face_detect import DetectedFace
from lumen.live_fx_stack import LIVE_FX_KINDS, LiveFxNode, LiveFxStack, apply_live_fx_stack_rgb
from lumen.media import ffmpeg_binary, probe
from lumen import media_process as subprocess
from lumen.model import Clip, Editor, Media, Project
from lumen.portrait_makeup import PortraitMakeupConfig, apply_portrait_makeup_rgb
from lumen.ui import MainWindow
from lumen.ui_command_palette import collect_palette_actions
from lumen.ui_live_fx_stack import LiveFxStackStudioDialog
from lumen.ui_pro_upgrade_studio import ProUpgradeStudioDialog
from lumen.vocal_formant_fx import (
    VOICE_FORMANT_PRESETS,
    VocalFormantConfig,
    apply_vinyl_scratch_pcm,
    estimate_f0_autocorr,
    process_vocal_formant_pcm,
    render_vocal_formant_fx,
    snap_frequency_to_scale,
)


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_synth_av_mp4(path: Path, dur: float = 1.6) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size=320x180:rate=24:duration={dur}',
        '-f', 'lavfi', '-i', f'sine=frequency=220:sample_rate=48000:duration={dur}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def _make_synth_wav(path: Path, freq_hz: float = 220.0, dur: float = 0.6, sr: int = 48000) -> Path:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.45 * np.sin(2.0 * np.pi * freq_hz * t) + 0.15 * np.sin(4.0 * np.pi * freq_hz * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=-1)
    i16 = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. Continuous Analytical Curve Speed & Beat Auto-Ramp
# ---------------------------------------------------------------------------

def test_curve_speed_closed_form_calculus_and_invertibility():
    # Verify piece_duration_sec against dense trapezoidal numerical integral
    p1, p2 = CurveSpeedPoint(0.2, 0.4), CurveSpeedPoint(0.7, 3.2)
    L = 10.0
    analytic = piece_duration_sec(p1, p2, L)
    us = np.linspace(p1.u, p2.u, 40000)
    speeds = p1.speed + (p2.speed - p1.speed) * ((us - p1.u) / (p2.u - p1.u))
    numeric = float(np.trapezoid(L / speeds, us))
    assert abs(analytic - numeric) < 1e-4

    # Verify invertibility and harmonic average speed across all 6 profiles
    for _key, _lbl, pts in CURVE_SPEED_PROFILES:
        out_dur = curve_output_duration(pts, L)
        avg = curve_average_speed(pts, L)
        assert abs(avg - (L / out_dur)) < 1e-6
        for frac in np.linspace(0.0, 1.0, 21):
            t_src = float(frac * L)
            t_out = map_source_to_output_time(t_src, pts, L)
            t_back = map_output_to_source_time(t_out, pts, L)
            assert abs(t_back - t_src) < 1e-3

    # Verify split_curve_speed seam velocity continuity and duration conservation
    hero_pts = CURVE_SPEED_PROFILES[0][2]
    split_u = 0.42
    left, right = split_curve_speed(hero_pts, split_u)
    expected_seam = evaluate_piecewise_speed(hero_pts, split_u)
    assert abs(left[-1].speed - expected_seam) < 1e-4
    assert abs(right[0].speed - expected_seam) < 1e-4
    d_total = curve_output_duration(hero_pts, L)
    d_parts = curve_output_duration(left, L * split_u) + curve_output_duration(right, L * (1.0 - split_u))
    assert abs(d_total - d_parts) < 1e-3


def test_curve_speed_beat_generator_and_audio_stretch_and_mp4_render(tmp_path: Path):
    beats = [0.5 * i for i in range(1, 16)]
    for gear in range(5):
        curve = generate_beat_speed_curve(beats, 8.0, gear=gear)
        assert len(curve) >= 2
        assert curve[0].u == 0.0 and curve[-1].u == 1.0
        assert all(a.u <= b.u for a, b in zip(curve, curve[1:]))

    # Audio stretch both pitch-preserved and tape-bend
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    stereo = np.stack([0.4 * np.sin(2.0 * np.pi * 330.0 * t)] * 2, axis=-1)
    pts = ((0.0, 2.0), (0.5, 0.5), (1.0, 2.0))
    expected_dur = curve_output_duration(pts, 1.0)
    for preserve in (True, False):
        stretched = stretch_audio_variable_curve(stereo, sr, pts, preserve_pitch=preserve)
        assert stretched.ndim == 2 and stretched.shape[1] == 2
        assert np.all(np.isfinite(stretched))
        assert abs((stretched.shape[0] / float(sr)) - expected_dur) < 0.08

    # End-to-end MP4 render
    src_mp4 = _make_synth_av_mp4(tmp_path / 'src.mp4', dur=1.4)
    out_mp4 = tmp_path / 'out_curve.mp4'
    res = render_continuous_curve_speed_video(
        src_mp4, out_mp4, CURVE_SPEED_PROFILES[0][2],
        preserve_pitch=True, smooth_slow_blend=True,
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 2048
    assert res.output_frames >= 12
    assert res.audio_processed is True
    probed = probe(out_mp4)
    assert probed.has_video and probed.has_audio


# ---------------------------------------------------------------------------
# 2. 27 W3C Standard Compositing Blend Modes
# ---------------------------------------------------------------------------

def test_blend_modes_27_all_valid_and_analytical():
    assert len(BLEND_MODES_27) == 27
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 1.0, size=(32, 48, 3)).astype(np.float32)
    b = rng.uniform(0.0, 1.0, size=(32, 48, 3)).astype(np.float32)

    for mode, _lbl in BLEND_MODES_27:
        out = blend_rgb_f32(a, b, mode=mode, opacity=0.85)
        assert out.shape == a.shape and out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert float(out.min()) >= -1e-5 and float(out.max()) <= 1.0 + 1e-5
        # Zero opacity must return base identically
        ident = blend_rgb_f32(a, b, mode=mode, opacity=0.0)
        assert np.allclose(ident, a, atol=1e-6)

    assert np.allclose(blend_rgb_f32(a, b, 'multiply', 1.0), a * b, atol=1e-5)
    assert np.allclose(blend_rgb_f32(a, b, 'screen', 1.0), 1.0 - (1.0 - a) * (1.0 - b), atol=1e-5)
    assert np.allclose(blend_rgb_f32(a, a, 'difference', 1.0), 0.0, atol=1e-5)
    assert np.allclose(blend_rgb_f32(a, b, 'average', 1.0), 0.5 * (a + b), atol=1e-5)

    u8 = blend_rgb_u8((a * 255).astype(np.uint8), (b * 255).astype(np.uint8), 'overlay', 0.7)
    assert u8.dtype == np.uint8 and u8.shape == a.shape


# ---------------------------------------------------------------------------
# 3. Pro Color Science (Dehaze, Backlight Rescue, Clarity, 8-Band HSL, Grain)
# ---------------------------------------------------------------------------

def test_pro_color_science_dehaze_backlight_clarity_hsl_and_live_fx():
    assert len(HSL_BANDS_8) == 8

    # Synthetic hazy image (lifted veil + compressed contrast)
    yy, xx = np.mgrid[0:120, 0:160]
    clean = np.zeros((120, 160, 3), dtype=np.float32)
    clean[..., 0] = (xx / 159.0) * 0.7 + 0.1
    clean[..., 1] = (yy / 119.0) * 0.6 + 0.15
    clean[..., 2] = 0.25 + 0.4 * ((xx + yy) / 278.0)
    hazy_u8 = np.clip((clean * 0.45 + 0.48) * 255.0, 0, 255).astype(np.uint8)

    dehazed = apply_pro_color_science_rgb(hazy_u8, ProColorScienceConfig(dehaze=0.80))
    assert float(dehazed.std()) > float(hazy_u8.std()) * 1.10

    # Backlight rescue: dark bottom half + bright top sky
    backlit = np.zeros((120, 160, 3), dtype=np.uint8)
    backlit[:60, :, :] = 235
    backlit[60:, :, :] = 34
    rescued = apply_pro_color_science_rgb(backlit, ProColorScienceConfig(backlight_rescue=0.85, highlight_rolloff=0.5))
    assert float(rescued[70:, :, :].mean()) > float(backlit[70:, :, :].mean()) + 12.0
    assert float(rescued[:50, :, :].mean()) <= 245.0

    # 8-Band Selective HSL: target Red without shifting Blue
    split_rgb = np.zeros((80, 160, 3), dtype=np.uint8)
    split_rgb[:, :80] = (210, 45, 45)    # Red patch
    split_rgb[:, 80:] = (45, 80, 215)    # Blue patch
    hsl_cfg = ProColorScienceConfig(hsl_bands={'red': (25.0, 0.3, 0.1)})
    hsl_out = apply_pro_color_science_rgb(split_rgb, hsl_cfg)
    red_delta = float(np.abs(hsl_out[:, :80].astype(float) - split_rgb[:, :80].astype(float)).mean())
    blue_delta = float(np.abs(hsl_out[:, 80:].astype(float) - split_rgb[:, 80:].astype(float)).mean())
    assert red_delta > 10.0 and blue_delta < 2.0

    # Full combo + LiveFxStack mounting
    node = LiveFxNode(kind='pro_color_lab', params={
        'dehaze': 0.35, 'clarity': 0.45, 'perceptual_brightness': 0.2,
        'fade_lift': 0.1, 'sat_to_sat_vibrance': 0.3, 'sat_to_lum_density': 0.25,
        'grain_shadows': 0.25, 'grain_highlights': 0.15,
    })
    out_fx = apply_live_fx_stack_rgb(hazy_u8, LiveFxStack(nodes=(node,)), frame_idx=0, fps=24.0)
    assert out_fx.shape == hazy_u8.shape and out_fx.dtype == np.uint8
    assert not np.array_equal(out_fx, hazy_u8)


# ---------------------------------------------------------------------------
# 4. Interactive 2D Brush Liquefy Engine
# ---------------------------------------------------------------------------

def test_brush_liquefy_all_tools_undo_redo_and_live_fx():
    assert len(LIQUEFY_TOOLS) == 6
    # High-contrast checkerboard so every warp produces measurable change
    yy, xx = np.mgrid[0:180, 0:320]
    checker = (((xx // 16) + (yy // 16)) % 2 * 220 + 20).astype(np.uint8)
    rgb = np.stack([checker, checker, checker], axis=-1)

    session = LiquefySession()
    for tool in ('push', 'pinch', 'bloat', 'swirl_cw', 'swirl_ccw'):
        st = LiquefyStroke(tool, 0.45, 0.45, 0.62, 0.52, radius=0.18, strength=0.75)
        warped = apply_brush_liquefy_rgb(rgb, (st,))
        assert warped.shape == rgb.shape and warped.dtype == np.uint8
        assert float(np.abs(warped.astype(float) - rgb.astype(float)).mean()) > 1.0
        session.add_stroke(st)

    assert len(session.strokes) == 5
    # Reconstruct stroke reduces warp magnitude at target area
    dx_before, dy_before = build_displacement_field(session.strokes)
    mag_before = float(np.hypot(dx_before, dy_before).mean())
    session.add_stroke(LiquefyStroke('reconstruct', 0.48, 0.48, 0.48, 0.48, radius=0.35, strength=0.95))
    dx_after, dy_after = build_displacement_field(session.strokes)
    mag_after = float(np.hypot(dx_after, dy_after).mean())
    assert mag_after < mag_before

    # Undo / Redo / Reset
    assert session.undo() is True and len(session.strokes) == 5
    assert session.redo() is True and len(session.strokes) == 6
    serialized = session.to_dicts()
    node = LiveFxNode(kind='brush_liquefy', params={'strokes': serialized, 'intensity': 1.0})
    live_out = apply_live_fx_stack_rgb(rgb, LiveFxStack(nodes=(node,)), frame_idx=0, fps=24.0)
    assert float(np.abs(live_out.astype(float) - rgb.astype(float)).mean()) > 1.0
    session.reset()
    assert len(session.strokes) == 0


# ---------------------------------------------------------------------------
# 5. Full 9-Entity Studio Portrait Digital Makeup
# ---------------------------------------------------------------------------

def test_portrait_makeup_9_entities_and_live_fx():
    rgb = np.full((360, 480, 3), (218, 178, 152), dtype=np.uint8)
    # Dark eye regions & lips so catchlight/contacts/lipstick have clear landmarks
    cv2.circle(rgb, (210, 155), 14, (55, 42, 36), -1)
    cv2.circle(rgb, (270, 155), 14, (55, 42, 36), -1)
    cv2.ellipse(rgb, (240, 225), (26, 10), 0, 0, 360, (175, 115, 115), -1)
    face = DetectedFace(
        index=0, x=155.0, y=90.0, w=170.0, h=190.0,
        right_eye=(210.0, 155.0), left_eye=(270.0, 155.0),
        nose=(240.0, 190.0), right_mouth=(215.0, 225.0), left_mouth=(265.0, 225.0),
        score=0.99,
    )
    cfg = PortraitMakeupConfig(
        lipstick=0.65, lipstick_finish='glossy', blush=0.45, eyeshadow=0.40,
        catchlight=0.70, hair_tint=0.35, eyebrow=0.55, eyeliner=0.60,
        contacts=0.65, contour=0.50, aegyo_sal=0.55, foundation=0.45,
    )
    out = apply_portrait_makeup_rgb(rgb, cfg, faces=(face,))
    assert out.shape == rgb.shape and out.dtype == np.uint8
    face_diff = float(np.abs(out[90:280, 155:325].astype(float) - rgb[90:280, 155:325].astype(float)).mean())
    corner_diff = float(np.abs(out[:25, :25].astype(float) - rgb[:25, :25].astype(float)).mean())
    assert face_diff > 2.0
    assert corner_diff < 1.0


# ---------------------------------------------------------------------------
# 6. Pro Formant Voice Changer, Musical Auto-Tune & DJ Vinyl Scratch
# ---------------------------------------------------------------------------

def test_vocal_formant_pitch_autotune_presets_and_render(tmp_path: Path):
    assert len(VOICE_FORMANT_PRESETS) == 12
    sr = 48000
    t = np.arange(4096, dtype=np.float32) / float(sr)
    sine_220 = (0.5 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    f0 = estimate_f0_autocorr(sine_220, sr)
    assert abs(f0 - 220.0) < 2.5
    assert estimate_f0_autocorr(np.zeros(2048, dtype=np.float32), sr) == 0.0

    # 448 Hz snaps to A4 = 440.0 Hz in C Major
    assert abs(snap_frequency_to_scale(448.0, 'C', 'major') - 440.0) < 0.25

    # Run all 12 studio voice presets on short stereo harmonic signal
    t_long = np.arange(int(0.35 * sr), dtype=np.float32) / float(sr)
    voice_sig = (
        0.40 * np.sin(2.0 * np.pi * 196.0 * t_long)
        + 0.20 * np.sin(2.0 * np.pi * 392.0 * t_long)
        + 0.12 * np.sin(2.0 * np.pi * 588.0 * t_long)
    ).astype(np.float32)
    stereo = np.stack([voice_sig, voice_sig], axis=-1)
    ceil_lin = float(10.0 ** (-1.0 / 20.0)) + 1e-3

    for pk, _lbl, *_ in VOICE_FORMANT_PRESETS:
        cfg = VocalFormantConfig.from_preset(pk)
        out = process_vocal_formant_pcm(stereo, sr, cfg)
        assert out.shape == stereo.shape and out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= ceil_lin

    scratched = apply_vinyl_scratch_pcm(stereo, sr, 0.85)
    assert scratched.shape == stereo.shape and np.all(np.isfinite(scratched))

    # End-to-end WAV & MP4 render
    in_wav = _make_synth_wav(tmp_path / 'voice.wav', freq_hz=230.0, dur=0.5)
    out_wav = render_vocal_formant_fx(in_wav, tmp_path / 'voice_out.wav', VocalFormantConfig.from_preset('male_to_female'))
    assert out_wav.is_file() and out_wav.stat().st_size > 4096
    in_mp4 = _make_synth_av_mp4(tmp_path / 'clip.mp4', dur=0.8)
    out_mp4 = render_vocal_formant_fx(in_mp4, tmp_path / 'clip_autotune.mp4', VocalFormantConfig.from_preset('hard_autotune'))
    assert out_mp4.is_file() and probe(out_mp4).has_video and probe(out_mp4).has_audio


# ---------------------------------------------------------------------------
# 7. UI Studio Dialog, BrushLiquefyCanvas, Command Palette & Live FX Integration
# ---------------------------------------------------------------------------

def test_pro_upgrade_studio_ui_wiring_and_live_fx_commit(qapp, tmp_path: Path):
    i18n.set_locale('zh-CN')
    src_mp4 = _make_synth_av_mp4(tmp_path / 'ui_clip.mp4', dur=1.2)
    probed = probe(src_mp4)
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        w.edit(lambda: w.editor.import_media_batch([probed]))
        clip = w.edit(lambda: w.editor.add_clip(probed.id, track=0, start=0))
        clip_id = clip.id
        w.select_clip(clip_id)
        w._select_effect_category('live_fx')

        # 1. Left Effects Live FX Gallery shows all Live FX cards (>= 10)
        assert len(LIVE_FX_KINDS) >= 10
        assert w.live_fx_gallery.count() == len(LIVE_FX_KINDS)

        # 2. Command Palette exposes all 4 new pro commands
        palette_labels = [lbl for lbl, _kw, _cb in collect_palette_actions(w)]
        assert len(palette_labels) >= 120
        assert any('去雾' in str(lbl) for lbl in palette_labels)
        assert any('画笔液化' in str(lbl) for lbl in palette_labels)
        assert any('连续解析曲线变速' in str(lbl) for lbl in palette_labels)
        assert any('共振峰变声' in str(lbl) for lbl in palette_labels)

        # 3. Open 4-tab ProUpgradeStudioDialog, test BrushLiquefyCanvas mouse stroke + Undo + Mount
        dlg = ProUpgradeStudioDialog(w, initial_tab=0)
        assert dlg.tabs.count() == 4
        dlg.col_dehaze.setValue(0.55)
        dlg._mount_color_live_fx()
        stk1 = next(c for c in w.project.clips if c.id == clip_id).live_fx_stack
        assert any(n.kind == 'pro_color_lab' for n in stk1.nodes)

        dlg.tabs.setCurrentIndex(1)
        dlg.liq_canvas.resize(480, 270)
        p0 = QPointF(160.0, 130.0)
        p1 = QPointF(260.0, 145.0)
        ev_press = QMouseEvent(QEvent.Type.MouseButtonPress, p0, p0, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        ev_rel = QMouseEvent(QEvent.Type.MouseButtonRelease, p1, p1, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        dlg.liq_canvas.mousePressEvent(ev_press)
        dlg.liq_canvas.mouseReleaseEvent(ev_rel)
        assert len(dlg._liquefy_session.strokes) == 1
        dlg._liq_undo()
        assert len(dlg._liquefy_session.strokes) == 0
        dlg._liq_redo()
        assert len(dlg._liquefy_session.strokes) == 1
        dlg._mount_liquefy_live()
        stk2 = next(c for c in w.project.clips if c.id == clip_id).live_fx_stack
        assert any(n.kind == 'brush_liquefy' for n in stk2.nodes)

        # Beat auto-curve preview tab
        dlg.tabs.setCurrentIndex(2)
        dlg._build_beat_curve_preview()
        assert dlg._custom_curve_pts is not None and len(dlg._custom_curve_pts) >= 2

        # Formant voice preset load tab
        dlg.tabs.setCurrentIndex(3)
        dlg.vf_preset.setCurrentIndex(1)
        assert abs(dlg.vf_pitch.value() - 5.5) < 0.05
        dlg.close()

        # 4. LiveFxStackStudioDialog exposes all 9 makeup entities
        fx_dlg = LiveFxStackStudioDialog(w, initial_tab=1)
        for attr in ('mk_brow', 'mk_liner', 'mk_contacts', 'mk_contour', 'mk_aegyo', 'mk_found'):
            assert hasattr(fx_dlg, attr), f'Missing {attr}'
        fx_dlg.mk_brow.setValue(0.5)
        fx_dlg.mk_contacts.setValue(0.6)
        fx_dlg.close()
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        if getattr(w, 'smart_cache_controller', None) is not None:
            w.smart_cache_controller.shutdown()
        w.close()
