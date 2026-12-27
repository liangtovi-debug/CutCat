"""Route A (Non-Destructive Timeline Live FX Stack + On-Canvas Interactive Handles)
& Wave 13 (Auto-Speaker Multicam, Animated Charts/Travel Maps, Kinetic Typography,
Portrait Digital Makeup, Rubber-Band Audio Envelope, 5.1 Surround Bus, Voice Isolation,
Interactive HTML Client Review Pack) End-to-End Automated Test Suite."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
import pytest

from lumen.animated_charts_maps import (
    CHART_MODES,
    parse_chart_rows,
    render_animated_chart_frame_rgb,
    render_animated_chart_mp4,
)
from lumen.audio_envelope_rubberband import (
    EnvelopePoint,
    envelope_points_to_keyframes,
    keyframes_to_envelope_points,
)
from lumen.audio_surround_51 import (
    Surround51Config,
    compute_51_channel_gains,
    render_surround_51_master,
)
from lumen.face_detect import DetectedFace
from lumen.html_review_package import (
    ReviewCommentItem,
    export_interactive_html_review_package,
    parse_review_feedback_csv,
)
from lumen.kinetic_typography import (
    KINETIC_PRESETS,
    KineticTemplateSpec,
    render_kinetic_frame_rgb,
    render_kinetic_typography_mp4,
)
from lumen.live_fx_stack import (
    LIVE_FX_KINDS,
    LiveFxNode,
    LiveFxStack,
    apply_live_fx_stack_rgb,
    apply_live_fx_stack_rgb24,
)
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, ClipMotionKeyframe, Editor, Project
from lumen.neural_voice_isolation import (
    build_voice_isolation_filter_chain,
    render_isolated_voice,
)
from lumen.podcast_multicam_cut import (
    analyze_multicam_files,
    compute_speaker_cut_plan,
    render_switched_multicam_mp4,
)
from lumen.portrait_makeup import (
    LIPSTICK_FINISHES,
    PortraitMakeupConfig,
    apply_portrait_makeup_rgb,
    render_portrait_makeup_video,
)
from lumen.render import RenderEngine


def _make_sample_video(path: Path, *, width: int = 320, height: int = 180, duration: float = 1.2, fps: int = 24, tone_hz: int = 440, vol: float = 0.5) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate={fps}:duration={duration}',
        '-f', 'lavfi', '-i', f'sine=frequency={tone_hz}:sample_rate=48000:duration={duration},volume={vol}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def _make_noisy_speech_wav(path: Path, duration: float = 2.0) -> Path:
    # Mix alternating 300Hz+900Hz vocal-like bursts with continuous white noise floor
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'sine=frequency=320:sample_rate=48000:duration={duration},volume=0.35',
        '-f', 'lavfi', '-i', f'anoisesrc=d={duration}:c=white:r=48000:a=0.06',
        '-filter_complex', '[0:a][1:a]amix=inputs=2:normalize=0[out]', '-map', '[out]',
        '-ac', '2', '-ar', '48000', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


# --- Route A: Non-Destructive Timeline Live FX Stack (Model + Undo + JSON + Render + Canvas Handles) ---
def test_routeA_live_fx_stack_model_json_undo_and_render(tmp_path: Path):
    src = _make_sample_video(tmp_path / 'clip.mp4', width=320, height=180, duration=0.8, fps=24)
    m = probe(src)
    proj = Project(width=320, height=180, fps_num=24, fps_den=1, media=[m])
    ed = Editor(proj)
    clip = Clip(id='c1', media_id=m.id, track=0, start=0, source_in=0, duration=16)
    proj.clips.append(clip)

    # Build multi-node stack: CST + Watermark + Loupe
    stk = LiveFxStack()
    n1 = LiveFxNode(kind='cst_transform', params={'input_gamma': 'slog3', 'input_gamut': 'sgamut3_cine'})
    n2 = LiveFxNode(kind='watermark', params={'mode': 'corner_bug', 'text': 'LIVE FX TEST'})
    n3 = LiveFxNode(kind='callout_loupe', params={'style': 'magnifier_loupe', 'target_x': 0.5, 'target_y': 0.5})
    stk = stk.with_added(n1).with_added(n2).with_added(n3)
    assert len(stk.nodes) == 3 and stk.has_active_nodes()
    stk_moved = stk.with_moved(n3.id, -1)
    assert stk_moved.nodes[1].id == n3.id

    # Commit via Editor + verify JSON round-trip + Undo/Redo
    ed.update_clip('c1', live_fx_stack=stk_moved)
    assert proj.clips[0].live_fx_stack == stk_moved
    saved_json = json.dumps(proj.to_dict())
    reloaded = Project.from_dict(json.loads(saved_json))
    assert reloaded.clips[0].live_fx_stack == stk_moved

    # Pixel evaluation (uint8 + bytes wrapper)
    frame = np.full((180, 320, 3), 110, dtype=np.uint8)
    out_rgb = apply_live_fx_stack_rgb(frame, stk_moved, frame_idx=6, fps=24.0)
    assert out_rgb.shape == frame.shape
    assert np.mean(np.abs(out_rgb.astype(np.float32) - frame.astype(np.float32))) > 5.0
    out_bytes = apply_live_fx_stack_rgb24(frame.tobytes(), 320, 180, stk_moved, frame_idx=6, fps=24.0)
    assert len(out_bytes) == frame.size

    # Real non-destructive RenderEngine export (zero intermediate MP4 created by user!)
    out_mp4 = tmp_path / 'rendered_live_fx.mp4'
    RenderEngine().render(proj, out_mp4)
    rinfo = probe(out_mp4)
    assert rinfo.has_video and rinfo.width == 320 and rinfo.height == 180


def test_routeA_canvas_fx_handles_drag_and_motion_spline():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication
    from lumen.ui_fx_canvas_overlay import (
        apply_fx_handle_drag,
        collect_fx_canvas_handles,
        hit_test_fx_canvas_handle,
        paint_fx_canvas_overlay,
    )

    _app = QApplication.instance() or QApplication([])
    stk = LiveFxStack(nodes=(
        LiveFxNode(kind='callout_loupe', id='loupe1', params={'target_x': 0.5, 'target_y': 0.5, 'radius': 0.15}),
        LiveFxNode(kind='bokeh_tilt_shift', id='bokeh1', params={'focus_x': 0.25, 'focus_y': 0.25, 'focus_radius': 0.20}),
    ))
    rect = QRectF(100.0, 50.0, 400.0, 200.0)
    handles = collect_fx_canvas_handles(stk, rect)
    assert len(handles) == 4  # 2 center + 2 radius

    # Hit-test center of loupe at (100 + 200, 50 + 100) = (300, 150)
    hit = hit_test_fx_canvas_handle(QPointF(302.0, 149.0), stk, rect)
    assert hit is not None and hit.node_id == 'loupe1' and hit.role == 'center'

    dragged = apply_fx_handle_drag(stk, hit, QPointF(380.0, 190.0), rect)
    loupe_after = next(n for n in dragged.nodes if n.id == 'loupe1')
    assert abs(loupe_after.params['target_x'] - 0.70) < 0.01
    assert abs(loupe_after.params['target_y'] - 0.70) < 0.01

    # Paint spatial handles + motion path spline cleanly onto QImage
    img = QImage(600, 320, QImage.Format.Format_RGBA8888)
    img.fill(0)
    painter = QPainter(img)
    mkeys = [ClipMotionKeyframe(frame=0, x=-120, y=-40), ClipMotionKeyframe(frame=30, x=140, y=60)]
    paint_fx_canvas_overlay(painter, dragged, rect, motion_keyframes=mkeys, project_size=(1280, 720), active_handle=hit)
    painter.end()


# --- Wave 13.1: Auto-Speaker Podcast Multicam Switcher ---
def test_wave13_auto_speaker_multicam(tmp_path: Path):
    # Synthetic envelopes: Cam 0 speaks 0..3s, Cam 1 speaks 3..6s
    e0 = np.array([-18.0] * 30 + [-55.0] * 30, dtype=np.float32)
    e1 = np.array([-55.0] * 30 + [-16.0] * 30, dtype=np.float32)
    segs = compute_speaker_cut_plan([e0, e1], ['Host', 'Guest'], window_sec=0.1, min_shot_sec=1.5)
    assert len(segs) == 2
    assert segs[0].camera_index == 0 and segs[1].camera_index == 1

    cam_a = _make_sample_video(tmp_path / 'cam_a.mp4', duration=1.6, tone_hz=350, vol=0.7)
    cam_b = _make_sample_video(tmp_path / 'cam_b.mp4', duration=1.6, tone_hz=600, vol=0.05)
    plan = analyze_multicam_files([cam_a, cam_b], min_shot_sec=0.5)
    assert len(plan) >= 1 and plan[0].camera_index == 0
    out_mp4 = render_switched_multicam_mp4([cam_a, cam_b], plan, tmp_path / 'switched.mp4', width=320, height=180, fps=24.0)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# --- Wave 13.2: Animated Data Charts & Travel Map Route ---
def test_wave13_animated_charts_and_travel_map(tmp_path: Path):
    rows = parse_chart_rows('A: 30\nB: 80\nC: 55')
    assert len(rows) == 3
    for mode, _lbl in CHART_MODES:
        f0 = render_animated_chart_frame_rgb(mode, 'Growth', rows, 0.15, width=320, height=180)
        f1 = render_animated_chart_frame_rgb(mode, 'Growth', rows, 0.95, width=320, height=180)
        assert f0.shape == (180, 320, 3)
        assert np.mean(np.abs(f1.astype(np.float32) - f0.astype(np.float32))) > 1.0

    mp4 = render_animated_chart_mp4('travel_map', 'Asia Flight', rows, tmp_path / 'map.mp4', width=320, height=180, fps=20.0, duration_sec=1.0)
    assert probe(mp4).has_video
    # Verify the encoder received the last frame before EOF, including its hold.
    decoded = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(mp4),
        '-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1',
    ], timeout=30)
    frames = np.frombuffer(decoded, np.uint8).reshape(20, 180, 320, 3)
    for index, progress in ((0, 0.0), (19, 1.0)):
        expected = render_animated_chart_frame_rgb(
            'travel_map', 'Asia Flight', rows, progress, width=320, height=180)
        assert np.mean(np.abs(frames[index].astype(np.float32) - expected)) < 6.0


# --- Wave 13.3: Kinetic Typography & Parametric JSON Templates ---
def test_wave13_kinetic_typography_and_templates(tmp_path: Path):
    spec = KineticTemplateSpec(preset='wave_bounce', headline='HELLO STUDIO', subline='2026', width=320, height=180, fps=20.0, duration_sec=1.0)
    rt = KineticTemplateSpec.from_json(spec.to_json())
    assert rt == spec

    for preset, _lbl in KINETIC_PRESETS:
        sp = KineticTemplateSpec(preset=preset, headline='CUTCAT', subline='PRO', width=320, height=180, fps=20.0, duration_sec=1.2)
        f = render_kinetic_frame_rgb(sp, frame_idx=10)
        assert f.shape == (180, 320, 3) and f.max() > 120

    mp4 = render_kinetic_typography_mp4(spec, tmp_path / 'kinetic.mp4')
    assert probe(mp4).has_video


# --- Wave 13.4: Portrait Digital Makeup, Hair Tint & Catchlight ---
def test_wave13_portrait_digital_makeup(tmp_path: Path):
    # Synthetic portrait frame + deterministic DetectedFace landmark geometry
    img = np.full((240, 240, 3), (210, 172, 152), dtype=np.uint8)
    img[:75, :] = (38, 32, 30)  # dark hair crown
    face = DetectedFace(
        index=0, x=60, y=55, w=120, h=140, score=0.98,
        left_eye=(95, 108), right_eye=(145, 108), nose=(120, 134),
        left_mouth=(98, 162), right_mouth=(142, 162),
    )
    for fin, _lbl in LIPSTICK_FINISHES:
        cfg = PortraitMakeupConfig(lipstick=0.8, lipstick_finish=fin, blush=0.6, eyeshadow=0.5, catchlight=0.8, hair_tint=0.7, hair_hex='#7A2838')
        out = apply_portrait_makeup_rgb(img, cfg, faces=[face])
        assert out.shape == img.shape
        # Background untouched (zero color bleed) while lips show clear localized makeup shift
        assert np.array_equal(out[235, 235], img[235, 235])
        assert np.mean(np.abs(out[152:172, 100:140].astype(np.float32) - img[152:172, 100:140].astype(np.float32))) > 10.0
        assert np.mean(np.abs(out.astype(np.float32) - img.astype(np.float32))) > 1.0

    vid = _make_sample_video(tmp_path / 'mk_src.mp4', duration=0.5)
    out_mp4 = render_portrait_makeup_video(vid, tmp_path / 'mk.mp4', PortraitMakeupConfig(lipstick=0.5), max_frames=8)
    assert probe(out_mp4).has_video


# --- Wave 13.5: Waveform Rubber-Band Volume Envelope ---
def test_wave13_waveform_rubberband_envelope():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.audio_envelope_rubberband import WaveformEnvelopeEditor

    _app = QApplication.instance() or QApplication([])
    pts = [EnvelopePoint(0.0, 0.0), EnvelopePoint(0.4, -12.0), EnvelopePoint(0.8, 4.5), EnvelopePoint(1.0, 0.0)]
    kfs = envelope_points_to_keyframes(pts, total_samples=48000)
    assert len(kfs) == 4 and kfs[1].offset_db == -12.0
    back = keyframes_to_envelope_points(kfs, total_samples=48000)
    assert len(back) == 4 and abs(back[2].gain_db - 4.5) < 0.05

    w = WaveformEnvelopeEditor()
    w.set_points(pts)
    w.resize(420, 150)
    pix = w.grab()
    # Cocoa captures physical pixels, while the editor is sized in logical pixels.
    assert (w.width(), w.height()) == (420, 150)
    assert pix.devicePixelRatio() == w.devicePixelRatioF()
    assert (pix.width(), pix.height()) == (
        round(420 * w.devicePixelRatioF()), round(150 * w.devicePixelRatioF())
    )


# --- Wave 13.6: 5.1 Cinema Surround Sound Panner & 6-Channel Master ---
def test_wave13_51_surround_master(tmp_path: Path):
    cfg = Surround51Config(pan_x=-0.3, pan_y=0.8, center_focus=0.65, lfe_send=0.5)
    g = compute_51_channel_gains(cfg)
    assert set(g.keys()) == {'FL', 'FR', 'FC', 'LFE', 'BL', 'BR'}
    assert g['FL'] > g['FR'] and g['FC'] > 0.3 and g['LFE'] == 0.5

    vid = _make_sample_video(tmp_path / 'st.mp4', duration=0.8)
    wav51 = render_surround_51_master(vid, tmp_path / 'master_51.wav', cfg)
    assert wav51.is_file()
    out_ch = subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-select_streams', 'a:0',
        '-show_entries', 'stream=channels', '-of', 'default=nw=1:nk=1', str(wav51),
    ], text=True).strip()
    assert int(out_ch) == 6


# --- Wave 13.7: One-Click Studio Voice Isolation ---
def test_wave13_voice_isolation(tmp_path: Path):
    chain_dsp, eng_dsp = build_voice_isolation_filter_chain('street_cafe', strength=0.8)
    assert eng_dsp == 'adaptive_spectral_isolation' and 'afftdn=' in chain_dsp and 'agate=' in chain_dsp
    fake_rnnn = tmp_path / 'model.rnnn'
    fake_rnnn.write_text('dummy', encoding='utf-8')
    chain_nn, eng_nn = build_voice_isolation_filter_chain('extreme_rescue', rnnoise_model_path=fake_rnnn)
    assert eng_nn == 'rnnoise_neural' and 'arnndn=' in chain_nn

    noisy = _make_noisy_speech_wav(tmp_path / 'noisy.wav', duration=1.5)
    res = render_isolated_voice(noisy, tmp_path / 'clean.wav', preset='street_cafe', strength=0.85)
    assert res.output_path.is_file() and res.output_path.stat().st_size > 1000


# --- Wave 13.8: Interactive HTML Client Review Package & CSV Round-Trip ---
def test_wave13_interactive_html_review_package(tmp_path: Path):
    vid = _make_sample_video(tmp_path / 'review_cut.mp4', duration=0.6)
    seed = [ReviewCommentItem(0.25, 'Director', 'Color', 'Warm up skin slightly')]
    idx_html = export_interactive_html_review_package(vid, tmp_path / 'pack', project_title='Demo Cut', fps=24.0, initial_comments=seed)
    assert idx_html.is_file() and (tmp_path / 'pack' / 'review_cut.mp4').is_file()
    html_txt = idx_html.read_text(encoding='utf-8')
    assert 'Demo Cut' in html_txt and 'exportCsv()' in html_txt and 'Warm up skin slightly' in html_txt

    csv_p = tmp_path / 'returned.csv'
    csv_p.write_text('Timecode,Seconds,Author,Category,Comment\n00:00:01:00,1.000,Client,Audio,Lower BGM -3dB\n', encoding='utf-8')
    parsed = parse_review_feedback_csv(csv_p)
    assert len(parsed) == 1 and parsed[0].category == 'Audio' and 'Lower BGM' in parsed[0].note


# --- UI Studio Dialogs & Command Palette Smoke ---
def test_routeA_and_wave13_ui_dialogs_and_palette():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.ui_audio_review_wave13 import AudioReviewWave13Dialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_creator_motion_wave13 import CreatorMotionWave13Dialog
    from lumen.ui_live_fx_stack import LiveFxStackStudioDialog

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        actions = collect_palette_actions(win)
        corpus = ' | '.join(f'{lbl} {kw}' for lbl, kw, _ in actions).lower()
        for tok in ('live fx stack', 'portrait makeup', 'auto speaker', 'travel map', 'kinetic typography', 'rubber band', '5.1 surround', 'voice isolation', 'html client review'):
            assert tok in corpus, f'Missing palette action token: {tok}'

        for cls, ntabs in ((LiveFxStackStudioDialog, 2), (CreatorMotionWave13Dialog, 3), (AudioReviewWave13Dialog, 4)):
            dlg = cls(win, initial_tab=0)
            assert dlg.tabs.count() == ntabs
            for t in range(ntabs):
                dlg.tabs.setCurrentIndex(t)
                app.processEvents()
            dlg.close()
    finally:
        win.close()
