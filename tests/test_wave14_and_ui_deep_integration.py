"""Wave 14 & Deep Main-UI Integration Test Suite:
Live FX Node Keyframes, Timeline Envelope/Badge Painting, Tracked Object/Watermark Remover,
Beat-Reactive Music VFX, CinemaDNG 16-bit RAW Develop, Bidirectional Optical-Flow Slow-Mo,
Dialogue Word-Patch Seamless Replacer & 12 Curated Offline Project Templates."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest

from lumen.audio_gain import AudioGainKeyframe
from lumen.beat_reactive_vfx import (
    BEAT_VFX_STYLES,
    BeatVfxConfig,
    apply_beat_vfx_frame_rgb,
    beat_impulse_at,
    detect_audio_beat_times,
    render_beat_reactive_video,
)
from lumen.live_fx_stack import (
    LiveFxNode,
    LiveFxStack,
    apply_live_fx_stack_rgb,
    evaluate_node_params,
)
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.project_templates_hub import (
    CURATED_PROJECT_TEMPLATES,
    ProjectTemplateBlueprint,
    apply_template_to_project,
    get_template_by_id,
)
from lumen.raw_cinema_dng import (
    CinemaRawDevelopConfig,
    decode_raw_frame_linear,
    develop_linear_raw_to_rgb8,
    render_raw_sequence_to_mp4,
)
from lumen.super_slowmo_engine import (
    compute_bidirectional_flow,
    interpolate_frame_pair_optical_flow,
    render_super_slowmo_video,
)
from lumen.video_object_remover import (
    ObjectRemoveConfig,
    remove_object_frame_rgb,
    render_object_removed_video,
)
from lumen.voice_patch_replace import (
    render_dialogue_word_patch,
    splice_dialogue_patch_pcm,
)


def _make_sample_video(path: Path, *, width: int = 240, height: int = 136, duration: float = 0.8, fps: int = 24) -> Path:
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


def _make_pulsed_beat_wav(path: Path, duration: float = 2.0) -> Path:
    import wave
    sr = 48000
    n = int(sr * duration)
    sig = np.zeros(n, dtype=np.float32)
    for bt in (0.3, 0.8, 1.3, 1.8):
        i0 = int(bt * sr)
        i1 = min(n, i0 + int(0.08 * sr))
        t = np.arange(i1 - i0, dtype=np.float32) / sr
        sig[i0:i1] = np.sin(2.0 * np.pi * 120.0 * t) * np.exp(-t * 25.0) * 0.85
    pcm = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(np.stack([pcm, pcm], axis=-1).tobytes())
    return path


# 1. Live FX Per-Node Keyframe Interpolation (Rack Focus / Moving Loupe / Ramp Shake)
def test_live_fx_node_keyframes_interpolation_and_roundtrip():
    node = LiveFxNode(
        kind='callout_loupe',
        params={'target_x': 0.2, 'target_y': 0.5, 'zoom_factor': 2.0},
        keyframes=(
            {'frame': 0, 'params': {'target_x': 0.2, 'zoom_factor': 2.0}, 'easing': 'linear'},
            {'frame': 40, 'params': {'target_x': 0.8, 'zoom_factor': 4.0}, 'easing': 'ease_in_out'},
        ),
    )
    p0 = evaluate_node_params(node, 0)
    p_mid = evaluate_node_params(node, 20)
    p_end = evaluate_node_params(node, 40)
    assert abs(p0['target_x'] - 0.2) < 1e-4
    assert abs(p_mid['target_x'] - 0.5) < 0.02 and abs(p_mid['zoom_factor'] - 3.0) < 0.05
    assert abs(p_end['target_x'] - 0.8) < 1e-4

    rt = LiveFxNode.from_dict(node.to_dict())
    assert rt == node

    # Confirm frame 0 vs frame 40 visibly move the loupe across the canvas
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (300, 160), (90, 140, 220), -1)
    stk = LiveFxStack(nodes=(node,))
    f0 = apply_live_fx_stack_rgb(img, stk, frame_idx=2, fps=24.0)
    f40 = apply_live_fx_stack_rgb(img, stk, frame_idx=40, fps=24.0)
    assert np.mean(np.abs(f40.astype(np.float32) - f0.astype(np.float32))) > 2.0


# 2. Tracked Video Object / Watermark / Passerby Remover
def test_wave14_video_object_remover_static_and_tracked(tmp_path: Path):
    img = np.full((180, 320, 3), (60, 120, 180), dtype=np.uint8)
    # Paint bright white watermark stamp in bottom-right corner
    cv2.rectangle(img, (250, 145), (308, 170), (255, 255, 255), -1)
    cfg = ObjectRemoveConfig(mode='static_watermark', method='telea', box_x=0.77, box_y=0.79, box_w=0.20, box_h=0.16)
    cleaned = remove_object_frame_rgb(img, cfg)
    # Bright white stamp should be gone and restored close to background color
    patch_after = cleaned[150:166, 256:300]
    assert float(patch_after.mean()) < 160.0

    vid = _make_sample_video(tmp_path / 'wm_vid.mp4', duration=0.5)
    out_mp4 = render_object_removed_video(vid, tmp_path / 'cleaned.mp4', ObjectRemoveConfig(mode='tracked_moving', method='temporal_hybrid'), max_frames=10)
    info = probe(out_mp4)
    assert info.has_video and info.has_audio


# 3. Audio Beat-Driven Dynamic Video VFX
def test_wave14_beat_reactive_vfx(tmp_path: Path):
    wav = _make_pulsed_beat_wav(tmp_path / 'beats.wav', duration=2.0)
    beats = detect_audio_beat_times(wav, sensitivity=0.7, min_beat_gap_sec=0.25)
    assert len(beats) >= 3
    assert beat_impulse_at(beats[0] + 0.01, beats) > 0.7
    assert beat_impulse_at(beats[0] + 0.90, [beats[0]]) < 0.05

    img = np.full((180, 320, 3), (80, 100, 140), dtype=np.uint8)
    for gx in range(0, 320, 20):
        cv2.line(img, (gx, 0), (gx, 179), (200, 220, 255), 2)
    cv2.circle(img, (160, 90), 40, (220, 180, 90), -1)
    for style, _lbl in BEAT_VFX_STYLES:
        out = apply_beat_vfx_frame_rgb(img, 0.9, BeatVfxConfig(style=style, intensity=0.8), frame_idx=5)
        assert out.shape == img.shape
        assert np.mean(np.abs(out.astype(np.float32) - img.astype(np.float32))) > 2.0

    vid = _make_sample_video(tmp_path / 'src.mp4', duration=0.8)
    saved, found_beats = render_beat_reactive_video(vid, tmp_path / 'beat.mp4', BeatVfxConfig(style='combo_amv'), audio_source=wav, max_frames=16)
    assert probe(saved).has_video and len(found_beats) >= 3


# 4. CinemaDNG / 16-bit Linear RAW Sequence Decoder & Metadata Colorist
def test_wave14_cinema_dng_raw_develop_and_sequence(tmp_path: Path):
    raw_dir = tmp_path / 'raw_seq'
    raw_dir.mkdir()
    # Create 4 genuine 16-bit single-channel Bayer CFA TIFF frames + verify demosaic & develop
    for i in range(4):
        cfa = np.full((120, 160), 18000 + i * 1500, dtype=np.uint16)
        cfa[30:90, 40:120] = 42000
        cv2.imwrite(str(raw_dir / f'A001_{i:04d}.tiff'), cfa)

    lin = decode_raw_frame_linear(raw_dir / 'A001_0000.tiff', bayer_pattern='rggb')
    assert lin.shape == (120, 160, 3) and lin.dtype == np.float32

    cool = develop_linear_raw_to_rgb8(lin, CinemaRawDevelopConfig(exposure_ev=0.0, kelvin=3200.0, color_science='filmic_709'))
    warm = develop_linear_raw_to_rgb8(lin, CinemaRawDevelopConfig(exposure_ev=0.8, kelvin=8200.0, color_science='filmic_709'))
    assert warm[:, :, 0].mean() > cool[:, :, 0].mean()  # warmer Kelvin + higher EV increases red & brightness

    log_out = develop_linear_raw_to_rgb8(lin, CinemaRawDevelopConfig(color_science='log_flat'))
    assert log_out.shape == (120, 160, 3)

    mp4, n_written = render_raw_sequence_to_mp4(raw_dir, tmp_path / 'developed.mp4', CinemaRawDevelopConfig(), fps=24.0)
    assert n_written == 4 and probe(mp4).has_video


# 5. Bidirectional Optical-Flow Super Slow-Motion Engine
def test_wave14_optical_flow_super_slowmo(tmp_path: Path):
    f0 = np.zeros((120, 160, 3), dtype=np.uint8)
    f1 = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.circle(f0, (45, 60), 18, (240, 200, 120), -1)
    cv2.circle(f1, (65, 60), 18, (240, 200, 120), -1)
    fwd, bwd = compute_bidirectional_flow(f0, f1)
    mid = interpolate_frame_pair_optical_flow(f0, f1, 0.5, flow_fwd=fwd, flow_bwd=bwd)
    assert mid.shape == f0.shape and mid[60, 55].sum() > 80  # object warped cleanly to midpoint x=55

    vid = _make_sample_video(tmp_path / 'fast.mp4', width=160, height=96, duration=0.4, fps=24)
    res = render_super_slowmo_video(vid, tmp_path / 'slow2x.mp4', slow_factor=2, preserve_audio=True, max_source_frames=8)
    assert res.output_frames >= res.source_frames * 2 - 1
    assert probe(res.output_mp4).has_video


# 6. Dialogue Word-Patch Seamless Replacer
def test_wave14_dialogue_word_patch_seamless(tmp_path: Path):
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    base = np.stack([np.sin(2 * np.pi * 300 * t) * 0.35, np.sin(2 * np.pi * 300 * t) * 0.35], axis=-1).astype(np.float32)
    tp = np.arange(int(sr * 0.5), dtype=np.float32) / sr
    quiet_patch = np.stack([np.sin(2 * np.pi * 520 * tp) * 0.08, np.sin(2 * np.pi * 520 * tp) * 0.08], axis=-1).astype(np.float32)
    out, gain_db, room_db = splice_dialogue_patch_pcm(base, quiet_patch, start_sec=0.5, end_sec=1.0, sr=sr)
    assert out.shape == base.shape
    assert gain_db > 6.0  # boosted quiet patch to match original speaker loudness!

    base_mp4 = _make_sample_video(tmp_path / 'talk.mp4', duration=1.5)
    patch_wav = _make_pulsed_beat_wav(tmp_path / 'fix.wav', duration=0.4)
    res = render_dialogue_word_patch(base_mp4, patch_wav, tmp_path / 'talk_fixed.mp4', start_sec=0.4, end_sec=0.9)
    assert res.output_path.is_file() and probe(res.output_path).has_video and probe(res.output_path).has_audio


# 7. Curated Offline Project Template Hub (12 Production Blueprints)
def test_wave14_curated_project_templates_hub(tmp_path: Path):
    assert len(CURATED_PROJECT_TEMPLATES) == 12
    tpl = get_template_by_id('cinema_trailer_239')
    rt = ProjectTemplateBlueprint.from_json(tpl.to_json())
    assert rt == tpl

    src = _make_sample_video(tmp_path / 'tclip.mp4', duration=0.5)
    m = probe(src)
    proj = Project(width=1280, height=720, fps_num=30, fps_den=1, media=[m])
    proj.clips.append(Clip(id='vc1', media_id=m.id, track=0, start=0, source_in=0, duration=12))
    ed = Editor(proj)
    n_upd = apply_template_to_project(ed, tpl)
    assert n_upd == 1
    assert proj.width == 2560 and proj.height == 1080 and proj.fps_num == 24
    assert proj.clips[0].live_fx_stack is not None and proj.clips[0].live_fx_stack.has_active_nodes()


# 8. Wave 14 UI Lab + MainWindow Timeline Rubber-Band & FX Badge + Inline Buttons Smoke
def test_wave14_ui_lab_and_main_window_deep_integration(tmp_path: Path):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_wave14_pro_lab import Wave14ProLabDialog

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        # Verify inline inspector quick buttons exist
        assert hasattr(win, 'inline_live_fx_button') and hasattr(win, 'inline_cst_button')

        # Add a clip with LiveFxStack + AudioGainKeyframes and paint TimelineWidget cleanly!
        src = _make_sample_video(tmp_path / 'tl.mp4', duration=0.8)
        m = probe(src)
        win.editor.add_media(m)
        c_vid = Clip(
            id='v_fx', media_id=m.id, track=0, start=0, source_in=0, duration=18,
            live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='cst_transform'),)),
        )
        c_aud = Clip(
            id='a_env', media_id=m.id, track=1, start=0, source_in=0, duration=18,
            audio_gain_keyframes=[AudioGainKeyframe(0, 0.0), AudioGainKeyframe(12000, -9.0), AudioGainKeyframe(24000, 3.0)],
        )
        win.project.clips.extend([c_vid, c_aud])
        win.timeline.repaint()
        app.processEvents()

        # Verify command palette entries
        corpus = ' | '.join(f'{lbl} {kw}' for lbl, kw, _ in collect_palette_actions(win)).lower()
        for tok in ('object remove', 'beat reactive', 'cinemadng', 'super slow motion', 'project template hub'):
            assert tok in corpus, f'Missing Wave 14 palette token: {tok}'

        # Open Wave 14 Pro Lab and visit all 5 tabs
        dlg = Wave14ProLabDialog(win, initial_tab=0)
        assert dlg.tabs.count() == 5
        for i in range(5):
            dlg.tabs.setCurrentIndex(i)
            app.processEvents()
        dlg.close()
    finally:
        win.close()
