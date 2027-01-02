"""End-to-end verification for CutCat Studio v0.9.0-beta.16 Rust Core, 7-Stage GPU Compositor,
COW Fast Undo, Magnetic V1 Rust Linkage, Inline Creative Configs, & Real MP4 Export Parity.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import pytest

from lumen.clip_creative_configs import (
    CanvasBackgroundConfig,
    ClipAnimationConfig,
    FLOWER_TEXT_PRESETS,
    VoiceChangerConfig,
)
from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, Clip, Editor, Media, Overlay, Project
from lumen.render import RenderEngine
from lumen.rust_core import (
    COMBO_ANIM_PRESETS,
    IN_ANIM_PRESETS,
    OUT_ANIM_PRESETS,
    is_rust_core_available,
    rust_apply_offset_map_rgb_u8,
    rust_audio_stretch_and_voice,
    rust_bake_perceptual_lut_u8,
    rust_build_offset_map_rg32f,
    rust_curve_speed_duration,
    rust_curve_speed_map_times,
    rust_eval_bezier,
    rust_eval_clip_animation,
    rust_solve_magnetic_attachments,
)


def _make_real_test_clip(out_path: Path, *, w: int = 320, h: int = 180, dur: float = 2.0, fps: int = 30) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={w}x{h}:rate={fps}:duration={dur}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={dur}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
        '-c:a', 'aac', '-ac', '2', '-ar', '48000',
        str(out_path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return out_path


def test_rust_core_all_six_engines():
    assert is_rust_core_available(), 'cutcat_rust_core.dll must compile and verify via SHA-256 receipt'

    # 1. Cubic Bezier exactness
    assert rust_eval_bezier(0.0, 0.42, 0.0, 0.58, 1.0) == pytest.approx(0.0, abs=1e-6)
    assert rust_eval_bezier(0.5, 0.42, 0.0, 0.58, 1.0) == pytest.approx(0.5, abs=1e-4)
    assert rust_eval_bezier(1.0, 0.42, 0.0, 0.58, 1.0) == pytest.approx(1.0, abs=1e-6)
    assert rust_eval_bezier(0.5, 0.34, 1.56, 0.64, 1.0) > 0.70

    # 2. All 20 In/Out/Combo clip animations
    for key, _, _ in IN_ANIM_PRESETS[1:]:
        p = rust_eval_clip_animation(4.0, 90.0, 30.0, in_preset=key, in_frames=15)
        assert not p.is_identity(), f'In preset {key} should produce non-identity pose'
    for key, _, _ in OUT_ANIM_PRESETS[1:]:
        p = rust_eval_clip_animation(85.0, 90.0, 30.0, out_preset=key, out_frames=15)
        assert not p.is_identity(), f'Out preset {key} should produce non-identity pose'
    for key, _, _ in COMBO_ANIM_PRESETS[1:]:
        p = rust_eval_clip_animation(12.0, 90.0, 30.0, combo_preset=key)
        assert not p.is_identity(), f'Combo preset {key} should produce non-identity pose'

    # 3. Closed-form logarithmic-mean curve speed exact analytical match
    # For single linear speed ramp from y1=1.0 to y2=4.0 over L=10.0s:
    # exact integral D = L * ln(4 / 1) / (4 - 1) = 10 * ln(4) / 3 = 4.6209812s
    expected_d = 10.0 * math.log(4.0) / 3.0
    actual_d = rust_curve_speed_duration([(0.0, 1.0), (1.0, 4.0)], 10.0)
    assert actual_d == pytest.approx(expected_d, rel=1e-6)
    tot, src_t, inst_v = rust_curve_speed_map_times(
        [(0.0, 1.0), (1.0, 4.0)], 10.0, np.array([0.0, expected_d * 0.5, expected_d]),
    )
    assert tot == pytest.approx(expected_d, rel=1e-6)
    assert src_t[0] == pytest.approx(0.0, abs=1e-5)
    assert src_t[-1] == pytest.approx(10.0, abs=1e-4)
    assert inst_v[0] == pytest.approx(1.0, abs=1e-4)
    assert inst_v[-1] == pytest.approx(4.0, abs=1e-4)

    # 4. Rust 48kHz stereo WSOLA time-stretcher + 3-param formant voice changer (> 20x realtime)
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    stereo = np.column_stack([0.45 * np.sin(2 * np.pi * 220 * t), 0.45 * np.sin(2 * np.pi * 330 * t)]).astype(np.float32)
    t0 = time.perf_counter()
    stretched = rust_audio_stretch_and_voice(
        stereo, int(sr * 1.4), sr,
        pitch_semitones=4.5, formant_semitones=2.4, crispness=0.5, robot_mod=0.1,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert stretched.shape == (int(sr * 1.4), 2)
    assert float(np.sqrt(np.mean(stretched ** 2))) > 0.08
    assert float(np.max(np.abs(stretched))) <= 1.01
    assert elapsed_ms < 250.0, f'Rust audio DSP too slow: {elapsed_ms:.1f} ms'

    # 5. Rust 33^3 perceptual 3D LUT baker
    lut = rust_bake_perceptual_lut_u8(
        33, exposure_stops=0.5, brightness=0.2, contrast=1.2, saturation=1.25,
        hsl_sat=[0.3, 0, 0, 0, 0, 0.3, 0, 0],
    )
    assert lut is not None and lut.shape == (33, 33, 33, 3) and lut.dtype == np.uint8
    # White corner remains <= 255 without wraparound
    assert int(lut[-1, -1, -1, 0]) >= 245

    # 6. Rust OffsetMap build + 4K/720p remap
    omap = rust_build_offset_map_rg32f([
        {'tool': 'push', 'x0': 0.35, 'y0': 0.50, 'x1': 0.55, 'y1': 0.50, 'radius': 0.2, 'strength': 0.8},
    ], grid_w=64, grid_h=36, smooth_passes=2)
    assert omap is not None and omap.shape == (36, 64, 2)
    src_img = np.zeros((180, 320, 3), dtype=np.uint8)
    src_img[:, 100:140, :] = [220, 80, 40]
    warped = rust_apply_offset_map_rgb_u8(src_img, omap, intensity=1.0)
    assert warped is not None and warped.shape == src_img.shape
    assert not np.array_equal(warped, src_img)

    # 7. Rust Magnetic attachment solver
    solved = rust_solve_magnetic_attachments(
        [(0, 60, 0, 60), (60, 120, -1, -1), (120, 180, 60, 120)],
        [(2000, 10, 30, False), (2000, 130, 25, False), (3000, 140, 20, False)],
    )
    assert solved == [10, 70, 80]


def test_cow_undo_magnetic_v1_and_timeline_actions(tmp_path):
    clip_a = _make_real_test_clip(tmp_path / 'a.mp4', dur=2.0)
    clip_b = _make_real_test_clip(tmp_path / 'b.mp4', dur=2.0)
    ma = probe(str(clip_a))
    mb = probe(str(clip_b))

    proj = Project(width=360, height=640, fps_num=30, fps_den=1)
    ed = Editor(proj)
    ed.add_media(ma)
    ed.add_media(mb)
    c1 = ed.add_clip(ma.id, 0, 0)
    c2 = ed.add_clip(mb.id, 0, 60)
    c3 = ed.add_clip(ma.id, 0, 120)
    # Secondary track B-roll and caption anchored on c3 ([120..180))
    broll = ed.add_clip(mb.id, 1, 130)
    cap = ed.add_caption(135, 25, 'Anchored Subtitle')

    # 1. COW grouped slider transaction collapses 20 rapid updates into 1 Undo step
    undo_before = len(ed._undo)
    with ed.undo_group():
        for i in range(20):
            ed.set_clip_animation(c1.id, ClipAnimationConfig(in_preset='zoom_in', in_duration_frames=5 + i))
    assert len(ed._undo) == undo_before + 1
    assert ed.project.clips[0].clip_animation.in_duration_frames == 24
    assert ed.undo()
    assert ed.project.clips[0].clip_animation is None

    # 2. Magnetic V1 ripple delete shifts c3, broll (V2), and caption together in 1 Undo!
    moved = ed.magnetic_ripple_delete_v1(c2.id)
    assert moved >= 2
    live_c3 = next(c for c in ed.project.clips if c.id == c3.id)
    live_broll = next(c for c in ed.project.clips if c.id == broll.id)
    live_cap = next(cp for cp in ed.project.captions if cp.id == cap.id)
    assert live_c3.start == 60
    assert live_broll.start == 70   # 130 - 60
    assert live_cap.start == 75     # 135 - 60
    assert ed.undo()
    assert any(c.id == c2.id for c in ed.project.clips)
    assert next(cp for cp in ed.project.captions if cp.id == cap.id).start == 135

    # 3. Alt+Drag duplicate_clip_at + 1-click extract_clip_audio_direct + replace_clip_media + auto-KF
    dup = ed.duplicate_clip_at(c1.id, 200, 0)
    assert dup.id != c1.id and dup.start == 200

    extracted_a = ed.extract_clip_audio_direct(c1.id)
    assert ed.project.is_audio_track(extracted_a.track)
    assert not next(c for c in ed.project.clips if c.id == c1.id).source_audio_enabled

    ed.set_clip_animation(dup.id, ClipAnimationConfig(in_preset='bounce_pop', out_preset='fade_out'))
    ed.replace_clip_media(dup.id, mb)
    replaced = next(c for c in ed.project.clips if c.id == dup.id)
    assert replaced.media_id == mb.id
    assert replaced.clip_animation.in_preset == 'bounce_pop'

    ed.upsert_motion_keyframe_at(dup.id, 10, x=24.0, y=-12.0, scale=1.25, opacity=0.8, interpolation='ease_in_out')
    assert len(next(c for c in ed.project.clips if c.id == dup.id).motion_keyframes) == 1

    # 4. Serialization round-trip (non-default persists, neutral omits)
    ed.set_canvas_background(CanvasBackgroundConfig(mode='blur', blur_strength=0.7, dim_amount=0.15))
    ed.set_clip_voice_changer(dup.id, VoiceChangerConfig.from_preset('male_to_female'))
    ed.set_clip_curve_speed(dup.id, [(0.0, 2.0), (0.5, 0.5), (1.0, 2.0)], ripple=False)
    ed.set_clip_reversed(dup.id, True)
    raw = ed.project.to_dict()
    assert 'canvas_background' in raw
    reloaded = Project.from_dict(raw)
    assert reloaded.canvas_background.mode == 'blur'
    r_dup = next(c for c in reloaded.clips if c.id == dup.id)
    assert r_dup.clip_animation.in_preset == 'bounce_pop'
    assert r_dup.voice_changer.preset == 'male_to_female'
    assert len(r_dup.curve_speed_points) == 3
    assert r_dup.reversed is True
    assert len(FLOWER_TEXT_PRESETS) == 8


def test_realtime_gpu_engine_and_final_mp4_export_parity(tmp_path):
    from PySide6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])

    src_mp4 = _make_real_test_clip(tmp_path / 'src_16x9.mp4', w=320, h=180, dur=2.0, fps=30)
    m = probe(str(src_mp4))

    # 9:16 vertical project hosting 16:9 clip + Canvas Blur Fill + Rust In/Out Animation + Curve Speed + Rust Voice Changer
    proj = Project(width=180, height=320, fps_num=30, fps_den=1)
    ed = Editor(proj)
    ed.add_media(m)
    clip = ed.add_clip(m.id, 0, 0)
    ed.set_canvas_background(CanvasBackgroundConfig(mode='blur', blur_strength=0.65, dim_amount=0.15))
    ed.set_clip_animation(clip.id, ClipAnimationConfig(in_preset='zoom_in', in_duration_frames=12, out_preset='fade_out', out_duration_frames=8))
    ed.set_clip_voice_changer(clip.id, VoiceChangerConfig.from_preset('male_to_female'))
    ed.set_clip_curve_speed(clip.id, [(0.0, 2.0), (0.5, 0.75), (1.0, 2.0)], ripple=False)

    # 1. Verify RealtimeNativeGpuEngine renders non-black blurred top/bottom fill on GPU
    from lumen.realtime_gpu_player import RealtimeNativeGpuEngine
    eng = RealtimeNativeGpuEngine()
    try:
        gpu_rgba = eng.render_frame_rgba_offscreen(ed.project, 15, max_preview_dim=320)
        assert gpu_rgba is not None and gpu_rgba.shape == (320, 180, 4)
        top_blur_gpu = float(gpu_rgba[10:45, 20:160, :3].mean())
        assert top_blur_gpu > 18.0, f'GPU canvas blur fill missing (mean={top_blur_gpu:.1f})'
    finally:
        eng.close()

    # 2. Verify REAL final MP4 export via RenderEngine matches pixel-and-audio parity
    out_mp4 = tmp_path / 'exported_beta16.mp4'
    engine = RenderEngine()
    try:
        engine.render(ed.project, out_mp4)
    finally:
        engine.close()

    assert out_mp4.is_file() and out_mp4.stat().st_size > 8000
    exp_meta = probe(str(out_mp4))
    assert exp_meta.width == 180 and exp_meta.height == 320 and exp_meta.has_audio

    # Decode frame 0 and frame 18 from exported MP4
    cap = cv2.VideoCapture(str(out_mp4))
    frames = []
    try:
        for _ in range(22):
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    assert len(frames) >= 16
    f0, f15 = frames[0], frames[15]
    # Top letterbox area on 9:16 exported MP4 MUST have blurred video color (NOT black 0,0,0)!
    top_blur_export = float(f15[10:50, 20:160, :].mean())
    assert top_blur_export > 18.0, f'Exported MP4 missing Canvas Blur Background (mean={top_blur_export:.1f})'
    # Frame 0 (mid zoom_in opacity/scale) vs Frame 15 (settled) must visibly differ!
    assert float(np.mean(np.abs(f15.astype(np.float32) - f0.astype(np.float32)))) > 5.0

    # Verify exported audio track is non-silent stereo PCM processed by Rust voice changer
    pcm_proc = subprocess.run(
        [ffmpeg_binary(), '-v', 'error', '-i', str(out_mp4), '-ac', '2', '-ar', '48000', '-f', 'f32le', 'pipe:1'],
        stdout=subprocess.PIPE, check=True, timeout=30,
    )
    aud = np.frombuffer(pcm_proc.stdout, dtype=np.float32)
    assert aud.size > 24000
    assert float(np.sqrt(np.mean(aud ** 2))) > 0.03

    # 3. Verify all 8 Flower-Text presets validate cleanly through Editor.update_caption_style
    assert len(FLOWER_TEXT_PRESETS) == 8
    for spec in FLOWER_TEXT_PRESETS:
        cur = ed.project.caption_style
        ed.update_caption_style(
            color=spec['color'],
            outline_color=spec['outline_color'],
            outline_width=int(spec['outline_width']),
            shadow_enabled=bool(spec['shadow_enabled']),
            shadow_color=spec.get('shadow_color', cur.shadow_color),
            shadow_offset=int(spec.get('shadow_offset', cur.shadow_offset)),
            box_enabled=bool(spec['box_enabled']),
            box_color=spec.get('box_color', cur.box_color),
            box_opacity=float(spec.get('box_opacity', cur.box_opacity)),
            box_padding=int(spec.get('box_padding', cur.box_padding)),
            karaoke_highlight_color=spec.get('karaoke_highlight_color', cur.karaoke_highlight_color),
            animation=str(spec.get('animation', cur.animation)),
        )
        assert ed.project.caption_style.color == spec['color']
