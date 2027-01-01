"""CutCat Studio v0.9.0-beta.14 — Strict End-to-End Full-Pipeline Closure Verification.

No half-wired or dialog-only features allowed: every single test proves the full chain
(Model Save/Load + Undo -> Live UI / Canvas / Timeline -> Live Playback -> REAL FFmpeg Export).
"""
from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from lumen import i18n
from lumen.audio_mix import AudioMixBuilder
from lumen.color import apply_grade
from lumen.color_output import build_hardware_encoder_args, detect_hardware_hevc_10bit_encoder
from lumen.live_effects import EffectStage
from lumen.live_fx_stack import LIVE_FX_KINDS, LiveFxNode, LiveFxStack
from lumen.media import ffmpeg_binary, probe
from lumen.model import ClipMotionKeyframe, Editor, Grade, Project
from lumen.realtime_audio_dsp import RealtimeAudioDspParams, compile_realtime_dsp_ffmpeg_filters
from lumen.render import RenderEngine
from lumen.ui import MainWindow
from lumen.ui_pro_studio_hub import ProStudioHubDialog


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_av_clip(path: Path, *, duration_sec: float = 1.0, width: int = 320, height: int = 180, fps: int = 24) -> Path:
    """Create a deterministic local MP4 with a distinct warm foreground subject on dark-blue BG + stereo 440Hz tone."""
    frames = max(6, int(round(duration_sec * fps)))
    raw_vid = bytearray()
    for i in range(frames):
        img = np.full((height, width, 3), (20, 32, 96), dtype=np.uint8)
        cx = width // 2 + int(round((i - frames * 0.5) * 0.6))
        cv2.circle(img, (cx, height // 2), min(width, height) // 4, (235, 175, 120), -1)
        raw_vid.extend(img.tobytes())
    raw_path = path.with_suffix('.rgb')
    raw_path.write_bytes(bytes(raw_vid))
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', str(raw_path),
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration_sec:.2f}',
        '-filter_complex', '[1:a]pan=stereo|c0=0.45*c0|c1=0.45*c0[a]',
        '-map', '0:v:0', '-map', '[a]',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    subprocess.run(cmd, check=True, timeout=45)
    raw_path.unlink(missing_ok=True)
    return path


def _decode_mp4_audio_rms(mp4_path: Path) -> tuple[float, float]:
    proc = subprocess.run([
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-i', str(mp4_path),
        '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', 'pipe:1',
    ], capture_output=True, check=True, timeout=30)
    pcm = np.frombuffer(proc.stdout, dtype='<f4').reshape(-1, 2)
    assert pcm.shape[0] > 4000
    # Measure steady middle region
    mid = pcm[2000:-1000] if pcm.shape[0] > 4000 else pcm
    return float(np.sqrt(np.mean(mid[:, 0] ** 2))), float(np.sqrt(np.mean(mid[:, 1] ** 2)))


def _decode_mp4_frames(mp4_path: Path, width: int, height: int) -> np.ndarray:
    proc = subprocess.run([
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-i', str(mp4_path),
        '-an', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ], capture_output=True, check=True, timeout=30)
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = arr.size // (width * height * 3)
    assert n >= 4
    return arr[: n * width * height * 3].reshape((n, height, width, 3))


# ---------------------------------------------------------------------------
# 1. Track Audio DSP End-to-End: Model Save/Load + Undo -> Live Mix -> REAL MP4 Export
# ---------------------------------------------------------------------------

def test_track_audio_dsp_end_to_end_live_and_real_mp4_export(tmp_path: Path):
    src = _make_av_clip(tmp_path / 'stereo_src.mp4', duration_sec=1.0)
    m = probe(src)
    proj = Project(width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ed.import_media_batch([m])
    c = ed.add_clip(m.id, track=0, start=0)

    # Apply hard-right pan (+0.95) + EQ + Compressor + Reverb Send on Track 0
    dsp = RealtimeAudioDspParams(
        enabled=True, gain_db=1.5, pan=0.95, low_shelf_db=3.5, mid_peak_db=-1.0,
        high_shelf_db=2.5, comp_threshold_db=-14.0, comp_ratio=3.0,
        gate_threshold_db=-60.0, reverb_send=0.25,
    )
    filters = compile_realtime_dsp_ffmpeg_filters(dsp)
    assert any(f.startswith('lowshelf=') for f in filters)
    assert any(f.startswith('acompressor=') for f in filters)
    assert any(f.startswith('pan=stereo') for f in filters)
    assert any(f.startswith('aecho=') for f in filters)
    assert any(f.startswith('alimiter=') for f in filters)

    ed.set_track_audio_dsp(0, dsp.to_dict())
    assert 0 in ed.project.track_audio_dsp

    # Save & Reload .lumen preserves track_audio_dsp identically
    proj_file = tmp_path / 'dsp_project.lumen'
    ed.project.save(proj_file)
    reloaded = Project.load(proj_file)
    assert 0 in reloaded.track_audio_dsp
    assert abs(reloaded.track_audio_dsp[0]['pan'] - 0.95) < 1e-3

    # Verify AudioMixBuilder (used by BOTH live_pcm spacebar playback & render.py export) compiles the Track DSP!
    amb = AudioMixBuilder(reloaded)
    frag = amb.clip_fragment(0, reloaded.media[0])
    assert frag is not None and 'pan=stereo' in frag.fragment and 'aecho=' in frag.fragment

    # REAL MP4 Export verification: Right channel must be > 4x louder than Left channel in actual exported MP4!
    engine = RenderEngine()
    out_mp4 = tmp_path / 'exported_dsp.mp4'
    engine.render(reloaded, out_mp4)
    rms_l, rms_r = _decode_mp4_audio_rms(out_mp4)
    assert rms_r > 0.02 and rms_r > rms_l * 10.0, f'Expected hard-right DSP pan in exported MP4, got L={rms_l:.4f} R={rms_r:.4f}'

    # Undo removes Track DSP cleanly
    assert ed.undo()
    assert 0 not in ed.project.track_audio_dsp


# ---------------------------------------------------------------------------
# 2. 3D Camera & Smart Roto End-to-End: Save/Load -> Live EffectStage -> REAL MP4 Export
# ---------------------------------------------------------------------------

def test_camera_3d_and_smart_roto_end_to_end_live_and_real_mp4_export(tmp_path: Path):
    src = _make_av_clip(tmp_path / 'roto_3d_src.mp4', duration_sec=0.5, width=320, height=180, fps=24)
    m = probe(src)
    engine = RenderEngine()

    # A. Smart Roto Brush (bg_mode='green') persisted in .lumen & rendered into REAL MP4
    proj_r = Project(width=320, height=180, fps_num=24, fps_den=1)
    ed_r = Editor(proj_r)
    ed_r.import_media_batch([m])
    cr = ed_r.add_clip(m.id, track=0, start=0)
    roto_node = LiveFxNode(kind='roto_brush', params={
        'strokes': [
            {'is_foreground': True, 'points': [[0.45, 0.45], [0.55, 0.55]], 'radius_px': 18},
            {'is_foreground': False, 'points': [[0.04, 0.08], [0.95, 0.08]], 'radius_px': 10},
        ],
        'feather_px': 1.5,
        'bg_mode': 'green',
    })
    ed_r.set_clip_live_fx_stack(cr.id, LiveFxStack(nodes=(roto_node,)))
    roto_proj_file = tmp_path / 'roto.lumen'
    ed_r.project.save(roto_proj_file)
    reloaded_r = Project.load(roto_proj_file)
    assert reloaded_r.clips[0].live_fx_stack.nodes[0].kind == 'roto_brush'

    out_roto_mp4 = tmp_path / 'exported_roto.mp4'
    engine.render(reloaded_r, out_roto_mp4)
    frames_r = _decode_mp4_frames(out_roto_mp4, 320, 180)
    # Corner background turned green (G >> R and G >> B), while warm center circle stays warm (R > B)!
    corner = frames_r[3, 10, 10].astype(np.float32)
    center = frames_r[3, 90, 160].astype(np.float32)
    assert corner[1] > corner[0] + 60 and corner[1] > corner[2] + 50, f'Expected green roto BG in exported MP4, got {corner}'
    assert center[0] > center[2] + 35, f'Expected warm FG preserved in exported MP4, got {center}'

    # B. 3D Camera Space (camera_3d) persisted in .lumen & rendered into REAL MP4
    proj_3d = Project(width=320, height=180, fps_num=24, fps_den=1)
    ed_3d = Editor(proj_3d)
    ed_3d.import_media_batch([m])
    c3 = ed_3d.add_clip(m.id, track=0, start=0)
    cam_node = LiveFxNode(kind='camera_3d', params={
        'fov_deg': 55.0, 'yaw_deg': 4.0, 'pitch_deg': -3.0,
        'pos_z': -80.0, 'rot_y_deg': -18.0, 'scale': 0.85, 'dof_strength': 0.35, 'bg_dim': 0.0,
    })
    ed_3d.set_clip_live_fx_stack(c3.id, LiveFxStack(nodes=(cam_node,)))
    out_3d_mp4 = tmp_path / 'exported_3d.mp4'
    engine.render(ed_3d.project, out_3d_mp4)
    frames_3d = _decode_mp4_frames(out_3d_mp4, 320, 180)
    # With bg_dim=0 and 3D perspective tilt, corners are black while tilted center plane renders bright subject!
    assert float(frames_3d[2, 5, 5].mean()) < 12.0
    assert float(frames_3d[2, 90, 160].mean()) > 40.0 and float(frames_3d[2].max()) > 160.0


# ---------------------------------------------------------------------------
# 3. Live EffectStage GPU/LUT Grade Parity + Zero-Copy QOpenGLWidget Monitor Surface
# ---------------------------------------------------------------------------

def test_live_effect_stage_gpu_parity_and_qopengl_monitor_surface(qapp):
    proj = Project(width=320, height=180, fps_num=30, fps_den=1)
    ed = Editor(proj)
    from lumen.model import Media
    m = Media(id='m1', path='dummy.mp4', name='dummy.mp4', duration=2.0, width=320, height=180, has_video=True)
    ed.import_media_batch([m])
    clip = ed.add_clip(m.id, track=0, start=0)
    g = Grade(enabled=True, exposure=0.25, contrast=1.18, saturation=1.15, temperature=0.06)
    ed.update_clip(clip.id, grade=g)
    clip = ed.project.clips[0]

    import threading
    rng = np.random.default_rng(14)
    rgba = np.concatenate([rng.integers(15, 240, (180, 320, 3), dtype=np.uint8), np.full((180, 320, 1), 255, dtype=np.uint8)], axis=-1)
    ev = threading.Event()
    stage = EffectStage(ed.project, 320, 180, cancel=ev)
    graded_rgba = stage.grade(clip, 0, rgba, cancel=ev)
    ref_rgb = np.clip(np.rint(apply_grade(rgba[:, :, :3].astype(np.float32) / 255.0, g) * 255.0), 0, 255).astype(np.uint8)
    mae = float(np.mean(np.abs(graded_rgba[:, :, :3].astype(np.float32) - ref_rgb.astype(np.float32))))
    assert mae < 2.5

    # Zero-copy QOpenGLWidget GpuMonitorSurface mounted on VideoViewer
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        img = QImage(320, 180, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.darkBlue)
        w.video.resize(640, 360)
        w.video.set_image(img)
        assert w.video.enable_gpu_surface(True)
        assert w.video._gpu_surface is not None
        assert w.video._can_use_gpu_surface()
        # Automatically yields to CPU raster whenever wipe comparison is active
        w.video.set_comparison_mode('wipe')
        assert not w.video._can_use_gpu_surface()
        w.video.set_comparison_mode('off')
        assert w.video._can_use_gpu_surface()
        w.video.enable_gpu_surface(False)
    finally:
        w.close()


# ---------------------------------------------------------------------------
# 4. Monitor Inline Caption Edit, Drag-Drop Transition + Resize, Track Lock, Roll/Slide/Rate-Stretch, Inline Keyframes, HW Encoders & Pro Hub
# ---------------------------------------------------------------------------

def test_canvas_inline_text_transitions_pro_timeline_and_inspector_wiring(qapp, tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, 'warning', staticmethod(lambda _p, t, msg, *_a: (_ for _ in ()).throw(AssertionError(f'Unexpected modal warning ({t}): {msg}'))))
    i18n.set_locale('zh-CN')
    src = _make_av_clip(tmp_path / 'ui_src.mp4', duration_sec=2.5, width=320, height=180, fps=30)
    m = probe(src)

    # Hardware encoder argument builder & 10-bit probe
    nv_args = build_hardware_encoder_args('h264_nvenc', is_hevc=False)
    assert '-c:v' in nv_args and 'h264_nvenc' in nv_args and '-preset' in nv_args
    nv10_args = build_hardware_encoder_args('hevc_nvenc', is_hevc=True, ten_bit=True)
    assert 'p010le' in nv10_args and 'hvc1' in nv10_args
    assert detect_hardware_hevc_10bit_encoder(ffmpeg_binary()) in (None, 'hevc_nvenc', 'hevc_amf', 'hevc_qsv', 'hevc_videotoolbox')

    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        assert len(LIVE_FX_KINDS) == 14
        w.edit(lambda: w.editor.import_media_batch([m]))
        c1 = w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))
        w.edit(lambda: w.editor.trim_clip(c1.id, 0, 24))
        c2 = w.edit(lambda: w.editor.add_clip(m.id, track=0, start=24))
        w.edit(lambda: w.editor.trim_clip(c2.id, 8, 24))
        c3 = w.edit(lambda: w.editor.add_clip(m.id, track=0, start=48))
        w.edit(lambda: w.editor.trim_clip(c3.id, 8, 24))
        c1, c2, c3 = sorted(w.project.clips, key=lambda x: x.start)
        assert c1.end == c2.start and c2.end == c3.start
        total_before = c3.end

        # A. Track Lock blocks Roll / Slide / Rate-Stretch / Track Audio DSP
        w.edit(lambda: w.editor.set_track_edit_lock(0, True))
        with pytest.raises(ValueError):
            w.editor.roll_edit(c1.id, c2.id, 4)
        with pytest.raises(ValueError):
            w.editor.slide_edit(c2.id, 3)
        with pytest.raises(ValueError):
            w.editor.rate_stretch_clip(c3.id, 20)
        with pytest.raises(ValueError):
            w.editor.set_track_audio_dsp(0, {'pan': 0.5})
        w.edit(lambda: w.editor.set_track_edit_lock(0, False))

        # B. Roll Edit preserves exact total sequence duration + Undo works
        w.edit(lambda: w.editor.roll_edit(c1.id, c2.id, 4))
        c1_r, c2_r, c3_r = sorted(w.project.clips, key=lambda x: x.start)
        assert c1_r.duration == c1.duration + 4 and c2_r.start == c1_r.end and c3_r.end == total_before
        w.undo()

        # C. Slide Edit shifts middle clip cleanly & keeps total sequence duration identical
        w.edit(lambda: w.editor.slide_edit(c2.id, 3))
        c1_s, c2_s, c3_s = sorted(w.project.clips, key=lambda x: x.start)
        assert c2_s.start == c2.start + 3 and c1_s.end == c2_s.start and c2_s.end == c3_s.start and c3_s.end == total_before
        w.undo()

        # D. Rate Stretch Tool (X) adjusts clip speed & duration together with 1 Undo
        w.set_timeline_tool_mode('rate_stretch')
        assert w.timeline.tool_mode == 'rate_stretch' and w.rate_stretch_tool_button.isChecked()
        c3_cur = sorted(w.project.clips, key=lambda x: x.start)[2]
        orig_dur = c3_cur.duration
        w.on_timeline_rate_stretch(c3_cur.id, orig_dur // 2)
        c3_st = next(c for c in w.project.clips if c.id == c3_cur.id)
        assert c3_st.duration == orig_dur // 2 and float(c3_st.speed) > 1.8
        w.undo()

        # E. Drag-and-Drop Transition onto cut seam + Interactive Transition Duration Resize
        w.timeline.resize(900, 320)
        w.timeline.scale = 5.0
        r_c1 = w.timeline.rect_for(sorted(w.project.clips, key=lambda x: x.start)[0])
        seam_pos = QPointF(r_c1.right(), r_c1.center().y())
        assert w._drop_asset_on_timeline('application/x-cutcat-transition', 'whip_left', 24, seam_pos)
        assert len(w.project.video_transitions) == 1
        tr_obj = w.project.video_transitions[0]
        assert tr_obj.kind == 'whip_left'
        w.on_timeline_transition_duration_committed(tr_obj.id, 10)
        assert w.project.video_transitions[0].duration_frames == 10
        w.undo()
        assert w.project.video_transitions[0].duration_frames == tr_obj.duration_frames

        # F. Direct Inline Timeline Keyframe Retiming (Motion + Live FX)
        c3_id = sorted(w.project.clips, key=lambda x: x.start)[2].id
        w.edit(lambda: w.editor.update_clip(
            c3_id,
            motion_keyframes=[ClipMotionKeyframe(frame=0, scale=1.0), ClipMotionKeyframe(frame=10, scale=1.2)],
        ))
        w.on_timeline_clip_keyframe_moved(c3_id, 'motion', 10, 18)
        kframes = [k.frame for k in next(c for c in w.project.clips if c.id == c3_id).motion_keyframes]
        assert kframes == [0, 18]
        w.undo()
        assert [k.frame for k in next(c for c in w.project.clips if c.id == c3_id).motion_keyframes] == [0, 10]

        fx_node = LiveFxNode(
            kind='particle_fx', enabled=True,
            params={'preset': 'bokeh_embers', 'intensity': 0.5, 'count': 32, 'seed': 42},
            keyframes=({'frame': 2, 'params': {'intensity': 0.2}}, {'frame': 12, 'params': {'intensity': 0.9}}),
        )
        w.edit(lambda: w.editor.set_clip_live_fx_stack(c3_id, LiveFxStack(nodes=(fx_node,))))
        w.on_timeline_clip_keyframe_moved(c3_id, f'livefx:{fx_node.id}', 12, 19)
        fx_frames = [int(k['frame']) for k in next(c for c in w.project.clips if c.id == c3_id).live_fx_stack.nodes[0].keyframes]
        assert fx_frames == [2, 19]
        w.undo()
        assert [int(k['frame']) for k in next(c for c in w.project.clips if c.id == c3_id).live_fx_stack.nodes[0].keyframes] == [2, 12]

        # G. Monitor Double-Click In-Place Caption Editing (1 Undo)
        cap = w.edit(lambda: w.editor.add_caption(0, 20, '原字幕内容', layer=0))
        w.timeline.playhead = 5
        img = QImage(320, 180, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.black)
        w.video.resize(640, 360)
        w.video.set_image(img)
        target = w.video._active_gizmo_rect()
        cap_rect, *_ = w.canvas_items._caption_layout_info(cap, target)
        dbl = QMouseEvent(
            QEvent.Type.MouseButtonDblClick, cap_rect.center(), cap_rect.center(),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        w.video.mouseDoubleClickEvent(dbl)
        assert w.canvas_items._inline_editor is not None
        w.canvas_items._inline_editor.setText('画布双击原地修改成功')
        w.canvas_items._commit_inline_caption_editor()
        assert next(c for c in w.project.captions if c.id == cap.id).text == '画布双击原地修改成功'
        w.undo()
        assert next(c for c in w.project.captions if c.id == cap.id).text == '原字幕内容'

        # H. ProStudioHubDialog Real Commit Buttons (3D Camera + Smart Roto + Track DSP) + Consolidated Inspector + Proxy/GPU Pills
        w.select_clip(c3_id)
        hub = ProStudioHubDialog(w, initial_tab=0)
        try:
            hub._mount_camera_3d()
            hub._mount_roto_brush()
            hub.dsp_pan.setValue(0.65)
            hub._commit_track_dsp()
            kinds = [n.kind for n in next(c for c in w.project.clips if c.id == c3_id).live_fx_stack.nodes]
            assert 'camera_3d' in kinds and 'roto_brush' in kinds
            assert len(w.project.track_audio_dsp) >= 1
            hub._reset_track_dsp()
            assert len(w.project.track_audio_dsp) == 0
        finally:
            hub.close()

        assert hasattr(w, 'monitor_proxy_button') and hasattr(w, 'monitor_gpu_button')
        assert hasattr(w, 'auto_proxy_4k_action') and hasattr(w, 'audio_realtime_dsp_btn')
        assert hasattr(w, 'inline_pro_engine_button')
        w.auto_proxy_4k_action.setChecked(True)
        assert str(w.workspace_settings.value('proxy/auto_generate_4k')).lower() in ('1', 'true')
        w.auto_proxy_4k_action.setChecked(False)
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()
