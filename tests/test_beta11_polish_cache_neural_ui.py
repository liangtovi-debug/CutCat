"""Comprehensive tests for v0.9.0-beta.11 Polish Pillars:
1. Main-Workspace Interactive Convergence (Effects Live FX direct mount, InlineLiveFxPanel + ◆ keyframes,
   Direct on-timeline mouse rubber-band audio volume envelope editing).
2. Smart Background Render Cache (Red/Amber/Blue bar, strict per-clip fingerprint invalidation, pre-render).
3. Optional DirectML / ONNX Neural Acceleration Bridge (RIFE, LaMa, RNNoise discovery & mock ONNX inference).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import wave

import cv2
import numpy as np
import pytest

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.audio_gain import AudioGainKeyframe
from lumen.live_fx_stack import LIVE_FX_KINDS, LiveFxNode, LiveFxStack, evaluate_node_params
from lumen.media import ffmpeg_binary, probe
from lumen.neural_onnx_bridge import (
    compute_file_sha256, detect_onnx_runtime_status, discover_neural_models,
    import_neural_model, run_lama_onnx_inpaint, run_rife_onnx_interp,
)
from lumen.neural_voice_isolation import build_voice_isolation_filter_chain
from lumen.smart_render_cache import (
    CACHE_STATE_CACHED, CACHE_STATE_CLEAN, CACHE_STATE_NEEDS,
    SmartRenderCacheController, SmartRenderCacheManager, clip_cache_fingerprint,
    clip_needs_smart_cache,
)
from lumen.super_slowmo_engine import render_super_slowmo_video
from lumen.video_object_remover import ObjectRemoveConfig, remove_object_frame_rgb


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance() or QApplication([])
    return app


def _make_tiny_video(path: Path, *, width: int = 320, height: int = 180, frames: int = 18, fps: int = 24) -> Path:
    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps),
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = (40 + i * 8) % 255
        frame[:, :, 1] = 90
        frame[:, :, 2] = 160
        cv2.circle(frame, (40 + i * 10, height // 2), 20, (255, 220, 80), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    # Python 3.12's ``Popen.communicate`` attempts to flush ``stdin`` even
    # after the caller has closed it.  Detach the closed pipe before waiting
    # so the helper remains portable across CPython releases.
    proc.stdin = None
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err.decode('utf-8', 'replace')
    return path


def _make_tiny_wav(path: Path, seconds: float = 2.0, sr: int = 48000) -> Path:
    n = int(sr * seconds)
    t = np.linspace(0, seconds, n, endpoint=False)
    sig = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return path


# ---------------------------------------------------------------------------
# Pillar 1: Main-Workspace Interactive Convergence
# ---------------------------------------------------------------------------

def test_effects_gallery_live_fx_direct_mount_and_inline_panel_keyframes(qapp, tmp_path):
    from lumen.ui import MainWindow

    vid = _make_tiny_video(tmp_path / 'clip.mp4')
    w = MainWindow()
    try:
        # Disable auto background rendering during unit test
        w.smart_cache_controller.set_auto_idle(False)
        media = probe(vid)
        w.edit(lambda: w.editor.import_media_batch([media]))
        clip = w.edit(lambda: w.editor.add_clip(media.id, track=0, start=0))
        w.select_clip(clip.id)

        # Inline Live FX panel stays hidden when clip has 0 Live FX nodes
        assert w.inline_live_fx_panel.isHidden()

        # Switch left Effects Library to Live FX pill & verify all 8 cards appear
        w._select_effect_category('live_fx')
        assert w.live_fx_gallery.count() == len(LIVE_FX_KINDS)

        # Select 'callout_loupe' card and mount directly onto selected clip (1 atomic Undo)
        loupe_row = next(
            i for i in range(w.live_fx_gallery.count())
            if w.live_fx_gallery.item(i).data(Qt.ItemDataRole.UserRole) == 'callout_loupe'
        )
        w.live_fx_gallery.setCurrentRow(loupe_row)
        w._apply_selected_live_fx_node()

        c1 = next(c for c in w.project.clips if c.id == clip.id)
        assert c1.live_fx_stack is not None
        assert len(c1.live_fx_stack.nodes) == 1
        assert c1.live_fx_stack.nodes[0].kind == 'callout_loupe'
        assert not w.inline_live_fx_panel.isHidden()

        # Also mount camera_shake to test reorder + keyframe diamonds + opacity
        shake_row = next(
            i for i in range(w.live_fx_gallery.count())
            if w.live_fx_gallery.item(i).data(Qt.ItemDataRole.UserRole) == 'camera_shake'
        )
        w.live_fx_gallery.setCurrentRow(shake_row)
        w._apply_selected_live_fx_node()
        c2 = next(c for c in w.project.clips if c.id == clip.id)
        assert len(c2.live_fx_stack.nodes) == 2
        n_loupe, n_shake = c2.live_fx_stack.nodes

        # Toggle playhead keyframes (◆) at frame 0 and frame 12 with different zoom_factor
        w.display_playhead(0)
        w.inline_live_fx_panel.toggle_keyframe_at_playhead(n_loupe.id)
        w.inline_live_fx_panel.set_node_primary_param(n_loupe.id, 2.0)

        w.display_playhead(12)
        w.inline_live_fx_panel.toggle_keyframe_at_playhead(n_loupe.id)
        w.inline_live_fx_panel.set_node_primary_param(n_loupe.id, 4.0)

        c3 = next(c for c in w.project.clips if c.id == clip.id)
        loupe_node = next(n for n in c3.live_fx_stack.nodes if n.id == n_loupe.id)
        assert len(loupe_node.keyframes) == 2
        mid_params = evaluate_node_params(loupe_node, 6)
        assert 2.8 <= float(mid_params['zoom_factor']) <= 3.2

        # Reorder & disable & opacity & remove through inline panel
        w.inline_live_fx_panel.move_node(n_shake.id, -1)
        c4 = next(c for c in w.project.clips if c.id == clip.id)
        assert c4.live_fx_stack.nodes[0].id == n_shake.id

        w.inline_live_fx_panel.set_node_opacity(n_shake.id, 0.5)
        w.inline_live_fx_panel.set_node_enabled(n_shake.id, False)
        c5 = next(c for c in w.project.clips if c.id == clip.id)
        sh5 = next(n for n in c5.live_fx_stack.nodes if n.id == n_shake.id)
        assert sh5.enabled is False and abs(sh5.opacity - 0.5) < 1e-3

        w.inline_live_fx_panel.remove_node(n_shake.id)
        c6 = next(c for c in w.project.clips if c.id == clip.id)
        assert len(c6.live_fx_stack.nodes) == 1

        # Single Undo restores removed node
        w.undo()
        c7 = next(c for c in w.project.clips if c.id == clip.id)
        assert len(c7.live_fx_stack.nodes) == 2
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


def test_direct_on_timeline_rubberband_audio_envelope_mouse_editing(qapp, tmp_path):
    from lumen.ui import MainWindow

    wav = _make_tiny_wav(tmp_path / 'music.wav', seconds=2.5)
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        media = probe(wav)
        w.edit(lambda: w.editor.import_media_batch([media]))
        audio_track = next(i for i in range(w.project.track_count) if w.project.is_audio_track(i))
        clip = w.edit(lambda: w.editor.add_clip(media.id, track=audio_track, start=0))
        w.select_clip(clip.id)
        w.timeline.resize(900, 320)
        w.timeline.scale = 5.0

        r = w.timeline.rect_for(clip)
        assert r.width() >= 60 and r.height() >= 30

        # 1. Double-click directly on audio gain line inserts rubber-band envelope (3 points: start, click, end)
        gy = w.timeline._gain_line_y(clip, r)
        mid_pt = QPointF(r.center().x(), gy)
        dbl = QMouseEvent(
            QEvent.Type.MouseButtonDblClick, mid_pt, mid_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        w.timeline.mouseDoubleClickEvent(dbl)

        c1 = next(c for c in w.project.clips if c.id == clip.id)
        assert len(c1.audio_gain_keyframes) == 3

        # 2. Left-drag the middle emerald dot upward (+dB) and slightly right -> commits 1 atomic Undo
        mid_kf = sorted(c1.audio_gain_keyframes, key=lambda k: k.sample)[1]
        dot_pos = w.timeline._env_kf_pos(c1, r, mid_kf.sample, mid_kf.offset_db)
        assert w.timeline._env_point_at(c1, dot_pos) == 1

        press = QMouseEvent(
            QEvent.Type.MouseButtonPress, dot_pos, dot_pos,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        w.timeline.mousePressEvent(press)
        assert w.timeline._env_drag is not None

        drag_target = QPointF(dot_pos.x() + 18.0, r.top() + 8.0)
        move = QMouseEvent(
            QEvent.Type.MouseMove, drag_target, drag_target,
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        w.timeline.mouseMoveEvent(move)
        # Render while dragging to verify live badge + curve painting
        w.timeline.grab()

        rel = QMouseEvent(
            QEvent.Type.MouseButtonRelease, drag_target, drag_target,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
        w.timeline.mouseReleaseEvent(rel)
        assert w.timeline._env_drag is None

        c2 = next(c for c in w.project.clips if c.id == clip.id)
        mid_kf2 = sorted(c2.audio_gain_keyframes, key=lambda k: k.sample)[1]
        assert mid_kf2.offset_db > 4.0
        assert mid_kf2.sample > mid_kf.sample

        # 3. Alt+Right-Click on that emerald dot deletes it cleanly
        r = w.timeline.rect_for(c2)
        dot_pos2 = w.timeline._env_kf_pos(c2, r, mid_kf2.sample, mid_kf2.offset_db)
        ctx = QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse,
            QPoint(int(round(dot_pos2.x())), int(round(dot_pos2.y()))),
            QPoint(0, 0),
            Qt.KeyboardModifier.AltModifier,
        )
        w.timeline.contextMenuEvent(ctx)
        c3 = next(c for c in w.project.clips if c.id == clip.id)
        assert len(c3.audio_gain_keyframes) == 2

        # Undo restores the deleted keyframe cleanly
        w.undo()
        c4 = next(c for c in w.project.clips if c.id == clip.id)
        assert len(c4.audio_gain_keyframes) == 3
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


# ---------------------------------------------------------------------------
# Pillar 2: Smart Background Render Cache (Red/Amber/Blue + Per-Clip Invalidation)
# ---------------------------------------------------------------------------

def test_smart_render_cache_classification_prerender_and_per_clip_invalidation(qapp, tmp_path):
    from lumen.model import Editor, Project

    vid = _make_tiny_video(tmp_path / 'src.mp4', width=320, height=180, frames=12, fps=24)
    media = probe(vid)
    proj = Project(width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ed.import_media_batch([media])
    c1 = ed.add_clip(media.id, track=0, start=0)
    c2 = ed.add_clip(media.id, track=0, start=c1.duration)

    mgr = SmartRenderCacheManager(cache_dir=tmp_path / 'cache', max_height=360)

    # Clean clips need no cache
    assert not clip_needs_smart_cache(c1)
    spans0 = mgr.classify_project(ed.project)
    assert all(s.state == CACHE_STATE_CLEAN for s in spans0)

    # Attach Live FX stack to both clips -> both become Red (needs_cache)
    ed.update_clip(c1.id, live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='camera_shake'),)))
    ed.update_clip(c2.id, live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='retro_glitch'),)))
    spans1 = mgr.classify_project(ed.project)
    assert [s.state for s in spans1] == [CACHE_STATE_NEEDS, CACHE_STATE_NEEDS]

    # Pre-render both clips -> both transition to Blue (cached) with real MP4 files on disk
    p1 = mgr.pre_render_clip(ed.project, c1.id)
    p2 = mgr.pre_render_clip(ed.project, c2.id)
    assert p1.is_file() and p1.stat().st_size > 1000
    assert p2.is_file() and p2.stat().st_size > 1000
    spans2 = mgr.classify_project(ed.project)
    assert [s.state for s in spans2] == [CACHE_STATE_CACHED, CACHE_STATE_CACHED]

    # Modify ONLY clip 1 -> ONLY clip 1 reverts to Red while clip 2 stays Blue!
    ed.update_clip(c1.id, live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='camera_shake', opacity=0.45),)))
    spans3 = mgr.classify_project(ed.project)
    by_id = {s.clip_id: s.state for s in spans3}
    assert by_id[c1.id] == CACHE_STATE_NEEDS
    assert by_id[c2.id] == CACHE_STATE_CACHED

    # Clear disk cache -> all heavy clips revert to Red
    removed = mgr.clear_cache()
    assert removed == 2
    spans4 = mgr.classify_project(ed.project)
    assert all(s.state == CACHE_STATE_NEEDS for s in spans4)


# ---------------------------------------------------------------------------
# Pillar 3: DirectML / ONNX Neural Acceleration Bridge & Integrations
# ---------------------------------------------------------------------------

def test_neural_onnx_bridge_discovery_import_sha256_and_mock_inference(tmp_path, monkeypatch):
    rt = detect_onnx_runtime_status()
    assert isinstance(rt.backend_label, str) and len(rt.backend_label) > 0

    model_dir = tmp_path / 'neural_models'
    raw_rife = tmp_path / 'custom_v4.onnx'
    raw_rife.write_bytes(b'MOCK-ONNX-RIFE-MODEL-PAYLOAD-12345')
    raw_rnnn = tmp_path / 'voice_clean.rnnn'
    raw_rnnn.write_bytes(b'MOCK-RNNOISE-WEIGHTS-67890')

    rec_rife = import_neural_model(raw_rife, 'rife', target_dir=model_dir)
    assert rec_rife.name.startswith('rife_')
    assert rec_rife.sha256 == compute_file_sha256(rec_rife.path)

    rec_voice = import_neural_model(raw_rnnn, 'voice_denoise', target_dir=model_dir)
    assert rec_voice.format == 'rnnn'

    # Reject wrong extension cleanly
    bad_file = tmp_path / 'bad.txt'
    bad_file.write_text('nope', encoding='utf-8')
    with pytest.raises(ValueError):
        import_neural_model(bad_file, 'lama', target_dir=model_dir)

    discovered = discover_neural_models(models_dir=model_dir)
    assert discovered['rife'] is not None and discovered['rife'].sha256 == rec_rife.sha256
    assert discovered['voice_denoise'] is not None and discovered['voice_denoise'].format == 'rnnn'
    assert discovered['lama'] is None

    # Voice isolation filter chain auto-discovers .rnnn from env dir
    monkeypatch.setenv('CUTCAT_NEURAL_MODELS_DIR', str(model_dir))
    af, engine = build_voice_isolation_filter_chain('street_cafe')
    assert engine == 'rnnoise_neural'
    assert 'arnndn=' in af

    # Mock ONNX RIFE session (packed [1, 6, H, W]) blends f0 and f1 at t=0.5
    class _MockRifeSession:
        def get_inputs(self):
            return [SimpleNamespace(name='pair', shape=[1, 6, None, None])]

        def run(self, _outputs, feed):
            x = feed['pair']
            return [0.5 * x[:, :3] + 0.5 * x[:, 3:]]

    f0 = np.full((50, 70, 3), 40, dtype=np.uint8)
    f1 = np.full((50, 70, 3), 200, dtype=np.uint8)
    mid = run_rife_onnx_interp(_MockRifeSession(), f0, f1, t=0.5)
    assert mid.shape == (50, 70, 3) and mid.dtype == np.uint8
    assert abs(int(mid[25, 35, 0]) - 120) <= 2

    # Mock ONNX LaMa session fills masked pixels cleanly via remove_object_frame_rgb
    class _MockLamaSession:
        def get_inputs(self):
            return [
                SimpleNamespace(name='image', shape=[1, 3, 64, 64]),
                SimpleNamespace(name='mask', shape=[1, 1, 64, 64]),
            ]

        def run(self, _outputs, feed):
            img_t = feed['image']
            # Return solid green fill in [0..1]
            out = np.zeros_like(img_t)
            out[:, 1, :, :] = 0.8
            return [out]

    scene = np.full((120, 160, 3), 20, dtype=np.uint8)
    scene[80:105, 110:150] = (255, 0, 0)  # bright red watermark
    cfg = ObjectRemoveConfig(mode='static_watermark', method='telea', box_x=0.68, box_y=0.66, box_w=0.25, box_h=0.22)
    cleaned = remove_object_frame_rgb(scene, cfg, lama_session=_MockLamaSession())
    assert cleaned.shape == scene.shape
    # Center of watermark replaced by mock LaMa green output!
    assert cleaned[92, 130, 1] > 150 and cleaned[92, 130, 0] < 40

    # Super Slow-Motion runs cleanly with automatic CPU optical-flow fallback when no valid ONNX binary is loaded
    vid = _make_tiny_video(tmp_path / 'slow_in.mp4', width=160, height=90, frames=6, fps=24)
    res = render_super_slowmo_video(vid, tmp_path / 'slow_out.mp4', slow_factor=2, use_neural_onnx=True)
    assert res.output_mp4.is_file()
    assert res.output_frames == 6 * 2 - 1
    assert res.engine_used == 'bidirectional_optical_flow'


def test_neural_cache_hub_dialog_and_command_palette(qapp, tmp_path):
    from lumen.ui import MainWindow
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_neural_cache_hub import NeuralCacheHubDialog

    vid = _make_tiny_video(tmp_path / 'hub_clip.mp4', width=160, height=90, frames=10, fps=24)
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        media = probe(vid)
        w.edit(lambda: w.editor.import_media_batch([media]))
        clip = w.edit(lambda: w.editor.add_clip(media.id, track=0, start=0))
        w.edit(lambda: w.editor.update_clip(clip.id, live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='cst_transform'),))))

        dlg = NeuralCacheHubDialog(w, initial_tab=0)
        assert dlg.tabs.count() == 2
        assert dlg.cache_table.rowCount() == 1
        assert dlg.neural_table.rowCount() == 4
        dlg.tabs.setCurrentIndex(1)
        dlg.grab()
        dlg.close()

        # Verify smart render bar paints cleanly on timeline
        w.timeline.resize(800, 260)
        w.timeline.grab()

        # Verify command palette includes both new hub actions
        labels = [lbl for lbl, _kw, _cb in collect_palette_actions(w)]
        assert any('Smart Background Render Cache' in lbl or '智能后台预渲染缓存' in lbl for lbl in labels)
        assert any('DirectML / ONNX' in lbl for lbl in labels)
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()
