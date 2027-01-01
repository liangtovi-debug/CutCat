"""Comprehensive regressions for:
1. Fast media probe cache + non-flashing media status scan + crisp HiDPI thumbnails
2. Double-click Media Bin preview (opens Source Monitor, never silently appends to timeline)
3. Automatic track creation & multi-asset timeline drag-and-drop (video/audio/FX/sound/sticker/caption)
4. Background idle Smart Render Cache worker actually rendering Red -> Blue without crashing
5. Full audio clip speed-up & slow-motion (0.25x - 4.0x) in Audio panel, MCP, live playback & render
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import time
import wave

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

from lumen.live_fx_stack import LiveFxNode, LiveFxStack
from lumen.mcp_server import CutCatMCPHandler
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import ClipEffect, Editor, Media, Project
from lumen.render import RenderEngine
from lumen.smart_render_cache import (
    CACHE_STATE_CACHED,
    CACHE_STATE_NEEDS,
    SmartRenderCacheController,
    SmartRenderCacheManager,
    clip_needs_smart_cache,
)
from lumen.ui_media_bins import MEDIA_MIME
from test_ui import app, window, pump_until


def _make_sample_mp4(path: Path, *, duration: float = 1.2, width: int = 320, height: int = 180) -> Path:
    cmd = [
        ffmpeg_binary(), '-y',
        '-f', 'lavfi', '-i', f'testsrc=size={width}x{height}:rate=24:duration={duration}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    return path


def _make_sample_wav(path: Path, *, duration: float = 2.0, freq: float = 440.0, sr: int = 48000) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    pcm = (np.sin(2.0 * np.pi * freq * t) * 14000.0).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_fast_probe_cache_and_non_flashing_media_status_and_hidpi_thumbs(window, tmp_path):
    vid = _make_sample_mp4(tmp_path / 'fast_clip.mp4')
    # fast=True skips slow frame decoding while still returning valid metadata + hits cache on repeat
    m1 = probe(vid, fast=True)
    assert m1.has_video and m1.has_audio and m1.width == 320 and m1.height == 180 and m1.duration > 0.9
    t0 = time.perf_counter()
    m2 = probe(vid, fast=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert m2.id != m1.id and m2.duration == m1.duration and dt_ms < 50.0

    # Pre-seeded status cache never re-marks existing items as Checking on refresh
    window.editor.add_media(m1)
    key = (window.editor, window.editor.session_id, m1.id, m1.path)
    window._media_status_cache[key] = True
    window.refresh_media_browser()
    assert key not in window._media_status_waiting
    assert 'Checking' not in window.bin.item(0).text() and '正在检查' not in window.bin.item(0).text()

    # HiDPI card renders at >= 2x physical resolution for sharp thumbnails
    icon = window._decorate_media_card(None, m1, 156, 88)
    pm = icon.pixmap(156, 88)
    assert pm.width() >= 156 and pm.height() >= 88
    assert window._thumbnail_dpr() >= 2.0


def test_double_click_media_previews_in_source_monitor_without_adding_to_timeline(window, app, tmp_path):
    vid = _make_sample_mp4(tmp_path / 'preview_only.mp4')
    media = probe(vid, fast=True)
    window.editor.add_media(media)
    window.refresh()
    assert len(window.project.clips) == 0

    window.bin.setCurrentRow(0)
    window.bin.item(0).setSelected(True)
    window.bin.itemDoubleClicked.emit(window.bin.item(0))
    pump_until(app, lambda: not window.docked_source_monitor.isHidden() and window.docked_source_monitor.current_media_id() == media.id)

    # Double-clicking NEVER appends onto the timeline!
    assert len(window.project.clips) == 0
    assert window.docked_source_monitor.current_media_id() == media.id
    window.docked_source_monitor.dismiss_preview()
    assert window.docked_source_monitor.isHidden()


def test_auto_track_drag_drop_for_media_effects_sounds_stickers_and_captions(window, app, tmp_path):
    v1 = Media('v1', str(tmp_path / 'v1.mp4'), 'v1.mp4', 2.0, 640, 360, True, True)
    v2 = Media('v2', str(tmp_path / 'v2.mp4'), 'v2.mp4', 2.0, 640, 360, True, True)
    v3 = Media('v3', str(tmp_path / 'v3.mp4'), 'v3.mp4', 2.0, 640, 360, True, True)
    a1 = Media('a1', str(tmp_path / 'a1.wav'), 'a1.wav', 2.0, 0, 0, False, True)
    for m in (v1, v2, v3, a1):
        window.editor.add_media(m)
    window.refresh()

    # Fill both default video tracks V1 (0) and V2 (1) at frame 0
    window.editor.add_clip('v1', 0, 0)
    window.editor.add_clip('v2', 1, 0)
    window.refresh()
    assert len(window.project.video_tracks) == 2

    # Dragging single video v3 onto occupied V1 automatically creates a 3rd video track in 1 Undo step!
    t = window.timeline
    t.resize(900, 360)
    mime_v3 = QMimeData()
    mime_v3.setData(MEDIA_MIME, b'v3')
    v1_y = t.video_tracks_top() + window.project.track_row_index(0) * t.track_stride + 12
    pos_v1 = QPoint(round(88 + 0 * t.scale), v1_y)
    actions = (Qt.DropAction.CopyAction, mime_v3, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(t, QDragEnterEvent(pos_v1, *actions))
    mv = QDragMoveEvent(pos_v1, *actions)
    app.sendEvent(t, mv)
    assert mv.isAccepted()
    dp = QDropEvent(QPointF(pos_v1), *actions)
    app.sendEvent(t, dp)
    assert dp.isAccepted()
    assert len(window.project.video_tracks) == 3
    v3_clip = next(c for c in window.project.clips if c.media_id == 'v3')
    assert v3_clip.track == window.project.video_tracks[-1] and v3_clip.start == 0

    # Single Undo removes BOTH the auto-created track and v3 clip atomically!
    window.undo()
    assert len(window.project.video_tracks) == 2
    assert not any(c.media_id == 'v3' for c in window.project.clips)

    # Dragging an audio-only asset onto a video track auto-routes onto a compatible audio track (never cross-track!)
    mime_a1 = QMimeData()
    mime_a1.setData(MEDIA_MIME, b'a1')
    actions_a = (Qt.DropAction.CopyAction, mime_a1, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(t, QDragEnterEvent(pos_v1, *actions_a))
    dp_a = QDropEvent(QPointF(pos_v1), *actions_a)
    app.sendEvent(t, dp_a)
    assert dp_a.isAccepted()
    a1_clip = next(c for c in window.project.clips if c.media_id == 'a1')
    assert window.project.is_audio_track(a1_clip.track)

    # Dragging an Effect directly onto timeline auto-creates FX track clip at drop frame
    mime_fx = QMimeData()
    mime_fx.setData('application/x-cutcat-effect-kind', b'vignette')
    pos_fx = QPoint(round(88 + 15 * t.scale), v1_y)
    actions_fx = (Qt.DropAction.CopyAction, mime_fx, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(t, QDragEnterEvent(pos_fx, *actions_fx))
    dp_fx = QDropEvent(QPointF(pos_fx), *actions_fx)
    app.sendEvent(t, dp_fx)
    assert dp_fx.isAccepted()
    assert len(window.project.effect_clips) == 1
    assert window.project.effect_clips[0].start == 15

    # Dragging a Subtitle/Title preset directly onto timeline creates a caption at drop frame
    mime_cap = QMimeData()
    mime_cap.setData('application/x-cutcat-title-preset', b'cinema_white')
    actions_cap = (Qt.DropAction.CopyAction, mime_cap, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(t, QDragEnterEvent(pos_fx, *actions_cap))
    dp_cap = QDropEvent(QPointF(pos_fx), *actions_cap)
    app.sendEvent(t, dp_cap)
    assert dp_cap.isAccepted()
    assert len(window.project.captions) == 1 and window.project.captions[0].start == 15


def test_smart_background_idle_prerender_actually_renders_red_to_blue(app, tmp_path):
    vid = _make_sample_mp4(tmp_path / 'heavy.mp4', duration=0.8)
    media = probe(vid, fast=True)
    ed = Editor(Project(width=320, height=180, fps_num=24, fps_den=1))
    ed.import_media_batch([media])
    c1 = ed.add_clip(media.id, track=0, start=0)
    # Also test overlapping FX adjustment layer detection!
    ed.add_effect_clip([ClipEffect(id='fx1', kind='vignette', amount=0.45, enabled=True)], start=0, duration=c1.duration, name='Vignette')
    assert clip_needs_smart_cache(c1, ed.project)

    mgr = SmartRenderCacheManager(cache_dir=tmp_path / 'smart_cache', max_height=360)
    ctrl = SmartRenderCacheController(mgr, idle_ms=300)
    messages: list[str] = []
    ctrl.status_message.connect(messages.append)
    try:
        spans_before = ctrl.on_project_changed(ed.project, schedule_idle=True)
        assert len(spans_before) == 1 and spans_before[0].state == CACHE_STATE_NEEDS

        # Wait for the idle timer (300ms) -> background _SmartCacheWorker -> real RenderEngine MP4 -> Blue state!
        pump_until(
            app,
            lambda: bool(ctrl.spans) and ctrl.spans[0].state == CACHE_STATE_CACHED and not ctrl.is_rendering_active,
            timeout=25.0,
        )
        assert ctrl.spans[0].state == CACHE_STATE_CACHED
        assert ctrl.spans[0].cache_path is not None and ctrl.spans[0].cache_path.is_file()
        assert ctrl.spans[0].cache_path.stat().st_size > 1000
        assert any('Blue' in m or '蓝条' in m for m in messages)
    finally:
        ctrl.shutdown()


def test_audio_clip_speed_up_and_slow_down_ui_mcp_and_render(window, tmp_path):
    wav = _make_sample_wav(tmp_path / 'tone.wav', duration=2.0)
    media = probe(wav, fast=True)
    window.editor.add_media(media)
    a_track = window.project.audio_tracks[0]
    clip = window.editor.add_clip(media.id, track=a_track, start=0)
    orig_dur = clip.duration
    window.refresh()
    window.select_clip(clip.id)

    # Audio inspector speed controls are enabled and work directly for audio clips!
    assert window.audio_speed_slider.isEnabled()
    assert '2' in window.audio_speed_pills and '0.5' in window.audio_speed_pills

    # 2.0x speed-up halves clip duration
    window.audio_speed_pills['2'].click()
    c_fast = next(c for c in window.project.clips if c.id == clip.id)
    assert c_fast.speed == Fraction(2)
    assert c_fast.duration == orig_dur // 2
    assert window.audio_speed_readout.text() == '2.00×'

    # 0.5x slow-down via MCP set_clip_speed works on audio clips too and doubles duration!
    handler = CutCatMCPHandler(lambda: window.editor, on_changed=window.changed, window=window)
    res = handler.call_tool('set_clip_speed', {'clip_id': clip.id, 'speed': 0.5})
    assert res['ok'] is True and clip.id in res['clips']
    c_slow = next(c for c in window.project.clips if c.id == clip.id)
    assert c_slow.speed == Fraction(1, 2)
    assert c_slow.duration == orig_dur * 2

    # Real export of slowed-down audio-only project produces valid 4.0s AAC stream!
    out_mp4 = tmp_path / 'slow_audio_export.mp4'
    engine = RenderEngine(timeout=90)
    try:
        rendered = engine.render(window.project, out_mp4)
        assert rendered.is_file() and rendered.stat().st_size > 1000
    finally:
        engine.close()
    pr = subprocess.run(
        [ffprobe_binary(), '-v', 'error', '-show_format', '-show_streams', '-print_format', 'json', str(out_mp4)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(pr.stdout)
    a_streams = [s for s in info['streams'] if s.get('codec_type') == 'audio']
    assert len(a_streams) == 1
    assert 3.6 <= float(info['format']['duration']) <= 4.4


def test_media_bin_thumbnail_true_brightness_no_gray_veil_and_hdr_log_tonemap(window):
    """Ensure media bin cards never leak a dark badge brush over the image and tone-map HDR/Log cleanly."""
    from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
    from lumen.model import Media
    from lumen.ui_thumbnails import _apply_apple_log_preview, _hdr_or_gamut_filter, thumbnail_color_info

    # 1) Regression guard against dark brush leak in _decorate_media_card:
    # A bright (220, 180, 120) source frame must stay exact (220, 180, 120) across the upper 65% of the card!
    m = Media(
        id='hdr1', name='clip_hlg.mp4', path='clip_hlg.mp4', duration=6.0,
        width=3840, height=2160, has_video=True, has_audio=True,
        color_space='bt2020nc', color_transfer='arib-std-b67', color_primaries='bt2020', color_range='tv',
    )
    src = QPixmap(312, 176)
    src.fill(QColor(220, 180, 120))
    icon = window._decorate_media_card(src, m, 156, 88)
    for mode in (QIcon.Mode.Normal, QIcon.Mode.Selected, QIcon.Mode.Active):
        img = icon.pixmap(156, 88, mode).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        r, g, b, a = img.pixelColor(img.width() // 2, 22).getRgb()
        assert abs(r - 220) <= 3 and abs(g - 180) <= 3 and abs(b - 120) <= 3 and a == 255

    # 2) HLG / PQ HDR metadata produces a Mobius Rec.709 tone-mapping chain
    cinfo = thumbnail_color_info(m)
    assert cinfo == ('bt2020nc', 'arib-std-b67', 'bt2020', 'tv', 'rec709')
    vf = _hdr_or_gamut_filter(cinfo)
    assert 'arib-std-b67' in vf and 'tonemap=tonemap=mobius' in vf and 'p=709:t=709' in vf

    # 3) Apple Log mid-gray input lifts into natural SDR range instead of staying flat muddy gray
    flat_log = bytes([110, 110, 110] * (8 * 8))
    lifted = _apply_apple_log_preview(flat_log, 8, 8)
    assert len(lifted) == len(flat_log)
    assert lifted != flat_log

