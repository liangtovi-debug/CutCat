"""Tests for Beat-Synced AMV auto-cut & Cubic-Bezier rhythm motion engine and UI."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen.beat_amv import (
    AMV_MOTION_STYLES,
    build_amv_motion_keyframes,
    extract_beat_marker_frames,
    select_beat_cut_frames,
)
from lumen.clip_motion import parse_bezier_interpolation, validate_motion_keyframes
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Media, Project
from lumen.render import RenderEngine
from lumen.ui import MainWindow
from lumen.ui_beat_amv import AMVBeatSyncDialog
from lumen.ui_command_palette import collect_palette_actions


def _make_test_video(path: Path, width: int = 160, height: int = 120, frames: int = 60) -> Path:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'testsrc2=s={width}x{height}:r=24:d={frames / 24:.6f}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def test_select_beat_cut_frames_cadence_and_min_gap():
    beats = [0, 10, 20, 30, 40, 50, 58, 60]
    assert select_beat_cut_frames(beats, 0, 60, cadence=1, min_segment_frames=6) == [10, 20, 30, 40, 50]
    assert select_beat_cut_frames(beats, 0, 60, cadence=2, min_segment_frames=6) == [10, 30, 50]
    assert select_beat_cut_frames(beats, 0, 60, cadence=4, min_segment_frames=6) == [10, 50]
    assert select_beat_cut_frames(beats, 0, 60, cadence=0) == []


@pytest.mark.parametrize('style', [s for s in AMV_MOTION_STYLES if s != 'none'])
@pytest.mark.parametrize('duration', [2, 6, 24, 90])
def test_build_amv_motion_keyframes_valid_and_bezier(style, duration):
    keys0 = build_amv_motion_keyframes(duration, style=style, intensity=1.1, clip_index=0, canvas_width=1280)
    keys1 = build_amv_motion_keyframes(duration, style=style, intensity=1.1, clip_index=1, canvas_width=1280)
    validate_motion_keyframes(keys0)
    validate_motion_keyframes(keys1)
    assert keys0[0].frame == 0 and keys0[-1].frame == duration - 1
    assert parse_bezier_interpolation(keys0[0].interpolation) is not None
    if style == 'whip_pan':
        assert keys0[0].x > 0 and keys1[0].x < 0
    if style == 'cinematic_breath':
        assert keys0[0].scale < keys0[-1].scale and keys1[0].scale > keys1[-1].scale


def test_editor_apply_beat_amv_single_undo_and_roundtrip():
    m = Media(id='m1', path='anime.mp4', name='anime.mp4', duration=10.0,
              width=1280, height=720, fps_num=24, fps_den=1, has_video=True, has_audio=True)
    p = Project(width=1280, height=720, fps_num=24, fps_den=1, media=[m],
                clips=[Clip('c1', 'm1', 0, 0, 0, 120)])
    editor = Editor(p)
    editor.add_beat_markers([24, 48, 72, 96], 120.0, clip_start=0, clip_end=120, soundtrack_clip_id='c1')
    frames, bpm = extract_beat_marker_frames(editor.project)
    assert frames == [24, 48, 72, 96] and bpm == pytest.approx(120.0)

    before = deepcopy(editor.project)
    undo_depth = len(editor._undo)
    pieces = editor.apply_beat_amv_cuts_and_motion(
        ['c1'], beat_frames=frames, cadence=1, motion_style='zoom_punch', intensity=1.0,
    )
    assert len(pieces) == 5
    assert [c.start for c in pieces] == [0, 24, 48, 72, 96]
    assert [c.duration for c in pieces] == [24, 24, 24, 24, 24]
    assert all(len(c.motion_keyframes) == 3 for c in pieces)
    assert all(parse_bezier_interpolation(c.motion_keyframes[0].interpolation) is not None for c in pieces)
    assert len(editor._undo) == undo_depth + 1

    # Full serialization round-trip preserves beat cuts + Bezier motion
    restored = Project.from_dict(editor.project.to_dict())
    assert restored == editor.project

    # Single Undo reverts BOTH splits and Bezier motion atomically
    assert editor.undo()
    assert editor.project == before
    assert editor.redo()
    assert len(editor.project.clips) == 5


def test_real_beat_amv_mp4_export(tmp_path):
    src = _make_test_video(tmp_path / 'amv_src.mp4', width=160, height=120, frames=36)
    media = probe(str(src)); media.id = 'm_src'
    p = Project(width=160, height=120, fps_num=24, fps_den=1, media=[media],
                clips=[Clip('c1', 'm_src', 0, 0, 0, 36)])
    editor = Editor(p)
    pieces = editor.apply_beat_amv_cuts_and_motion(
        ['c1'], beat_frames=[12, 24], cadence=1, motion_style='zoom_punch', intensity=1.0,
    )
    assert len(pieces) == 3

    engine = RenderEngine()
    try:
        out_mp4 = tmp_path / 'beat_amv_out.mp4'
        engine.render(editor.project, str(out_mp4), export_profile='h264_8bit')
    finally:
        engine.close()
    info = probe(str(out_mp4))
    assert info.width == 160 and info.height == 120 and info.duration >= 1.4


def test_amv_dialog_and_palette_workflow(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        # Command palette includes Beat-Sync AMV Studio
        actions = collect_palette_actions(w)
        assert any('漫剪' in kw and '卡点' in kw for _, kw, _ in actions)

        src = _make_test_video(tmp_path / 'ui_amv.mp4', width=160, height=120, frames=60)
        media = probe(str(src)); media.id = 'm_ui'
        w.editor.add_media(media)
        clip = w.editor.add_clip(media.id, 0, start=0)
        w.editor.add_beat_markers([15, 30, 45], 128.0, clip_start=0, clip_end=60)
        w.changed()
        w.select_clip(clip.id)

        dlg = AMVBeatSyncDialog(w)
        assert '3' in dlg.beat_status_label.text() and '128 BPM' in dlg.beat_status_label.text()
        assert dlg.apply_btn.isEnabled()

        # Switch to every beat + whip pan + amv_pro FX and apply
        dlg.cadence_combo.setCurrentIndex(0)  # cadence=1
        dlg.style_combo.setCurrentIndex(1)    # whip_pan
        dlg.fx_combo.setCurrentIndex(3)       # amv_pro (film_grain + alternating rgb_split)
        assert '0.20, 1.00, 0.22, 1.00' in dlg.curve_readout.text()
        dlg._apply()
        assert len(w.project.clips) == 4
        assert all(c.motion_keyframes for c in w.project.clips)
        assert [len(c.effects) for c in w.project.clips] == [1, 2, 1, 2]
        assert w.project.clips[1].effects[1].kind == 'rgb_split'

        # Single Ctrl+Z reverts entire AMV pass (cuts + Bezier motion + ClipEffects)
        w.undo()
        assert len(w.project.clips) == 1
        assert not w.project.clips[0].motion_keyframes
        assert not w.project.clips[0].effects
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()


def test_beat_marker_scope_never_mixes_tracks_or_prefix_notes():
    from types import SimpleNamespace
    from lumen.timeline_markers import TimelineMarker

    marker = lambda key, at, comment, owner=None, end=None: TimelineMarker(
        key, key, comment, 'cyan', at, end, owner)
    project = SimpleNamespace(timeline_markers=[
        marker('dialogue', 12, 'auto-beat · 80 BPM', 'voice'),
        marker('music1', 18, 'auto-beat · 120 BPM', 'music'),
        marker('music2', 42, 'auto-beat · 120 BPM', 'music'),
        marker('legacy', 24, 'auto-beat · 110 BPM'),
        marker('prefix-note', 30, 'auto-beat check later'),
        marker('range', 32, 'auto-beat', end=40),
    ])
    assert extract_beat_marker_frames(project) == ([12, 18, 24, 42], 80)
    assert extract_beat_marker_frames(project, soundtrack_clip_id='music') == ([18, 42], 120)
    assert extract_beat_marker_frames(project, soundtrack_clip_id='missing') == ([], None)
    assert extract_beat_marker_frames(project, legacy_only=True) == ([24], 110)


def test_amv_uses_visible_soundtrack_for_preview_apply_and_undo(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec',
                   ui_language='zh-CN')
    try:
        editor = w.editor
        editor.add_media(Media(id='picture', path='picture.mp4', name='picture.mp4',
                                   duration=6, width=160, height=120, fps_num=24, fps_den=1,
                                   has_video=True, has_audio=True))
        for name in ('music', 'voice'):
            editor.add_media(Media(id=name, path=f'{name}.wav', name=f'{name}.wav',
                                   duration=6, has_audio=True, has_video=False))
        video = editor.add_clip('picture', 0, start=0)
        music = editor.add_clip('music', 2, start=0)
        voice = editor.add_clip('voice', 3, start=0)
        for clip, frames, bpm in ((video, [12, 24], 60), (music, [18, 42], 120),
                                  (voice, [20, 40, 60], 90)):
            editor.add_beat_markers(frames, bpm, clip_start=clip.start,
                                    clip_end=clip.end, soundtrack_clip_id=clip.id)
        w.changed()
        w.select_clip(video.id)
        dlg = AMVBeatSyncDialog(w)
        try:
            dlg.cadence_combo.setCurrentIndex(0)
            dlg.style_combo.setCurrentIndex(dlg.style_combo.findData('none'))
            assert dlg.soundtrack_combo.currentData() == music.id
            assert '120 BPM' in dlg.beat_status_label.text()
            assert '2 处切点' in dlg.summary_label.text()
            dlg.soundtrack_combo.setCurrentIndex(dlg.soundtrack_combo.findData(voice.id))
            assert '90 BPM' in dlg.beat_status_label.text()
            assert '3 处切点' in dlg.summary_label.text()
            dlg.soundtrack_combo.setCurrentIndex(dlg.soundtrack_combo.findData(music.id))
            before = deepcopy(w.project)
            dlg._apply()
            assert [c.start for c in w.project.clips if c.track == video.track] == [0, 18, 42]
            expected_points = [(m.id, m.start_frame) for m in before.timeline_markers]
            assert [(m.id, m.start_frame) for m in w.project.timeline_markers] == expected_points
            assert [m for m in w.project.timeline_markers if m.soundtrack_clip_id in {music.id, voice.id}] == [
                        m for m in before.timeline_markers if m.soundtrack_clip_id in {music.id, voice.id}]
            w.undo()
            assert w.project == before
        finally:
            dlg.close()
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()


def test_amv_detects_only_the_chosen_real_audio_file(tmp_path):
    import wave
    import numpy as np
    from lumen.audio_beat import SAMPLE_RATE
    from lumen.timeline_markers import TimelineMarker

    def kick_wav(name, bpm):
        pcm = np.zeros(SAMPLE_RATE * 6, dtype=np.float64)
        t = np.arange(int(SAMPLE_RATE * .08)) / SAMPLE_RATE
        kick = .9 * np.sin(2 * np.pi * 80 * t) * np.exp(-t * 35)
        for time in np.arange(.25, 5.8, 60 / bpm):
            start = round(time * SAMPLE_RATE)
            pcm[start:start + len(kick)] += kick
        path = tmp_path / f'{name}.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
            wav.writeframes(np.rint(32767 * pcm).astype('<i2').tobytes())
        return path

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='en')
    try:
        editor = w.editor
        for name, bpm in [('fast', 120), ('slow', 80)]:
            media = probe(str(kick_wav(name, bpm)))
            media.id = name
            editor.add_media(media)
        fast = editor.add_clip('fast', 2, start=0)
        slow = editor.add_clip('slow', 3, start=0)
        manual = editor.add_timeline_marker('Review', 11, comment='auto-beat check later')
        fast_markers = editor.add_beat_markers([15, 30, 45], 120, clip_start=0,
                                              clip_end=fast.end, soundtrack_clip_id=fast.id)
        w.changed()
        w.select_clip(fast.id)
        dlg = AMVBeatSyncDialog(w)
        try:
            assert dlg.soundtrack_combo.currentData() == fast.id
            dlg.soundtrack_combo.setCurrentIndex(dlg.soundtrack_combo.findData(slow.id))
            assert 'No beat markers for this source' in dlg.beat_status_label.text()
            dlg.detect_beats_btn.click()
            new = [m for m in w.project.timeline_markers if m.soundtrack_clip_id == slow.id]
            assert len(new) >= 6
            assert all(type(m) is TimelineMarker for m in new)
            assert 76 <= extract_beat_marker_frames(w.project, soundtrack_clip_id=slow.id)[1] <= 84
            assert [m for m in w.project.timeline_markers if m.soundtrack_clip_id != slow.id] == [
                manual, *fast_markers]
            assert '120 BPM' not in dlg.beat_status_label.text()
        finally:
            dlg.close()
    finally:
        w.dirty = False
        w.close()
        app.processEvents()
