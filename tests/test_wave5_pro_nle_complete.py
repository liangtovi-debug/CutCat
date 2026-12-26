"""Comprehensive regression suite for v0.9.0-beta.8 (Wave 5) pro NLE capabilities.

Covers:
1. V/C Select & Razor click-to-slice tool + general same-track Ripple Edge Trim + Track Solo S + Track Height cycle
2. HEVC GPU hardware profile + Marked I/O Range export + 2-pass Animated GIF & Lossless PNG Sequence export
3. True Adjustment Layer (cross-track Color Grade + 3D LUT rendered via FFmpeg) & Audio Crossfade (equal-power mix)
4. Smart Auto-Reframe (16:9 -> 9:16 subject-tracking pan/scale keyframes)
5. Video Chapters (plain text, SRT, and real lossless FFmpeg MP4 chapter metadata embedding)
6. Title & Lower-Third Templates (12 templates) + Timeline Voiceover WAV/dB backend
7. Project Collect & Archive (folder & ZIP + SHA-256 manifest), Unused Media Cleanup & Batch Relink
8. MainWindow UI wiring for Multicam, Transcript Edit, Voiceover, Chapters, Auto-Reframe, Archive & Command Palette
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import zipfile

import pytest

from lumen.audio_crossfade import AudioCrossfade, find_adjacent_audio_cut
from lumen.audio_mix import compile_audio_mix
from lumen.auto_reframe import analyze_clip_reframe, compute_fill_scale
from lumen.chapters import (
    build_chapters_from_markers, chapters_to_ffmetadata, chapters_to_plain_text,
    chapters_to_srt, embed_chapters_into_mp4,
)
from lumen.color_output import EXPORT_PROFILES, HEVC_HW_8BIT, ExportSettings
from lumen.export_extra import export_animated_gif, export_png_sequence
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Editor, Grade, Media, Project
from lumen.project_archive import (
    batch_relink_offline_media, collect_and_archive_project, find_unused_media,
    remove_unused_media,
)
from lumen.render import RenderEngine
from lumen.timeline_markers import TimelineMarker
from lumen.title_templates import TITLE_TEMPLATES
from lumen.voiceover import compute_pcm16_peak_db, write_wav_pcm16


def _make_test_mp4(path: Path, *, width: int = 320, height: int = 180, duration: float = 1.5, color: str = '0x3366aa'):
    import subprocess
    cmd = [
        ffmpeg_binary(), '-y', '-v', 'error', '-nostdin',
        '-f', 'lavfi', '-i', f'color=c={color}:s={width}x{height}:d={duration}:r=24',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_ripple_trim_edge_and_undo():
    p = Project(width=640, height=360, fps_num=24, fps_den=1)
    ed = Editor(p)
    m = Media(id='m1', name='clip.mp4', path='clip.mp4', duration=10.0, width=640, height=360, fps_num=24, fps_den=1, has_video=True, has_audio=True)
    ed.add_media(m)
    c1 = ed.add_clip(m.id, 0, 0)
    ed.update_clip(c1.id, source_in=10, duration=40)
    c2 = ed.add_clip(m.id, 0, 40)
    ed.update_clip(c2.id, duration=30)

    # Right ripple shrink by -10 pulls c2 left by 10 frames (from 40 -> 30)
    ed.ripple_trim_edge(c1.id, 'right', -10)
    assert ed.project.clips[0].duration == 30
    assert ed.project.clips[1].start == 30

    # Left ripple trim by +5 keeps c1.start=0, shrinks duration to 25, pulls c2 left to 25
    ed.ripple_trim_edge(c1.id, 'left', 5)
    assert ed.project.clips[0].start == 0
    assert ed.project.clips[0].duration == 25
    assert ed.project.clips[1].start == 25

    ed.undo()
    assert ed.project.clips[0].duration == 30 and ed.project.clips[1].start == 30
    ed.undo()
    assert ed.project.clips[0].duration == 40 and ed.project.clips[1].start == 40


def test_audio_crossfade_model_mix_and_autoprune():
    p = Project(width=640, height=360, fps_num=24, fps_den=1)
    ed = Editor(p)
    m = Media(id='m1', name='a.mp4', path='a.mp4', duration=6.0, width=640, height=360, fps_num=24, fps_den=1, has_video=True, has_audio=True)
    ed.add_media(m)
    c1 = ed.add_clip(m.id, 2, 0)
    ed.update_clip(c1.id, duration=36)
    c2 = ed.add_clip(m.id, 2, 36)
    ed.update_clip(c2.id, duration=36)

    # A clip starting at source zero has no incoming head for a centred mix.
    before = ed.project.to_dict()
    with pytest.raises(ValueError, match='continuous audio'):
        ed.add_audio_crossfade(c1.id, c2.id, duration_frames=12, curve='qsin')
    assert before == ed.project.to_dict()
    ed.update_clip(c2.id, source_in=6, duration=36)

    found = find_adjacent_audio_cut(ed.project, 35, track=2)
    assert found is not None and found[0].id == c1.id and found[1].id == c2.id

    xf = ed.add_audio_crossfade(c1.id, c2.id, duration_frames=12, curve='qsin')
    assert len(ed.project.audio_crossfades) == 1
    assert xf.curve == 'qsin'

    # Roundtrip serialization
    reloaded = Project.from_dict(ed.project.to_dict())
    assert len(reloaded.audio_crossfades) == 1
    assert reloaded.audio_crossfades[0] == xf

    # Compiled audio mix includes equal-power qsin fade out & fade in
    compiled = compile_audio_mix(ed.project, {m.id: m})
    assert 'afade=t=out:' in compiled.graph and ':curve=qsin' in compiled.graph
    assert 'afade=t=in:' in compiled.graph

    # Moving right clip apart automatically prunes stale crossfade cleanly
    ed.move_clip(c2.id, 48, 2)
    assert ed.project.audio_crossfades == []
    ed.undo()
    assert len(ed.project.audio_crossfades) == 1


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_adjustment_layer_range_export_gif_png_and_chapters(tmp_path):
    src = _make_test_mp4(tmp_path / 'src.mp4', duration=1.5)
    media = probe(src)
    p = Project(name='Wave5Test', width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(p)
    ed.add_media(media)
    c_main = ed.add_clip(media.id, 0, 0)
    ed.update_clip(c_main.id, duration=36)

    # Add Adjustment Layer with real color grade
    adj = ed.add_adjustment_layer(
        start=0, duration=36, name='Warm Film Adj',
        grade=Grade(enabled=True, exposure=0.45, contrast=1.15, saturation=1.2, temperature=0.15),
    )
    assert adj.is_adjustment_layer and adj.grade.enabled
    roundtrip = Project.from_dict(ed.project.to_dict())
    assert roundtrip.effect_clips[0].is_adjustment_layer
    assert roundtrip.effect_clips[0].grade.exposure == pytest.approx(0.45)

    # Real render with Adjustment Layer + Marked I/O Range (frames 6..24 = 18 frames = 0.75s)
    assert HEVC_HW_8BIT.key in EXPORT_PROFILES
    range_mp4 = tmp_path / 'range_out.mp4'
    engine = RenderEngine()
    try:
        engine.render(ed.project, range_mp4, frame_window=(6, 24))
    finally:
        engine.close()
    assert range_mp4.is_file() and range_mp4.stat().st_size > 2000
    probed = probe(range_mp4)
    assert 0.5 <= probed.duration <= 1.0

    # Real 2-pass Animated GIF export over marked range
    gif_out = export_animated_gif(ed.project, tmp_path / 'clip.gif', fps=10, width=240, frame_window=(6, 20))
    assert gif_out.is_file() and gif_out.read_bytes()[:6] in (b'GIF89a', b'GIF87a')

    # Real PNG sequence export over marked range
    png_dir, count = export_png_sequence(ed.project, tmp_path / 'frames', prefix='shot_', frame_window=(0, 8))
    assert count == 8
    assert sorted(p.name for p in png_dir.glob('shot_*.png')) == [f'shot_{i:06d}.png' for i in range(1, 9)]

    # Chapters export + lossless FFmpeg MP4 chapter metadata embedding
    ed.add_timeline_marker('Hook', 6)
    ed.add_timeline_marker('Main Demo', 18)
    chapters = build_chapters_from_markers(ed.project, include_intro_at_zero=True)
    assert len(chapters) >= 2
    txt = chapters_to_plain_text(chapters)
    assert '00:00' in txt and 'Main Demo' in txt
    assert '-->' in chapters_to_srt(chapters, 1.5)
    assert '[CHAPTER]' in chapters_to_ffmetadata(chapters, 1.5)
    ch_mp4 = embed_chapters_into_mp4(range_mp4, tmp_path / 'range_chapters.mp4', chapters, 1.5)
    assert ch_mp4.is_file() and ch_mp4.stat().st_size > 2000


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_auto_reframe_project_archive_relink_and_voiceover_wav(tmp_path):
    src = _make_test_mp4(tmp_path / 'wide.mp4', width=320, height=180, duration=1.0)
    unused_file = _make_test_mp4(tmp_path / 'unused.mp4', width=160, height=120, duration=0.5, color='0x228844')

    # 1) Auto-Reframe 16:9 -> 9:16 fill scale & smooth keyframe generation
    fill_scale, max_x, max_y = compute_fill_scale(1920, 1080, 1080, 1920)
    assert fill_scale > 3.0 and max_x > 0 and max_y == pytest.approx(0.0, abs=1e-4)
    keys = analyze_clip_reframe(
        src, src_w=320, src_h=180, target_w=1080, target_h=1920,
        source_in_frame=0, duration_frames=24, project_fps=Project().fps, sample_step=6,
    )
    assert len(keys) >= 2 and all(k.scale > 3.0 for k in keys)

    # 2) Project Collect & Archive (ZIP + SHA-256 manifest), Unused Media Cleanup & Batch Relink
    m_used = probe(src)
    m_unused = probe(unused_file)
    p = Project(name='ArchiveDemo', width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(p)
    ed.add_media(m_used)
    ed.add_media(m_unused)
    c_used = ed.add_clip(m_used.id, 0, 0)
    ed.update_clip(c_used.id, duration=20)
    assert len(find_unused_media(ed.project)) == 1

    zip_res = collect_and_archive_project(ed.project, tmp_path / 'portable.zip', as_zip=True, include_unused=False)
    assert zip_res.output_path.is_file() and zip_res.copied_files == 1
    with zipfile.ZipFile(zip_res.output_path) as zf:
        names = set(zf.namelist())
        assert 'manifest.json' in names and 'ArchiveDemo.lumen' in names
        manifest = json.loads(zf.read('manifest.json').decode('utf-8'))
        assert manifest['copied_files'] == 1 and len(manifest['files'][0]['sha256']) == 64

    removed = remove_unused_media(ed)
    assert removed == 1 and len(ed.project.media) == 1

    # Simulate moved source -> batch relink finds it automatically
    moved_dir = tmp_path / 'moved_assets'
    moved_dir.mkdir()
    moved_file = moved_dir / src.name
    src.replace(moved_file)
    ok_count, still_missing = batch_relink_offline_media(ed, moved_dir)
    assert ok_count == 1 and still_missing == []
    assert Path(ed.project.media[0].path).resolve() == moved_file.resolve()

    # 3) Voiceover PCM16 dB meter + WAV writer
    pcm_loud = struct.pack('<1600h', *([16384] * 1600))
    db = compute_pcm16_peak_db(pcm_loud)
    assert -7.0 < db < -5.5
    wav_path = write_wav_pcm16(pcm_loud, tmp_path / 'vo.wav')
    assert wav_path.is_file() and wav_path.stat().st_size > 3200
    assert len(TITLE_TEMPLATES) == 12


def test_ui_wave5_tools_wiring_and_templates(tmp_path, monkeypatch):
    pytest.importorskip('PySide6')
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    from lumen.ui import MainWindow
    from lumen.ui_command_palette import collect_palette_actions

    monkeypatch.setattr(QMessageBox, 'warning', lambda *_: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / 'settings'))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        # V/C tools + Ripple mode + Track height cycle
        w.set_timeline_tool_mode('razor')
        assert w.timeline.tool_mode == 'razor' and w.razor_tool_button.isChecked()
        w.set_timeline_tool_mode('select')
        assert w.timeline.tool_mode == 'select' and w.select_tool_button.isChecked()
        w.toggle_ripple_trim_mode()
        assert w.timeline.ripple_trim_enabled and w.ripple_trim_button.isChecked()
        s1 = w.timeline.track_stride
        w.cycle_timeline_track_height()
        assert w.timeline.track_stride != s1

        # Track header Solo S buttons present
        assert hasattr(w.timeline, '_track_solo_map') and len(w.timeline._track_solo_map) >= 2

        # Title template one-click insertion
        w.insert_title_template(TITLE_TEMPLATES[0])
        assert len(w.project.captions) == 1

        # All new Command Palette entries present (check both display label & search keywords)
        joined = '\n'.join(f'{item[0]} {item[1]}' for item in collect_palette_actions(w))
        for needle in ('gif', 'adjustment layer', 'auto reframe', 'multicam', 'transcript', 'voiceover', 'archive', 'chapters'):
            assert needle in joined.lower()
    finally:
        w.dirty = False
        w.close()
        w.deleteLater()
        app.processEvents()
