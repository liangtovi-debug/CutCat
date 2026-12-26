"""Comprehensive Wave 7 Studio Master verification suite (all 12 new NLE capabilities)."""
from __future__ import annotations

import os
from pathlib import Path
import wave

import cv2
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from lumen import media_process as subprocess
from lumen.audio_fx_rack import AudioFxRack, compile_audio_fx_rack
from lumen.audio_mix import compile_audio_mix
from lumen.audio_sidechain import SidechainDuckSettings, render_sidechain_ducked_bgm
from lumen.audio_sync import align_clips_by_audio_waveform, compute_audio_sync_offset
from lumen.bilingual_captions import (
    export_bilingual_srt, merge_bilingual_srt_into_editor,
    split_stacked_bilingual_to_dual_layers,
)
from lumen.burnin import BurnInSettings, export_review_with_burnin
from lumen.cinema_optics import (
    CinemaOpticsSettings, apply_cinema_optics_rgb, deflicker_filters,
)
from lumen.live_preview_cache import render_live_composite_frame
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Project
from lumen.music_remix import remix_music_to_duration
from lumen.render import RenderEngine
from lumen.screen_recorder import ScreenCaptureConfig, build_screen_record_command
from lumen.sequences_snapshots import (
    create_sequence, restore_version_snapshot, save_version_snapshot, switch_sequence,
)
from lumen.smart_bins import evaluate_smart_bin, inspect_media_metadata
from lumen.storyboard_export import (
    export_shot_list_csv, export_storyboard_html, export_storyboard_png,
)


def _make_video(path: Path, *, color='0x3060c0', duration=1.5, width=160, height=90, fps=30, tone_hz=440) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'color=c={color}:s={width}x{height}:r={fps}:d={duration}',
        '-f', 'lavfi', '-i', f'sine=frequency={tone_hz}:sample_rate=48000:duration={duration}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return path


def _write_wav(path: Path, samples_stereo: np.ndarray, sr: int = 48000) -> Path:
    pcm = np.round(np.clip(samples_stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_clip_disable_color_label_render_and_audio_skip(tmp_path):
    bg = _make_video(tmp_path / 'bg.mp4', color='0x10a020', duration=0.8)
    fg = _make_video(tmp_path / 'fg.mp4', color='0xe02020', duration=0.8)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m_bg = ed.add_media(probe(bg))
    m_fg = ed.add_media(probe(fg))
    c_bg = ed.add_clip(m_bg.id, 0, 0)
    c_fg = ed.add_clip(m_fg.id, 1, 0)
    ed.update_clip(c_bg.id, duration=10)
    ed.update_clip(c_fg.id, duration=10)

    # Default omits enabled & color_label
    raw_default = ed.project.to_dict()['clips'][1]
    assert 'enabled' not in raw_default and 'color_label' not in raw_default

    # Disable top red clip & assign color label
    ed.update_clip(c_fg.id, enabled=False, color_label='violet')
    raw = ed.project.to_dict()
    assert raw['clips'][1]['enabled'] is False
    assert raw['clips'][1]['color_label'] == 'violet'
    reloaded = Project.from_dict(raw)
    assert reloaded.clips[1].enabled is False and reloaded.clips[1].color_label == 'violet'

    # Audio mix skips disabled clip
    mix = compile_audio_mix(reloaded, {m_bg.id: m_bg, m_fg.id: m_fg})
    assert len(mix.source_ids) == 1 and mix.source_ids[0] == m_bg.id

    # Live preview skips disabled top red clip -> shows green background
    live = render_live_composite_frame(reloaded, 2, max_width=160)
    assert live is not None and int(live[45, 80, 1]) > int(live[45, 80, 0]) + 40

    # FFmpeg render skips disabled top red clip -> shows green background
    out = tmp_path / 'disabled_clip.mp4'
    RenderEngine().render(reloaded, out)
    cap = cv2.VideoCapture(str(out))
    ok, bgr = cap.read()
    cap.release()
    assert ok and int(bgr[45, 80, 1]) > int(bgr[45, 80, 2]) + 40


def test_multi_sequence_and_version_snapshots_roundtrip(tmp_path):
    v = _make_video(tmp_path / 'seq.mp4', duration=1.0)
    ed = Editor(Project(name='Master', width=1280, height=720, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    ed.add_clip(m.id, 0, 0)

    snap = save_version_snapshot(ed, 'v1 Rough Cut', note='Initial layout')
    assert len(ed.project.version_snapshots) == 1

    seq2 = create_sequence(ed, 'Vertical 9:16', width=1080, height=1920, duplicate_current=False)
    assert ed.project.width == 1080 and ed.project.height == 1920 and len(ed.project.clips) == 0
    assert len(ed.project.sequences) == 2

    # Switch back to Sequence 1
    switch_sequence(ed, ed.project.sequences[0].id)
    assert ed.project.width == 1280 and len(ed.project.clips) == 1

    # Mutate & restore snapshot
    ed.delete_clip(ed.project.clips[0].id)
    assert len(ed.project.clips) == 0
    restore_version_snapshot(ed, snap.id)
    assert len(ed.project.clips) == 1

    # Full JSON roundtrip
    reloaded = Project.from_dict(ed.project.to_dict())
    assert len(reloaded.sequences) == 2 and len(reloaded.version_snapshots) == 1
    assert reloaded.active_sequence_id == ed.project.active_sequence_id


def test_smart_bins_and_media_metadata_inspector(tmp_path):
    land = _make_video(tmp_path / 'land.mp4', width=160, height=90, duration=1.0)
    port = _make_video(tmp_path / 'port.mp4', width=90, height=160, duration=1.0)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    ml = ed.add_media(probe(land))
    mp = ed.add_media(probe(port))
    ed.add_clip(ml.id, 0, 0)

    assert len(evaluate_smart_bin(ed.project, 'all')) == 2
    assert [m.id for m in evaluate_smart_bin(ed.project, 'landscape')] == [ml.id]
    assert [m.id for m in evaluate_smart_bin(ed.project, 'portrait')] == [mp.id]
    assert [m.id for m in evaluate_smart_bin(ed.project, 'used')] == [ml.id]
    assert [m.id for m in evaluate_smart_bin(ed.project, 'unused')] == [mp.id]

    meta = inspect_media_metadata(land)
    assert meta.resolution == '160×90' and meta.video_codec == 'h264' and meta.audio_sample_rate == 48000


def test_audio_waveform_auto_sync_fft_cross_correlation(tmp_path):
    sr = 48000
    rng = np.random.default_rng(42)
    # 2.5s reference with distinct bursty fingerprint at t=0.8s..1.4s
    ref = np.zeros((int(sr * 2.5), 2), dtype=np.float32)
    burst = rng.standard_normal(int(sr * 0.6)).astype(np.float32) * 0.4
    ref[int(sr * 0.8):int(sr * 1.4), 0] = burst
    ref[int(sr * 0.8):int(sr * 1.4), 1] = burst
    # Target starts 0.40s AFTER ref (so burst appears at t=0.4s inside target!)
    tgt = np.zeros((int(sr * 2.0), 2), dtype=np.float32)
    tgt[int(sr * 0.4):int(sr * 1.0), 0] = burst
    tgt[int(sr * 0.4):int(sr * 1.0), 1] = burst

    p_ref = _write_wav(tmp_path / 'cam_scratch.wav', ref, sr)
    p_tgt = _write_wav(tmp_path / 'lav_mic.wav', tgt, sr)
    offset_s, offset_f, conf = compute_audio_sync_offset(p_ref, p_tgt, fps=30.0)
    assert abs(offset_s - 0.40) < 0.02
    assert abs(offset_f - 12) <= 1
    assert conf > 0.4

    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    mr = ed.add_media(probe(p_ref))
    mt = ed.add_media(probe(p_tgt))
    c_ref = ed.add_clip(mr.id, 2, 10)
    c_tgt = ed.add_clip(mt.id, 3, 0)
    res = align_clips_by_audio_waveform(ed, c_ref.id, c_tgt.id)
    assert abs(ed._clip(c_tgt.id).start - (10 + 12)) <= 1
    assert res.offset_frames in (11, 12, 13)
    ed.undo()
    assert ed._clip(c_tgt.id).start == 0


def test_cinema_optics_halation_defish_ca_flare_deflicker_and_render(tmp_path):
    # Dark frame with a bright white lamp box in center
    img = np.full((90, 160, 3), 0.05, dtype=np.float32)
    img[38:52, 72:88, :] = 1.0
    opt = CinemaOpticsSettings(
        enabled=True, halation_amount=0.8, halation_threshold=0.7, halation_radius=16.0,
        lens_k1=-0.15, chromatic_aberration=0.4, anamorphic_flare=0.5, deflicker_strength=0.4,
    )
    out_rgb = apply_cinema_optics_rgb(img, opt)
    assert out_rgb.shape == img.shape and np.all(np.isfinite(out_rgb))
    # Above lamp (y=36, x=80): physical red-orange film halation glow (R > B)
    assert float(out_rgb[36, 80, 0]) > 0.12
    assert float(out_rgb[36, 80, 0]) > float(out_rgb[36, 80, 2]) + 0.04
    # Horizontally right of lamp (y=45, x=92): cyan anamorphic streak flare (B > R)
    assert float(out_rgb[45, 92, 2]) > float(out_rgb[45, 92, 0]) + 0.02
    assert any('deflicker=' in f for f in deflicker_filters(opt))

    v = _make_video(tmp_path / 'opt.mp4', color='0xe8e8e8', duration=0.5)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    assert 'optics' not in ed.project.to_dict()['clips'][0]
    ed.update_clip(c.id, optics=opt)
    reloaded = Project.from_dict(ed.project.to_dict())
    assert reloaded.clips[0].optics.halation_amount == pytest.approx(0.8)
    out_mp4 = tmp_path / 'optics_out.mp4'
    RenderEngine().render(reloaded, out_mp4)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000


def test_burnin_timecode_watermark_and_logo_export(tmp_path):
    v = _make_video(tmp_path / 'rev.mp4', color='0x204080', duration=0.6)
    ed = Editor(Project(name='ClientCut', width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    ed.update_clip(c.id, duration=12)

    logo = tmp_path / 'logo.png'
    cv2.imwrite(str(logo), np.full((32, 64, 4), (255, 220, 80, 255), dtype=np.uint8))
    out = tmp_path / 'review_burnin.mp4'
    export_review_with_burnin(
        ed.project, out,
        BurnInSettings(show_timecode=True, watermark_text='DRAFT', logo_png_path=str(logo)),
    )
    assert out.is_file() and out.stat().st_size > 1000


def test_storyboard_contact_sheet_png_html_and_csv(tmp_path):
    v1 = _make_video(tmp_path / 's1.mp4', color='0xaa3030', duration=0.8)
    v2 = _make_video(tmp_path / 's2.mp4', color='0x30aa30', duration=0.8)
    ed = Editor(Project(name='BoardDemo', width=160, height=90, fps_num=30, fps_den=1))
    m1 = ed.add_media(probe(v1))
    m2 = ed.add_media(probe(v2))
    c1 = ed.add_clip(m1.id, 0, 0)
    ed.update_clip(c1.id, duration=15)
    c2 = ed.add_clip(m2.id, 0, 15)
    ed.update_clip(c2.id, duration=15)
    ed.add_timeline_marker('Hero Reveal', 5)

    p_png, n1 = export_storyboard_png(ed.project, tmp_path / 'board.png', columns=2)
    p_html, n2 = export_storyboard_html(ed.project, tmp_path / 'board.html')
    p_csv, n3 = export_shot_list_csv(ed.project, tmp_path / 'shots.csv')
    assert n1 == n2 == n3 == 2
    assert p_png.is_file() and p_png.stat().st_size > 2000
    assert 'Hero Reveal' in p_html.read_text(encoding='utf-8')
    assert 'Hero Reveal' in p_csv.read_text(encoding='utf-8-sig')


def test_smart_music_remix_shorten_and_extend(tmp_path):
    sr = 48000
    t = np.linspace(0.0, 5.0, sr * 5, endpoint=False, dtype=np.float32)
    # 120 BPM pulsed musical synth wave
    env = 0.25 + 0.5 * (np.sin(2 * np.pi * 2.0 * t) > 0.7).astype(np.float32)
    sig = env * np.sin(2 * np.pi * 220.0 * t)
    src_wav = _write_wav(tmp_path / 'song.wav', np.stack([sig, sig], axis=-1), sr)

    short = remix_music_to_duration(src_wav, tmp_path / 'short.wav', 2.5)
    assert abs(short.actual_seconds - 2.5) < 0.05 and short.output_path.is_file()

    long = remix_music_to_duration(src_wav, tmp_path / 'long.wav', 9.0)
    assert abs(long.actual_seconds - 9.0) < 0.05 and long.splice_count >= 1


def test_audio_pitch_shift_pan_and_true_sidechain_ducking(tmp_path):
    rack = AudioFxRack(enabled=True, pitch_semitones=4.0, pan=-0.5)
    filters = compile_audio_fx_rack(rack)
    assert any('asetrate=' in f for f in filters)
    assert any('atempo=' in f for f in filters)
    assert any('pan=stereo' in f for f in filters)
    reloaded = AudioFxRack.from_dict(rack.to_dict())
    assert reloaded.pitch_semitones == pytest.approx(4.0) and reloaded.pan == pytest.approx(-0.5)

    # True sidechain ducking test: constant BGM + loud voice in middle second -> middle drops!
    sr = 48000
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    bgm = np.sin(2 * np.pi * 300.0 * t) * 0.5
    vox = np.zeros_like(bgm)
    vox[sr:sr * 2] = np.sin(2 * np.pi * 700.0 * t[sr:sr * 2]) * 0.8
    p_bgm = _write_wav(tmp_path / 'bgm.wav', np.stack([bgm, bgm], axis=-1), sr)
    p_vox = _write_wav(tmp_path / 'vox.wav', np.stack([vox, vox], axis=-1), sr)
    out = render_sidechain_ducked_bgm(p_bgm, p_vox, tmp_path / 'ducked.wav', SidechainDuckSettings(ratio=10.0))
    with wave.open(str(out), 'rb') as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    mono = pcm.reshape(-1, 2).mean(axis=1)
    rms_quiet = float(np.sqrt(np.mean(mono[:sr // 2] ** 2)))
    rms_ducked = float(np.sqrt(np.mean(mono[int(sr * 1.2):int(sr * 1.8)] ** 2)))
    assert rms_ducked < rms_quiet * 0.6


def test_screen_recorder_command_builder_and_bilingual_subtitles(tmp_path):
    cmd = build_screen_record_command(ScreenCaptureConfig(
        output_mp4=tmp_path / 'rec.mp4', fps=30, region=(10, 20, 640, 360), audio_device='TestMic',
    ))
    assert str(tmp_path / 'rec.mp4') in cmd and 'libx264' in cmd

    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    ed.add_caption(0, 30, '你好世界')
    en_srt = tmp_path / 'en.srt'
    en_srt.write_text('1\n00:00:00,000 --> 00:00:01,000\nHello World\n', encoding='utf-8')
    paired = merge_bilingual_srt_into_editor(ed, en_srt, mode='stacked')
    assert paired == 1 and 'Hello World' in ed.project.captions[0].text

    split_n = split_stacked_bilingual_to_dual_layers(ed)
    assert split_n == 1 and len(ed.project.captions) == 2
    assert ed.project.captions[0].layer == 0 and ed.project.captions[1].layer == 1

    out_srt, blocks = export_bilingual_srt(ed.project, tmp_path / 'bi.srt')
    assert blocks == 1
    text = out_srt.read_text(encoding='utf-8')
    assert '你好世界' in text and 'Hello World' in text


def test_mainwindow_wave7_ui_guides_labels_disable_and_all_dialogs(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QMessageBox
    from lumen.ui import MainWindow
    from lumen.ui_bilingual_captions import BilingualCaptionsDialog
    from lumen.ui_burnin import BurnInExportDialog
    from lumen.ui_cinema_optics import CinemaOpticsDialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_lut_gallery import LutGalleryDialog
    from lumen.ui_music_remix import MusicRemixAndSidechainDialog
    from lumen.ui_screen_recorder import ScreenRecorderDialog
    from lumen.ui_sequences_bins import ProjectOrganizerDialog
    from lumen.ui_storyboard import StoryboardExportDialog
    from lumen.ui_teleprompter import TeleprompterDialog

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **kw: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **kw: QMessageBox.StandardButton.Ok)

    settings = QSettings(str(tmp_path / 'ws7.ini'), QSettings.Format.IniFormat)
    sc_settings = QSettings(str(tmp_path / 'sc7.ini'), QSettings.Format.IniFormat)
    win = MainWindow(
        workspace_settings=settings,
        shortcut_settings=sc_settings,
        recovery_root=tmp_path / 'rec7',
        ui_language='zh-CN',
    )
    try:
        v = _make_video(tmp_path / 'u7.mp4', duration=1.0)
        m = win.editor.add_media(probe(v))
        c = win.editor.add_clip(m.id, 0, 0)
        win.changed()
        win.select_clip(c.id)

        # Clip disable (D) & Color label
        win.toggle_selected_clips_enabled()
        assert win.editor._clip(c.id).enabled is False
        win.toggle_selected_clips_enabled()
        assert win.editor._clip(c.id).enabled is True
        win.set_selected_clips_color_label('amber')
        assert win.editor._clip(c.id).color_label == 'amber'

        # All 6 Monitor Framing Guides paint cleanly
        pix = QPixmap(320, 180)
        for mode in ('safe_margins', 'thirds', 'golden', 'cinema_239', 'social_916', 'off'):
            win.set_monitor_framing_guide(mode)
            assert win.video._framing_guide_mode == mode
            painter = QPainter(pix)
            win.video._paint_framing_guides(painter, pix.rect().toRectF())
            painter.end()

        assert len(collect_palette_actions(win)) >= 72

        for dlg in (
            CinemaOpticsDialog(win, c.id),
            LutGalleryDialog(win, c.id),
            BurnInExportDialog(win),
            StoryboardExportDialog(win),
            ProjectOrganizerDialog(win, initial_tab=0),
            MusicRemixAndSidechainDialog(win),
            ScreenRecorderDialog(win),
            BilingualCaptionsDialog(win),
            TeleprompterDialog(win),
        ):
            dlg.close()
            dlg.deleteLater()
        app.processEvents()
    finally:
        win.dirty = False
        win.close()
        win.deleteLater()
        app.processEvents()
