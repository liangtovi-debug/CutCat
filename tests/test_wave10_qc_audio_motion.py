"""Wave 10 Comprehensive Verification: Broadcast QC Audit, Goniometer, Stems/Ambience, Skin-Tone Align, Weather/Anime/Color-Splash VFX, Lower-Thirds, Progress Timer, Rough-Cut Assembly & WebP/APNG."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.audio_goniometer import (
    analyze_media_goniometer, analyze_stereo_phase, render_goniometer_rgb,
)
from lumen.audio_stems_ambience import (
    AMBIENCE_PRESETS, generate_ambience_bed_wav, split_vocal_instrumental_offline,
)
from lumen.color_skin_align import analyze_and_align_skin_tone, compute_gray_world_wb_gains
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Project
from lumen.motion_lower_thirds import (
    LOWER_THIRD_STYLES, render_lower_third_frame_rgb, render_lower_third_overlay_video,
)
from lumen.progress_timer_overlay import (
    apply_progress_timer_frame_rgb, render_progress_timer_video,
)
from lumen.rough_cut_assembly import assemble_rough_cut, get_media_rating, set_media_rating
from lumen.timeline_qc_audit import audit_timeline_qc, auto_fix_timeline_qc
from lumen.vfx_particles import PARTICLE_STYLES, apply_particles_frame_rgb, render_particles_video
from lumen.vfx_stylize_pro import (
    apply_anime_cel_shade_rgb, apply_color_splash_rgb, apply_manga_halftone_rgb,
    render_stylize_pro_video,
)
from lumen.webp_apng_export import export_animated_apng, export_animated_webp


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _make_stereo_clip(path: Path, *, duration_sec: float = 0.9, width: int = 320, height: int = 180, fps: int = 20) -> Path:
    res = subprocess.run([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}',
        '-f', 'lavfi', '-i', f"aevalsrc='0.4*sin(2*PI*440*t)|0.4*sin(2*PI*440*t+0.35)':s=48000:d={duration_sec}",
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and path.is_file(), res.stderr
    return path


def test_broadcast_qc_auditor_and_rough_cut_assembly(tmp_path):
    src1 = _make_stereo_clip(tmp_path / 'clip_01.mp4', duration_sec=0.8)
    src2 = _make_stereo_clip(tmp_path / 'clip_02.mp4', duration_sec=1.0)
    m1, m2 = probe(src1), probe(src2)

    proj = Project(name='QcTest', width=320, height=180, fps_num=20, fps_den=1)
    ed = Editor(proj)
    ed.add_media(m1); ed.add_media(m2)
    c1 = ed.add_clip(m1.id, track=0, start=5)   # leading gap!
    ed.update_clip(c1.id, duration=10, gain_db=11.0)  # clipping warning!
    c2 = ed.add_clip(m2.id, track=0, start=20)  # gap between f15..f20 + flash frame!
    ed.update_clip(c2.id, duration=2)
    ed.add_caption(0, 12, 'First line')
    # Also verify caption overlap detection on a detached project snapshot (e.g. legacy import)
    from copy import deepcopy
    from lumen.model import Caption
    detached = deepcopy(ed.project)
    detached.captions.append(Caption('ov-1', 8, 10, 'Overlapping line'))
    assert any(i.code == 'caption_overlap' for i in audit_timeline_qc(detached).issues)

    rep = audit_timeline_qc(ed.project)
    codes = {i.code for i in rep.issues}
    assert {'v1_gap', 'flash_frame', 'audio_clipping'} <= codes
    assert 'QC Audit' in rep.format_summary()

    fixed = auto_fix_timeline_qc(ed, close_v1_gaps=True, remove_flash_frames=True, fix_caption_overlaps=True)
    assert fixed >= 2
    rep_after = audit_timeline_qc(ed.project)
    assert not any(i.code in ('v1_gap', 'flash_frame', 'caption_overlap') for i in rep_after.issues)

    # Media Logging (Favorite / Reject) & Auto Rough-Cut Assembly
    r_path = tmp_path / 'ratings.json'
    set_media_rating(src1, flag='favorite', stars=5, ratings_path=r_path)
    set_media_rating(src2, flag='reject', stars=1, ratings_path=r_path)
    assert get_media_rating(src1, r_path).flag == 'favorite'
    assert get_media_rating(src2, r_path).flag == 'reject'

    n_asm = assemble_rough_cut(ed, filter_mode='exclude_rejects', replace_v1=True, ratings_path=r_path)
    assert n_asm == 1 and ed.project.clips[0].media_id == m1.id
    n_all = assemble_rough_cut(ed, filter_mode='all', sort_mode='duration_desc', crossfade_frames=4, replace_v1=True, ratings_path=r_path)
    assert n_all == 2 and len(ed.project.video_transitions) == 1


def test_audio_goniometer_stems_and_procedural_ambience(tmp_path):
    # In-phase vs out-of-phase correlation math
    t = np.linspace(0, 0.2, 9600, dtype=np.float32)
    sig = np.sin(2 * np.pi * 440 * t) * 0.5
    m_in = analyze_stereo_phase(sig, sig)
    assert m_in.correlation > 0.99 and m_in.phase_status == 'MONO_SAFE'
    m_out = analyze_stereo_phase(sig, -sig)
    assert m_out.correlation < -0.99 and m_out.phase_status == 'PHASE_WARNING'

    gon_img, _ = render_goniometer_rgb(sig, sig * 0.8, width=260, height=260)
    assert gon_img.shape == (260, 260, 3)

    src = _make_stereo_clip(tmp_path / 'stereo.mp4', duration_sec=0.8)
    g_img, g_met = analyze_media_goniometer(src, width=260, height=260)
    assert g_img.shape == (260, 260, 3) and -1.0 <= g_met.correlation <= 1.0

    # Offline Vocal / Karaoke Instrumental Stem Split
    stems = split_vocal_instrumental_offline(src, tmp_path / 'stems', stem_name='song')
    assert stems.instrumental_wav.is_file() and stems.vocals_wav.is_file()
    assert stems.instrumental_wav.stat().st_size > 4000 and stems.vocals_wav.stat().st_size > 4000

    # Procedural Ambience Beds (all 5 presets)
    for key, _lbl in AMBIENCE_PRESETS:
        wav = generate_ambience_bed_wav(key, tmp_path / f'amb_{key}.wav', duration_sec=1.5, level_db=-16.0)
        assert wav.is_file() and wav.stat().st_size > 40000


def test_skin_align_particles_stylize_lower_thirds_timer_and_webp_apng(tmp_path):
    src = _make_stereo_clip(tmp_path / 'vfx.mp4', duration_sec=0.7)

    # 1) Gray-World WB & Skin-Tone Aligner
    tinted = np.full((120, 160, 3), (170, 130, 95), dtype=np.uint8)
    gains = compute_gray_world_wb_gains(tinted, strength=1.0)
    assert gains[2] > gains[0]  # boosts deficient blue
    res_align = analyze_and_align_skin_tone(tinted, tmp_path / 'wb.cube', strength=0.8)
    assert res_align.cube_path is not None and res_align.cube_path.is_file()

    # 2) Particles (all 5 styles) + MP4
    for p_key, _lbl in PARTICLE_STYLES:
        pf = apply_particles_frame_rgb(tinted, 10, style=p_key)
        assert pf.shape == tinted.shape and not np.array_equal(pf, tinted)
    p_mp4 = render_particles_video(src, tmp_path / 'snow.mp4', style='snow', max_frames=8)
    assert p_mp4.is_file() and p_mp4.stat().st_size > 1000

    # 3) Stylize Pro: Color Splash, Anime Cel-Shade, Manga Halftone & Slit-Scan
    rainbow = np.zeros((120, 180, 3), dtype=np.uint8)
    rainbow[:, :90] = (230, 30, 30)   # vivid red
    rainbow[:, 90:] = (30, 60, 230)   # vivid blue
    splash = apply_color_splash_rgb(rainbow, target_hue_deg=0.0, hue_width_deg=30.0)
    assert int(splash[60, 45, 0]) - int(splash[60, 45, 2]) > 140  # red stays vivid
    assert abs(int(splash[60, 135, 0]) - int(splash[60, 135, 2])) < 10  # blue becomes monochrome!
    assert apply_anime_cel_shade_rgb(rainbow).shape == rainbow.shape
    assert apply_manga_halftone_rgb(rainbow).shape == rainbow.shape
    sty_mp4 = render_stylize_pro_video(src, tmp_path / 'slit.mp4', mode='slit_scan', max_frames=8)
    assert sty_mp4.is_file()

    # 4) Animated Lower-Third Title Cards (all 4 styles + MP4)
    for lt_key, _lbl in LOWER_THIRD_STYLES:
        lt_f = render_lower_third_frame_rgb(rainbow, 0.5, title='中文主标题', subtitle='CutCat Studio', style=lt_key)
        assert lt_f.shape == rainbow.shape and not np.array_equal(lt_f, rainbow)
    lt_mp4 = render_lower_third_overlay_video(src, tmp_path / 'lt.mp4', title='嘉宾访谈', subtitle='4K 演示', max_frames=8)
    assert lt_mp4.is_file()

    # 5) Progress Bar & Countdown Timer Overlay
    tm_f = apply_progress_timer_frame_rgb(rainbow, 0.5, 5.0, 10.0, bar_position='bottom', timer_mode='countdown')
    assert tm_f.shape == rainbow.shape and not np.array_equal(tm_f, rainbow)
    tm_mp4 = render_progress_timer_video(src, tmp_path / 'timer.mp4', timer_mode='elapsed', max_frames=8)
    assert tm_mp4.is_file()

    # 6) Animated WebP & Lossless APNG Sticker Exporters
    webp = export_animated_webp(src, tmp_path / 'sticker.webp', duration_sec=0.6, width=256, fps=10)
    assert webp.is_file() and webp.stat().st_size > 200
    apng = export_animated_apng(src, tmp_path / 'loop.png', duration_sec=0.5, width=200, fps=8)
    assert apng.is_file() and apng.stat().st_size > 200


def test_wave10_mainwindow_and_all_three_studio_dialogs(app, tmp_path):
    from lumen.ui import MainWindow
    from lumen.ui_audio_qc_stems import AudioQcStemsDialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_creative_motion_lab import CreativeMotionLabDialog
    from lumen.ui_qc_and_assembly import QcAssemblyDialog

    set_locale('zh-CN')
    settings = QSettings(str(tmp_path / 'wave10.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    settings.setValue('language', 'zh-CN')
    win = MainWindow(workspace_settings=settings)
    try:
        labels = [str(lbl) for lbl, _kw, _cb in collect_palette_actions(win)]
        assert any('质检' in s for s in labels)
        assert any('相位' in s for s in labels)
        assert any('WebP' in s for s in labels)

        for dlg in (
            QcAssemblyDialog(win, ratings_path=tmp_path / 'ui_ratings.json'),
            AudioQcStemsDialog(win),
            CreativeMotionLabDialog(win),
        ):
            dlg.show()
            app.processEvents()
            assert not dlg.grab().isNull()
            dlg.close()
            dlg.deleteLater()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
