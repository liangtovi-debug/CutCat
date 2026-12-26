"""Wave 9 Comprehensive Verification: CIE 1931 Scope, PowerGrade Album, 3D LUT Lab, Broadcast Finishing, Visualizer, Slideshow, Multi-Aspect & Cue Sheet."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.audio_mastering_repair import (
    AudioRepairMasterSpec, compile_audio_repair_master_filters,
    render_audio_repair_master,
)
from lumen.audio_visualizer import (
    VISUALIZER_STYLES, render_audio_visualizer_frame, render_audio_visualizer_video,
)
from lumen.boomerang_loop import (
    render_boomerang_video, render_seamless_loop_video, render_strobe_cadence_video,
)
from lumen.cie_chromaticity import render_cie1931_scope_rgb, rgb_u8_to_cie_xy
from lumen.cue_sheet_review import (
    build_cue_sheet_rows, export_cue_sheet_csv, format_cue_sheet_markdown,
    generate_publish_chapters_text, import_review_notes_to_editor, parse_review_notes_csv,
)
from lumen.i18n import set_locale
from lumen.lut_lab import (
    adjust_cube_lut_strength, blend_cube_luts, eval_cube_lut_trilinear,
    identity_cube_lut, invert_cube_lut, load_cube_lut, save_cube_lut,
)
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Grade, Project
from lumen.multi_aspect_export import DELIVERY_ASPECTS, export_multi_aspect_pack
from lumen.photo_slideshow import render_ken_burns_slideshow_video
from lumen.power_grade_gallery import (
    apply_power_grade_to_clip, delete_power_grade, export_power_grade_bundle,
    import_power_grade_bundle, list_power_grades, save_power_grade,
)
from lumen.video_restoration_pro import (
    VideoRestorationProSpec, compile_video_restoration_filters,
    render_video_restoration_pro,
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _make_clip(path: Path, *, duration_sec: float = 1.2, width: int = 320, height: int = 180, fps: int = 24) -> Path:
    res = subprocess.run([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration_sec}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and path.is_file(), res.stderr
    return path


def test_cie1931_chromaticity_powergrade_album_and_3d_lut_lab(tmp_path):
    # 1) CIE 1931 Chromaticity Scope math & rendering
    patch = np.zeros((60, 90, 3), dtype=np.uint8)
    patch[:, :30] = (230, 30, 30)
    patch[:, 30:60] = (30, 220, 40)
    patch[:, 60:] = (30, 50, 235)
    xs, ys, cols = rgb_u8_to_cie_xy(patch)
    assert len(xs) > 100 and cols.shape[1] == 3
    scope_img, metrics = render_cie1931_scope_rgb(patch, width=320, height=320)
    assert scope_img.shape == (320, 320, 3)
    assert metrics['rec709_coverage_pct'] > 45.0

    # 2) PowerGrade Stills Album persistence, apply (1 Undo) & bundle import/export
    src = _make_clip(tmp_path / 'pg.mp4', duration_sec=0.8)
    m = probe(src)
    ed = Editor(Project(name='PGTest', width=320, height=180, fps_num=24, fps_den=1))
    ed.add_media(m)
    clip = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(clip.id, duration=12)

    gal_dir = tmp_path / 'power_grades'
    saved = save_power_grade(
        'Warm Cinema 01',
        Grade(enabled=True, exposure=0.35, contrast=1.18, saturation=1.12),
        preview_rgb_u8=patch,
        tags=('cinema', 'warm'),
        note='Hero scene look',
        gallery_dir=gal_dir,
    )
    assert Path(saved.thumbnail_path).is_file()
    listed = list_power_grades(gal_dir)
    assert len(listed) == 1 and listed[0].id == saved.id

    apply_power_grade_to_clip(ed, clip.id, saved)
    c_after = next(c for c in ed.project.clips if c.id == clip.id)
    assert c_after.grade.exposure == pytest.approx(0.35) and c_after.grade.contrast == pytest.approx(1.18)
    ed.undo()
    assert next(c for c in ed.project.clips if c.id == clip.id).grade.exposure == 0.0

    bundle = export_power_grade_bundle(saved, tmp_path / 'exported.ccgrade')
    reimported = import_power_grade_bundle(bundle, gallery_dir=gal_dir)
    assert reimported.name == 'Warm Cinema 01'
    assert delete_power_grade(saved.id, gallery_dir=gal_dir)

    # 3) 3D LUT Lab: load, save, parallel blend, cascade, strength trim & numerical inversion
    ident = identity_cube_lut(9, 'Ident')
    warm = adjust_cube_lut_strength(ident, 1.0, contrast_trim=1.15, warmth_trim=0.10, title='Warm')
    cool = adjust_cube_lut_strength(ident, 1.0, contrast_trim=0.95, warmth_trim=-0.08, title='Cool')
    warm_file = save_cube_lut(warm, tmp_path / 'warm.cube')
    reloaded = load_cube_lut(warm_file)
    assert reloaded.size == 9 and np.allclose(reloaded.table, warm.table, atol=1e-4)

    blended = blend_cube_luts(warm, cool, mix=0.5, mode='parallel', size=9)
    cascaded = blend_cube_luts(warm, cool, mix=1.0, mode='cascade', size=9)
    assert blended.size == 9 and cascaded.size == 9

    inv = invert_cube_lut(warm, iterations=20, size=9)
    mid_pts = np.array([[0.3, 0.5, 0.6], [0.6, 0.4, 0.3], [0.5, 0.5, 0.5]], dtype=np.float32)
    roundtrip = eval_cube_lut_trilinear(warm, eval_cube_lut_trilinear(inv, mid_pts))
    assert float(np.mean(np.abs(roundtrip - mid_pts))) < 0.015


def test_broadcast_restoration_audio_mastering_and_boomerang_time_vfx(tmp_path):
    src = _make_clip(tmp_path / 'fin_src.mp4', duration_sec=1.2)

    # 1) Video Deinterlace + Temporal Denoise + Organic Film Grain
    vspec = VideoRestorationProSpec(deinterlace=True, denoise_strength=0.4, grain_preset='35mm_fine', grain_strength=0.6)
    vfilts = compile_video_restoration_filters(vspec)
    assert any('bwdif=' in f for f in vfilts) and any('hqdn3d=' in f for f in vfilts) and any('noise=' in f for f in vfilts)
    restored = render_video_restoration_pro(src, tmp_path / 'restored.mp4', vspec)
    assert restored.is_file() and restored.stat().st_size > 1000

    # 2) Audio De-Hum (50Hz) + De-Click + De-Reverb + Phase + Multiband Comp + Limiter + -14 LUFS
    aspec = AudioRepairMasterSpec(
        dehum_hz=50, dehum_strength=0.8, declick=True, dereverb_amount=0.35,
        phase_invert='left', mono_sum=True, multiband_comp=True,
        enable_limiter=True, limiter_ceiling_db=-1.0, target_lufs=-14.0,
    )
    afilts = compile_audio_repair_master_filters(aspec)
    assert any('f=50:' in f for f in afilts) and any('adeclick=' in f for f in afilts)
    assert any('mcompand=' in f for f in afilts) and any('alimiter=' in f for f in afilts) and any('loudnorm=' in f for f in afilts)
    master_wav = render_audio_repair_master(src, tmp_path / 'mastered.wav', aspec)
    assert master_wav.is_file() and master_wav.stat().st_size > 4000

    # 3) Boomerang, Seamless Crossfade Loop & Retro Strobe Cadence
    boom = render_boomerang_video(src, tmp_path / 'boom.mp4', start_sec=0.0, duration_sec=0.6, cycles=2, speed=1.5)
    assert boom.is_file() and probe(boom).duration > 1.0
    looped = render_seamless_loop_video(src, tmp_path / 'loop.mp4', crossfade_sec=0.25, repeats=2)
    assert looped.is_file() and probe(looped).duration > 1.5
    strobe = render_strobe_cadence_video(src, tmp_path / 'strobe.mp4', target_fps=6.0)
    assert strobe.is_file() and strobe.stat().st_size > 1000


def test_visualizer_slideshow_multi_aspect_and_cue_sheet_review(tmp_path):
    src = _make_clip(tmp_path / 'deliv_src.mp4', duration_sec=0.9)

    # 1) Reactive Audio Visualizer (all 3 styles + MP4 render)
    bands = np.linspace(0.2, 0.9, 32, dtype=np.float32)
    wave = np.sin(np.linspace(0, 12, 256)).astype(np.float32) * 0.6
    for style_key, _lbl in VISUALIZER_STYLES:
        f = render_audio_visualizer_frame(bands, wave, 320, 180, style=style_key)
        assert f.shape == (180, 320, 3) and int(f.max()) > 100
    vis_mp4 = render_audio_visualizer_video(src, tmp_path / 'vis.mp4', style='bars_mirror', width=320, height=180, fps=15, max_duration_sec=0.8)
    assert vis_mp4.is_file() and probe(vis_mp4).has_audio

    # 2) Dynamic Ken Burns Photo Slideshow
    p1 = tmp_path / 'photo1.png'
    p2 = tmp_path / 'photo2.png'
    img1 = np.full((240, 320, 3), (60, 120, 210), dtype=np.uint8)
    img2 = np.full((240, 320, 3), (210, 130, 70), dtype=np.uint8)
    cv2.imwrite(str(p1), img1); cv2.imwrite(str(p2), img2)
    kb_mp4 = render_ken_burns_slideshow_video([p1, p2], tmp_path / 'slideshow.mp4', slide_sec=1.2, crossfade_sec=0.3, width=320, height=180, fps=15)
    assert kb_mp4.is_file() and probe(kb_mp4).duration >= 1.8

    # 3) Multi-Aspect Simultaneous Delivery Pack (16:9 + 9:16 + 1:1 in 1 render pass)
    m = probe(src)
    proj = Project(name='MultiPack', width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ed.add_media(m)
    c = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c.id, duration=14)
    pack = export_multi_aspect_pack(ed.project, tmp_path / 'pack', 'Demo', ('16:9', '9:16', '1:1'), framing_mode='fill')
    assert len(pack) == 3 and all(r.ok and r.output_path is not None and r.output_path.is_file() for r in pack)
    assert probe(pack[1].output_path).width == 1080 and probe(pack[1].output_path).height == 1920
    assert len(DELIVERY_ASPECTS) == 5

    # 4) Cue Sheet CSV / Markdown, Chapters & Review Notes CSV Importer
    rows = build_cue_sheet_rows(ed.project)
    assert len(rows) == 1 and rows[0].track_label == 'V1'
    cue_csv = export_cue_sheet_csv(ed.project, tmp_path / 'cue.csv')
    assert 'deliv_src.mp4' in cue_csv.read_text(encoding='utf-8-sig')
    assert '# Cue Sheet' in format_cue_sheet_markdown(ed.project)

    review_csv = "Timecode,Author,Comment,Color\n00:00:00:00,Director,Strong opening hook,green\n00:00:00:10,Client,Tighten cut here,red\n"
    parsed = parse_review_notes_csv(review_csv, ed.project.fps)
    assert len(parsed) == 2 and parsed[1].start_frame == 10 and parsed[1].color == 'red'
    n_imp = import_review_notes_to_editor(ed, review_csv)
    assert n_imp == 2 and len(ed.project.timeline_markers) == 2
    ch_text = generate_publish_chapters_text(ed.project)
    assert '00:00 Director' in ch_text
    ed.undo()
    assert len(ed.project.timeline_markers) == 0


def test_wave9_mainwindow_and_all_three_studio_dialogs(app, tmp_path):
    from lumen.ui import MainWindow
    from lumen.ui_broadcast_finishing import BroadcastFinishingDialog
    from lumen.ui_color_master_lab import ColorMasterLabDialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_delivery_motion_studio import DeliveryMotionStudioDialog

    set_locale('zh-CN')
    settings = QSettings(str(tmp_path / 'wave9.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    settings.setValue('language', 'zh-CN')
    win = MainWindow(workspace_settings=settings)
    try:
        labels = [str(lbl) for lbl, _kw, _cb in collect_palette_actions(win)]
        assert any('CIE 1931' in s for s in labels)
        assert any('PowerGrade' in s for s in labels)
        assert any('多画幅' in s for s in labels)

        for dlg in (
            ColorMasterLabDialog(win, gallery_dir=tmp_path / 'pg_ui'),
            BroadcastFinishingDialog(win),
            DeliveryMotionStudioDialog(win),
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
