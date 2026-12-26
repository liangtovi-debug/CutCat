"""Wave 8 Comprehensive Verification: Cinema Exposure/Color Science, Pro VFX, Editorial Tools, Viral Creator & 3D Spatial Audio."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import os
from pathlib import Path
from uuid import uuid4

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QRectF, QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.audio_fx_rack import AudioFxRack, compile_audio_fx_rack
from lumen.batch_transcode import TRANSCODE_PRESETS, batch_transcode_files
from lumen.color_advanced import (
    COLOR_CHART_24_REF, ChannelMixerSplitTone, apply_channel_mixer_split_tone,
    bake_color_transform_to_cube, calibrate_from_24_patch_chart,
    compute_false_color_rgb, compute_zebra_overlay_rgb,
)
from lumen.color_scopes import SKIN_TONE_ANGLE_DEG, Scopes, skin_tone_line_endpoints
from lumen.face_privacy_blur import apply_privacy_box_rgb, render_auto_face_privacy_video
from lumen.highlight_finder import analyze_video_highlights, apply_highlights_to_editor
from lumen.i18n import set_locale
from lumen.lyrics_and_collage import (
    COLLAGE_LAYOUTS, apply_collage_grid_to_editor, compute_collage_placements,
    import_lrc_to_editor, parse_lrc_lyrics,
)
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Grade, Media, Project
from lumen.render_in_place import diff_timeline_states, render_clip_in_place
from lumen.sky_bg_replace import (
    SKY_PRESETS, composite_sky_replacement_rgb, estimate_sky_mask,
    generate_procedural_sky, render_sky_replacement_video,
)
from lumen.thumbnail_maker import pick_hero_frames, render_thumbnail_cover_png
from lumen.vfx_bokeh_trail import (
    BokehTiltShiftSettings, apply_bokeh_tilt_shift_rgb,
    render_bokeh_video, render_motion_trail_video,
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _make_test_video(path: Path, *, duration_sec: float = 2.0, width: int = 320, height: int = 180, fps: int = 24, burst_mid: bool = False) -> Path:
    """Create a real H.264 + AAC test clip using FFmpeg."""
    if burst_mid:
        # Quiet dark-ish first/last third, bright high-motion loud middle third for highlight detection
        vf = (
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec},"
            f"geq=r='if(between(T,1.5,3.5),r(X,Y),r(X,Y)*0.25)':"
            f"g='if(between(T,1.5,3.5),g(X,Y),g(X,Y)*0.25)':"
            f"b='if(between(T,1.5,3.5),b(X,Y),b(X,Y)*0.25)',format=yuv420p"
        )
        af = f"aevalsrc='if(between(t,1.5,3.5),0.75*sin(2*PI*440*t),0.02*sin(2*PI*220*t))':s=48000:d={duration_sec}"
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'lavfi', '-i', vf,
            '-f', 'lavfi', '-i', af,
            '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
        ]
    else:
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}',
            '-f', 'lavfi', '-i', f'sine=frequency=520:sample_rate=48000:duration={duration_sec}',
            '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f'FFmpeg fixture failed: {res.stderr}'
    assert path.is_file() and path.stat().st_size > 1000
    return path


def test_false_color_zebra_and_vectorscope_skin_tone_line(app):
    # 4 vertical bands: crushed black (1%), middle gray (43%), skin tone (58%), clipped white (99%)
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    img[:, 0:20] = (2, 2, 2)
    img[:, 20:40] = (110, 110, 110)
    img[:, 40:60] = (148, 148, 148)
    img[:, 60:80] = (252, 252, 252)

    fc = compute_false_color_rgb(img)
    assert tuple(fc[20, 10]) == (82, 24, 158)    # purple crushed black
    assert tuple(fc[20, 30]) == (48, 186, 92)    # emerald middle gray
    assert tuple(fc[20, 50]) == (236, 134, 178)  # studio pink skin zone
    assert tuple(fc[20, 70]) == (230, 38, 42)    # alert red clip

    zb = compute_zebra_overlay_rgb(img, threshold_ire=0.92)
    assert np.array_equal(zb[:, 0:60], img[:, 0:60])
    # Clipped band gets red/dark diagonal zebra stripes
    assert np.any((zb[:, 60:80, 0] == 255) & (zb[:, 60:80, 1] == 64))

    # Vectorscope 123° Skin-Tone I-Line geometry
    assert SKIN_TONE_ANGLE_DEG == 123.0
    p0, p1 = skin_tone_line_endpoints(QRectF(0, 0, 200, 200))
    assert p1.x() < p0.x() < 100.0  # negative Cb (left of center)
    assert p1.y() < p0.y() < 100.0  # positive Cr (above center)

    sc = Scopes()
    sc.resize(320, 220)
    sc.set_mode('vectorscope')
    sc.set_image(QImage(img.data, 80, 40, 240, QImage.Format.Format_RGB888).copy())
    sc.show()
    app.processEvents()
    assert not sc.grab().isNull()
    sc.close()


def test_channel_mixer_split_tone_and_24_patch_chart_calibration(tmp_path):
    spec = ChannelMixerSplitTone(
        r_row=(1.1, -0.05, -0.05),
        shadow_rgb=(0.15, 0.55, 0.85), shadow_strength=0.45,
        highlight_rgb=(0.98, 0.72, 0.35), highlight_strength=0.40,
    )
    sample = np.array([[[0.15, 0.15, 0.15], [0.85, 0.85, 0.85]]], dtype=np.float32)
    out = apply_channel_mixer_split_tone(sample, spec)
    assert out[0, 0, 2] > out[0, 0, 0]  # cool teal shadows
    assert out[0, 1, 0] > out[0, 1, 2]  # warm amber highlights

    lut_path = bake_color_transform_to_cube(
        lambda pts: apply_channel_mixer_split_tone(pts, spec),
        tmp_path / 'mixer.cube', title='Test Mixer', size=9,
    )
    text = lut_path.read_text(encoding='utf-8')
    assert 'LUT_3D_SIZE 9' in text
    assert len([ln for ln in text.splitlines() if ln and ln[0].isdigit()]) == 9 ** 3

    # Synthesize a 4x6 24-patch chart with a strong green/magenta cast & verify calibration reduces error
    chart = np.zeros((240, 360, 3), dtype=np.uint8)
    cw, ch = 60, 60
    idx = 0
    for r in range(4):
        for c in range(6):
            ref = COLOR_CHART_24_REF[idx]
            cast = np.clip(ref * np.array([0.82, 1.15, 0.76], dtype=np.float32) + np.array([0.04, -0.02, 0.05]), 0.0, 1.0)
            chart[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = np.round(cast * 255).astype(np.uint8)
            idx += 1

    cal_cube, mat, improvement = calibrate_from_24_patch_chart(
        chart, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), tmp_path / 'cal24.cube',
    )
    assert cal_cube.is_file()
    assert mat.shape == (3, 4)
    assert improvement > 0.03


def test_face_privacy_bokeh_trail_and_sky_replacement(tmp_path):
    src = _make_test_video(tmp_path / 'vfx_src.mp4', duration_sec=0.75, width=256, height=144, fps=16)

    # Privacy styles on RGB frame
    rng = np.random.default_rng(7)
    frame = rng.integers(30, 230, (144, 256, 3), dtype=np.uint8)
    for st in ('mosaic', 'gaussian', 'black_bar'):
        res_img = apply_privacy_box_rgb(frame, (80, 30, 60, 60), style=st, strength=0.8)
        assert res_img.shape == frame.shape
        assert not np.array_equal(res_img[40:80, 90:130], frame[40:80, 90:130])

    # Render Face Privacy MP4 with fallback box
    priv = render_auto_face_privacy_video(
        src, tmp_path / 'privacy_out.mp4', style='mosaic', max_frames=10,
        fallback_box_norm=(0.3, 0.2, 0.3, 0.4),
    )
    assert priv.output_path.is_file() and priv.frames_processed >= 8 and priv.faces_blurred_frames >= 8

    # Bokeh / Tilt-Shift + Motion Trail
    for mode in ('radial', 'tilt_shift'):
        b_img = apply_bokeh_tilt_shift_rgb(frame, BokehTiltShiftSettings(mode=mode, blur_radius=12.0))
        assert b_img.shape == frame.shape and not np.array_equal(b_img, frame)
    bokeh_mp4 = render_bokeh_video(src, tmp_path / 'bokeh_out.mp4', BokehTiltShiftSettings(mode='radial'), max_frames=8)
    assert bokeh_mp4.is_file() and bokeh_mp4.stat().st_size > 1000
    trail_mp4 = render_motion_trail_video(src, tmp_path / 'trail_out.mp4', decay=0.86, echo_mix=0.55)
    assert trail_mp4.is_file() and trail_mp4.stat().st_size > 1000

    # Sky Replacement
    outdoor = np.zeros((144, 256, 3), dtype=np.uint8)
    outdoor[:72, :] = (160, 205, 248)  # bright blue sky
    outdoor[72:, :] = (40, 58, 42)     # dark ground
    matte = estimate_sky_mask(outdoor, horizon_ratio=0.55, sensitivity=0.6)
    assert float(matte[:50, :].mean()) > 0.65
    assert float(matte[100:, :].mean()) < 0.15
    for key, _lbl, _tc, _bc in SKY_PRESETS:
        sky = generate_procedural_sky(key, 256, 144)
        comp = composite_sky_replacement_rgb(outdoor, sky, horizon_ratio=0.55, harmonize=0.3)
        assert comp.shape == outdoor.shape and not np.array_equal(comp[:50], outdoor[:50])
    sky_mp4 = render_sky_replacement_video(src, tmp_path / 'sky_out.mp4', preset_key='golden_sunset', max_frames=8)
    assert sky_mp4.is_file() and sky_mp4.stat().st_size > 1000


def test_render_in_place_sequence_diff_and_batch_transcoder(tmp_path):
    src = _make_test_video(tmp_path / 'rip_src.mp4', duration_sec=0.8, width=320, height=180, fps=24)
    media = probe(src)
    proj = Project(name='Wave8Test', width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ed.add_media(media)
    clip = ed.add_clip(media.id, track=0, start=0)
    ed.update_clip(clip.id, duration=12, grade=Grade(enabled=True, exposure=0.45, contrast=1.18))
    snap_before = deepcopy(ed.project.to_dict())

    res = render_clip_in_place(ed, clip.id, tmp_path / 'rip_cache', profile='h264_8bit')
    assert res.rendered_path.is_file()
    updated = next(c for c in ed.project.clips if c.id == clip.id)
    assert updated.media_id == res.new_media_id
    assert updated.grade.exposure == 0.0 and updated.grade.contrast == 1.0  # baked into intermediate
    assert any(m.id == media.id for m in ed.project.media)  # original preserved in bin

    # Sequence / Snapshot Diff detects grade + duration/caption changes
    ed.add_caption(0, 10, 'Diff test line')
    report = diff_timeline_states(snap_before, ed.project, label_a='Before RIP', label_b='After RIP')
    assert report.has_changes
    assert any(e.category == 'modified_clip' for e in report.entries)
    assert any(e.category == 'caption_change' for e in report.entries)
    assert 'Before RIP' in report.format_summary()

    # Undo restores original media + grade cleanly
    ed.undo()  # undo caption
    ed.undo()  # undo render-in-place
    restored = next(c for c in ed.project.clips if c.id == clip.id)
    assert restored.media_id == media.id and restored.grade.exposure == pytest.approx(0.45)

    # Batch Transcoder across multiple presets
    for preset_key in ('proxy_720p', 'vertical_9_16_1080', 'pcm_wav_48k'):
        outs = batch_transcode_files([src], tmp_path / f'tx_{preset_key}', preset_key)
        assert len(outs) == 1 and outs[0].ok and outs[0].output_path is not None and outs[0].output_path.is_file()
    assert len(TRANSCODE_PRESETS) == 5


def test_highlight_finder_cover_thumbnail_lrc_collage_and_spatial_audio(tmp_path):
    src = _make_test_video(tmp_path / 'hl_src.mp4', duration_sec=4.8, width=320, height=180, fps=20, burst_mid=True)
    m = probe(src)
    proj = Project(name='CreatorTest', width=1280, height=720, fps_num=20, fps_den=1)
    ed = Editor(proj)
    ed.add_media(m)

    # 1) Highlight Finder locates middle high-energy burst
    segs = analyze_video_highlights(src, target_clip_sec=1.6, top_k=3)
    assert len(segs) >= 1
    assert segs[0].score >= 60.0
    # Top highlight overlaps the 1.5s..3.5s active burst window
    assert segs[0].end_sec > 1.5 and segs[0].start_sec < 3.6
    created = apply_highlights_to_editor(ed, m.id, segs[:2], vertical_9_16=True)
    assert len(created) == len(segs[:2])
    assert (ed.project.width, ed.project.height) == (1080, 1920)
    ed.undo()
    assert (ed.project.width, ed.project.height) == (1280, 720)

    # 2) Auto Hero-Frame Picker & Cover Thumbnail Designer (16:9 + 3:4 with Chinese text)
    heroes = pick_hero_frames(src, count=3)
    assert len(heroes) >= 1
    for aspect, expected_wh in (('16:9', (1280, 720)), ('3:4', (1080, 1440))):
        png = render_thumbnail_cover_png(
            heroes[0].rgb_u8, tmp_path / f'cover_{aspect.replace(":", "x")}.png',
            headline='4K 电影高光', subheadline='CutCat Studio', badge='4K 60FPS', aspect=aspect,
        )
        assert png.is_file()
        im = cv2.imread(str(png))
        assert im is not None and (im.shape[1], im.shape[0]) == expected_wh

    # 3) LRC Synchronized Lyrics (multi-timestamp + stacked bilingual + offset)
    lrc = "[offset:100]\n[ti:Test Song]\n[00:00.50]Hello world\n[00:00.50]你好世界\n[00:02.00][00:04.00]Chorus line\n"
    cues = parse_lrc_lyrics(lrc, Fraction(20, 1))
    assert len(cues) == 4
    assert cues[0].layer == 0 and cues[1].layer == 1
    imported = import_lrc_to_editor(ed, lrc, replace=True)
    assert imported == 4 and len(ed.project.captions) == 4
    ed.undo()
    assert len(ed.project.captions) == 0

    # 4) Multi-Screen Collage Grid
    c1 = ed.add_clip(m.id, track=0, start=0)
    ed.update_clip(c1.id, duration=20)
    c2 = ed.add_clip(m.id, track=1, start=0)
    ed.update_clip(c2.id, duration=20)
    for spec in COLLAGE_LAYOUTS:
        pls = compute_collage_placements(spec.key, 1280, 720, len(spec.cells))
        assert len(pls) == len(spec.cells)
    n_applied = apply_collage_grid_to_editor(ed, [c1.id, c2.id], '2_side')
    assert n_applied == 2
    u1 = next(c for c in ed.project.clips if c.id == c1.id)
    u2 = next(c for c in ed.project.clips if c.id == c2.id)
    assert u1.transform.x < 0 and u2.transform.x > 0
    assert u1.composite.transparent_outside_transform and u2.composite.transparent_outside_transform

    # 5) 3D Spatial Stereo Audio backwards compatibility & FFmpeg compilation
    default_rack = AudioFxRack()
    assert 'spatial_width' not in default_rack.to_dict()
    wide_rack = AudioFxRack(enabled=True, spatial_width=0.75)
    assert wide_rack.to_dict()['spatial_width'] == 0.75
    assert AudioFxRack.from_dict(wide_rack.to_dict()).spatial_width == 0.75
    compiled = compile_audio_fx_rack(wide_rack)
    assert any('stereotools=' in f for f in compiled) and any('extrastereo=' in f for f in compiled)


def test_wave8_mainwindow_and_all_four_studio_dialogs(app, tmp_path):
    from lumen.ui import MainWindow
    from lumen.ui_color_advanced import ColorAdvancedDialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_creator_studio import CreatorStudioDialog
    from lumen.ui_editorial_pro import EditorialProDialog
    from lumen.ui_vfx_studio import VfxStudioDialog

    set_locale('zh-CN')
    settings = QSettings(str(tmp_path / 'wave8.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    settings.setValue('language', 'zh-CN')
    win = MainWindow(workspace_settings=settings)
    try:
        # Viewer exposure assist toggles cleanly without mutating image
        img = QImage(64, 36, QImage.Format.Format_RGB888)
        img.fill(0xFFE0B0)
        win.video.set_image(img)
        for mode in ('false_color', 'zebra_70', 'zebra_95', 'off'):
            win.set_monitor_exposure_assist(mode)
            assert win.video.exposure_assist_mode() == mode
            assert win.exposure_assist_actions[mode].isChecked()
            app.processEvents()
            assert not win.video.grab().isNull()

        # Command palette includes Wave 8 entries
        labels = [str(lbl) for lbl, _kw, _cb in collect_palette_actions(win)]
        assert any('伪色' in s for s in labels)
        assert any('24 色卡' in s for s in labels)
        assert any('LRC' in s for s in labels)

        # Instantiate & paint all 4 multi-tab Wave 8 Pro UI dialogs
        for dlg_cls in (ColorAdvancedDialog, VfxStudioDialog, EditorialProDialog, CreatorStudioDialog):
            dlg = dlg_cls(win)
            dlg.show()
            app.processEvents()
            assert not dlg.grab().isNull()
            dlg.close()
            dlg.deleteLater()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
