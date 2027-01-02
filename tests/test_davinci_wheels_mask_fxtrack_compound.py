"""End-to-end tests for R86: Large Multi-Group DaVinci Color Wheels,
Mask/Opacity/Blend/Spatial Keying, Stretchable Dedicated FX Tracks,
Compound Clips (Nesting), and Video Grouping.
"""
from __future__ import annotations

import copy
from pathlib import Path
import subprocess

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from lumen.clip_composite import ClipComposite
from lumen.clip_mask import ClipMask, SpatialKeySettings
from lumen.color import apply_grade
from lumen.media import ffmpeg_binary, probe
from lumen.model import ClipEffect, Editor, Grade, Project
from lumen.render import RenderEngine, RenderError
from lumen.ui import MainWindow
from lumen.ui_clip_groups import clip_group


def _make_clip_file(path: Path, color: str, *, duration: float = 1.5, size: str = '160x90', freq: int = 440) -> Path:
    subprocess.run(
        [
            ffmpeg_binary(), '-y',
            '-f', 'lavfi', '-i', f'color=c={color}:s={size}:r=24:d={duration}',
            '-f', 'lavfi', '-i', f'sine=frequency={freq}:duration={duration}',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
            '-shortest', str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return path


def _decode_frame_rgb(video_path: Path, frame_index: int) -> np.ndarray:
    proc = subprocess.run(
        [
            ffmpeg_binary(), '-v', 'error', '-i', str(video_path),
            '-vf', f'select=eq(n\\,{frame_index})', '-vframes', '1',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ],
        check=True,
        capture_output=True,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    assert arr.size == 160 * 90 * 3
    return arr.reshape((90, 160, 3))


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def two_clips(tmp_path):
    bg = _make_clip_file(tmp_path / 'bg_red.mp4', 'red', duration=1.5, freq=330)
    fg = _make_clip_file(tmp_path / 'fg_green.mp4', '#00b140', duration=1.5, freq=660)
    return bg, fg


def test_davinci_multi_group_large_wheels_math_and_ui(app, two_clips):
    bg, _ = two_clips
    w = MainWindow(ui_language='zh-CN')
    w.set_workspace_mode('professional', persist=False)
    m = w.editor.add_media(probe(bg))
    c = w.editor.add_clip(m.id, 0)
    w.changed()
    w.select_clip(c.id)
    w.inspector_tabs.setCurrentIndex(1)
    w.color_tabs.setCurrentIndex(1)
    w.show()
    app.processEvents()

    # 3 wheel groups & 7 wheels total (4 Primaries + 3 Log)
    assert set(w.wheel_group_buttons.keys()) == {'primaries', 'log', 'precision'}
    assert set(w.wheel_controls.keys()) == {
        'lift', 'gamma', 'gain', 'offset',
        'log_shadows', 'log_midtones', 'log_highlights',
    }
    assert w.wheel_controls['lift'].wheel.sizeHint().width() >= 140
    assert w.precision_wheel.sizeHint().width() >= 200

    # Switch to Log Wheels group -> Color Boost & Midtone Detail
    w.wheel_group_buttons['log'].click()
    app.processEvents()
    assert w.wheel_group_stack.currentIndex() == 1
    assert w.wheel_choice.currentIndex() == 4  # log_shadows

    before = copy.deepcopy(w.project)
    w.wheel_controls['offset'].committed.emit([0.12, -0.05, 0.04])
    assert w.selected_clip().grade.offset == pytest.approx([0.12, -0.05, 0.04])
    w.undo()
    assert w.project == before

    w.wheel_controls['log_shadows'].committed.emit([0.10, 0.0, -0.08])
    w.wheel_extra_sliders['color_boost'].committed.emit(0.45)
    w.wheel_extra_sliders['midtone_detail'].committed.emit(0.30)
    assert w.selected_clip().grade.log_shadows == pytest.approx([0.10, 0.0, -0.08])
    assert w.selected_clip().grade.color_boost == pytest.approx(0.45)
    assert w.selected_clip().grade.midtone_detail == pytest.approx(0.30)

    # Switch to Precision Zoom Single Wheel and edit active wheel
    w.wheel_group_buttons['precision'].click()
    app.processEvents()
    assert w.wheel_group_stack.currentIndex() == 2
    w.wheel_choice.setCurrentIndex(3)  # offset
    w.precision_wheel.committed.emit([0.08, 0.02, -0.04])
    assert w.selected_clip().grade.offset == pytest.approx([0.08, 0.02, -0.04])

    # JSON round-trip preserves all new wheel fields and omits defaults
    reloaded = Project.from_dict(w.project.to_dict())
    rg = reloaded.clips[0].grade
    assert rg.offset == pytest.approx([0.08, 0.02, -0.04])
    assert rg.log_shadows == pytest.approx([0.10, 0.0, -0.08])
    assert rg.color_boost == pytest.approx(0.45)
    assert rg.midtone_detail == pytest.approx(0.30)

    # Real float32 pixel color math verification
    img = np.full((16, 16, 3), [0.35, 0.45, 0.55], dtype=np.float32)
    out = apply_grade(img, rg)
    assert out.shape == img.shape
    assert not np.allclose(out, img)

    # Reset all wheels in 1 Undo step & verify defaults omitted from JSON
    w.reset_all_wheels()
    assert w.selected_clip().grade.offset == [0.0, 0.0, 0.0]
    assert w.selected_clip().grade.log_shadows == [0.0, 0.0, 0.0]
    assert w.selected_clip().grade.color_boost == 0.0
    reset_grade_dict = w.project.to_dict()['clips'][0]['grade']
    assert 'offset' not in reset_grade_dict and 'color_boost' not in reset_grade_dict


def test_mask_opacity_blend_spatial_key_ui_and_ffmpeg_render(app, two_clips, tmp_path):
    bg, fg = two_clips
    w = MainWindow(ui_language='zh-CN')
    w.set_workspace_mode('professional', persist=False)
    m_bg = w.editor.add_media(probe(bg))
    m_fg = w.editor.add_media(probe(fg))
    w.editor.add_clip(m_bg.id, 0)
    c_fg = w.editor.add_clip(m_fg.id, 1)
    w.changed()
    w.select_clip(c_fg.id)
    w.show()
    app.processEvents()

    # Sub-tab 2 is Mask & Key
    assert w.inspector_tabs.count() == 3
    w.inspector_tabs.setCurrentIndex(2)
    app.processEvents()

    # Apply Blend mode + Opacity via Mask & Key tab
    w.apply_blend_mode('screen')
    w.mk_opacity_slider.committed.emit(80.0)
    assert w.selected_clip().composite.blend_mode == 'screen'
    assert w.selected_clip().composite.opacity == pytest.approx(0.8)

    # Apply Ellipse Mask
    w.mask_shape_gallery.setCurrentRow(1)
    w._on_mask_shape_clicked(w.mask_shape_gallery.item(1))
    assert w.selected_clip().mask.shape == 'ellipse'
    assert w.selected_clip().mask.is_active()

    # Apply Chroma Spatial Key on green screen over red background
    w.apply_spatial_key_mode('chroma')
    assert w.selected_clip().spatial_key.mode == 'chroma'
    assert w.selected_clip().spatial_key.is_active()

    # ProRes 10-bit guardrail rejects mask / spatial key / blend mode
    with pytest.raises(RenderError, match='ProRes 10-bit'):
        RenderEngine().render(w.project, tmp_path / 'prores_fail.mov', export_profile='prores_422_hq_10bit')

    # Real H.264 FFmpeg render: green fg keyed over red bg reveals strong red pixels!
    w.project.width, w.project.height = 160, 90
    w.apply_blend_mode('normal')
    w.mk_opacity_slider.committed.emit(100.0)
    out_mp4 = tmp_path / 'masked_keyed.mp4'
    RenderEngine().render(w.project, out_mp4, export_profile='h264_8bit')
    frame = _decode_frame_rgb(out_mp4, 10)
    # Corner pixel (outside ellipse mask and keyed green) must show underlying red background
    corner = frame[5, 5]
    assert int(corner[0]) > 140 and int(corner[1]) < 60

    # JSON round-trip preserves mask, spatial_key, and blend_mode
    w.apply_blend_mode('multiply')
    reloaded = Project.from_dict(w.project.to_dict())
    rc = next(c for c in reloaded.clips if c.id == c_fg.id)
    assert rc.mask.shape == 'ellipse'
    assert rc.spatial_key.mode == 'chroma'
    assert rc.composite.blend_mode == 'multiply'


def test_dedicated_fx_track_stretch_split_and_real_ffmpeg_overlay(app, two_clips, tmp_path):
    bg, _ = two_clips
    w = MainWindow(ui_language='zh-CN')
    w.set_workspace_mode('professional', persist=False)
    m_bg = w.editor.add_media(probe(bg))
    c1 = w.editor.add_clip(m_bg.id, 0)
    w.changed()
    w.show()
    app.processEvents()

    # With 0 FX tracks, upper overlay stack starts at 1 unified lane above V1
    assert w.timeline.fx_track_count() == 0
    base_upper = w.timeline.upper_lane_count()
    assert w.timeline.video_tracks_top() >= 34 + 68

    # Clicking +FX adds an extra unified upper overlay lane above V1
    w.add_fx_track_button.click()
    app.processEvents()
    assert w.timeline.fx_track_count() == 1
    assert w.timeline.upper_lane_count() == base_upper + 1

    # Add effect directly to FX track (works even with no clip selected!)
    w.select_clip('')
    w.effect_kind.setCurrentIndex(w.effect_kind.findData('vignette'))
    w.seek_frame(12)
    w.effect_add_track_button.click()
    app.processEvents()
    assert len(w.project.effect_clips) == 1
    ec = w.project.effect_clips[0]
    assert ec.start == 12
    assert not w.fx_track_editor.isHidden()

    # Freely stretch right edge longer & trim left edge
    orig_dur = ec.duration
    w.trim_effect_clip_ui(ec.id, 'right', 12)
    assert w.project.effect_clips[0].duration == orig_dur + 12
    w.move_effect_clip_ui(ec.id, 10, 0)
    assert w.project.effect_clips[0].start == 10

    # Set FX range to [12, 26) and verify real FFmpeg output affects frame 18 but NOT frame 4
    w.project.width, w.project.height = 160, 90
    w.edit(lambda: w.editor.update_effect_clip(
        ec.id, start=12, duration=14,
        effects=[ClipEffect(id='fx1', kind='vignette', amount=1.0, enabled=True)],
    ))
    out_mp4 = tmp_path / 'fx_track_render.mp4'
    RenderEngine().render(w.project, out_mp4, export_profile='h264_8bit')
    f_before = _decode_frame_rgb(out_mp4, 4)
    f_during = _decode_frame_rgb(out_mp4, 18)
    # Vignette darkens corners during [12, 26) significantly compared to untouched frame 4
    assert int(f_before[4, 4, 0]) - int(f_during[4, 4, 0]) > 40

    # Split FX clip at playhead & Undo
    w.select_effect_track_clip(ec.id)
    w.seek_frame(18)
    w.split_selected()
    assert len(w.project.effect_clips) == 2
    assert w.project.effect_clips[0].end == 18
    assert w.project.effect_clips[1].start == 18
    w.undo()
    assert len(w.project.effect_clips) == 1

    # Delete FX clip via delete_selected
    w.select_effect_track_clip(ec.id)
    w.delete_selected()
    assert len(w.project.effect_clips) == 0


def test_compound_clips_nesting_decompose_and_grouping(app, two_clips, tmp_path):
    bg, fg = two_clips
    w = MainWindow(ui_language='zh-CN')
    w.set_workspace_mode('professional', persist=False)
    m1 = w.editor.add_media(probe(bg))
    m2 = w.editor.add_media(probe(fg))
    c1 = w.editor.add_clip(m1.id, 0)
    c2 = w.editor.add_clip(m2.id, 0)
    w.changed()
    w.show()
    app.processEvents()

    # 1. Video Grouping via 1-click timeline Group/Ungroup button
    w.set_selected_clip_ids((c1.id, c2.id), anchor=c1.id)
    w.refresh_inspector()
    assert w.group_clips_button.isEnabled()
    w.group_clips_button.click()
    app.processEvents()
    assert clip_group(w.project, c1.id) is not None
    assert clip_group(w.project, c2.id) is not None
    w.group_clips_button.click()
    app.processEvents()
    assert clip_group(w.project, c1.id) is None

    # 2. Compound Clip (Nesting) via timeline Compound button
    w.project.width, w.project.height = 160, 90
    w.set_selected_clip_ids((c1.id, c2.id), anchor=c1.id)
    w.refresh_inspector()
    w.compound_clip_button.click()
    app.processEvents()
    assert len(w.project.clips) == 1
    assert len(w.project.compounds) == 1
    assert w.project.missing_media() == []
    comp_clip = w.project.clips[0]
    comp_media = next(m for m in w.project.media if m.id == comp_clip.media_id)
    assert comp_media.compound_id == w.project.compounds[0].id

    # 3. Real FFmpeg render of Compound Clip + JSON round-trip
    reloaded = Project.from_dict(w.project.to_dict())
    assert len(reloaded.compounds) == 1
    out_mp4 = tmp_path / 'compound_render.mp4'
    RenderEngine().render(reloaded, out_mp4, export_profile='h264_8bit')
    # First clip was red, second clip was green
    f_red = _decode_frame_rgb(out_mp4, 10)
    f_green = _decode_frame_rgb(out_mp4, 48)
    assert int(f_red[45, 80, 0]) > 140 and int(f_red[45, 80, 1]) < 60
    assert int(f_green[45, 80, 1]) > 120 and int(f_green[45, 80, 0]) < 60

    # 4. Open Compound Timeline tab, edit inside, and save back to parent in 1 Undo step
    w.open_compound_clip_tab(comp_clip.id)
    app.processEvents()
    host = getattr(w, '_project_tabs', None)
    assert host is not None and len(host.pages()) == 2
    sub_win = host.pages()[1]
    assert sub_win._compound_id == comp_media.compound_id
    sub_clip = sub_win.project.clips[0]
    sub_win.edit(lambda: sub_win.editor.update_clip(sub_clip.id, gain_db=-6.0))
    sub_win.compound_save_return_button.click()
    app.processEvents()
    updated_spec = w.project.compound_by_id(comp_media.compound_id)
    assert Project.from_dict(updated_spec.sub_project).clips[0].gain_db == pytest.approx(-6.0)

    # 5. Recursive nesting: add a 3rd clip and nest [Compound1, Clip3] -> Compound2 + render!
    c3 = w.editor.add_clip(m1.id, 0)
    w.changed()
    outer_clip = w.edit(lambda: w.editor.create_compound_clip((comp_clip.id, c3.id), name='Outer Compound'))
    assert outer_clip is not None
    assert len(w.project.compounds) == 2
    out_nested = tmp_path / 'nested_compound.mp4'
    RenderEngine().render(w.project, out_nested, export_profile='h264_8bit')
    assert out_nested.exists() and out_nested.stat().st_size > 2000

    # 6. Decompose outer compound restores [Compound1, Clip3] in 1 Undo step
    w.select_clip(outer_clip.id)
    w.compound_clip_button.click()
    app.processEvents()
    assert len(w.project.clips) == 2
    w.undo()
    assert len(w.project.clips) == 1
    for page in host.pages():
        page.dirty = False
        page._project_tabs_close_confirmed = True
    host.close()


@pytest.mark.parametrize('locale', ['zh-CN', 'en'])
def test_narrow_320px_zero_overflow_all_new_panels(app, two_clips, locale):
    bg, _ = two_clips
    w = MainWindow(ui_language=locale)
    w.set_workspace_mode('professional', persist=False)
    m = w.editor.add_media(probe(bg))
    c = w.editor.add_clip(m.id, 0)
    w.changed()
    w.select_clip(c.id)
    w.side_tabs.setFixedWidth(320)
    w.show()
    app.processEvents()

    # Check Wheels across all 3 groups
    w.side_tabs.setCurrentWidget(w.inspector)
    w.inspector_tabs.setCurrentIndex(1)
    w.color_tabs.setCurrentIndex(1)
    for grp_key in ('primaries', 'log', 'precision'):
        w.wheel_group_buttons[grp_key].click()
        app.processEvents()
        assert w.inspector.horizontalScrollBar().maximum() == 0, (locale, 'wheels', grp_key)

    # Check Mask & Key tab with Mask + Chroma + Luma open
    w.inspector_tabs.setCurrentIndex(2)
    w.mask_shape_gallery.setCurrentRow(1)
    w._on_mask_shape_clicked(w.mask_shape_gallery.item(1))
    for sk in ('chroma', 'luma', 'color_key'):
        w.apply_spatial_key_mode(sk)
        app.processEvents()
        assert w.inspector.horizontalScrollBar().maximum() == 0, (locale, 'mask_key', sk)

    # Check Effects tab with FX track clip editor open
    w.side_tabs.setCurrentWidget(w.clip_effects_panel)
    w.effect_add_track_button.click()
    app.processEvents()
    assert w.clip_effects_panel.horizontalScrollBar().maximum() == 0, (locale, 'effects_fx_editor')
