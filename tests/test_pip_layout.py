"""Tests for Picture-in-Picture & Split-Screen Studio math, compositing, and UI."""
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

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen.clip_motion import parse_bezier_interpolation, validate_motion_keyframes
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, ClipComposite, ClipTransform, Editor, Media, Project, SPLIT_SCREEN_VERSION, VERSION
from lumen.pip_layout import PIP_ENTRANCE_MODES, PIP_LAYOUT_IDS, compute_pip_layout
from lumen.render import RenderEngine
from lumen.ui import MainWindow
from lumen.ui_command_palette import collect_palette_actions
from lumen.ui_pip_layout import PipLayoutDialog


def _make_solid(path: Path, color: str, w: int = 160, h: int = 120, frames: int = 8,
                marker: tuple[int, int, int] | None = None) -> Path:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'color=c={color}:s={w}x{h}:r=24:d={frames / 24:.6f}',
    ]
    if marker:
        x, y, side = marker
        cmd += ['-vf', f'drawbox=x={x}:y={y}:w={side}:h={side}:color=white:t=fill']
    cmd += [
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '10',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


@pytest.mark.parametrize('layout_id', PIP_LAYOUT_IDS)
@pytest.mark.parametrize('entrance', PIP_ENTRANCE_MODES)
def test_compute_pip_layout_valid_geometry_and_bezier(layout_id, entrance):
    plan = compute_pip_layout(layout_id, 1280, 720, 60, pip_scale=0.36, entrance=entrance)
    if layout_id == 'full':
        assert plan.transform.is_identity()
        assert not plan.composite.transparent_outside_transform
        assert plan.motion_keyframes == []
    else:
        assert plan.composite.transparent_outside_transform is True
        if entrance != 'none':
            validate_motion_keyframes(plan.motion_keyframes)
            assert parse_bezier_interpolation(plan.motion_keyframes[0].interpolation) is not None
            assert plan.motion_keyframes[-1].x == plan.transform.x
            assert plan.motion_keyframes[-1].y == plan.transform.y
            assert plan.motion_keyframes[-1].scale == plan.transform.scale


def test_real_v2_over_v1_pip_compositing_pixels(tmp_path):
    bg = _make_solid(tmp_path / 'red.mp4', '0xff0000')
    fg = _make_solid(tmp_path / 'blue.mp4', '0x0000ff')
    m_bg = probe(str(bg)); m_bg.id = 'm_bg'
    m_fg = probe(str(fg)); m_fg.id = 'm_fg'

    project = Project(
        width=160, height=120, fps_num=24, fps_den=1,
        media=[m_bg, m_fg],
        clips=[Clip('bg', 'm_bg', 0, 0, 0, 8), Clip('fg', 'm_fg', 1, 0, 0, 8)],
    )
    editor = Editor(project)
    before = deepcopy(editor.project)
    editor.apply_clip_pip_layout('fg', 'pip_br', pip_scale=0.38, entrance='none')
    assert editor.project.clips[1].composite.transparent_outside_transform is True
    assert Project.from_dict(editor.project.to_dict()) == editor.project

    snap = capture_final_frame_preview(editor.project, 2)
    img = np.frombuffer(snap.rgb_bytes, dtype=np.uint8).reshape(snap.height, snap.width, 3)
    # Top-left shows V1 pure red; bottom-right corner PiP shows V2 pure blue!
    tl = img[20, 20]
    br = img[92, 128]
    assert tl[0] > 200 and tl[1] < 40 and tl[2] < 40, f'Expected V1 red top-left, got {tl}'
    assert br[2] > 200 and br[0] < 40 and br[1] < 40, f'Expected V2 blue PiP bottom-right, got {br}'

    # Single atomic Undo reverts transform + composite + motion
    assert editor.undo()
    assert editor.project == before


def test_half_screen_crop_is_explicit_and_old_transforms_still_roundtrip():
    media = Media('m', 'source.mp4', 'Source', 2, 160, 120, True, False)
    clip = Clip('c', media.id, 0, 0, 0, 8, transform=ClipTransform(x=-40, scale=0.5),
                composite=ClipComposite(transparent_outside_transform=True))
    project = Project(width=160, height=120, media=[media], clips=[clip])
    legacy = project.to_dict()
    assert legacy['version'] == VERSION
    assert 'split_side' not in legacy['clips'][0]['composite']
    editor = Editor(Project.from_dict(legacy))
    assert editor.project == project

    editor.apply_clip_pip_layout('c', 'split_left')
    split = editor.project.to_dict()
    assert split['version'] == SPLIT_SCREEN_VERSION
    assert split['clips'][0]['composite']['split_side'] == 'left'
    assert Project.from_dict(split) == editor.project
    assert editor.undo()
    assert editor.project.to_dict() == legacy

    for value in ('left', None):
        old_with_split = deepcopy(legacy)
        old_with_split['clips'][0]['composite']['split_side'] = value
        with pytest.raises(ValueError):
            Project.from_dict(old_with_split)
    missing_split = deepcopy(legacy)
    missing_split['version'] = SPLIT_SCREEN_VERSION
    with pytest.raises(ValueError):
        Project.from_dict(missing_split)
    split['clips'][0]['composite']['split_side'] = 'middle'
    with pytest.raises(ValueError):
        Project.from_dict(split)

    for layout_id, side in (('split_top', 'top'), ('split_bottom', 'bottom')):
        editor.apply_clip_pip_layout('c', layout_id)
        data = editor.project.to_dict()
        assert data['version'] == SPLIT_SCREEN_VERSION
        assert data['clips'][0]['composite']['split_side'] == side
        assert Project.from_dict(data) == editor.project
        assert editor.undo()
        assert editor.project.to_dict() == legacy


@pytest.mark.parametrize('left_width,right_width,left_marker,right_marker,left_track', [
    (160, 160, (52, 80, 16), (88, 12, 16), 0),
    (240, 60, (92, 80, 16), (36, 24, 12), 1),
], ids=['canvas-sized-sources', 'wide-and-portrait-sources'])
def test_split_screen_fills_each_half_with_center_cropped_video(
        tmp_path, left_width, right_width, left_marker, right_marker, left_track):
    red = probe(str(_make_solid(tmp_path / 'red.mp4', '0xff0000', w=left_width, marker=left_marker)))
    blue = probe(str(_make_solid(tmp_path / 'blue.mp4', '0x0000ff', w=right_width, marker=right_marker)))
    editor = Editor(Project(
        width=160, height=120, fps_num=24, fps_den=1, media=[red, blue],
        # Swap track order between cases so that either half spilling across
        # the center would cover the other clip in one of the renders.
        clips=[Clip('left', red.id, left_track, 0, 0, 8),
               Clip('right', blue.id, 1 - left_track, 0, 0, 8)],
    ))
    editor.apply_clip_pip_layout('left', 'split_left')
    editor.apply_clip_pip_layout('right', 'split_right')
    project = Project.from_dict(editor.project.to_dict())

    snap = capture_final_frame_preview(project, 2)
    preview = np.frombuffer(snap.rgb_bytes, dtype=np.uint8).reshape(snap.height, snap.width, 3)
    engine = RenderEngine()
    output_path = tmp_path / 'split.mp4'
    try:
        engine.render(project, str(output_path), export_profile='h264_8bit')
    finally:
        engine.close()
    decoded = subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-i', str(output_path), '-frames:v', '1',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ], check=True, capture_output=True)
    exported = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(120, 160, 3)

    for image in (preview, exported):
        assert image.shape == (120, 160, 3)
        # Sample the audit's top, center and bottom on both sides, plus the
        # canvas edges and the join. A uniformly shrunk source leaves black bars.
        rows = [1, 10, 60, 110, 118]
        left = image[np.ix_(rows, [1, 40, 77])]
        right = image[np.ix_(rows, [82, 120, 158])]
        assert np.all(left[:, :, 0] > 200) and np.all(left[:, :, 1:] < 40), left
        assert np.all(right[:, :, 2] > 200) and np.all(right[:, :, :2] < 40), right

        # The off-center white squares must land at these bounds after cover
        # and center crop. Squashing a whole source shifts and narrows them.
        for half, expected in ((image[:, :80], (12, 80, 16, 16)),
                               (image[:, 80:], (48, 12, 16, 16))):
            y, x = np.where(np.all(half > 200, axis=2))
            assert x.size, 'White marker disappeared from its half'
            bounds = (x.min(), y.min(), x.max() - x.min() + 1, y.max() - y.min() + 1)
            assert bounds == pytest.approx(expected, abs=2)


@pytest.mark.parametrize('top_size,bottom_size,top_marker,bottom_marker,expected_top,expected_bottom,top_track', [
    ((160, 120), (160, 120), (20, 42, 16), (120, 52, 16), (20, 12, 16, 16), (120, 22, 16, 16), 0),
    ((80, 120), (240, 80), (10, 52, 8), (160, 32, 16), (20, 14, 16, 16), (110, 22, 12, 12), 1),
], ids=['canvas-sized-horizontal', 'portrait-and-ultrawide-horizontal'])
def test_split_top_and_bottom_fill_each_half_with_center_cropped_video(
        tmp_path, top_size, bottom_size, top_marker, bottom_marker, expected_top, expected_bottom, top_track):
    red = probe(str(_make_solid(tmp_path / 'red_top.mp4', '0xff0000', w=top_size[0], h=top_size[1], marker=top_marker)))
    blue = probe(str(_make_solid(tmp_path / 'blue_bot.mp4', '0x0000ff', w=bottom_size[0], h=bottom_size[1], marker=bottom_marker)))
    editor = Editor(Project(
        width=160, height=120, fps_num=24, fps_den=1, media=[red, blue],
        clips=[Clip('top', red.id, top_track, 0, 0, 8),
               Clip('bottom', blue.id, 1 - top_track, 0, 0, 8)],
    ))
    editor.apply_clip_pip_layout('top', 'split_top')
    editor.apply_clip_pip_layout('bottom', 'split_bottom')
    project = Project.from_dict(editor.project.to_dict())

    snap = capture_final_frame_preview(project, 2)
    preview = np.frombuffer(snap.rgb_bytes, dtype=np.uint8).reshape(snap.height, snap.width, 3)
    engine = RenderEngine()
    output_path = tmp_path / 'split_tb.mp4'
    try:
        engine.render(project, str(output_path), export_profile='h264_8bit')
    finally:
        engine.close()
    decoded = subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-i', str(output_path), '-frames:v', '1',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ], check=True, capture_output=True)
    exported = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(120, 160, 3)

    for image in (preview, exported):
        assert image.shape == (120, 160, 3)
        cols = [1, 10, 80, 150, 158]
        top_samples = image[np.ix_([1, 30, 57], cols)]
        bottom_samples = image[np.ix_([62, 90, 118], cols)]
        assert np.all(top_samples[:, :, 0] > 200) and np.all(top_samples[:, :, 1:] < 40), top_samples
        assert np.all(bottom_samples[:, :, 2] > 200) and np.all(bottom_samples[:, :, :2] < 40), bottom_samples

        for half, expected in ((image[:60, :], expected_top),
                               (image[60:, :], expected_bottom)):
            y, x = np.where(np.all(half > 200, axis=2))
            assert x.size, 'White marker disappeared from its horizontal half'
            bounds = (x.min(), y.min(), x.max() - x.min() + 1, y.max() - y.min() + 1)
            assert bounds == pytest.approx(expected, abs=2)


def test_pip_dialog_and_palette_workflow(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        actions = collect_palette_actions(w)
        assert any('画中画' in kw and '分屏' in kw for _, kw, _ in actions)

        src = _make_solid(tmp_path / 'v.mp4', '0x4488ff', 160, 120, 30)
        media = probe(str(src)); media.id = 'm_v'
        w.editor.add_media(media)
        clip = w.editor.add_clip(media.id, 0, start=0)
        w.changed()
        w.select_clip(clip.id)

        dlg = PipLayoutDialog(w, clip)
        assert len(dlg.tiles) == 9
        dlg._select_tile('pip_tl')
        dlg.pip_scale_spin.setValue(40.0)
        dlg.entrance_combo.setCurrentIndex(2)  # pop_in
        assert '3 Bezier keys' in dlg.readout_label.text()
        dlg._apply()

        updated = w.selected_clip()
        assert updated.transform.scale == pytest.approx(0.40)
        assert updated.composite.transparent_outside_transform is True
        assert len(updated.motion_keyframes) == 3

        # Single Undo reverts entire PiP layout + Bezier pop-in
        w.undo()
        restored = w.selected_clip()
        assert restored.transform.is_identity()
        assert not restored.composite.transparent_outside_transform
        assert not restored.motion_keyframes
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()
