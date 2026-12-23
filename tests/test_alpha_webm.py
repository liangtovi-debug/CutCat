"""Selected-clip asset export, real libvpx alpha decoding and no-replace semantics."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog

from lumen import foreground_matting
from lumen.alpha_webm import export_portrait_webm
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, ClipEffect, Editor, Project
from lumen.render import ExportCancellation, RenderCancelled, RenderError
from lumen.timing import ClipTimeMap
from test_ui import app, pump_until, window


@pytest.fixture
def picture(tmp_path, monkeypatch):
    path = tmp_path / 'portrait.mp4'
    subprocess.run([ffmpeg_binary(), '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=red:size=96x64:rate=12:d=1', '-f', 'lavfi', '-i',
                    'sine=frequency=330:duration=1', '-c:v', 'libx264', '-c:a', 'aac',
                    str(path)], check=True, timeout=20)
    src = probe(path)
    def matte(rgb, **kwargs):
        assert rgb.shape == (64, 96, 3)
        return np.repeat(np.array([[0., .5, 1.]], np.float32), 32, axis=1).repeat(64, axis=0)
    monkeypatch.setattr(foreground_matting, 'portrait_matte_rgb_u8', matte)
    return Project(width=96, height=64, fps_num=12, media=[src],
                   clips=[Clip('selected', src.id, 0, 2, 1, 4, time_map=ClipTimeMap(1, 9, 2))])


def check_video(path, levels):
    info = subprocess.check_output([ffprobe_binary(), '-v', 'error', '-show_streams',
                                    '-of', 'json', str(path)], timeout=20)
    stream, = json.loads(info)['streams']
    assert stream['codec_name'] == 'vp9'
    assert stream['avg_frame_rate'] == '12/1'
    assert stream['color_space'] == 'bt709'
    raw = subprocess.check_output([ffmpeg_binary(), '-nostdin', '-v', 'error', '-c:v', 'libvpx-vp9',
                                   '-i', str(path), '-pix_fmt', 'rgba', '-f', 'rawvideo', 'pipe:1'], timeout=20)
    video = np.frombuffer(raw, np.uint8).reshape(4, 64, 96, 4)
    for i, expected in enumerate(levels):
        band = video[:, :, i*32:(i+1)*32]
        np.testing.assert_allclose(band[..., 3], expected, atol=1, rtol=0)
        # Straight RGB must survive even behind a fully transparent matte.
        assert band[..., 0].mean() > 220 and band[..., 2].mean() < 32


def test_selected_clip_real_webm_and_undo_independence(picture, tmp_path):
    picture.clips[0].effects = [ClipEffect('matte', 'portrait_cutout', .5)]
    original = picture.to_dict()
    media = Path(picture.media[0].path)
    before = media.read_bytes()
    out = export_portrait_webm(picture, 'selected', tmp_path / '透明人像.webm')
    check_video(out, [128, 191, 255])
    assert picture.to_dict() == original and media.read_bytes() == before


def test_menu_exports_automatic_matte_without_replacing_project(window, app, picture, tmp_path, monkeypatch):
    window.editor = Editor(picture)
    window.refresh()
    window.select_clip('selected')
    before = window.project.to_dict()
    action = next(a for a in window.findChildren(QAction) if 'WebM' in a.text())
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: (str(tmp_path / 'clip'), ''))
    action.trigger()
    assert window.export_job is not None
    pump_until(app, lambda: not window.jobs, timeout=50)
    assert not window.test_warnings
    check_video(tmp_path / 'clip.webm', [0, 128, 255])
    assert window.project.to_dict() == before and not window.editor.can_undo


@pytest.mark.parametrize('mode', ['preexisting', 'race', 'early_cancel', 'late_cancel'])
def test_cancellation_and_collision_leave_no_partial_files(picture, tmp_path, mode):
    out = tmp_path / 'protected.webm'
    token = ExportCancellation()
    if mode == 'preexisting':
        out.write_bytes(b'keep')
    if mode == 'early_cancel':
        token.set()
    def progress(value):
        if value == .98:
            if mode == 'race':
                out.write_bytes(b'keep')
            if mode == 'late_cancel':
                token.set()
    cancelled = mode.endswith('cancel')
    with pytest.raises(RenderCancelled if cancelled else RenderError,
                       match='cancelled' if cancelled else 'already exists'):
        export_portrait_webm(picture, 'selected', out, cancel=token, progress=progress)
    if cancelled:
        assert not out.exists()
    else:
        assert out.read_bytes() == b'keep'
    assert not list(tmp_path.glob('.cutcat-alpha-*'))
