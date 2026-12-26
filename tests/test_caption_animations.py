"""Tests for dynamic caption entrance/exit animations (model, pixels, 10-bit, UI)."""
from __future__ import annotations

import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from lumen.caption_render import CaptionRenderError, caption_filters, font_identity
from lumen.media import ffmpeg_available, ffmpeg_binary
from lumen.model import CAPTION_ANIMATIONS, Caption, CaptionStyle, Editor, Project
from lumen.render import RenderEngine


def _pick_latin_font() -> str:
    for family in ('DejaVu Sans', 'Arial', 'Helvetica'):
        try:
            font_identity(CaptionStyle(font_family=family))
            return family
        except CaptionRenderError:
            continue
    pytest.skip('No local Latin font available')


def _decode_rgb(path: Path, width: int = 320, height: int = 180) -> np.ndarray:
    res = subprocess.run(
        [ffmpeg_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
         '-i', str(path), '-an', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'],
        capture_output=True, check=True,
    )
    return np.frombuffer(res.stdout, np.uint8).reshape(-1, height, width, 3)


def test_caption_animation_model_defaults_validation_and_roundtrip(tmp_path):
    assert CAPTION_ANIMATIONS == (
        'none', 'fade', 'slide_up', 'slide_down', 'pop_in', 'typewriter',
        'slide_left', 'slide_right', 'zoom_in', 'glitch_in', 'karaoke',
    )
    p = Project(captions=[Caption('c1', 0, 30, 'Hello')])
    assert p.caption_style.animation == 'none'
    assert p.caption_style.animation_frames == 8

    # Legacy dict without animation fields loads seamlessly with defaults
    legacy = p.to_dict()
    del legacy['caption_style']['animation']
    del legacy['caption_style']['animation_frames']
    assert Project.from_dict(legacy) == p

    # Valid update + save/load roundtrip + single Undo
    ed = Editor(p)
    ed.update_caption_style(animation='pop_in', animation_frames=12)
    assert ed.project.caption_style.animation == 'pop_in'
    assert ed.project.caption_style.animation_frames == 12
    save_path = tmp_path / 'anim.lumen'
    ed.project.save(save_path)
    assert Project.load(save_path) == ed.project

    # Invalid values roll back atomically
    before = deepcopy(ed.project)
    for bad in ('spin', '', 123, None):
        with pytest.raises(ValueError, match='Unsupported caption animation'):
            ed.update_caption_style(animation=bad)
        assert ed.project == before
    for bad_frames in (0, 1, 61, True, 8.5, '8'):
        with pytest.raises(ValueError, match='must be an integer'):
            ed.update_caption_style(animation_frames=bad_frames)
        assert ed.project == before

    assert ed.undo()
    assert ed.project.caption_style.animation == 'none'


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
@pytest.mark.parametrize('anim', ['fade', 'slide_up', 'slide_down', 'pop_in', 'typewriter'])
def test_caption_animations_decoded_pixels_and_exact_frame_gates(tmp_path, anim):
    font = _pick_latin_font()
    p = Project(
        width=320, height=180, fps_num=30, fps_den=1,
        captions=[Caption('c1', 2, 18, 'HELLO WORLD')],
        caption_style=CaptionStyle(
            font_family=font, font_size=28, color='#FFFFFF',
            outline_color='#000000', outline_width=2, margin_bottom=36,
            animation=anim, animation_frames=6,
        ),
    )
    engine = RenderEngine(timeout=60)
    try:
        out = engine.render(p, tmp_path / f'{anim}.mp4')
        frames = _decode_rgb(out)
        assert len(frames) == 20
        # Exact frame gates: frames 0, 1 before caption start are pure black
        assert frames[0].max() < 8 and frames[1].max() < 8
        # Peak mid-caption frame (frame 12) clearly visible
        mid = frames[12]
        assert np.count_nonzero(mid > 160) > 120

        if anim == 'fade':
            assert float(frames[2].max()) < float(frames[10].max())
            assert float(frames[19].max()) < float(frames[10].max())
        elif anim == 'slide_up':
            y_start = np.argwhere(frames[2] > 20)[:, 0].mean()
            y_rest = np.argwhere(frames[10] > 160)[:, 0].mean()
            assert y_start > y_rest + 4.0
        elif anim == 'slide_down':
            y_start = np.argwhere(frames[2] > 20)[:, 0].mean()
            y_rest = np.argwhere(frames[10] > 160)[:, 0].mean()
            assert y_start < y_rest - 4.0
        elif anim == 'pop_in':
            # Stage 1 (overshoot 1.12x around frame 4) has more bright pixels than stage 0 (0.72x at frame 2)
            px_launch = np.count_nonzero(frames[2] > 100)
            px_pop = np.count_nonzero(frames[4] > 100)
            assert px_pop > px_launch * 1.15
        elif anim == 'typewriter':
            # Early frame reveals only first characters; later frame reveals full text
            px_early = np.count_nonzero(frames[2] > 160)
            px_full = np.count_nonzero(frames[15] > 160)
            assert px_full > px_early * 2.0
    finally:
        engine.close()


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_caption_animation_native_10bit_prores_filter_compatibility(tmp_path):
    """Animated drawtext filters must execute cleanly in native 10-bit yuv422p10le with -noauto_conversion_filters."""
    from lumen.highbit_captions import highbit_caption_filters
    font = _pick_latin_font()
    p = Project(
        width=320, height=180, fps_num=30, fps_den=1,
        captions=[Caption('c1', 0, 12, 'PRORES 10BIT')],
        caption_style=CaptionStyle(
            font_family=font, font_size=26, color='#FFFFFF',
            outline_color='#000000', outline_width=2, margin_bottom=30,
            animation='slide_up', animation_frames=6,
        ),
    )
    filters = highbit_caption_filters(p, tmp_path, 30, None, RuntimeError, RuntimeError)
    assert filters
    out = tmp_path / 'hb10.raw'
    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-noauto_conversion_filters',
        '-f', 'lavfi', '-i', 'color=black:s=320x180:r=30:d=0.4,format=yuv422p10le',
        '-vf', ','.join(filters), '-frames:v', '12', '-an', '-c:v', 'rawvideo',
        '-pix_fmt', 'yuv422p10le', '-f', 'rawvideo', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert out.stat().st_size == 12 * 320 * 180 * 4


def test_caption_animation_ui_controls_and_presets():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        keys = [w.caption_animation.itemData(i) for i in range(w.caption_animation.count())]
        assert tuple(keys) == CAPTION_ANIMATIONS
        assert not w.caption_animation_frames.isEnabled()

        # Select slide_up + 12f and apply
        w.caption_animation.setCurrentIndex(w.caption_animation.findData('slide_up'))
        w.caption_animation_frames.setValue(12)
        app.processEvents()
        assert w.caption_animation_frames.isEnabled()
        w.apply_caption_style()
        assert w.project.caption_style.animation == 'slide_up'
        assert w.project.caption_style.animation_frames == 12

        # 1-click preset updates animation cleanly and supports single Undo
        w.caption_style_preset.setCurrentIndex(w.caption_style_preset.findData('cyber_cyan'))
        app.processEvents()
        assert w.project.caption_style.animation == 'typewriter'
        assert w.editor.undo()
        assert w.project.caption_style.animation == 'slide_up'
    finally:
        w.dirty = False
        w.close()


def test_per_cue_slide_easing_round_trip_and_pixels(tmp_path):
    modes = ('ease-out', 'linear', 'ease-in-out', 'ease-in')
    project = Project(width=320, height=180, fps_num=30, fps_den=1,
                      captions=[Caption(str(i), i*20, 20, 'HELLO', slide_easing=mode)
                                for i, mode in enumerate(modes)],
                      caption_style=CaptionStyle(font_family=_pick_latin_font(), font_size=28,
                                                 margin_bottom=36, animation='slide_up', animation_frames=8))
    raw = project.to_dict()
    assert 'slide_easing' not in raw['captions'][0] and Project.from_dict(raw) == project
    editor = Editor(project)
    with pytest.raises(ValueError):
        editor.update_caption('1', slide_easing='bogus')
    assert editor.project.to_dict() == raw
    engine = RenderEngine(timeout=60)
    try:
        frames = _decode_rgb(engine.render(editor.project, tmp_path / 'easing.mp4'))
        ys = [np.argwhere(frames[i*20+2] > 42)[:, 0].mean() for i in range(4)]
        assert np.isfinite(ys).all() and all(b - a > 1 for a, b in zip(ys, ys[1:]))
        assert np.ptp([np.argwhere(frames[i*20+12] > 160)[:, 0].mean() for i in range(4)]) < 1
    finally:
        engine.close()
