"""Native HDR captions with independently calculated display white and PCM windows."""
from copy import deepcopy
from dataclasses import replace
import math
from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from lumen import hdr_captions
from lumen.hdr_cut import _timeline, export_hdr_cut
from lumen.hdr_grade import HDRGrade
from lumen.model import Caption, Editor, Project
from lumen.render import RenderCancelled, RenderError
from lumen.timing import sample_boundary
from lumen.ui_hdr_grade import HDRGradeDialog
from test_hdr_cut import _raw, _source
from test_live_captions import style
from test_ui import app, window, pump_until


def _cues(project, style):
    project.caption_style = replace(style, font_size=21, outline_width=2, margin_bottom=4)
    project.captions = [Caption('left', 1, 4, 'M', pos_x=.25, pos_y=.5, layer=0),
                        Caption('right', 2, 2, 'H', pos_x=.75, pos_y=.5, layer=7)]


def _white(transfer, nits):
    # Independent ST 2084 and reference HLG OETF after 1.2 system gamma.
    if transfer == 'smpte2084':
        y = (nits / 10000) ** (2610 / 16384)
        value = ((3424/4096 + (2413/128)*y) / (1 + (2392/128)*y)) ** (2523/32)
    else:
        y = (nits / 1000) ** (1 / 1.2)
        value = math.sqrt(3*y) if y <= 1/12 else .17883277 * math.log(12*y-.28466892)+.55991073
    return round(64 + 876*value)


@pytest.mark.parametrize('white', [True, 0, 79, 401, float('nan'), float('inf')])
def test_reject_invalid_hdr_graphics_white(white):
    with pytest.raises(ValueError, match='subtitle white'):
        HDRGrade(caption_white_nits=white)


@pytest.mark.parametrize('transfer', ['smpte2084', 'arib-std-b67'])
@pytest.mark.parametrize('white', [80, 203, 400])
def test_opaque_white_outline_and_antialias_blend_in_linear_light(style, transfer, white):
    pytest.importorskip('PyOpenColorIO')
    project = Project(width=128, height=64)
    _cues(project, style)
    stage = hdr_captions.HDRCompositor(project, transfer, white, Event())
    try:
        # A controlled two-channel glyph. R is fill, G is the border.
        mask = np.zeros((64, 128, 4), np.uint8)
        mask[2:4, 0:2] = [255, 0, 0, 255]
        mask[2:4, 2:4] = [255, 0, 0, 128]
        mask[2:4, 4:6] = [0, 255, 0, 255]
        mask[2:4, 6:8] = [128, 127, 0, 255]
        stage.stage.apply = lambda *args: mask
        data = np.full(128*64*3//2, 512, '<u2')
        y = data[:128*64].reshape(64, 128)
        y[:] = 64
        y[2:4, 4:6] = 900
        y[19:25] = 1010
        stage.apply(2, data, lambda: None)
        assert abs(int(y[2, 0]) - _white(transfer, white)) <= 1
        assert abs(int(y[2, 2]) - _white(transfer, white * 128/255)) <= 1
        assert int(y[2, 4]) == 64
        assert abs(int(y[2, 6]) - _white(transfer, white * 128/255)) <= 1
        assert np.all(y[19:25] == 1010)
        assert np.all(data[128*64:] == 512)
    finally:
        stage.close()


def test_srgb_primary_conversion_and_missing_glyph_mask_rejection(style):
    pytest.importorskip('PyOpenColorIO')
    project = Project(width=128, height=64)
    _cues(project, replace(style, color='#FF0000', outline_color='#00FF00'))
    stage = hdr_captions.HDRCompositor(project, 'smpte2084', 203, Event())
    try:
        np.testing.assert_allclose(stage.fill, np.array([.6274, .0691, .0164])*2.03, atol=.0002)
        np.testing.assert_allclose(stage.stroke, np.array([.3293, .9195, .0880])*2.03, atol=.0002)
        stage.stage.apply = lambda *args: np.zeros((64, 128, 4), np.uint8)
        with pytest.raises(RenderError, match='render every'):
            stage.apply(1, bytearray(128*64*3), lambda: None)
    finally:
        stage.close()


def test_tracking_changes_coverage_during_a_fade_and_preserves_project(style):
    pytest.importorskip('PyOpenColorIO')
    project = Project(width=128, height=64)
    _cues(project, style)
    project.captions = project.captions[:1]
    project.caption_style.animation = 'fade'
    project.caption_style.animation_frames = 2
    project.captions[0].tracking_keyframes = [
        {'frame': 0, 'x': .25, 'y': .5, 'interpolation': 'linear'},
        {'frame': 3, 'x': .75, 'y': .5, 'interpolation': 'linear'},
    ]
    before = deepcopy(project)
    stage = hdr_captions.HDRCompositor(project, 'arib-std-b67', 203, Event())
    try:
        centers, peak = [], []
        for frame in range(1, 5):
            data = np.full(128*64*3//2, 512, '<u2')
            y = data[:128*64].reshape(64, 128)
            y[:] = 64
            stage.apply(frame, data, lambda: None)
            centers.append(np.nonzero(y > 64)[1].mean())
            peak.append(int(y.max()))
        assert all(b - a > 10 for a, b in zip(centers, centers[1:]))
        assert peak[0] < peak[1] == peak[2] > peak[3]
        assert project == before
    finally:
        stage.close()


@pytest.mark.parametrize('transfer,audio', [('smpte2084', True), ('arib-std-b67', False)])
def test_two_layer_hard_cut_native_10bit_and_pcm(tmp_path, style, transfer, audio):
    pytest.importorskip('PyOpenColorIO')
    project, expected = _source(tmp_path, transfer, audio)
    _cues(project, style)
    before = deepcopy(project)
    with pytest.raises(RenderError, match='set subtitle white'):
        export_hdr_cut(project, tmp_path/'unsupported.mov')
    assert not (tmp_path/'unsupported.mov').exists()
    out = export_hdr_cut(project, tmp_path/'master.mov', grade=HDRGrade(caption_white_nits=203))
    raw = _raw(out, '-an', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo')
    result = np.frombuffer(raw, '<u2').reshape(6, -1)
    np.testing.assert_array_equal(result[[0, 5]], expected[[0, 5]])
    y = result[:, :128*64].reshape(6, 64, 128)
    changed = y != expected[:, :128*64].reshape(6, 64, 128)
    assert np.any(changed[:, :, :64], axis=(1, 2)).tolist() == [False, True, True, True, True, False]
    assert np.any(changed[:, :, 64:], axis=(1, 2)).tolist() == [False, False, True, True, False, False]
    assert np.unique(y[2]).size > 256
    np.testing.assert_array_equal(result[:, :4], expected[:, :4])
    for frame in (1, 2, 3, 4):
        fill = y[frame][changed[frame]].astype(int)
        assert (np.abs(fill - _white(transfer, 203)) <= 1).sum() > 10
        assert (fill == 64).sum() > 10
    for plane in (128*64, 128*64 + 64*32):
        actual = result[:, plane:plane+64*32].reshape(6, 32, 64)
        source = expected[:, plane:plane+64*32].reshape(6, 32, 64)
        np.testing.assert_array_equal(actual[:, :4], source[:, :4])
    if audio:
        source = _raw(project.media[0].path, '-vn', '-c:a', 'pcm_s16le', '-f', 's16le')
        def pos(frame):
            return sample_boundary(frame, project.fps) * 4
        pcm = _raw(out, '-vn', '-f', 's16le')
        assert pcm == source[pos(6):pos(6)+pos(3)] + source[pos(1):pos(1)+pos(6)-pos(3)]
    assert project == before


def test_ui_graded_hdr_captions_are_added_after_exposure(tmp_path, window, app, style, monkeypatch):
    pytest.importorskip('PyOpenColorIO')
    project, _ = _source(tmp_path, 'smpte2084', audio=False)
    plain = export_hdr_cut(project, tmp_path/'trim.mov', grade=HDRGrade(-1, 1))
    _cues(project, style)
    window.editor = Editor(project)
    window.refresh()
    out = tmp_path/'subtitles.mov'
    def accept(dialog):
        assert dialog.caption_white.value() == 203
        dialog.caption_white.setValue(300)
        dialog.exposure.setValue(-1)
        assert dialog.value() == HDRGrade(-1, 1, 300)
        return True
    monkeypatch.setattr(HDRGradeDialog, 'exec', accept)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(out), ''))
    window.export_hdr_cut_ui(use_grade=True)
    assert window.export_job
    pump_until(app, lambda: not window.jobs, timeout=60)
    assert not window.test_warnings and out.is_file()
    def video(path):
        return np.frombuffer(_raw(path, '-an', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo'), '<u2').reshape(6, -1)
    actual, background = video(out), video(plain)
    np.testing.assert_array_equal(actual[[0, 5]], background[[0, 5]])
    ink = actual[2, :128*64].astype(int)
    assert (np.abs(ink - _white('smpte2084', 300)) <= 1).sum() > 50
    assert not window.editor.can_undo


def test_unsupported_or_cancelled_captions_publish_nothing(tmp_path, style, monkeypatch):
    project, _ = _source(tmp_path, 'smpte2084', audio=False)
    _cues(project, style)
    project.captions[0].duration = 6
    with pytest.raises(RenderError, match='within the video'):
        _timeline(project, allow_captions=True)
    project.captions[0].duration = 4
    options = HDRGrade(caption_white_nits=203)
    out = tmp_path/'must-not-exist.mov'
    with monkeypatch.context() as m:
        m.setenv('OCIO_PYTHON_LOAD_DLLS_FROM_PATH', '1')
        with pytest.raises(RenderError, match='OpenColorIO'):
            export_hdr_cut(project, out, grade=options)
    assert not out.exists() and not list(tmp_path.glob('.cutcat-hdr-*'))
    pytest.importorskip('PyOpenColorIO')
    token = Event()
    def cancel_in_pipe(value):
        if value > .30:
            token.set()
    with pytest.raises(RenderCancelled):
        export_hdr_cut(project, out, grade=options, cancel=token, progress=cancel_in_pipe)
    assert not out.exists() and not list(tmp_path.glob('.cutcat-hdr-*'))
    project.caption_style.font_family = 'CutCat Nonexistent Test Font 203'
    with pytest.raises(RenderError, match='render every'):
        export_hdr_cut(project, out, grade=options)
    assert not out.exists() and not list(tmp_path.glob('.cutcat-hdr-*'))
