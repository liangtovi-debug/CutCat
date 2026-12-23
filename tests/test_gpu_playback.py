"""Bounded, clocked multi-layer playback. No accelerated device needed."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from lumen import gpu_playback as proxy, media_process, ui_quick_monitor as monitor
from lumen.clip_composite import ClipComposite
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, ClipEffect, Project
from lumen.range_audio_mix import compile_range_audio_mix
from lumen.timing import sample_boundary


def _ffmpeg(*args):
    return media_process.run([ffmpeg_binary(), '-nostdin', '-v', 'error', *map(str, args)],
                             check=True, capture_output=True, timeout=25).stdout


@pytest.fixture(scope='module')
def footage(tmp_path_factory):
    base = tmp_path_factory.mktemp('playback')
    media = []
    for index, frequency in enumerate((440, 660)):
        path = base / f'{index}.mp4'
        # Each frame has a different luma. Wrong stream order and off-by-one
        # source seeking are directly visible in the pixels before blending.
        _ffmpeg('-f', 'lavfi', '-i', 'color=c=black:s=160x90:r=30000/1001:d=1',
                '-f', 'lavfi', '-i', f'sine=f={frequency}:r=48000:d=1',
                '-vf', f"geq=lum='{32+index*22}+5*N':cb=128:cr=128,"
                       'setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-crf', '0', '-preset', 'ultrafast',
                '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                '-color_trc', 'bt709', '-c:a', 'aac', path)
        media.append(probe(path))
    return media


@pytest.fixture
def project(footage):
    a, b = deepcopy(footage)
    return Project(width=160, height=90, fps_num=30000, fps_den=1001, media=[a, b],
                   clips=[Clip('a', a.id, 0, 0, 1, 14, gain_db=-3),
                          Clip('b', b.id, 1, 0, 4, 14, composite=ClipComposite(True, .5))])


class ObserveLayers:
    """Replace only the shader for CI. Decode, encode, audio and timing are real."""
    def __init__(self):
        self.observed = []
        self.media_proofs = {}
        self.playback_frames = 0
        self.device = self

    def ensure_device(self):
        return True

    def render(self, layers):
        (bottom, _, _, _, _), (top, _, opacity, _, _) = layers
        assert opacity == .5
        self.observed.append((int(bottom[0, 0, 0]), int(top[0, 0, 0])))
        return ((bottom.astype(np.uint16) + top) // 2).astype(np.uint8)


def test_fractional_windows_keep_frames_audio_and_originals(project):
    gpu, token = ObserveLayers(), Event()
    original = project.to_dict()
    heard = []
    for start, end in ((0, 7), (7, 14)):
        movie = proxy.capture(gpu, project, start, end, token)
        assert movie and movie.stage == proxy.STAGE
        try:
            assert proxy.verify(movie, project, token)
            changed = deepcopy(project)
            changed.clips[1].gain_db = -4
            assert not proxy.verify(movie, changed, token)
            assert movie.work.mixed_samples == (sample_boundary(end, project.fps) -
                                                 sample_boundary(start, project.fps))
            sound = _ffmpeg('-i', movie.path, '-map', '0:a', '-f', 's16le', '-')
            assert len(sound) == movie.work.mixed_samples * 4
            heard.append(sound)
            pixels = _ffmpeg('-i', movie.path, '-map', '0:v', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-')
            pictures = np.frombuffer(pixels, np.uint8).reshape(-1, 90, 160, 3)
            assert pictures.shape[0] == end - start
            np.testing.assert_allclose(pictures[:, 40, 70, 0],
                                       np.mean(gpu.observed[start:end], axis=1), atol=4)
        finally:
            movie.close()
        assert not movie.path.exists()
    assert gpu.playback_frames == 14
    for i, (base, front) in enumerate(gpu.observed):
        assert base == pytest.approx((32+5*(i+1)-16)*255/219, abs=2)
        assert front == pytest.approx((54+5*(i+4)-16)*255/219, abs=2)
    whole = compile_range_audio_mix(project, {m.id: m for m in project.media}, 0, 14)
    expected = _ffmpeg(*whole.inputs, '-filter_complex', whole.graph,
                       '-map', '[aout]', '-f', 's16le', '-')
    assert b''.join(heard) == expected and np.frombuffer(expected, '<i2').max() > 1000
    assert project.to_dict() == original


@pytest.mark.parametrize('case', ['partial', 'later', 'fx', 'lut', 'conform', 'missing'])
def test_unsupported_stack_or_timing_falls_back(project, case):
    gpu = ObserveLayers()
    if case == 'partial':
        project.clips[0].duration = 6
    if case == 'later':
        project.clips.append(replace(project.clips[0], id='other', start=2))
    if case == 'fx':
        project.clips[0].effects.append(ClipEffect('x', 'negative', .5))
    if case == 'lut':
        project.clips[0].grade.lut_path = 'grade.cube'
    if case == 'conform':
        project.fps_num, project.fps_den = 24, 1
    if case == 'missing':
        project.media[1].path += '.gone'
    assert proxy.capture(gpu, project, 0, 7, Event()) is None
    assert not gpu.observed


def test_short_decode_falls_back_to_exact_original_bounds(monkeypatch, project):
    original = proxy._commands
    movies = []
    def shorten(*args):
        read, write, w, h = original(*args)
        index = read.index('-filter_complex') + 1
        read[index] = read[index].replace('trim=end_frame=7', 'trim=end_frame=5', 1)
        movies.append(Path(write[-1]))
        return read, write, w, h
    monkeypatch.setattr(proxy, '_commands', shorten)
    gpu, token = ObserveLayers(), Event()
    calls = []
    def capture_cpu(p, start, end, *, cancel):
        calls.append((p, start, end, cancel))
        return 'original range'
    monkeypatch.setattr(monitor.rendered, 'capture_range_preview', capture_cpu)
    assert monitor._layer_play_on_worker(gpu, project, (0, 7), token, True) is None
    assert not calls
    assert monitor._layer_play_on_worker(gpu, project, (0, 7), token, False) == 'original range'
    assert calls == [(project, 0, 7, token)]
    assert 0 < len(gpu.observed) <= 10 and gpu.playback_frames == 0
    assert len(movies) == 2 and not any(m.parent.exists() for m in movies)


def test_cancel_mid_render_reaps_pipes_and_never_starts_cpu(monkeypatch, project):
    gpu, token = ObserveLayers(), Event()
    popen = media_process.Popen
    children = []
    def record(*a, **kw):
        process = popen(*a, **kw)
        children.append(process)
        return process
    monkeypatch.setattr(media_process, 'Popen', record)
    def stop(*_):
        token.set()
        return np.zeros((90, 160, 4), dtype=np.uint8)
    monkeypatch.setattr(gpu, 'render', stop)
    monkeypatch.setattr(monitor.rendered, 'capture_range_preview',
                        lambda *_a, **_kw: pytest.fail('cancellation launched CPU playback'))
    with pytest.raises(monitor.rendered.RangePreviewCancelled):
        monitor._layer_play_on_worker(gpu, project, (0, 7), token, False)
    assert len(children) >= 4 and all(p.poll() is not None for p in children)
    assert not Path(children[-1].args[-1]).parent.exists()
    assert gpu.playback_frames == 0
