"""Bounded 48 kHz PCM proxies must slice the real, uncut signed-16 mix."""
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from lumen import gpu_playback as gpu, live_stream as live
from lumen.audio_mix import compile_audio_mix
from lumen.media import ffmpeg_available
from lumen.model import Clip, Project
from lumen.timing import sample_boundary
from test_audio_mix import pcm_source
from test_gpu_playback import ObserveLayers, _ffmpeg, footage, project

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')


def reference(p):
    full = compile_audio_mix(p, {m.id: m for m in p.media})
    audio = _ffmpeg(*full.inputs, '-filter_complex', full.graph, '-map', '[aout]', '-f', 's16le', '-')
    assert len(audio) == 4 * sample_boundary(p.duration_frames, p.fps)
    return audio


def test_decoded_proxy_interior_and_short_final_block(project):
    original = reference(project)
    assert len(original) // 4 % 1024 == 918
    for start, end in [(1, 2), (3, 8), (11, 14), (13, 14)]:
        movie = gpu.capture(ObserveLayers(), project, start, end, Event())
        assert movie is not None
        try:
            first = sample_boundary(start, project.fps)
            last = sample_boundary(end, project.fps)
            actual = _ffmpeg('-i', movie.path, '-map', '0:a', '-f', 's16le', '-')
            assert movie.work.mixed_samples == last - first
            assert actual == original[4*first:4*last]
        finally:
            movie.close()


@pytest.mark.parametrize('fps', [(24, 1), (60, 1), (24000, 1001), (30000, 1001)])
def test_prefetch_window_without_adjacent_source_access(pcm_source, fps):
    # The last two 60 fps frames span 1600 samples. One frame can end
    # inside a partial final packet before the project itself ends.
    p = Project(fps_num=fps[0], fps_den=fps[1], media=[pcm_source],
                clips=[Clip('cut', pcm_source.id, 2, 0, 8, 5, gain_db=-1.75)])
    original = reference(p)
    for first, stop in [(0, 1), (1, 2), (3, 4), (4, 5)]:
        stream = live.Stream(p, first, ObserveLayers())
        stream.end = stop
        # The prefetcher receives no picture or audio input outside this interval.
        window = SimpleNamespace(stream=stream, deps=gpu._identities(p, first, stop), spatial='')
        last, _, _, _, raw = live._Windows._load(window, first)
        assert last == stop
        left, right = (sample_boundary(f, p.fps) for f in (first, stop))
        assert raw == original[left*4:right*4]


def test_one_missing_pcm_sample_cannot_pass_proxy_checks(monkeypatch, project):
    compile_range = gpu.compile_range_audio_mix

    def short(*args):
        mix = compile_range(*args)
        assert mix.graph.endswith('[aout]')
        return replace(mix, graph=mix.graph[:-6] + f',atrim=end_sample={mix.end_sample - 1}[aout]')

    monkeypatch.setattr(gpu, 'compile_range_audio_mix', short)
    assert gpu.capture(ObserveLayers(), project, 0, 7, Event()) is None
