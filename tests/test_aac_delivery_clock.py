"""Presentation duration is the sample clock, not the AAC decoder's padded output."""
from contextlib import closing
from fractions import Fraction
import json
import subprocess

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, ffprobe_binary
from lumen.model import Clip, Editor, Project
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from scripts.benchmark_range_preview import make_av_source


def _assert_clock(path, rate, frames, expected):
    streams = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-show_entries', 'stream=codec_type,codec_name,start_pts,duration_ts,time_base,'
        'nb_frames,channels,sample_rate', '-of', 'json', str(path),
    ], timeout=20))['streams']
    video, audio = streams
    assert video['start_pts'] == audio['start_pts'] == 0
    assert video['codec_type'] == 'video' and int(video['nb_frames']) == frames
    assert video['duration_ts'] * Fraction(video['time_base']) == frames / rate
    assert audio['codec_name'] == 'aac' and audio['channels'] == 2 and int(audio['sample_rate']) == 48000
    raw = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-i', str(path), '-map', '0:a:0', '-f', 'f32le', 'pipe:1',
    ], timeout=20)
    pcm = np.frombuffer(raw, '<f4').reshape(-1, 2)
    assert expected <= len(pcm) < expected + 1024
    assert np.isfinite(pcm).all() and np.max(np.abs(pcm[:expected]), axis=0).min() > .05
    presented = audio['duration_ts'] * Fraction(audio['time_base']) * 48000
    assert presented == expected, (presented, expected, len(pcm))


@pytest.mark.parametrize('mode', ['full', 'preview', 'range-preview', 'marked'])
def test_retimed_aac_presents_every_sample(tmp_path, mode):
    source = make_av_source(tmp_path/'av')
    editor = Editor(Project(width=64, height=48, fps_num=24, media=[source],
                            clips=[Clip('v', source.id, 0, 0, 0, 24)]))
    editor.set_clip_speed('v', Fraction(3, 2))
    p = editor.project
    assert p.duration_frames == 16
    before = p.to_dict()
    with closing(RenderEngine(timeout=45)) as engine:
        if mode == 'range-preview':
            with closing(capture_range_preview(p, 3, 13)) as snapshot:
                assert snapshot.work.mixed_samples == 20000
                _assert_clock(snapshot.path, p.fps, 10, 20000)
        elif mode == 'marked':
            target = engine.render(p, tmp_path/'marked.mp4', frame_window=(3, 13))
            _assert_clock(target, p.fps, 10, 20000)
        else:
            target = engine.preview(p) if mode == 'preview' else engine.render(p, tmp_path/'full.mp4')
            _assert_clock(target, p.fps, 16, 32000)
    assert p.to_dict() == before


@pytest.mark.parametrize('start,end,expected', [(1, 2, 1601), (4, 6, 3204)])
@pytest.mark.parametrize('direct', [False, True])
def test_fractional_range_preview_uses_absolute_sample_boundaries(tmp_path, start, end, expected, direct):
    rate = Fraction(30000, 1001)
    source = make_av_source(tmp_path/'av', rate)
    p = Project(width=64, height=48, fps_num=rate.numerator, fps_den=rate.denominator,
                media=[source], clips=[Clip('v', source.id, 0, 0, 0, 24)])
    # [1,2) spans 3203 - 1602 samples and [4,6) spans 9610 - 6406.
    # Using the local duration gives 1602 and 3203 respectively.
    if direct:
        with closing(RenderEngine(timeout=45)) as engine:
            path = engine.render(p, tmp_path/'preview.mp4', preview=True, frame_window=(start, end))
            _assert_clock(path, rate, end-start, expected)
    else:
        with closing(capture_range_preview(p, start, end)) as snapshot:
            assert snapshot.work.mixed_samples == expected
            _assert_clock(snapshot.path, rate, end-start, expected)
