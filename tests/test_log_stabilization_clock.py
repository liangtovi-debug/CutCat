"""Read the actual movie/edit-list clocks used by AVFoundation, including SDR controls."""
from contextlib import closing
from fractions import Fraction
from pathlib import Path
import struct
from math import ceil

import pytest

from lumen.export_timing import audio_bounds
from lumen.model import Project, Clip
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from scripts.benchmark_range_preview import make_av_source
from test_log_stabilization_media import make_project


def _box(data, name):
    i = 0
    while i < len(data):
        size, tag = struct.unpack_from('>I4s', data, i)
        assert 8 <= size <= len(data) - i
        if tag == name:
            return data[i+8:i+size]
        i += size
    raise AssertionError(f'Missing {name!r}')


def _durations(movie):
    # Tiny local fixtures only. Video is first; reject an unexpected layout.
    moov = _box(Path(movie).read_bytes(), b'moov')
    header = _box(moov, b'mvhd')
    assert header[0] == 0
    scale = struct.unpack_from('>I', header, 12)[0]
    track = _box(moov, b'trak')
    assert _box(_box(track, b'mdia'), b'hdlr')[8:12] == b'vide'
    tkhd = _box(track, b'tkhd')
    edit = _box(_box(track, b'edts'), b'elst')
    assert tkhd[0] == edit[0] == 0 and struct.unpack_from('>I', edit, 4)[0] == 1
    return (scale, Fraction(struct.unpack_from('>I', tkhd, 20)[0], scale),
            Fraction(struct.unpack_from('>I', edit, 8)[0], scale))


@pytest.mark.parametrize('mode', ['log', 'log-range', 'sdr', 'sdr-change', 'sdr-60', 'integer'])
def test_both_track_and_edit_clocks_are_exact(tmp_path, mode, record_property):
    rate = Fraction(30000, 1001)
    if mode.startswith('log'):
        p = make_project(tmp_path, fps=rate, count=30)
    else:
        source_rate = Fraction(24) if mode in ('sdr-change', 'integer') else rate
        media = make_av_source(tmp_path/'av', source_rate, count=32)
        p = Project(width=64, height=48, fps_num=source_rate.numerator, fps_den=source_rate.denominator,
                    media=[media], clips=[Clip('v', media.id, 0, 0, 0, 30)])
    target = {'sdr-change': rate, 'sdr-60': 2 * rate}.get(mode, p.fps)
    span = (9, 23)
    frames = ceil(14 * target / p.fps)
    if mode == 'log-range':
        with closing(capture_range_preview(p, *span)) as snap:
            scale, track, edit = _durations(snap.path)
            assert snap.work.mixed_samples == 22423
    else:
        with closing(RenderEngine(timeout=60)) as engine:
            output = engine.render(p, tmp_path/'out.mp4', frame_window=span,
                                   output_rate=target if target != p.fps else None)
            scale, track, edit = _durations(output)
    first, last = audio_bounds(p, span)
    for key, val in [('scale', scale), ('frames', frames), ('audio_samples', last-first),
                     ('track', track), ('edit', edit)]:
        record_property(key, str(val))
    assert track == edit == Fraction(frames, 1) / target
    assert scale % 48000 == 0
    if mode != 'integer':
        assert scale == 240000
    if mode == 'integer':
        assert scale == 48000
