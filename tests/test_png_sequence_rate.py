"""PNG integer-speed edits must retain the existing movie's temporal phase."""
from fractions import Fraction

import numpy as np
import pytest

from lumen.media import ffmpeg_available
from lumen.model import Clip, Project
from test_png_sequence_media import _compare, _ff, _source


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')


def _movie_clock(path, rate, first, duration, width, height):
    """Decode gray16 from the original FFV1 source, without invoking CutCat rendering.

    The existing 1x movie path resets time after its source trim. From 5 s
    onwards it seeks to that same full-clip origin before filtering. A movie
    track gate hides any extra frame returned by FFmpeg's rounded trim.
    """
    start, span = first / rate, duration / rate
    seek = []
    trim = f'trim=start={start:.12g}:duration={span:.12g}'
    if start >= 5:
        seek = ['-ss', f'{start:.12g}', '-t', f'{span + 1:.12g}']
        trim = f'trim=duration={span:.12g}'
    filters = (f'setpts=PTS-STARTPTS,{trim},setpts=PTS-STARTPTS,'
               f'fps=fps={rate}/1:start_time=0,extractplanes=r')
    raw = _ff(*seek, '-i', path, '-map', '0:V:0', '-an', '-vf', filters,
              '-frames:v', duration, '-fps_mode', 'passthrough', '-pix_fmt', 'gray16le',
              '-threads', 1, '-f', 'rawvideo', 'pipe:1')
    assert len(raw) == duration * height * width * 2
    return np.frombuffer(raw, '<u2').reshape(duration, height, width)


@pytest.mark.parametrize('source_fps,output_fps', [(24, 30), (30, 24), (60, 24), (24, 24)])
@pytest.mark.parametrize('seconds', [0, 5], ids=['trim', 'seek'])
def test_integer_trim_matches_movie_sampling_and_in_out(tmp_path, source_fps, output_fps, seconds):
    first = seconds * output_fps + 1
    duration, width, height = 4, 32, 24
    codes = 7 + np.arange((seconds + 1) * source_fps, dtype=np.uint16) * 137
    pictures = np.broadcast_to(codes[:, None, None, None], (len(codes), height, width, 3))
    media = _source(tmp_path, 'coded', pictures, Fraction(source_fps))
    project = Project(width=width, height=height, fps_num=output_fps, fps_den=1, media=[media],
                      clips=[Clip('trim', media.id, 0, 0, first, duration, muted=True)])
    gray = _movie_clock(media.path, output_fps, first, duration, width, height)
    indices = (gray[:, 0, 0].astype(np.int32) - 7) // 137
    assert np.all((0 <= indices) & (indices < len(codes)))
    expected = pictures[indices]
    np.testing.assert_array_equal(gray, expected[..., 0])
    print('movie source indices', source_fps, output_fps, first, indices.tolist())
    full = _compare(project, tmp_path / 'full', expected, 16)
    marked = _compare(project, tmp_path / 'range', expected, 16, (1, 3))
    np.testing.assert_array_equal(marked, full[1:3])
