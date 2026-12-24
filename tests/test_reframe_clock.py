"""Check the analysis and delivered frame clocks against decoded source coordinates."""
from fractions import Fraction
import json
import subprocess

import numpy as np
import pytest

from lumen.auto_reframe import analyze_clip_reframe
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.render import RenderEngine
from lumen.timing import ClipTimeMap
from test_reframe_media import PORTRAIT, _centers, _decode, _project_centers


SOURCE = (160, 90)


def _moving_marker(path, fps, first, last):
    # Neighboring pictures differ in BOTH axes. Alternating height acts as
    # a clock independent of the horizontal crop. Lead-in and tail differ
    # from all selected pictures, even when seeking into the middle of a GOP.
    frames = np.empty((last + 3, SOURCE[1], SOURCE[0], 3), dtype=np.uint8)
    frames[:] = (65, 83, 130)
    for i, frame in enumerate(frames):
        x = 36 + 4 * (i - first) if first <= i <= last else 124
        y = 40 if i % 2 == 0 else 50
        frame[y-8:y+8, x-8:x+8] = (245, 235, 35)
    subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '160x90', '-framerate', str(fps), '-i', 'pipe:0',
        '-c:v', 'libx264', '-threads:v', '1', '-g', '100', '-sc_threshold', '0',
        '-crf', '8', '-pix_fmt', 'yuv420p', str(path),
    ], input=frames.tobytes(), timeout=30, check=True)
    return probe(path)


def _decode_centers(path, size, fps, count):
    stamps = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-select_streams', 'v:0', '-show_frames', '-show_streams',
        '-show_entries', 'stream=width,height,time_base,avg_frame_rate:frame=pts',
        '-of', 'json', str(path),
    ], timeout=20))
    stream, = stamps['streams']
    assert (stream['width'], stream['height']) == size
    assert Fraction(stream['avg_frame_rate']) == fps
    base = Fraction(stream['time_base'])
    assert [f['pts'] * base for f in stamps['frames']] == [i / fps for i in range(count)]
    raw = _decode(path, '-map', '0:v:0', '-pix_fmt', 'gray', '-threads:v', '1',
                  '-fps_mode', 'passthrough', '-f', 'rawvideo')
    frames = np.frombuffer(raw, np.uint8).reshape(count, size[1], size[0])
    centers = []
    for i, frame in enumerate(frames):
        y, x = np.nonzero(frame > 145)
        assert len(x), (path.name, i)
        centers.append((x.mean() + .5, y.mean() + .5))
    return np.array(centers)


@pytest.mark.parametrize('fps,origin,speed,count', [
    (Fraction(24), 133, 1, 21),
    (Fraction(24), Fraction(11, 2), Fraction(1, 4), 41),
    (Fraction(24), 7, 1, 1),
    (Fraction(24000, 1001), 19, 1, 17),
    (Fraction(24000, 1001), Fraction(11, 4), Fraction(1, 2), 33),
    (Fraction(30000, 1001), 159, 1, 20),
    (Fraction(30000, 1001), 155, 1, 1),
    (Fraction(60000, 1001), 321, 1, 18),
], ids=['seek', 'quarter-speed', 'single', '23.976', '23.976-half-speed',
        '29.97-seek', '29.97-seek-single', '59.94-seek'])
def test_reframe_clock(tmp_path, fps, origin, speed, count, record_property):
    indices = [int(origin + i * speed) for i in range(count)]
    media = _moving_marker(tmp_path / 'marker.mp4', fps, indices[0], indices[-1])
    source = _decode_centers(media.path, SOURCE, fps, indices[-1] + 3)
    timing = ClipTimeMap(origin, origin + count * speed, speed)
    clip = Clip('v', media.id, 0, 0, origin, count, time_map=timing)
    editor = Editor(Project(width=SOURCE[0], height=SOURCE[1], fps_num=fps.numerator,
                            fps_den=fps.denominator, media=[media], clips=[clip]))
    keys = analyze_clip_reframe(
        media.path, src_w=media.width, src_h=media.height, target_w=PORTRAIT[0],
        target_h=PORTRAIT[1], source_in_frame=timing.source_in, source_out_frame=timing.source_out,
        duration_frames=count, project_fps=fps, speed=timing.speed, sample_step=1, smoothing=0.,
    )
    assert keys[0].frame == 0 and keys[-1].frame == count - 1
    assert editor.apply_auto_reframe('v', keys, *PORTRAIT)
    assert editor.project.clips[0].timing == timing
    engine = RenderEngine(timeout=45)
    try:
        path = engine.render(editor.project, tmp_path / 'tracked.mp4')
    finally:
        engine.close()
    actual = _decode_centers(path, PORTRAIT, fps, count)
    expected = _project_centers(source[indices], PORTRAIT, keys, clip.transform, SOURCE)
    offset = float(np.max(np.abs(actual[:, 0] - PORTRAIT[0] / 2)))
    error = float(np.max(np.abs(actual - expected)))
    record_property('clock', json.dumps(dict(
        rate=str(fps), origin=str(origin), speed=str(speed), indices=indices,
        decoded_source=_centers(source[indices]), decoded_output=_centers(actual),
        max_horizontal_offset=offset, max_axis_error=error, key_count=len(keys))))
    # One source-frame error moves the marker by >11 output pixels horizontally.
    # Repeated source pictures must also retain the same side of the y midline.
    assert offset < 5
    np.testing.assert_allclose(actual, expected, atol=1.5, rtol=0)
    assert (actual[:, 1] > PORTRAIT[1] / 2).tolist() == [bool(i % 2) for i in indices]
