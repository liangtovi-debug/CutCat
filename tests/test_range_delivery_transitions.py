"""Real H.264/AAC selections across two handle-backed video transitions."""
from fractions import Fraction
import json
import subprocess

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Project
from lumen.render import RenderEngine
from lumen.video_transition import VideoTransition


W, H, FPS = 96, 64, 25
CUT, LENGTH = 12, 24
# Nine frames [8, 17). Frame 12 is exactly half-way through the picture
# transition, and the very first frame of the incoming clip's unblended sound.
SAMPLES = 48000 // FPS
IN_POINTS = (2, 6)
FREQUENCIES = (431, 997)


def _run(*args, data=None):
    return subprocess.check_output(args, input=data, timeout=30)


def _levels(side, indices):
    # Distinct, time-varying markers in both visible material and handles.
    return 35 + 125 * side + 17 * ((indices * 3 + side) % 4)


def _source(root, side):
    path = root / f'side-{side}.mkv'
    gray = _levels(side, np.arange(FPS))
    rgb = np.broadcast_to((gray * 257)[:, None, None, None], (FPS, H, W, 3))
    tone = f'0.2*sin(2*PI*{FREQUENCIES[side]}*t)'
    _run(ffmpeg_binary(), '-v', 'error', '-nostdin',
         '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{W}x{H}', '-r', str(FPS),
         '-i', 'pipe:0', '-f', 'lavfi', '-i', f'aevalsrc={tone}|{tone}:s=48000:d=1',
         '-c:v', 'ffv1', '-threads:v', '1', '-pix_fmt', 'gbrp16le', '-color_range', 'pc',
         '-colorspace', 'rgb', '-color_trc', 'bt709', '-color_primaries', 'bt709',
         '-c:a', 'pcm_s16le', str(path), data=rgb.astype('<u2').tobytes())
    return probe(path)


def _expected(kind):
    frame = np.arange(LENGTH)
    left = _levels(0, frame + IN_POINTS[0])
    right = _levels(1, frame - CUT + IN_POINTS[1])
    t = np.clip((frame - 8) / 8, 0, 1)
    if kind == 'cross_dissolve':
        gray = (1 - t) * left + t * right
    else:
        assert kind == 'dip_to_black'
        gray = np.where(t <= .5, (1 - 2*t) * left, (2*t - 1) * right)
    # Full-range RGB to limited-range neutral luma.
    y = 16 + 219 * gray / 255
    # Non-integral cycles per picture make a shifted audio slice detectable
    # even when the selection contains no cut.
    pcm = np.concatenate([
        .2 * np.sin(2 * np.pi * hz * np.arange(offset * SAMPLES, (offset + CUT) * SAMPLES) / 48000)
        for hz, offset in zip(FREQUENCIES, IN_POINTS)
    ])
    return y, pcm.reshape(LENGTH, SAMPLES)


def _decode(path, count):
    info = json.loads(_run(ffprobe_binary(), '-v', 'error', '-show_streams', '-show_frames',
                           '-show_entries', 'frame=media_type,pts:stream=codec_name,width,height,'
                           'time_base,start_pts,duration_ts,sample_rate,channels,avg_frame_rate',
                           '-of', 'json', str(path)))
    video, audio = info['streams']
    assert (video['codec_name'], video['width'], video['height']) == ('h264', W, H)
    assert (audio['codec_name'], audio['sample_rate'], audio['channels']) == ('aac', '48000', 2)
    assert Fraction(video['avg_frame_rate']) == FPS
    for stream in (video, audio):
        assert int(stream['start_pts']) == 0
        assert int(stream['duration_ts']) * Fraction(stream['time_base']) == Fraction(count, FPS)
    assert [f['pts'] * Fraction(video['time_base']) for f in info['frames']
            if f['media_type'] == 'video'] == [Fraction(i, FPS) for i in range(count)]
    base = [ffmpeg_binary(), '-v', 'error', '-i', str(path)]
    raw = _run(*base, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
               '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1')
    frames = np.frombuffer(raw, np.uint8).reshape(count, W * H * 3 // 2)
    data = _run(*base, '-map', '0:a:0', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1')
    pcm = np.frombuffer(data, '<f4').reshape(-1, 2)
    # Only unused samples in the final AAC packet may trail the exact edit.
    n = count * SAMPLES
    assert n <= len(pcm) < n + 1024
    return frames, pcm[:n].reshape(count, SAMPLES, 2)


def _check_audio(actual, expected):
    # Per picture and channel, including both frames adjacent to the cut.
    # Relative RMS checks phase, level and continuity despite lossy AAC.
    error = np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
    assert np.all(error < .15), error


@pytest.fixture(scope='module', params=['cross_dissolve', 'dip_to_black'])
def timeline(tmp_path_factory, request):
    root = tmp_path_factory.mktemp(request.param)
    a, b = (_source(root, i) for i in (0, 1))
    project = Project(width=W, height=H, fps_num=FPS, fps_den=1, media=[a, b],
                      clips=[Clip('a', a.id, 0, 0, IN_POINTS[0], CUT),
                             Clip('b', b.id, 0, CUT, IN_POINTS[1], LENGTH - CUT)],
                      video_transitions=[VideoTransition('join', 'a', 'b', 9, request.param)])
    project.validate()
    before = project.to_dict()
    engine = RenderEngine(timeout=45)
    try:
        full = engine.render(project, root / 'full.mp4')
    finally:
        engine.close()
    assert project.to_dict() == before
    frames, pcm = _decode(full, LENGTH)
    y, signal = _expected(request.param)
    np.testing.assert_allclose(frames[:, :W*H].mean(axis=1), y, atol=4, rtol=0)
    _check_audio(pcm, signal[:, :, None])
    return project, frames, pcm, y, signal


@pytest.mark.parametrize('start,end', [
    pytest.param(2, 8, id='before'),
    pytest.param(17, 23, id='after'),
    pytest.param(5, 20, id='contains-transition'),
    pytest.param(10, 21, id='trim-head'),
    pytest.param(3, 15, id='trim-tail'),
    pytest.param(10, 15, id='inside-across-cut'),
    pytest.param(9, 12, id='inside-only-outgoing-audio'),
    pytest.param(12, 16, id='inside-only-incoming-audio'),
])
def test_transition_delivery_matches_full_slice(timeline, tmp_path, start, end):
    project, full, full_pcm, y, signal = timeline
    before = project.to_dict()
    engine = RenderEngine(timeout=45)
    try:
        output = engine.render(project, tmp_path / 'selection.mp4', frame_window=(start, end))
    finally:
        engine.close()
    assert project.to_dict() == before
    frames, pcm = _decode(output, end - start)
    # Independent analytic check plus every decoded Y/U/V sample of the
    # corresponding complete export. Separate GOPs need not encode identically.
    np.testing.assert_allclose(frames[:, :W*H].mean(axis=1), y[start:end], atol=4, rtol=0)
    np.testing.assert_allclose(frames, full[start:end], atol=4, rtol=0)
    _check_audio(pcm, signal[start:end, :, None])
    _check_audio(pcm, full_pcm[start:end])


def test_all_transition_graphs_match_exact_yuv_pcm_window(tmp_path, record_property):
    """Compare actual lossless filter outputs before independent lossy GOPs."""
    from lumen.video_transition import TRANSITION_KINDS
    from test_video_transition_render import fixture
    project, _ = fixture(tmp_path, fps=Fraction(24), width=W, height=H, audio=True)
    engine = RenderEngine(timeout=45)

    def render_raw(window=None):
        args, graph, _ = engine._compile(project, delivery_window=window)
        audio = '[aout]' if window is None else '[arange]'
        nut = _run(ffmpeg_binary(), '-v', 'error', '-filter_complex_threads', '1', *args,
                   '-filter_complex', graph, '-map', '[vout]', '-map', audio,
                   '-fps_mode', 'passthrough', '-c:v', 'rawvideo', '-threads:v', '1',
                   '-c:a', 'pcm_s16le', '-f', 'nut', 'pipe:1')
        cmd = (ffmpeg_binary(), '-v', 'error', '-i', 'pipe:0')
        pic = _run(*cmd, '-map', '0:v', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p',
                   '-threads:v', '1', '-f', 'rawvideo', 'pipe:1', data=nut)
        pcm = _run(*cmd, '-map', '0:a', '-ac', '2', '-f', 's16le', 'pipe:1', data=nut)
        return np.frombuffer(pic, np.uint8).reshape(-1, W*H*3//2), np.frombuffer(pcm, '<i2').reshape(-1, 2)

    try:
        plain, sound = render_raw()
        assert len(plain) == 20 and len(sound) == 40000 and np.any(sound)
        for kind in TRANSITION_KINDS:
            project.video_transitions = [VideoTransition('join', 'left', 'right', 8, kind)]
            before = project.to_dict()
            full, full_pcm = render_raw()
            cut, cut_pcm = render_raw((7, 13))
            assert not np.array_equal(plain[7:13], full[7:13]), kind
            np.testing.assert_array_equal(cut, full[7:13], err_msg=kind)
            np.testing.assert_array_equal(full_pcm, sound, err_msg=kind)
            np.testing.assert_array_equal(cut_pcm, full_pcm[14000:26000], err_msg=kind)
            assert project.to_dict() == before
            record_property('lossless', kind)
    finally:
        engine.close()


def test_optical_dissolve_is_protected_on_local_ticks(tmp_path, record_property):
    from lumen.export_timing import _protected_spans
    from lumen.range_preview import RangePreviewError
    a, b = (_source(tmp_path, i) for i in (0, 1))
    p = Project(width=W, height=H, fps_num=FPS, fps_den=1, media=[a, b],
                clips=[Clip('a', a.id, 0, 0, IN_POINTS[0], CUT),
                       Clip('b', b.id, 0, CUT, IN_POINTS[1], LENGTH - CUT)],
                video_transitions=[VideoTransition('join', 'a', 'b', 9)])
    before = p.to_dict()
    # With an origin of 6, [8,17) maps to [5,27) at 60/25. At 9 it covers
    # the entire five-frame selection; the guard is clipped at both ends.
    assert _protected_spans(p, Fraction(60, FPS), 36, offset=6) == [(5, 27)]
    assert _protected_spans(p, Fraction(60, FPS), 12, offset=9) == [(0, 12)]
    engine = RenderEngine(timeout=45)
    try:
        with pytest.raises(RangePreviewError, match='active video transition'):
            engine.render(p, tmp_path/'preview.mp4', preview=True, frame_window=(9, 14))
        path = engine.render(p, tmp_path/'flow.mp4', frame_window=(9, 14),
                             output_rate=Fraction(60), optical_flow=True)
    finally:
        engine.close()
    raw = _run(ffmpeg_binary(), '-v', 'error', '-i', str(path), '-map', '0:v:0',
               '-pix_fmt', 'yuv420p', '-threads:v', '1', '-fps_mode', 'passthrough',
               '-f', 'rawvideo', 'pipe:1')
    y = np.frombuffer(raw, np.uint8).reshape(12, W*H*3//2)[:, :W*H].mean(axis=1)
    expected, _ = _expected('cross_dissolve')
    record_property('optical_dissolve', json.dumps(np.round(y, 2).tolist()))
    np.testing.assert_allclose(y, expected[9 + np.arange(12)*FPS//60], atol=4, rtol=0)
    assert p.to_dict() == before
