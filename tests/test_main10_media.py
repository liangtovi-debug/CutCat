"""Real local HEVC Main 10 exports, with decoded native-code and clock oracles.

The Apple Log and SDR inputs are synthetic. Only the portrait landmarks are
injected. FFmpeg, the grade/LUT/portrait pipeline and both encoders run for real.
"""
from contextlib import closing
from copy import deepcopy
from fractions import Fraction
import json
from math import ceil
import subprocess
import sys
import wave

import numpy as np
import pytest

from lumen import beauty, media_process
from lumen.beauty import BeautySettings
from lumen.media import ffmpeg_available, ffprobe_binary, probe
from lumen.model import Clip, Grade, Project
from lumen.render import ExportCancellation, RenderCancelled, RenderEngine, RenderError
import test_beauty_precision_media as portrait
from test_color_highbit_reference import ff, video_metadata


VT, SW = 'hevc_main10_vt', 'hevc_main10_sw'
pytestmark = [
    pytest.mark.skipif(sys.platform != 'darwin', reason='Main 10 delivery profiles are macOS-specific'),
    pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and FFprobe required'),
]


@pytest.fixture(params=[VT, SW])
def profile(request):
    return request.param


@pytest.fixture
def engine():
    with closing(RenderEngine(timeout=90)) as renderer:
        yield renderer


@pytest.fixture
def launched(monkeypatch):
    """Observe the real final encoder; a profile tag alone cannot prove its identity."""
    commands = []
    start = media_process.Popen

    def record(argv, *args, **kwargs):
        if '-progress' in argv:
            commands.append(list(argv))
        return start(argv, *args, **kwargs)

    monkeypatch.setattr(media_process, 'Popen', record)
    return commands


def _encode(engine, launched, profile, project, path, **options):
    before = deepcopy(project)
    index = len(launched)
    target = engine.render(project, path, export_profile=profile, **options)
    assert project == before and target == path
    command, = launched[index:]
    expected = {'-c:v': 'hevc_videotoolbox' if profile == VT else 'libx265',
                '-profile:v': 'main10', '-tag:v': 'hvc1',
                '-pix_fmt': 'p010le' if profile == VT else 'yuv420p10le'}
    if profile == VT:
        expected['-allow_sw'] = '0'
    options = command[command.index('-map'):]
    for flag, value in expected.items():
        assert options.count(flag) == 1 and options[options.index(flag) + 1] == value
    print(profile, path.name, expected, flush=True)
    return target


def _inspect(path, width, height, rate, count):
    def query(*args):
        command = [ffprobe_binary(), '-v', 'error', '-of', 'json', *args,
                   '-protocol_whitelist', 'file,pipe', str(path)]
        return json.loads(subprocess.check_output(command, timeout=30))

    v, a = query('-show_streams')['streams']
    assert (v['codec_name'], v['codec_tag_string'], v['profile']) == ('hevc', 'hvc1', 'Main 10')
    assert (a['codec_name'], a['sample_rate']) == ('aac', '48000')
    assert v['start_pts'] == a['start_pts'] == 0
    assert Fraction(v['avg_frame_rate']) == rate
    tick = Fraction(v['time_base'])
    assert int(v['nb_frames']) == count and v['duration_ts'] * tick == count / rate
    frames = query('-select_streams', 'v:0', '-show_frames', '-show_entries',
                   'frame=pts,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries')['frames']
    assert [f['pts'] * tick for f in frames] == [Fraction(i) / rate for i in range(count)]
    for item in [v, *frames]:
        assert (item['width'], item['height'], item['pix_fmt'], item['color_range']) == (
            width, height, 'yuv420p10le', 'tv')
        assert item['color_primaries'] == item['color_transfer'] == item['color_space'] == 'bt709'
    # Leading '+' forbids auto format conversion that could disguise an 8-bit decoder.
    raw = ff('-protocol_whitelist', 'file,pipe', '-i', path, '-map', '0:v:0', '-an',
             '-pix_fmt', '+yuv420p10le', '-threads:v', '1', '-fps_mode', 'passthrough',
             '-f', 'rawvideo', 'pipe:1')
    planes = np.frombuffer(raw, '<u2').reshape(count, height * 3 // 2, width)
    assert planes.max() <= 1023
    print(path.name, v['profile'], v['codec_tag_string'], v['pix_fmt'], v['color_range'],
          v['color_primaries'], width, height, rate, 'frames', count, flush=True)
    return planes[:, :height], a


@pytest.mark.parametrize('encoding', ['rec709', portrait.LOG])
def test_log_and_sdr_keep_real_neighbour_codes_through_beauty_and_creative_lut(
        tmp_path, engine, profile, launched, monkeypatch, encoding):
    t = portrait
    source = t._input(tmp_path / '10-bit.mkv', encoding)
    monkeypatch.setattr(beauty, 'detect_faces_rgb_u8', lambda *a, **kw: (t.FACE,))
    p = Project(width=t.W, height=t.H, fps_num=30, media=[source],
                clips=[Clip('picture', source.id, 0, 0, 0, t.N, grade=Grade(input_encoding=encoding))])
    original = t._stage(engine, p)
    pair = np.stack([original[t.LOW], original[t.HIGH]])
    assert np.unique(np.rint(pair / 257)).size == 1
    assert pair[1].mean() - pair[0].mean() > 150
    flat = original[t.FLAT].mean(axis=(1, 2))
    np.testing.assert_array_equal(np.rint(flat[1::2] / 257), np.rint(flat[::2] / 257))
    assert (flat[1::2] - flat[::2]).min() > 100

    def decode(label):
        output = _encode(engine, launched, profile, p, tmp_path / (label + '.mp4'))
        y, _ = _inspect(output, t.W, t.H, p.fps, t.N)
        return y.astype(np.float32)

    raw = decode('normalised')
    p.clips[0].beauty = BeautySettings(enabled=True, smooth=.38, even_tone=.3)
    after = decode('portrait')
    cube = tmp_path / 'creative.cube'
    cube.write_text('# Input: Rec.709. Output: Rec.709.\nLUT_3D_SIZE 2\n' + ''.join(
        f'{r} {g} {b}\n' for b in (.06, .94) for g in (.06, .94) for r in (.06, .94)), encoding='ascii')
    p.clips[0].grade.lut_path = str(cube)
    p.clips[0].grade.lut_strength = 1.
    saved = tmp_path / 'retouched.lumen'
    p.save(saved)
    reopened = Project.load(saved)
    assert p == reopened
    p = reopened
    looked = decode('creative')
    # Independent neutral references: the camera transfer and SDR shoulder
    # for input codes 310, 420, 540, 640, then the creative .06 + .88*x.
    reference = np.array([7364, 17639, 34137, 50091] if encoding == t.LOG else
                         [18404, 26633, 35610, 43092]) / 65535
    for pixels, label, low, span in [(after, 'portrait', 0., 1.), (looked, 'LUT+portrait', .06, .88)]:
        marker = pixels[t.MARKER].mean((1, 2))
        np.testing.assert_allclose(marker, 64 + 876 * (low + span * reference), atol=3, rtol=0)
        neutral = pixels[t.HIGH].mean((1, 2)) - pixels[t.LOW].mean((1, 2))
        skin = pixels[t.FLAT].mean((1, 2))
        skin_delta = skin[1::2] - skin[::2]
        ramp = np.unique(pixels[0, 8]).size
        expected = 64 + 876 * (low + span * (original[:, 8, :, 1] / 65535))
        ramp_mae = np.abs(pixels[:, 8] - expected).mean()
        texture = pixels[t.CHEEK].std((1, 2)) / (span * raw[t.CHEEK].std((1, 2)))
        print(profile, encoding, label, 'grey_delta', neutral, 'skin_delta', skin_delta,
              'texture_ratio', texture, 'ramp', ramp, 'ramp_mae', ramp_mae, flush=True)
        assert neutral.min() > 1 and skin_delta.min() > .5
        assert ramp > 300 and ramp_mae < .70
        assert np.all((texture > .25) & (texture < .90))
    assert np.abs(after[:, :24] - raw[:, :24]).mean() < 1.
    assert np.abs(after[t.CHEEK] - raw[t.CHEEK]).mean(axis=(1, 2)).min() > 3


def _native_yuv(path, data, width, height, fmt, rate=Fraction(24)):
    """Exact limited-range frames, with no implicit colour conversion."""
    tags = ['-colorspace', 'bt709', '-color_range', 'tv', '-color_primaries', 'bt709',
            '-color_trc', 'bt709']
    ff('-f', 'rawvideo', '-pix_fmt', fmt, '-s', f'{width}x{height}', '-r', str(rate),
       *tags, '-i', 'pipe:0', '-c:v', 'ffv1', '-level', '3', '-threads', '1',
       '-pix_fmt', fmt, *tags, path, data=data.tobytes())
    assert video_metadata(path)['pix_fmt'] == fmt
    assert ff('-i', path, '-pix_fmt', '+' + fmt, '-fps_mode', 'passthrough',
              '-f', 'rawvideo', 'pipe:1') == data.tobytes()
    media = probe(path, input_encoding='rec709')
    return Project(width=width, height=height, fps_num=rate.numerator, fps_den=rate.denominator,
                   media=[media],
                   clips=[Clip('native', media.id, 0, 0, 0, len(data))])


def test_eight_bit_sdr_negative_control(tmp_path, engine, profile, launched):
    # The HEVC stream still signals 10-bit. Lost source values must stay lost.
    w, h = portrait.W, portrait.H
    data = np.full((2, h * 3 // 2, w), 128, np.uint8)
    ramp = np.rint(np.linspace(16, 235, w))
    data[:, :h] = ramp
    data[:, 64:144, 16:336] = 82
    p = _native_yuv(tmp_path / 'coarse.mkv', data, w, h, 'yuv420p')
    path = _encode(engine, launched, profile, p, tmp_path / 'coarse.mp4')
    y, _ = _inspect(path, w, h, p.fps, 2)
    diff = y[portrait.HIGH].mean((1, 2)) - y[portrait.LOW].mean((1, 2))
    coarse = np.abs(y[:, 8] - ramp * 4).mean()
    fine = np.abs(y[:, 8] - np.linspace(64, 940, w)).mean()
    print(profile, '8-bit negative control', diff, 'MAE coarse/fine', coarse, fine, flush=True)
    assert np.abs(diff).max() < .5
    assert coarse < .55 and fine > .8


@pytest.mark.parametrize('output', [None, Fraction(60)])
def test_uhd_real_ten_bit_source(tmp_path, engine, profile, launched, output):
    w, h = 3840, 2160
    data = np.full((2, h * 3 // 2, w), 512, '<u2')
    data[0, :h], data[1, :h] = 280, 680
    data[:, 800:1300, 600:1400] = 327
    data[:, 800:1300, 1800:2600] = 330
    p = _native_yuv(tmp_path / 'uhd.mkv', data, w, h, 'yuv420p10le')
    path = _encode(engine, launched, profile, p, tmp_path / 'uhd.mp4', output_rate=output)
    expected = [280, 680] if output is None else [280, 280, 280, 680, 680]
    y, _ = _inspect(path, w, h, output or p.fps, len(expected))
    low = y[:, 900:1200, 700:1300].mean((1, 2))
    high = y[:, 900:1200, 1900:2500].mean((1, 2))
    print(profile, 'UHD decoded neighbour codes', low, high, flush=True)
    np.testing.assert_allclose(y[:, 100:700].mean((1, 2)), expected, atol=2, rtol=0)
    np.testing.assert_allclose(low, 327, atol=1, rtol=0)
    np.testing.assert_allclose(high, 330, atol=1, rtol=0)
    assert (high - low).min() > 1


def _markers(tmp_path, rate=Fraction(24)):
    # Each frame has a unique level. A wrong frame cannot pass at +/-3 codes.
    # Two static sub-RGB8 steps also expose depth loss during rate conversion.
    w, h = 256, 144
    levels = 111 + 9 * np.arange(72)
    data = np.full((len(levels), h * 3 // 2, w), 512, '<u2')
    data[:, :h] = levels[:, None, None]
    data[:, 64:h, 0:128], data[:, 64:h, 128:] = 327, 330
    p = _native_yuv(tmp_path / 'markers.mkv', data, w, h, 'yuv420p10le', rate)
    rng = np.random.default_rng(107)
    noise = rng.uniform(-1, 1, ceil(len(levels) * 48000 / rate) + 100)
    pcm = np.rint(2600 * np.convolve(noise, [1, 2, 3, 2, 1], 'same')).astype('<i2')
    path = tmp_path / 'cue.wav'
    with wave.open(str(path), 'wb') as wavefile:
        wavefile.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        wavefile.writeframes(pcm.tobytes())
    audio = probe(path)
    p.media.append(audio)
    p.clips.append(Clip('cue', audio.id, 2, 0, 0, len(levels)))
    p.validate()
    return p, levels, pcm


@pytest.mark.parametrize('rate,window,output', [
    (Fraction(24), (24, 48), None), (Fraction(24), (24, 48), Fraction(30)),
    (Fraction(24), (24, 48), Fraction(60)),
    (Fraction(24000, 1001), (23, 48), Fraction(30000, 1001)),
    (Fraction(30000, 1001), (1, 2), Fraction(60)),
    (Fraction(24), (71, 72), None),
])
def test_range_picture_and_audio_clocks(tmp_path, engine, profile, launched, rate, window, output):
    p, levels, pcm = _markers(tmp_path, rate)
    # Also exercise the delivery resize on one native-rate final frame.
    resize = (512, 288) if window == (71, 72) else None
    path = _encode(engine, launched, profile, p, tmp_path / 'range.mp4',
                   frame_window=window, output_rate=output, output_size=resize)
    start, end = window
    fps = output or rate
    count = ceil((end - start) * fps / rate)
    y, a = _inspect(path, *(resize or (p.width, p.height)), fps, count)
    if resize:
        y = y[:, ::2, ::2]
    expected = [levels[start + int(i * rate / fps)] for i in range(count)]
    np.testing.assert_allclose(y[:, :48].mean((1, 2)), expected, rtol=0, atol=3)
    low = y[:, 80:128, 16:112].mean((1, 2))
    high = y[:, 80:128, 144:240].mean((1, 2))
    assert (high - low).min() > 1
    print(profile, 'frame codes', y[:, :48].mean((1, 2)).round(2).tolist(),
          'minimum high-low', (high - low).min(), flush=True)
    data = ff('-i', path, '-map', '0:a:0', '-ac', '1', '-ar', '48000',
              '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1')
    samples = np.frombuffer(data, '<f4')
    first, stop = (int(Fraction(i * 48000) / rate + Fraction(1, 2)) for i in window)
    n = stop - first
    presented = a['duration_ts'] * Fraction(a['time_base']) * 48000
    assert presented == n
    # AAC may decode padding in its final packet, outside the presentation time.
    assert n <= len(samples) < n + 1024
    correlations = [float(np.corrcoef(samples[:n][s], pcm[first:stop][s])[0, 1])
                    for s in (slice(None), slice(0, 700), slice(-700, None))]
    print(profile, rate, window, 'to', fps, 'audio', first, stop, presented,
          'decoded', len(samples), 'correlations', correlations, flush=True)
    assert min(correlations) > .95


def test_cancel_and_destination_race_do_not_publish(tmp_path, engine, profile, launched):
    p, _, _ = _markers(tmp_path)
    original = deepcopy(p)
    target = tmp_path / 'destination.mp4'
    initial = set(tmp_path.iterdir())

    class CancelAtPublication(ExportCancellation):
        def begin_publication(self):
            self.set()
            super().begin_publication()

    class DestinationAppears(ExportCancellation):
        def begin_publication(self):
            with target.open('xb') as stream:
                stream.write(b'preserve this file')
            super().begin_publication()

    options = dict(frame_window=(24, 48), export_profile=profile)
    with pytest.raises(RenderCancelled):
        engine.render(p, target, cancel=CancelAtPublication(), **options)
    assert len(launched) == 1 and set(tmp_path.iterdir()) == initial
    with pytest.raises(RenderError, match='already exists'):
        engine.render(p, target, cancel=DestinationAppears(), **options)
    assert len(launched) == 2
    with pytest.raises(RenderError, match='already exists'):
        engine.render(p, target, **options)
    assert len(launched) == 2 and target.read_bytes() == b'preserve this file'
    assert set(tmp_path.iterdir()) == initial | {target}
    assert p == original


def test_cancel_after_final_encoder_starts(tmp_path, engine, profile, monkeypatch):
    p, _, _ = _markers(tmp_path)
    original = deepcopy(p)
    target = tmp_path / 'cancel.mp4'
    initial = set(tmp_path.iterdir())
    cancel = ExportCancellation()
    start = media_process.Popen
    launched = []

    def cancel_after_launch(argv, *args, **kwargs):
        process = start(argv, *args, **kwargs)
        if '-progress' in argv:
            launched.append((process, process.poll()))
            cancel.set()
        return process

    monkeypatch.setattr(media_process, 'Popen', cancel_after_launch)
    with pytest.raises(RenderCancelled):
        engine.render(p, target, export_profile=profile, cancel=cancel)
    (process, at_launch), = launched
    assert at_launch is None and process.poll() is not None
    assert set(tmp_path.iterdir()) == initial and p == original
