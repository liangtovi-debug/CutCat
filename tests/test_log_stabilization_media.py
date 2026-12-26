"""Synthetic Log 1 ProRes test charts. No phone footage or camera certification.

Fiducials and a frame counter are in the synthetic scene. Geometry comes
from decoded pixels, never from the renderer or its stabilization matrices.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import subprocess
import threading
import wave

import numpy as np
import pytest

from lumen.media import (APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA, ffmpeg_available,
                         ffmpeg_binary, ffprobe_binary, probe)
from lumen.model import Clip, Editor, Grade, Project
from lumen.render import RenderCancelled, RenderEngine
from lumen.stabilization_settings import StabilizationSettings

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
W, H = 320, 240
LOG = 'apple_log_bt2020'
CHIPS = ((485, 512, 512), (488, 512, 512), (450, 526, 496), (700, 512, 512))


def _ff(*args, data=None):
    return subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                           *map(str, args)], input=data, capture_output=True, check=True,
                          timeout=45).stdout


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _shift(i):
    return round(4 * math.sin(i * 1.2)), round(4 * math.cos(i * .9))


def _raw(motion, count):
    assert motion in ('still', 'shake', 'push')
    rng = np.random.default_rng(51508)
    luma = rng.integers(210, 760, (H // 8, W // 8), dtype=np.uint16).repeat(8, 0).repeat(8, 1)
    scene = np.full((H, W, 3), 512, dtype='<u2')
    scene[..., 0] = luma
    scene[108:132, 52:76] = (460, 512, 624)
    scene[108:132, 244:268] = (460, 624, 512)
    for index, chip in enumerate(CHIPS):
        scene[104:136, 96 + index * 32:128 + index * 32] = chip
    yy, xx = np.indices((H, W))
    for i in range(count):
        # An independently authored patch records the absolute frame number.
        frame = 0 if motion == 'still' else i
        scene[136:168, 144:176] = (260 + 15 * frame, 512, 512)
        for bit in range(6):
            scene[184:200, 112 + 16 * bit:128 + 16 * bit] = (690 if frame & (1 << bit) else 270, 512, 512)
        dx, dy = _shift(i) if motion != 'still' else (0, 0)
        scale = 1 + .16 * i / (count - 1) if motion == 'push' else 1
        u = np.clip(np.rint((xx - 159.5 - dx) / scale + 159.5), 0, W - 1).astype(int)
        v = np.clip(np.rint((yy - 119.5 - dy) / scale + 119.5), 0, H - 1).astype(int)
        picture = scene[v, u]
        yield picture[..., 0].tobytes()
        for channel in (1, 2):
            yield ((picture[:, ::2, channel] + picture[:, 1::2, channel]) // 2).astype('<u2').tobytes()


def make_project(root, motion='shake', *, fps=24, count=32, enabled=True, hd=False):
    """One native-grid picture with an isolated PCM calibration impulse."""
    assert 2 <= count <= 44
    rate = Fraction(fps)
    path = root / f'log-{motion}.mov'
    audio = path.with_suffix('.wav')
    ticks = np.zeros(round(48000 * count / rate), dtype='<i2')
    ticks[round(48000 * (count // 2) / rate) + 500] = 22000
    with wave.open(str(audio), 'wb') as output:
        output.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        output.writeframes(ticks.tobytes())
    width, height = (1280, 720) if hd else (W, H)
    upscale = 'scale=1280:720:flags=neighbor,' if hd else ''
    _ff('-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-s', f'{W}x{H}', '-r', str(rate),
        '-protocol_whitelist', 'file,pipe', '-i', 'pipe:0', '-i', audio, '-map', '0:v', '-map', '1:a',
        '-vf', upscale + 'setsar=1,setparams=color_primaries=bt2020:colorspace=bt2020nc:range=limited',
        '-c:v', 'prores_ks', '-profile:v', 'standard', '-quant_mat', 'hq',
        '-threads:v', '1', '-pix_fmt', 'yuv422p10le', '-tag:v', 'apcn', '-color_range', 'tv',
        '-colorspace', 'bt2020nc', '-color_primaries', 'bt2020', '-color_trc', 'unknown',
        '-metadata', f'{APPLE_CUSTOM_GAMMA_TAG}={APPLE_LOG1_GAMMA}',
        '-movflags', '+write_colr+use_metadata_tags', '-c:a', 'pcm_s16le', path,
        data=b''.join(_raw(motion, count)))
    media = probe(path, input_encoding=LOG)
    assert media.has_audio and media.has_video and media.input_encoding == LOG
    clip = Clip('picture', media.id, 0, 0, 0, count, grade=Grade(input_encoding=LOG),
                stabilization=StabilizationSettings(enabled=enabled, smoothing=5, max_zoom=1.2))
    project = Project(width=width, height=height, fps_num=rate.numerator, fps_den=rate.denominator,
                      media=[media], clips=[clip])
    project.validate()
    return project


@pytest.fixture
def engine():
    renderer = RenderEngine(timeout=60)
    cache = Path(renderer._cache_dir.name)
    try:
        yield renderer
    finally:
        renderer.close()
        assert not cache.exists()


def _rgb(path, *, data=None, bits=16, width=W, height=H, prores=False):
    # ProRes here leaves chroma_location unspecified. Match the left-sited
    # 4:2:2 zscale conversion explicitly. swscale's implicit centering moves
    # color edges by ~0.5 pixel even on an unstabilized reference export.
    filters = ['-vf', 'zscale=matrixin=709:rangein=limited:chromalin=left:'
               'matrix=gbr:range=full:dither=none,format=gbrp16le'] if prores else []
    fmt, dtype = ('rgb48le', '<u2') if bits == 16 else ('rgb24', 'u1')
    raw = _ff('-protocol_whitelist', 'file,pipe', '-i', path, '-map', '0:v:0', '-an', *filters,
              '-threads:v', '1', '-fps_mode', 'passthrough', '-pix_fmt', fmt,
              '-f', 'rawvideo', 'pipe:1', data=data)
    frames = np.frombuffer(raw, dtype).reshape(-1, height, width, 3)
    if (width, height) == (1280, 720):
        # Read native centers of the 4x3 authored cells, without rescaling
        # or filtering the decoded image back through an analysis path.
        frames = frames[:, 1::3, 2::4]
    return frames.astype(np.float32) / ((1 << bits) - 1)


def _info(path):
    return json.loads(subprocess.check_output([ffprobe_binary(), '-v', 'error', '-threads', '1',
        '-protocol_whitelist', 'file,pipe', '-show_streams', '-show_format', '-show_frames',
        '-of', 'json', str(path)], timeout=20))


def _delivery(path, p, start, end, route):
    info = _info(path)
    v, a = info['streams']
    frames = [f for f in info['frames'] if f['media_type'] == 'video']
    assert (v['width'], v['height']) == (p.width, p.height)
    if route == 'hq':
        assert (v['codec_name'], v['profile'], v['pix_fmt']) == ('prores', 'HQ', 'yuv422p10le')
    else:
        assert (v['codec_name'], v['pix_fmt']) == ('h264', 'yuv420p')
    assert all((f['color_range'], f['color_space'], f['color_primaries'], f['color_transfer']) ==
               ('tv', 'bt709', 'bt709', 'bt709') for f in frames)
    assert [f['pts'] * Fraction(v['time_base']) for f in frames] == [
        Fraction(i, 1) / p.fps for i in range(end - start)]
    assert v['duration_ts'] * Fraction(v['time_base']) == Fraction(end - start, 1) / p.fps
    assert (a['codec_name'], a['sample_rate'], a['channels'], a['start_pts']) == ('aac', '48000', 2, 0)
    samples = round(48000 * end / p.fps) - round(48000 * start / p.fps)
    assert a['duration_ts'] * Fraction(a['time_base']) * 48000 == samples
    pcm = np.frombuffer(_ff('-i', path, '-map', '0:a:0', '-vn', '-ac', '1', '-f', 'f32le', 'pipe:1'), '<f4')
    # Effective presentation and decoded AAC padding have separate contracts.
    assert samples <= len(pcm) < samples + 1024
    tick = int(np.argmax(np.abs(pcm)))
    assert pcm[tick] > .25 and tick == round(48000 * (p.duration_frames // 2 - start) / p.fps) + 500
    print(f'{route} {p.fps} fps [{start},{end}) {len(frames)} frames, 48k effective {samples}, '
          f'decoded {len(pcm)}, impulse {tick}, sha256 {_sha(path)}')
    return _rgb(path, bits=8 if route == '720p' else 16, width=p.width, height=p.height,
                prores=route == 'hq')


def _chip_rgb(ycode, ucode, vcode):
    """Independent scalar BT.2020 NCL → original Log inverse → Rec.709 SDR.

    These four interior chips are in gamut, so no saturation clipping is needed.
    """
    y, u, v = (ycode - 64) / 876, (ucode - 512) / 896, (vcode - 512) / 896
    r, b = y + 1.4746 * v, y + 1.8814 * u
    g = (y - .2627 * r - .0593 * b) / .678
    assert min(r, g, b) > .209  # log branch for every channel
    lin = [2 ** ((code - .69336945) / .08550479) - .00964052 for code in (r, g, b)]
    rgb = np.array([[1.660491002108, -.587641138789, -.072849863320],
                    [-.124550474522, 1.132899897126, -.008349422604],
                    [-.018150763355, -.100578898008, 1.118729661363]]) @ lin
    light = rgb @ [.212639005872, .715168678768, .072192315361]
    if light > .18:
        rgb *= (.18 + .82 * (1 - math.exp(-((light - .18) / .82)))) / light
    assert min(rgb) >= 0 and max(rgb) <= 1
    return np.array([4.5 * c if c < .018 else 1.099 * c ** .45 - .099 for c in rgb])


def _markers(images):
    centers = []
    for channel, x0 in ((0, 0), (2, 220)):
        roi = images[:, 75:165, x0:x0 + 100]
        weights = np.maximum(0., roi[..., channel] - roi[..., 1] - .35)
        mass = weights.sum(axis=(1, 2))
        assert min(mass) > 90, 'A fiducial is missing'
        yy, xx = np.indices(weights.shape[1:])
        centers.append(np.column_stack((x0 + (weights * xx).sum(axis=(1, 2)) / mass,
                                        75 + (weights * yy).sum(axis=(1, 2)) / mass)))
    red, blue = centers
    assert (red[:, 0] < blue[:, 0]).all()
    return (red + blue) / 2, np.linalg.norm(blue - red, axis=1)


def _check_chart(images, start, route):
    center, span = _markers(images)
    values = []
    observed = []
    for image, (x, y), scale in zip(images, center, span / 192):
        def sample(dx, dy):
            cx, cy = round(x + scale * dx), round(y + scale * dy)
            return np.median(image[cy - 3:cy + 4, cx - 3:cx + 4], axis=(0, 1))

        values.append([sample(dx, 0) for dx in (-48, -16, 16, 48)])
        observed.append(sum(1 << b for b in range(6) if sample(-40 + 16 * b, 72).mean() > .5))
    assert observed == list(range(start, start + len(images)))
    expected = np.array([_chip_rgb(*chip) for chip in CHIPS])
    values = np.asarray(values)
    error = abs(values - expected)
    # Include source ProRes rounding and the final encoder, both lossy.
    limit = .005 if route == 'stage' else .009 if route == 'hq' else .035
    print(f'{route} max chart error {error.max():.7f}, median RGB {np.median(values, axis=0).tolist()}')
    assert error.max() < limit
    if route in ('stage', 'hq'):
        # Y codes 485,488 both round to 123 at 8-bit Log ingress.
        assert round(255 * (485 - 64) / 876) == round(255 * (488 - 64) / 876)
        assert np.median(values[:, 1, 0] - values[:, 0, 0]) > .005


def _check_luma_geometry(movie, reference):
    # Unscaled native luma is independent of 4:2:2 chroma siting. Measure
    # small XY offsets against the full-resolution Rec.709 image gradients,
    # and prove detection with a one-pixel shift on each axis.
    raw = _ff('-i', movie, '-map', '0:v:0', '-an', '-pix_fmt', 'yuv422p10le',
              '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1')
    y = np.frombuffer(raw, '<u2').reshape(-1, H * 2, W)[:, :H]
    decoded = (y.astype(float) - 64) / 876
    expected = np.einsum('...i,i->...', reference, [.2126, .7152, .0722])
    assert np.percentile(abs(expected - decoded) * 876, 99.5) < 16
    shifts = []
    for a, b in zip(expected, decoded):
        gy, gx = np.gradient(a)
        gradients = np.stack((gx, gy), axis=-1).reshape(-1, 2)
        residuals = np.stack([a - b, a - np.roll(b, 1, 1), a - np.roll(b, 1, 0)])
        xy = np.linalg.lstsq(gradients, residuals.reshape(3, -1).T, rcond=None)[0]
        assert xy[0, 1] > .8 and xy[1, 2] > .8
        shifts.append(xy[:, 0])
    print('HQ raw Y max abs XY in pixels', np.max(np.abs(shifts), axis=0).tolist())
    assert np.max(np.abs(shifts)) < .05


def _stage(engine, p):
    return _rgb(engine._graded_segment(p.media[0], p.clips[0], p, None))


def _audio(path):
    return _ff('-i', path, '-map', '0:a', '-vn', '-c:a', 'copy', '-f', 'adts', 'pipe:1')


@pytest.mark.parametrize('route', ['stage', 'timeline', 'frame', 'final', 'range', 'h264', 'interval', 'hq'])
def test_actual_log_stabilization_routes(tmp_path, engine, route):
    from lumen.final_frame_preview import capture_final_frame_preview, verify_final_frame_preview
    from lumen.range_preview import capture_range_preview, verify_range_preview

    p = make_project(tmp_path)
    source = p.media[0].path
    original = _sha(source), deepcopy(p.to_dict())
    start, end = 0, p.duration_frames
    if route in ('range', 'interval'):
        start, end = 9, 23
    if route in ('frame', 'final'):
        start, end = 16, 17
    dest = tmp_path / 'output.mp4'
    if route == 'stage':
        path = engine._graded_segment(p.media[0], p.clips[0], p, None)
        images = _rgb(path)
    elif route == 'frame':
        png = engine.frame(p, start, width=W)
        images = _rgb('pipe:0', data=png, bits=8)
        np.testing.assert_array_equal(images, _rgb(engine.preview(p), bits=8)[start:end])
    elif route == 'final':
        still = capture_final_frame_preview(p, start)
        assert verify_final_frame_preview(still, p, start)
        images = np.frombuffer(still.rgb_bytes, 'u1').reshape(1, H, W, 3) / 255.
    elif route == 'range':
        snap = capture_range_preview(p, start, end)
        try:
            assert verify_range_preview(snap, p)
            assert snap.work.graded_frames == snap.work.composite_frames == end - start
            images = _delivery(snap.path, p, start, end, route)
        finally:
            snap.close()
        assert not snap.path.exists()
    else:
        if route == 'timeline':
            path = engine.preview(p)
        elif route == 'interval':
            path = engine.render(p, dest, frame_window=(start, end))
        elif route == 'hq':
            path = engine.render(p, dest.with_suffix('.mov'), export_profile='prores_422_hq_10bit')
        else:
            path = engine.render(p, dest)
        images = _delivery(path, p, start, end, route)
    assert images.shape == (end - start, H, W, 3)
    _check_chart(images, start, route)
    # Discern whether a pipeline dropped the warp or restarted its phase
    # at a trimmed boundary, including the single-frame inspectors.
    reference = _rgb(engine._graded_segment(p.media[0], p.clips[0], p, None))[start:end]
    center, span = _markers(images)
    expected_center, expected_span = _markers(reference)
    if route == 'hq':
        _check_luma_geometry(path, reference)
        default_center, _ = _markers(_rgb(path))
        print('HQ auto swscale max XY', abs(default_center - expected_center).max(axis=0).tolist(),
              'explicit left max XY', abs(center - expected_center).max(axis=0).tolist(),
              'max span error', abs(span - expected_span).max())
    np.testing.assert_allclose(center, expected_center, atol=.45, rtol=0)
    np.testing.assert_allclose(span, expected_span, atol=.7, rtol=0)
    assert min(span) > 192 * 1.015
    assert (_sha(source), p.to_dict()) == original


def test_actual_log_stabilization_controls(tmp_path, engine):
    """Validate the source and expected SDR chart even on the rejecting baseline."""
    p = make_project(tmp_path, enabled=False)
    path = p.media[0].path
    original = _sha(path)
    info = _info(path)
    assert info['format']['tags'][APPLE_CUSTOM_GAMMA_TAG] == APPLE_LOG1_GAMMA
    v, a = info['streams']
    assert (v['codec_name'], v['codec_tag_string'], v['sample_aspect_ratio'],
            v['field_order']) == ('prores', 'apcn', '1:1', 'progressive')
    assert (a['codec_name'], a['sample_rate'], a['duration_ts']) == ('pcm_s16le', '48000', 64000)
    video = [f for f in info['frames'] if f['media_type'] == 'video']
    assert len(video) == 32
    for i, frame in enumerate(video):
        assert frame['pts'] * Fraction(v['time_base']) == Fraction(i, 24)
        assert (frame['pix_fmt'], frame['color_primaries'], frame['color_space'], frame['color_range'],
                frame.get('color_transfer', 'unknown')) == ('yuv422p10le', 'bt2020', 'bt2020nc', 'tv', 'unknown')
    images = _stage(engine, p)
    _check_chart(images, 0, 'stage')
    p.clips[0].stabilization.enabled = True
    p.clips[0].stabilization.strength = 0
    np.testing.assert_array_equal(_stage(engine, p), images)
    exported = engine.render(p, tmp_path / 'control.mp4')
    _check_chart(_delivery(exported, p, 0, 32, 'control'), 0, 'control')
    print(f'Log source sha256 {original}, 320x240 progressive apcn, 32 frames, zero strength exact')
    assert _sha(path) == original


def test_log_static_preserves_exact_precision_and_bypass(tmp_path, engine):
    p = make_project(tmp_path, 'still', enabled=False, count=12)
    original = _sha(p.media[0].path)
    ordinary = _stage(engine, p)
    p.clips[0].stabilization.enabled = True
    stable = _stage(engine, p)
    # A source with no motion must not suffer any extra round trip.
    np.testing.assert_array_equal(stable, ordinary)
    p.clips[0].grade.enabled = False
    p.clips[0].grade.exposure = 2.
    np.testing.assert_array_equal(_stage(engine, p), ordinary)
    for x, chip in zip((112, 144, 176, 208), CHIPS):
        actual = stable[:, 118:122, x - 2:x + 2]
        assert abs(actual - _chip_rgb(*chip)).max() < 4 / 65535
    p.clips[0].grade.enabled = True
    p.clips[0].grade.exposure = -1.
    graded = _stage(engine, p)
    np.testing.assert_allclose(graded, ordinary * .5, atol=1 / 65535, rtol=0)
    assert p.clips[0].grade.input_encoding == LOG and _sha(p.media[0].path) == original


@pytest.mark.parametrize('motion', ['shake', 'push'])
def test_log_actual_shake_and_authored_zoom(tmp_path, engine, motion):
    p = make_project(tmp_path, motion, enabled=False)
    original = _sha(p.media[0].path)
    before = _stage(engine, p)
    pre_center, pre_span = _markers(before)
    control = engine.render(p, tmp_path / 'control.mp4')
    p.clips[0].stabilization.enabled = True
    after = _stage(engine, p)
    _check_chart(after, 0, 'stage')
    delivery = engine.render(p, tmp_path / 'stable.mp4')
    assert _audio(control) == _audio(delivery)
    frames = _delivery(delivery, p, 0, 32, motion)
    _check_chart(frames, 0, motion)
    # Measure the original trajectory before judging correction. Rounded
    # raster edges in the authored nearest-neighbour zoom can vary by 1 px.
    nominal = np.array([_shift(i) for i in range(len(before))]) + [159.5, 119.5]
    np.testing.assert_allclose(pre_center, nominal, atol=.65, rtol=0)
    scale = np.linspace(1, 1.16, len(before)) if motion == 'push' else np.ones(len(before))
    # The symmetric markers span [52,76) and [244,268) in raster space.
    # Propagate half-pixel edges independently of the inverse lookup in _raw.
    first = np.ceil(159.5 - 108 * scale)
    stop = np.ceil(159.5 - 84 * scale)
    authored = 2 * (159.5 - (first + stop - 1) / 2)
    np.testing.assert_allclose(pre_span, authored, atol=.75, rtol=0)

    def jitter(centers):
        # Ignore tapered source boundaries, as in the existing SDR qualification.
        return np.std(np.diff(centers[8:-8], axis=0), axis=0)

    input_jitter = jitter(pre_center)
    assert min(input_jitter) > 2.
    for name, data in [('RGB16', after), ('H264', frames)]:
        center, span = _markers(data)
        crop = np.median(span / pre_span)
        output_jitter = jitter(center)
        print(f'{motion} {name} median crop {crop:.6f}, XY jitter {input_jitter.tolist()} '
              f'→ {output_jitter.tolist()} pixels/frame, end/start size {span[-1] / span[0]:.5f}')
        assert 1.015 < crop < 1.2
        np.testing.assert_allclose(span / crop, pre_span, atol=1.2, rtol=0)
        assert (output_jitter < input_jitter * (.3 if motion == 'shake' else .65)).all()
    assert _sha(p.media[0].path) == original


@pytest.mark.parametrize('start,end', [(0, 30), (9, 23)])
def test_fractional_log_clock(tmp_path, engine, start, end):
    p = make_project(tmp_path, enabled=False, fps=Fraction(30000, 1001), count=30)
    original = _sha(p.media[0].path)
    window = (start, end) if start else None
    control = engine.render(p, tmp_path / 'control.mp4', frame_window=window)
    p.clips[0].stabilization.enabled = True
    output = engine.render(p, tmp_path / 'stable.mp4', frame_window=window)
    assert _audio(output) == _audio(control)
    _check_chart(_delivery(output, p, start, end, 'fractional'), start, 'fractional')
    assert _sha(p.media[0].path) == original


def test_cancel_mid_log_warp_no_partial_output(tmp_path, engine, monkeypatch):
    from lumen import stabilization_math

    p = make_project(tmp_path)
    original = _sha(p.media[0].path), deepcopy(p.to_dict())
    cancel = threading.Event()
    resample = stabilization_math.resample_float_rgb
    calls = []

    def interrupt(*args, **kwargs):
        result = resample(*args, **kwargs)
        calls.append(result.shape)
        if len(calls) == 3:
            cancel.set()
        return result

    monkeypatch.setattr(stabilization_math, 'resample_float_rgb', interrupt)
    dest = tmp_path / 'cancelled.mp4'
    previous = set(tmp_path.iterdir())
    with pytest.raises(RenderCancelled):
        engine.render(p, dest, cancel=cancel)
    assert len(calls) == 3
    assert set(tmp_path.iterdir()) == previous and not dest.exists()
    cache = Path(engine._cache_dir.name)
    assert not list(cache.glob('*.rendering')) and not list(cache.glob('*.mkv'))
    assert (_sha(p.media[0].path), p.to_dict()) == original


def test_native_720p_grid_real_movie(tmp_path, engine):
    p = make_project(tmp_path, count=16, hd=True)
    assert (p.media[0].width, p.media[0].height) == (1280, 720)
    p.clips[0].stabilization.smoothing = 3
    original = _sha(p.media[0].path)
    movie = engine.render(p, tmp_path / 'hd.mp4')
    frames = _delivery(movie, p, 0, 16, '720p')
    _check_chart(frames, 0, '720p')
    center, span = _markers(frames)
    assert min(span) > 192 * 1.015
    authored = np.array([_shift(i) for i in range(16)])

    def jitter(points):
        return np.std(np.diff(points[4:-4], axis=0), axis=0) * [4, 3]

    print(f'1280x720 native jitter {jitter(authored).tolist()} → {jitter(center).tolist()} px/frame')
    assert (jitter(center) < .65 * jitter(authored)).all()
    assert _sha(p.media[0].path) == original


def test_log_split_and_graded_phase(tmp_path, engine):
    # Source-wide estimation must not restart at a cut or a bounded decode.
    p = make_project(tmp_path)
    original = _sha(p.media[0].path)
    whole = _stage(engine, p)
    editor = Editor(p)
    left, right = editor.split_clip('picture', 11)
    p = editor.project
    assert right.source_in == 11 and right.grade.input_encoding == LOG
    for clip in (left, right):
        output = engine._graded_segment(p.media[0], clip, p, None)
        np.testing.assert_array_equal(_rgb(output), whole[clip.start:clip.end])
    window = engine._graded_segment(p.media[0], right, p, None, frame_window=(3, 8))
    np.testing.assert_array_equal(_rgb(window), whole[14:19])
    assert _sha(p.media[0].path) == original
