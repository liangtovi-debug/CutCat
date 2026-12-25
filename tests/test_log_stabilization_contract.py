"""Numerical and admission contracts for original Log camera stabilization."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import log_stabilization as ls
from lumen.media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA, APPLE_LOG2_GAMMA, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Project, Grade, Clip
from lumen.render import RenderEngine, RenderError
from lumen.stabilization_settings import StabilizationSettings
from test_log_stabilization_media import make_project


def _scene(width, height, *, border='black'):
    clip = Clip('v', 'id', 0, 0, 0, 4, grade=Grade(input_encoding=ls.APPLE_LOG_ENCODING),
                stabilization=StabilizationSettings(enabled=True, border=border))
    return Project(width=width, height=height, clips=[clip]), clip


def _display(value):
    mapped = max(0, value) if value <= .18 else 1 - .82 * math.exp(-((value - .18) / .82))
    return mapped * 4.5 if mapped < .018 else 1.099 * mapped ** .45 - .099


def _inverse(code):
    return (math.sqrt(max(0, code) / 47.28711236) - .05641088
            if code < 47.28711236 * (.01 + .05641088) ** 2 else 2 ** ((code - .69336945) / .08550479) - .00964052)


def _prepared(tx, ty):
    return SimpleNamespace(inverse_matrices=np.array([[[1., 0., tx], [0., 1., ty], [0., 0., 1.]]]))


@pytest.mark.parametrize('axis', [0, 1])
def test_warp_scene_light_not_log_or_display_codes(axis, record_property):
    # 0.02 and 1.00 scene light; check the published analytic anchors
    # independently of both the camera decoder and the interpolation library.
    p, c = _scene(2, 2)
    pixels = np.repeat(np.array([[.259322730, .694552983]] * 2, np.float32)[..., None], 3, axis=2)
    if axis:
        pixels = pixels.swapaxes(0, 1)
    original = pixels.copy()
    transform = ls.linear_picture_transform(_prepared(0 if axis else .5, .5 if axis else 0), p, c)
    actual = transform(pixels, 0)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual[0, 0], .669546405, atol=2e-7, rtol=0)
    assert abs(_display(.51) - .669546405) < 1e-8
    assert abs(_display(_inverse((.259322730 + .694552983) / 2)) - .387298810) < 1e-8
    assert abs((_display(.02) + _display(1)) / 2 - .463016956) < 1e-8
    # Border samples are scene black, not Log code zero (negative light).
    np.testing.assert_allclose(actual[1, 1], _display(.5), atol=2e-7, rtol=0)
    record_property('half_pixel', json.dumps(actual[0, 0].tolist()))
    np.testing.assert_array_equal(pixels, original)


@pytest.mark.parametrize('code', [0., .150476452, .16, .19, .259322730, .694552983])
def test_near_black_toe_and_zero_weight_outside_canvas(code):
    p, c = _scene(2, 2)
    pixels = np.full((2, 2, 3), code, np.float32)
    transform = ls.linear_picture_transform(_prepared(-.5, 0.), p, c)
    actual = transform(pixels, 0)
    np.testing.assert_allclose(actual[:, 0], _display(_inverse(code) / 2), rtol=0, atol=2e-7)
    np.testing.assert_allclose(actual[:, 1], _display(_inverse(code)), rtol=0, atol=2e-7)
    outside = ls.linear_picture_transform(_prepared(-2, 0), p, c)(pixels, 0)
    np.testing.assert_array_equal(outside, 0)
    c.stabilization.border = 'crop'
    with pytest.raises(ValueError, match='uncovered'):
        transform(pixels, 0)


def test_unmoved_picture_keeps_every_sixteen_bit_neutral_code():
    from lumen.apple_log import apple_log_to_rec709
    p, c = _scene(256, 256)
    values = np.arange(65536, dtype=np.float32).reshape(256, 256, 1) / np.float32(65535)
    pixels = np.repeat(values, 3, axis=-1)
    actual = ls.linear_picture_transform(_prepared(0, 0), p, c)(pixels, 0)
    np.testing.assert_array_equal(actual, apple_log_to_rec709(pixels))


@pytest.fixture(scope='module')
def original(tmp_path_factory):
    return make_project(tmp_path_factory.mktemp('tagged'), count=12)


@pytest.fixture
def sample(original):
    p = deepcopy(original)
    return p, p.clips[0], p.media[0]


@pytest.mark.parametrize('case', [
    'range', 'primaries', 'transfer', 'matrix', 'fps', 'size', 'transform', 'retime',
    'restoration', 'beauty', 'key', 'mask', 'second_layer', 'compound', 'frame_interpolation',
])
def test_reject_before_motion(sample, case, monkeypatch):
    from lumen import stabilization_analysis
    p, c, m = sample
    if case == 'range':
        m.color_range = 'pc'
    elif case == 'primaries':
        m.color_primaries = 'unknown'
    elif case == 'transfer':
        m.color_transfer = 'smpte2084'
    elif case == 'matrix':
        m.color_space = 'unknown'
    elif case == 'fps':
        p.fps_num, p.fps_den = 24000, 1001
    elif case == 'size':
        p.width *= 2
        p.height *= 2
    elif case == 'transform':
        c.transform.scale = 1.2
    elif case == 'retime':
        from lumen.timing import ClipTimeMap
        c.time_map = ClipTimeMap(Fraction(0), Fraction(6), Fraction(1, 2))
    elif case == 'restoration':
        c.restoration.enabled = True
    elif case == 'beauty':
        c.beauty.enabled = True
    elif case == 'key':
        c.grade.qualifier.enabled = True
    elif case == 'mask':
        c.mask.shape = 'ellipse'
    elif case == 'second_layer':
        p.clips.append(replace(c, id='other', track=1))
    elif case == 'compound':
        m.compound_id = 'sub'
    elif case == 'frame_interpolation':
        c.frame_interpolation = 'optical_flow'
    monkeypatch.setattr(stabilization_analysis, 'analyze_motion', lambda *a, **k: pytest.fail('unexpected analysis'))
    engine = RenderEngine()
    try:
        with pytest.raises(RenderError, match='Apple Log'):
            engine._graded_segment(m, c, p, None)
    finally:
        engine.close()


def _ff(*args, data=None):
    return subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1', *map(str, args)],
                          input=data, capture_output=True, check=True, timeout=60).stdout


@pytest.mark.parametrize('case', ['missing', 'wrong', 'log2', '90', '270'])
def test_remuxed_invalid_source_rejected_even_after_warm_cache(sample, case, tmp_path):
    p, clip, media = sample
    dest = tmp_path / 'candidate.mov'
    dest.write_bytes(Path(media.path).read_bytes())
    media.path = str(dest)
    rotation = ['-display_rotation', case] if case in ('90', '270') else []
    change = ([] if rotation else
              ['-metadata', APPLE_CUSTOM_GAMMA_TAG + '=' +
               {'log2': APPLE_LOG2_GAMMA, 'missing': '', 'wrong': 'unknown-gamma'}[case]])
    engine = RenderEngine(timeout=30)
    try:
        good = engine.preview(p)
        _ff(*rotation, '-i', dest, '-map', '0', '-c', 'copy', *change,
            '-movflags', '+write_colr+use_metadata_tags', tmp_path / 'changed.mov')
        (tmp_path / 'changed.mov').replace(dest)
        if rotation:
            info = json.loads(subprocess.check_output(
                [ffprobe_binary(), '-v', 'error', '-of', 'json', '-show_entries', 'stream_side_data=rotation',
                 '-select_streams', 'v:0', str(dest)], timeout=10))
            assert info['streams'][0]['side_data_list'][0]['rotation'] % 360 == int(case)
        with pytest.raises(ValueError, match='Apple Log'):
            ls.verify_log_source(dest, p, clip, media)
        with pytest.raises(RenderError):
            engine.preview(p)
        assert good.exists()
        with pytest.raises(RenderError):
            engine.render(p, tmp_path / 'bad.mp4')
        assert not (tmp_path / 'bad.mp4').exists()
    finally:
        engine.close()


def test_no_snapshot_on_low_space(sample, monkeypatch, tmp_path):
    p, c, m = sample
    original = hashlib.sha256(Path(m.path).read_bytes()).digest()
    engine = RenderEngine()
    monkeypatch.setattr(ls.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=1024))
    try:
        with pytest.raises(RenderError, match='temporary disk space'):
            engine.render(p, tmp_path / 'no-space.mp4')
        assert not list(Path(engine._cache_dir.name).iterdir())
        assert not list(tmp_path.iterdir())
        assert hashlib.sha256(Path(m.path).read_bytes()).digest() == original
    finally:
        engine.close()


def test_native_log_smoke(tmp_path, record_property):
    from lumen.stabilization_smoke import run_log_stabilization_smoke
    engine = RenderEngine(timeout=60)
    try:
        report = run_log_stabilization_smoke(engine, tmp_path)
        record_property('native_log', json.dumps(report))
        assert abs(_display(_inverse(.5)) - report['center_sdr']) < .02
    finally:
        engine.close()


def test_wrong_input_and_total_cache_space_fail_before_motion(sample, monkeypatch):
    from lumen import stabilization_analysis
    p, c, m = sample
    monkeypatch.setattr(stabilization_analysis, 'analyze_motion', lambda *a, **kw: pytest.fail('unsafe work'))
    engine = RenderEngine()
    try:
        c.grade.input_encoding = 'rec709'
        with pytest.raises(RenderError, match='Apple Log'):
            engine._compile(p)
        c.grade.input_encoding = ls.APPLE_LOG_ENCODING
        p.clips.append(replace(c, id='second', start=c.end))
        one = p.width * p.height * c.duration * 8
        free = 1024**3 + 2 * Path(m.path).stat().st_size + one + one // 2
        monkeypatch.setattr(ls.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=free))
        with pytest.raises(RenderError, match='temporary disk space'):
            engine._compile(p)
    finally:
        engine.close()


def test_picture_only_does_not_keep_dangling_crossfade(tmp_path):
    from test_crossfade_delivery import _edit
    from lumen.final_frame_preview import capture_final_frame_preview
    p = make_project(tmp_path, count=40)
    other = tmp_path / 'independent'
    other.mkdir()
    aux, _, _ = _edit(other, bandlimited=False)
    p.media.extend(aux.media[1:])
    p.clips.extend(aux.clips[1:])
    p.audio_crossfades = aux.audio_crossfades
    p.validate()
    before = deepcopy(p.to_dict())
    expected = capture_final_frame_preview(p, 35).rgb_bytes
    assert p.to_dict() == before and p.audio_crossfades
    p.audio_crossfades = []
    p.clips = p.clips[:1]
    p.media = p.media[:1]
    assert expected == capture_final_frame_preview(p, 35).rgb_bytes


@pytest.mark.parametrize('defect', ['duration', 'pts', 'hdr', 'range', 'side', 'aspect', 'crop', 'count'])
def test_one_wrong_frame_invalidates_the_proof(sample, defect):
    p, c, m = sample
    data = json.loads(subprocess.check_output([ffprobe_binary(), '-v', 'error', '-select_streams', 'v',
        '-protocol_whitelist', 'file', '-show_frames', '-show_streams', '-show_format', '-of', 'json', m.path],
        timeout=15))
    count, step = ls._check_stream(data, p, c)
    frames = data['frames']
    ls._check_frames(frames, count, step, p)
    if defect == 'count':
        frames.pop()
    else:
        field, value = {
            'duration': ('duration', step + 1), 'pts': ('pts', step * 9 + 1), 'hdr': ('color_transfer', 'arib-std-b67'),
            'range': ('color_range', 'pc'), 'side': ('side_data_list', [{'side_data_type': 'DOVI'}]),
            'aspect': ('sample_aspect_ratio', '2:1'), 'crop': ('crop_left', 1),
        }[defect]
        frames[9][field] = value
    with pytest.raises(ValueError, match='Apple Log'):
        ls._check_frames(frames, count, step, p)


def test_source_replacement_before_publication_invalidates_preview(tmp_path, monkeypatch):
    p = make_project(tmp_path, count=12)
    source = Path(p.media[0].path)
    alternate = tmp_path / 'swap.mov'
    alternate.write_bytes(source.read_bytes())
    engine = RenderEngine()
    render = engine.render

    def swap(*args, **kwargs):
        target = render(*args, **kwargs)
        alternate.replace(source)
        return target

    monkeypatch.setattr(engine, 'render', swap)
    try:
        with pytest.raises(RenderError, match='Source changed'):
            engine.preview(p)
        assert not list(Path(engine._cache_dir.name).glob('*.mp4'))
    finally:
        engine.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='VideoToolbox Main 10 delivery is macOS-only')
@pytest.mark.parametrize('size', [(240, 320), (3840, 2160)])
def test_native_portrait_and_uhd_hq(tmp_path, size, record_property):
    """Native axes including UHD with no display transform or Log-domain fit."""
    from lumen.source_playback import capture_crisp_still_frame
    from test_log_stabilization_media import _info
    width, height = size
    movie = tmp_path / 'hq.mov'
    # Four large neutral patches in known quadrants.
    # Sample at their native pixel coordinates, not a resized test chart.
    chips = [260, 390, 502, 675]
    vf = ['format=yuv422p10le', 'setsar=1']
    centers = []
    for i, ycode in enumerate(chips):
        x = (1 + 2 * (i % 2)) * width // 4
        y = (1 + 2 * (i // 2)) * height // 4
        centers.append((x, y))
    # 4 frames keep UHD disk/compute costs small. Encode *real* 10-bit levels.
    raw = tmp_path / 'chip.yuv'
    y = np.zeros((height, width), '<u2')
    y.reshape(2, height // 2, 2, width // 2)[:] = np.array(chips).reshape(2, 1, 2, 1)
    with raw.open('xb') as out:
        out.write(y.tobytes())
        out.write(np.full((height, width), 512, '<u2').tobytes())
    vf.append('setparams=range=limited:color_primaries=bt2020:colorspace=bt2020nc')
    _ff('-stream_loop', 3, '-f', 'rawvideo', '-pix_fmt', 'yuv422p10le',
        '-s', f'{width}x{height}', '-r', 24, '-i', raw, '-vf', ','.join(vf),
        '-frames:v', 4, '-threads:v', 1, '-c:v', 'prores_ks', '-profile:v', 'hq',
        '-flags', '+bitexact', '-color_range', 'tv', '-colorspace', 'bt2020nc',
        '-color_primaries', 'bt2020', '-movflags', '+write_colr+use_metadata_tags',
        '-metadata', f'{APPLE_CUSTOM_GAMMA_TAG}={APPLE_LOG1_GAMMA}', movie)
    original = hashlib.sha256(movie.read_bytes()).hexdigest()
    m = probe(movie, input_encoding=ls.APPLE_LOG_ENCODING)
    p, c = _scene(width, height, border='crop')
    p.fps_num, p.fps_den = 24, 1
    c.media_id = m.id
    p.media.append(m)
    p.validate()
    assert _info(movie)['streams'][0]['codec_tag_string'] == 'apch'
    before = deepcopy(p.to_dict())
    expected = [_display(_inverse((code-64)/876)) for code in chips]
    engine = RenderEngine(timeout=120)
    try:
        target = tmp_path / 'out.mp4'
        engine.render(p, target, export_profile='hevc_main10_vt')
        data = _info(target)
        video, audio = data['streams']
        assert (video['width'], video['height'], video['profile'], video['pix_fmt']) == (
            width, height, 'Main 10', 'yuv420p10le')
        assert (video['color_transfer'], video['color_space'], video['color_primaries']) == ('bt709',) * 3
        pts = [Fraction(video['time_base']) * f['pts'] for f in data['frames'] if f['media_type'] == 'video']
        assert pts == [Fraction(i, 24) for i in range(4)]
        assert Fraction(audio['time_base']) * audio['duration_ts'] * 48000 == 8000
        # Read only one native luma plane from the rendered bitstream.
        codes = np.frombuffer(_ff('-i', target, '-an', '-frames:v', 1, '-vf', 'extractplanes=y',
                                  '-pix_fmt', 'gray10le', '-f', 'rawvideo', 'pipe:1'), '<u2').reshape(height, width)
        center_codes = [int(codes[cy, cx]) for cx, cy in centers]
        np.testing.assert_allclose((np.asarray(center_codes) - 64) / 876, expected, atol=.006, rtol=0)
        w, h, display = capture_crisp_still_frame(p, 2, max_long_edge=3840)
        assert (w, h) == size
        pixels = np.frombuffer(display, 'u1').reshape(height, width, 3)
        monitor = [float(pixels[cy, cx].mean() / 255) for cx, cy in centers]
        np.testing.assert_allclose(monitor, expected, atol=.02, rtol=0)
        assert p.to_dict() == before and hashlib.sha256(movie.read_bytes()).hexdigest() == original
        record_property('native_axis', json.dumps(dict(
            size=size, profile=video['profile'], coded=center_codes, monitor=monitor, expected=expected,
            input_sha=original, output_sha=hashlib.sha256(target.read_bytes()).hexdigest())))
    finally:
        engine.close()


def test_real_vfr_looks_like_24fps_but_pts_disagree(sample, tmp_path, record_property):
    p, c, m = sample
    target = tmp_path / 'vfr.mov'
    # Keep the header duration, number of frames and mean 24 fps; shift
    # every other packet by 50 native ticks without changing the picture.
    original = json.loads(subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-show_streams', '-of', 'json', m.path], timeout=10))
    step = 1 / (24 * Fraction(original['streams'][0]['time_base']))
    assert step.denominator == 1 and step > 50
    _ff('-i', m.path, '-map', '0:v', '-c', 'copy', '-bsf:v',
        r'setts=pts=PTS+50*mod(N\,2):dts=DTS+50*mod(N\,2):duration=' + str(step + 50) + r'-100*mod(N\,2)',
        '-movflags', '+write_colr+use_metadata_tags', target)
    info = json.loads(subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-show_streams', '-show_frames', '-of', 'json', str(target)],
        timeout=10))
    assert Fraction(info['streams'][0]['avg_frame_rate']) == p.fps
    times = [f['pts'] for f in info['frames']]
    assert times == [i * step + 50 * (i % 2) for i in range(c.duration)]
    record_property('vfr_pts', json.dumps(times))
    with pytest.raises(ValueError, match='Apple Log'):
        ls.verify_log_source(target, p, c, m)


def test_bounded_space_does_not_charge_inactive_frames(sample, monkeypatch):
    p, clip, m = sample
    free = 1024**3 + 2 * Path(m.path).stat().st_size + p.width * p.height * 8
    monkeypatch.setattr(ls.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=free))
    ls.preflight(p, (2, 3))
    with pytest.raises(RenderError, match='temporary disk space'):
        ls.preflight(p, (2, 4))


def test_camera_and_stream_gamma_must_agree(sample):
    p, c, m = sample
    data = json.loads(subprocess.check_output([ffprobe_binary(), '-v', 'error', '-select_streams', 'v',
        '-protocol_whitelist', 'file', '-show_streams', '-show_format', '-of', 'json', m.path], timeout=15))
    ls._check_stream(data, p, c)
    data['streams'][0].setdefault('tags', {})[APPLE_CUSTOM_GAMMA_TAG] = APPLE_LOG2_GAMMA
    with pytest.raises(ValueError, match='Apple Log'):
        ls._check_stream(data, p, c)


def test_decoded_neutral_texture_follows_measured_affine_weights(tmp_path, record_property):
    """Use the actual ProRes codes and motion plan, independent scalar camera math."""
    from lumen.stabilization_render import prepare_stabilization
    from test_log_stabilization_media import _stage
    p = make_project(tmp_path, count=12)
    src = Path(p.media[0].path)
    raw = _ff('-protocol_whitelist', 'file,pipe', '-i', src, '-map', '0:v', '-an',
              '-pix_fmt', 'yuv422p10le', '-f', 'rawvideo', 'pipe:1')
    planes = np.frombuffer(raw, '<u2').reshape(12, 480, 320)
    engine = RenderEngine(timeout=60)
    try:
        motion = prepare_stabilization(engine, src, p.clips[0], p)
        output = _stage(engine, p)
    finally:
        engine.close()
    checks = []
    for i, matrix in enumerate(motion.inverse_matrices):
        # Top texture has neutral chroma. Avoid markers and padded boundaries.
        for y in range(20, 58, 4):
            for x in range(40, 285, 3):
                sx, sy, _ = matrix @ (x, y, 1.)
                u, v = math.floor(sx), math.floor(sy)
                if not (5 <= u <= 310 and 5 <= v <= 76):
                    continue
                a, b = sx - u, sy - v
                w = np.array([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b])
                codes = planes[i, v:v+2, u:u+2].astype(float).ravel()
                log = (codes - 64.) / 876.
                linear = [_inverse(q) for q in log]
                expected = _display(w @ linear)
                wrong = [_display(_inverse(w @ log)), w @ [_display(q) for q in linear]]
                if min(abs(expected - q) for q in wrong) < .025:
                    continue
                rgb = output[i, y, x].astype(float)
                np.testing.assert_allclose(rgb, expected, atol=.00015, rtol=0)
                checks.append(dict(frame=i, xy=[x, y], codes=codes.tolist(), weights=w.tolist(),
                                   expected=expected, actual=rgb.tolist(), wrong=wrong))
                break
    assert len({check['frame'] for check in checks}) >= 6
    record_property('decoded_affine', json.dumps(checks))
