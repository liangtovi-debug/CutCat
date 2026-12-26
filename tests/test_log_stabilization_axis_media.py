"""Coded 4:2:2 axes, independent RGB16 permutation, motion and delivery clocks."""
from copy import deepcopy
from fractions import Fraction
import json
import sys
import time

import numpy as np
import pytest

from lumen import log_stabilization as ls
from lumen.color_media import read_source_color, source_rgb_filters
from lumen.log_axis import decoder_options, quarter_turn
from lumen.media import probe
from lumen.render import RenderEngine, RenderError
from test_log_stabilization_media import (
    _audio, _check_chart, _delivery, _ff, _info, _markers, _rgb, _sha,
    _shift, _stage, make_project,
)


def _remux(raw, path, angle, *extra):
    _ff('-display_rotation', angle, *extra, '-i', raw, '-map', '0', '-c', 'copy',
        '-movflags', '+write_colr+use_metadata_tags', path)


def _point(p, path):
    m = probe(path, input_encoding=ls.APPLE_LOG_ENCODING)
    p.media = [m]
    p.clips[0].media_id = m.id
    p.width, p.height = m.width, m.height
    p.validate()
    return m


def _decode(path, options, filters, width, height):
    raw = _ff(*options, '-i', path, '-map', '0:v:0', '-an', '-vf', ','.join(filters),
              '-threads:v', '1', '-fps_mode', 'passthrough', '-pix_fmt', 'rgb48le',
              '-f', 'rawvideo', 'pipe:1')
    return np.frombuffer(raw, '<u2').reshape(-1, height, width, 3)


@pytest.mark.parametrize('angle,motion', [(90, 'shake'), (270, 'push')])
def test_422_orientation_clock_and_graded_motion(tmp_path, angle, motion, record_property):
    p = make_project(tmp_path, motion, count=24, enabled=False)
    source = tmp_path / 'turned.mov'
    raw = p.media[0].path
    original = _sha(raw)
    _remux(raw, source, angle)
    digest = _sha(source)
    frames = _info(source)
    video, audio = frames['streams']
    assert (video['width'], video['height'], video['codec_tag_string']) == (320, 240, 'apcn')
    assert quarter_turn(video) == angle and audio['sample_rate'] == '48000'
    assert [quarter_turn(f, frame=True) for f in frames['frames'] if f['media_type'] == 'video'] == [angle] * 24
    # Decode coded horizontal chroma positions, then permute the RGB words independently.
    coded = _decode(source, ['-noautorotate'], [
        'zscale=matrixin=2020_ncl:matrix=gbr:rangein=limited:range=full',
        'format=gbrp16le', 'format=rgb48le'], 320, 240)
    expected = np.rot90(coded, angle // 90, axes=(1, 2))
    info = read_source_color(source, 15, ValueError, input_encoding=ls.APPLE_LOG_ENCODING)
    filters = source_rgb_filters(source, 15, ValueError, info)
    assert decoder_options(filters) == ['-noautorotate']
    actual = _decode(source, decoder_options(filters), filters, 240, 320)
    assert actual.shape == (24, 320, 240, 3)
    np.testing.assert_array_equal(actual, expected)
    engine = RenderEngine(timeout=60)
    try:
        base = _stage(engine, p)
        m = _point(p, source)
        c = p.clips[0]
        assert (p.width, p.height, p.duration_frames) == (240, 320, 24)

        def unturn(pixels):
            return np.rot90(pixels, -(angle // 90), axes=(1, 2))

        def stage():
            return unturn(_rgb(engine._graded_segment(m, c, p, None), width=240, height=320))

        before = stage()
        np.testing.assert_array_equal(before, base)
        center, span = _markers(before)
        np.testing.assert_allclose(center, np.array([_shift(i) for i in range(24)]) + [159.5, 119.5],
                                   atol=.65, rtol=0)
        control = engine.render(p, tmp_path / 'control.mp4')
        c.stabilization.enabled = True
        fingerprint = deepcopy(p.to_dict())
        assert ls.verify_log_source(source, p, c, m) == 24
        stabilized = stage()
        target = engine.render(p, tmp_path / 'stabilized.mp4')
        assert _audio(control) == _audio(target)
        output = unturn(_delivery(target, p, 0, 24, 'h264'))
        assert not _info(target)['streams'][0].get('side_data_list')

        def jitter(points):
            return np.std(np.diff(points[6:-6], axis=0), axis=0)

        initial = jitter(center)
        assert min(initial) > 2
        stats = {}
        for name, pixels in [('stage', stabilized), ('h264', output)]:
            _check_chart(pixels, 0, name)
            pos, extent = _markers(pixels)
            crop = np.median(extent / span)
            assert 1.015 < crop < 1.2
            np.testing.assert_allclose(extent / crop, span, atol=1.2, rtol=0)
            reduced = jitter(pos)
            assert (reduced < initial * (.3 if motion == 'shake' else .65)).all()
            ratio = extent[-1] / extent[0]
            if motion == 'push':
                assert 1.14 < ratio < 1.18
            stats[name] = dict(crop=crop, ratio=ratio, jitter=reduced.tolist())
        assert p.to_dict() == fingerprint and (_sha(source), _sha(raw)) == (digest, original)
        record_property('display_matrix', json.dumps(dict(
            angle=angle, shape=[320, 240], platform=sys.platform, frames=24, source=digest,
            output=_sha(target), pcm=48000, compared_words=actual.size, max_delta=0,
            motion=motion, initial_jitter=initial.tolist(), measurements=stats)))
    finally:
        engine.close()


@pytest.mark.parametrize('bad', ['mirror', 'shear', 'scale', 'angle', 'legacy', 'copy',
                                  'partial', 'extra', 'rows', 'offset', 'hdr', 'nonint'])
def test_never_infer_pure_rotation_from_a_rounded_angle(bad):
    rows = [[0, -65536, 0], [65536, 0, 0], [0, 0, 1 << 30]]
    item = {'rotation': 90, 'side_data_type': 'Display Matrix'}
    stream = {'side_data_list': [item]}
    if bad == 'mirror':
        rows[0][1] *= -1
    elif bad == 'shear':
        rows[0][0] = 1
    elif bad == 'scale':
        rows[1][0] += 1
    elif bad == 'angle':
        item['rotation'] = -90
    elif bad == 'legacy':
        stream['tags'] = {'rotate': '90'}
    elif bad == 'copy':
        stream['side_data_list'].append(item)
    elif bad == 'partial':
        rows.pop()
    elif bad == 'extra':
        rows[0].append(0)
    elif bad == 'offset':
        rows[2][0] = 65536
    elif bad == 'hdr':
        stream['side_data_list'].append({'side_data_type': 'Mastering display metadata'})
    elif bad == 'nonint':
        item['rotation'] = 90.0
    item['displaymatrix'] = '\n'.join(
        f'{0 if bad == "rows" else i:08d}: ' + ' '.join(map(str, row)) for i, row in enumerate(rows))
    with pytest.raises(ValueError, match='Apple Log'):
        quarter_turn(stream)


@pytest.mark.parametrize('angle,extra', [(45, []), (180, []), (90, ['-display_hflip'])])
def test_other_real_display_matrices_blocked(tmp_path, angle, extra):
    p = make_project(tmp_path, count=6)
    path = tmp_path / 'bad.mov'
    _remux(p.media[0].path, path, angle, *extra)
    assert _info(path)['streams'][0]['side_data_list'][0]['displaymatrix']
    p.media[0].path = str(path)
    with pytest.raises(ValueError, match='Apple Log'):
        ls.verify_log_source(path, p, p.clips[0], p.media[0])
    engine = RenderEngine(timeout=30)
    try:
        with pytest.raises((RenderError, ValueError)):
            engine.render(p, tmp_path / 'rejected.mp4')
        assert not (tmp_path / 'rejected.mp4').exists()
    finally:
        engine.close()


@pytest.mark.parametrize('angle', [90, 270])
def test_axis_picker_viewer_and_log_still_sample_the_same_display(tmp_path, angle):
    from lumen.color import normalize_input
    from lumen.color_picker_source import capture_picker_snapshot
    from lumen.source_playback import capture_crisp_still_frame
    from lumen.source_viewer import SourcePreviewBackend, SourceViewerSession

    p = make_project(tmp_path, count=8, enabled=False)
    path = tmp_path / 'axis.mov'
    _remux(p.media[0].path, path, angle)
    m = _point(p, path)
    raw = _decode(path, ['-noautorotate'], [
        'zscale=matrixin=2020_ncl:matrix=gbr:rangein=limited:range=full',
        'format=gbrp16le', 'format=rgb48le'], 320, 240)
    session = SourceViewerSession(p, m.id)
    assert (session.width, session.height) == (240, 320)
    backend = SourcePreviewBackend()
    try:
        for i in (0, 5):
            expected = normalize_input(np.rot90(raw[i], angle // 90).astype('f4') / 65535, m.input_encoding)
            picker = capture_picker_snapshot(p, p.clips[0].id, i)
            np.testing.assert_allclose(picker.frame, expected, atol=2e-6, rtol=0)
            assert picker.valid_mask.all()
            session.seek(i)
            result = backend.inspect_frame(session)
            assert result.is_current(session, p)
            pixels = np.rint(np.clip(expected, 0, 1) * 255).astype('u1')
            np.testing.assert_array_equal(np.frombuffer(result.pixels, 'u1').reshape(pixels.shape), pixels)
            w, h, still = capture_crisp_still_frame(p, i, max_long_edge=320)
            assert (w, h) == (240, 320)
            np.testing.assert_array_equal(np.frombuffer(still, 'u1').reshape(pixels.shape), pixels)
    finally:
        backend.close()


@pytest.mark.parametrize('change', ['opposite', 'lost', 'reflected', 'offset'])
def test_changed_last_frame_matrix_cannot_reuse_proof(tmp_path, change):
    p = make_project(tmp_path, count=4)
    path = tmp_path / 'axis.mov'
    _remux(p.media[0].path, path, 90)
    m = _point(p, path)
    data = _info(path)
    frames = [f for f in data['frames'] if f['media_type'] == 'video']
    step = frames[1]['pts']
    ls._check_frames(frames, 4, step, m, angle=90)
    side = frames[-1]['side_data_list'][0]
    if change == 'lost':
        del frames[-1]['side_data_list']
    elif change == 'offset':
        side['displaymatrix'] = side['displaymatrix'].replace('1073741824', '1073741823')
    elif change == 'reflected':
        side['displaymatrix'] = side['displaymatrix'].replace('-65536', '65536')
    elif change == 'opposite':
        side.update(rotation=-90, displaymatrix='00000000: 0 65536 0\n00000001: -65536 0 0\n'
                                               '00000002: 0 0 1073741824')
    with pytest.raises(ValueError, match='Apple Log'):
        ls._check_frames(frames, 4, step, m, angle=90)


@pytest.mark.skipif(sys.platform != 'darwin', reason='VideoToolbox Main 10 delivery is macOS-only')
@pytest.mark.parametrize('angle,canvas', [(90, (2160, 3840)), (270, (1080, 1920))])
def test_uhd_hq_rotated_head_and_tail(tmp_path, angle, canvas, record_property):
    from lumen.media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA
    from test_log_stabilization_contract import _display, _inverse, _scene

    # Four native 4K frames. No auto-rotation of the oracle or post-export scaling.
    raw, coded, source = [tmp_path / f for f in ('neutral.yuv', 'coded.mov', 'portrait.mov')]
    luma = np.empty((2160, 3840), '<u2')
    chips = np.array([[260, 390], [502, 675]])
    luma.reshape(2, 1080, 2, 1920)[:] = chips.reshape(2, 1, 2, 1)
    with raw.open('xb') as handle:
        luma.tofile(handle)
        luma.fill(512)
        luma.tofile(handle)
    del luma
    _ff('-stream_loop', 3, '-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-s', '3840x2160',
        '-r', 24, '-i', raw, '-vf', 'setsar=1,setparams=range=limited:color_primaries=bt2020:colorspace=bt2020nc',
        '-frames:v', 4, '-threads:v', 1, '-c:v', 'prores_ks', '-profile:v', 'hq',
        '-flags', '+bitexact', '-color_range', 'tv', '-colorspace', 'bt2020nc',
        '-color_primaries', 'bt2020', '-movflags', '+write_colr+use_metadata_tags',
        '-metadata', f'{APPLE_CUSTOM_GAMMA_TAG}={APPLE_LOG1_GAMMA}', coded)
    _remux(coded, source, angle)
    digest = _sha(source)
    video, = _info(source)['streams']
    assert (video['width'], video['height'], video['codec_tag_string']) == (3840, 2160, 'apch')
    assert quarter_turn(video) == angle
    p, c = _scene(*canvas, border='crop')
    p.fps_num, p.fps_den = 24, 1
    media = _point(p, source)
    assert (media.width, media.height) == (2160, 3840)
    p.width, p.height = canvas
    p.validate()
    before = deepcopy(p.to_dict())
    engine = RenderEngine(timeout=120)
    start = time.perf_counter()
    try:
        target = tmp_path / 'delivery.mp4'
        engine.render(p, target, export_profile='hevc_main10_vt')
        elapsed = time.perf_counter() - start
        info = _info(target)
        video, audio = info['streams']
        w, h = canvas
        assert (video['width'], video['height'], video['profile'], video['pix_fmt']) == (
            w, h, 'Main 10', 'yuv420p10le')
        assert not video.get('side_data_list')
        assert (video['color_transfer'], video['color_space'], video['color_primaries']) == ('bt709',) * 3
        pts = [Fraction(video['time_base']) * f['pts'] for f in info['frames'] if f['media_type'] == 'video']
        assert pts == [Fraction(i, 24) for i in range(4)]
        assert Fraction(audio['time_base']) * audio['duration_ts'] * 48000 == 8000
        codes = np.frombuffer(_ff('-noautorotate', '-i', target, '-an', '-vf', 'extractplanes=y',
                                  '-pix_fmt', 'gray10le', '-f', 'rawvideo', 'pipe:1'), '<u2').reshape(4, h, w)
        measured = codes[:, h // 4::h // 2, w // 4::w // 2].astype('i4')
        expected = np.asarray([_display(_inverse((code - 64) / 876))
                               for code in np.rot90(chips, angle // 90).flat]).reshape(2, 2)
        np.testing.assert_allclose((measured - 64) / 876, np.tile(expected, (4, 1, 1)), atol=.006, rtol=0)
        assert p.to_dict() == before and _sha(source) == digest
        record_property('axis_uhd', json.dumps(dict(
            canvas=canvas, angle=angle, seconds=elapsed, measured=measured.tolist(),
            expected=expected.tolist(), source=digest, output=_sha(target))))
    finally:
        engine.close()


def test_black_fit_bars_are_not_source_pixels_for_creative_offsets(tmp_path):
    from test_log_stabilization_axis_area import _movie, _project, _stage as planar

    path, _, _ = _movie(tmp_path, 90, False)
    p = _project(path, (194, 214), bypass=False)
    c = p.clips[0]
    engine = RenderEngine(timeout=40)
    try:
        control = planar(engine, p)
        c.grade.offset = [.1, .02, .11]
        p.validate()
        graded = planar(engine, p)
        assert np.any(graded[..., 17:-17] != control[..., 17:-17])
        assert np.max(graded[..., :17]) == np.max(graded[..., -17:]) == 0
    finally:
        engine.close()


def test_motion_proxy_size_rejected_before_apply(tmp_path):
    p = make_project(tmp_path, count=4)
    m = p.media[0]
    m.width, m.height = 128, 1280
    p.width, p.height = 96, 960
    with pytest.raises(ValueError, match='Apple Log'):
        ls.validate_log_stabilization(p, p.clips[0], m)
