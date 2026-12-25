"""Decoded Apple Log 1 Fit oracle for display-oriented ProRes 422 MOV.

The chart is static. Two neutral patches, alternating strips and an asymmetric
edge distinguish area averaging in scene light from Log/SDR interpolation.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from lumen.media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA, ffmpeg_available, probe
from lumen.model import Clip, Grade, Project
from lumen.render import RenderEngine
from lumen.stabilization_settings import StabilizationSettings
from test_log_stabilization_media import _ff, _info, _sha

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
_COUNT = 5
_LOG = 'apple_log_bt2020'


def _movie(folder, turn, portrait):
    path = folder / 'source.mov'
    coded = folder / 'coded.mov' if turn else path
    y, x = np.indices((240, 320))
    # Two near-analytic anchors. A 2x2 output footprint in the striped
    # region receives two dark and two bright samples. Actual values are
    # remeasured *after* the lossy camera-codec step.
    low, high = 291, 672
    luma = np.where(x % 2, low, high).astype('<u2')
    luma[:80, :96] = low
    luma[:80, 96:192] = high
    luma[80:160] = np.where(y[80:160] % 2, high, low)
    luma[160:, 208:] = np.where(x[160:, 208:] - y[160:, 208:] > 54, 540, 355)
    if portrait:
        luma = np.rot90(luma)
    h, w = luma.shape
    chroma = np.full((h, w // 2), 512, '<u2').tobytes()
    frame = luma.tobytes() + chroma + chroma
    tags = ['-metadata', f'{APPLE_CUSTOM_GAMMA_TAG}={APPLE_LOG1_GAMMA}',
            '-movflags', '+write_colr+use_metadata_tags']
    _ff('-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-s', f'{w}x{h}', '-r', '24',
        '-protocol_whitelist', 'file,pipe', '-i', 'pipe:0', '-an',
        '-vf', 'setsar=1,setparams=color_primaries=bt2020:colorspace=bt2020nc:range=limited',
        '-c:v', 'prores_ks', '-threads:v', '1', '-profile:v', 'standard', '-quant_mat', 'hq',
        '-pix_fmt', 'yuv422p10le', '-tag:v', 'apcn', '-color_range', 'tv', '-colorspace', 'bt2020nc',
        '-color_primaries', 'bt2020', '-color_trc', 'unknown', *tags, coded, data=frame * _COUNT)
    if turn:
        _ff('-display_rotation', str(turn), '-protocol_whitelist', 'file', '-i', coded,
            '-map', '0:v:0', '-c:v', 'copy', *tags, path)
    info = _info(path)
    assert info['format']['tags'][APPLE_CUSTOM_GAMMA_TAG] == APPLE_LOG1_GAMMA
    stream, = info['streams']
    assert (stream['codec_name'], stream['codec_tag_string'], stream['width'], stream['height']) == (
        'prores', 'apcn', w, h)
    angles = [s['rotation'] % 360 for s in stream.get('side_data_list', []) if 'rotation' in s]
    assert angles == ([turn % 360] if turn else [])
    assert len(info['frames']) == _COUNT
    for f in info['frames']:
        assert (f['pix_fmt'], f['color_range'], f['color_primaries'], f['color_space']) == (
            'yuv422p10le', 'tv', 'bt2020', 'bt2020nc')
        assert f.get('color_transfer', 'unknown') == 'unknown'
    return path, w, h


def _measure(path, width, height, turn):
    # Decode planar 4:2:2 directly. Do not use the production RGB filter or
    # FFmpeg's autorotation to define the reference or to determine its axes.
    raw = _ff('-noautorotate', '-protocol_whitelist', 'file', '-i', path, '-map', '0:v:0',
              '-an', '-threads:v', '1', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv422p10le',
              '-f', 'rawvideo', 'pipe:1')
    planes = np.frombuffer(raw, '<u2').reshape(_COUNT, 2, height, width)
    assert (planes[:, 1] == 512).all()
    assert (planes[:, 0] == planes[0, 0]).all()
    y = np.rot90(planes[0, 0], turn // 90)
    assert 200 < y.min() < 330 and 650 < y.max() < 740
    # Neutrals have R'=G'=B'=Y'. Model the bridge's one 16-bit rounding.
    return np.rint((y.astype(np.float64) - 64) * (65535 / 876)) / 65535


def _inverse(code):
    return np.where(code < 47.28711236 * (.01 + .05641088)**2,
                    np.sqrt(code / 47.28711236) - .05641088,
                    2 ** ((code - .69336945) / .08550479) - .00964052)


def _display(value):
    # The BT.2020 -> Rec.709 matrix leaves the neutral axis unchanged.
    mapped = np.where(value <= .18, np.maximum(0., value),
                      1 - .82 * np.exp(-((value - .18) / .82)))
    return np.where(mapped < .018, 4.5 * mapped, 1.099 * mapped**.45 - .099)


def _weights(n, out):
    # Explicitly intersect every input cell with every destination cell.
    # Dense weights are practical only on these small calibration charts.
    left = np.arange(n)[None, :]
    boundaries = np.linspace(0., n, out + 1)[:, None]
    overlap = np.minimum(left + 1, boundaries[1:]) - np.maximum(left, boundaries[:-1])
    return np.maximum(overlap, 0.) * (out / n)


def _oracle(codes, active):
    wy = _weights(codes.shape[0], active[1])
    wx = _weights(codes.shape[1], active[0])

    def area(a):
        return np.einsum('xj,yj->yx', wx, np.einsum('yi,ij->yj', wy, a))

    linear = _inverse(codes)
    expected = _display(area(linear))
    wrong_log = _display(_inverse(area(codes)))
    wrong_sdr = area(_display(linear))
    mixed = (expected - wrong_log > .12) & (expected - wrong_sdr > .12)
    assert mixed.sum() > expected.size // 3
    return expected, wrong_log, wrong_sdr, mixed


def _stage(engine, project):
    path = engine._graded_segment(project.media[0], project.clips[0], project, None)
    stream, = _info(path)['streams']
    assert (stream['codec_name'], stream['pix_fmt'], stream['color_primaries'],
            stream['color_transfer'], stream['color_range']) == ('ffv1', 'gbrp16le', 'bt709', 'bt709', 'pc')
    raw = _ff('-protocol_whitelist', 'file', '-i', path, '-map', '0:v:0', '-an',
              '-threads:v', '1', '-fps_mode', 'passthrough', '-pix_fmt', 'gbrp16le',
              '-f', 'rawvideo', 'pipe:1')
    return np.frombuffer(raw, '<u2').reshape(_COUNT, 3, project.height, project.width)


def _project(path, canvas, *, bypass):
    media = probe(path, input_encoding=_LOG)
    clip = Clip('chart', media.id, 0, 0, 0, _COUNT,
                grade=Grade(enabled=not bypass, exposure=-1, input_encoding=_LOG),
                stabilization=StabilizationSettings(enabled=True, smoothing=2, border='black'))
    project = Project(width=canvas[0], height=canvas[1], fps_num=24, fps_den=1, media=[media], clips=[clip])
    project.validate()
    return project


@pytest.mark.parametrize('turn,portrait,canvas,active,bypass', [
    (0, False, (160, 120), (160, 120), True),
    (0, False, (214, 194), (214, 160), False),
    (0, True, (194, 214), (160, 214), True),
    (90, False, (120, 160), (120, 160), True),
    (90, False, (194, 214), (160, 214), False),
    (270, False, (186, 148), (110, 148), True),
])
def test_real_graded_area_and_axis(tmp_path, turn, portrait, canvas, active, bypass, record_property):
    path, w, h = _movie(tmp_path, turn, portrait)
    digest = _sha(path)
    project = _project(path, canvas, bypass=bypass)
    before = deepcopy(project)
    codes = _measure(path, w, h, turn)
    media = project.media[0]
    assert (media.width, media.height) == (codes.shape[1], codes.shape[0])
    assert all(a <= b for a, b in zip(canvas, (media.width, media.height)))
    expected, log_mix, sdr_mix, mixed = _oracle(codes, active)
    if canvas in ((160, 120), (120, 160)):
        # Repeated strips have exactly two samples of each level per output pixel.
        assert .64 < np.median(expected[mixed]) < .70
    engine = RenderEngine(timeout=60)
    cache = Path(engine._cache_dir.name)
    try:
        observed = _stage(engine, project)
    finally:
        engine.close()
    assert not cache.exists() and project == before and _sha(path) == digest
    x, y = (canvas[0] - active[0]) // 2, (canvas[1] - active[1]) // 2
    target = np.zeros((canvas[1], canvas[0]), np.int32)
    gain = 1. if bypass else .5
    target[y:y+active[1], x:x+active[0]] = np.rint(expected * gain * 65535)
    assert not observed[:, :, target == 0].any()
    error = np.abs(observed.astype(np.int32) - target)
    assert error.max() <= 1, (error.max(), np.percentile(error, [50, 95, 99]))
    picture = observed[:, :, y:y+active[1], x:x+active[0]] / (65535 * gain)
    for control in (log_mix, sdr_mix):
        assert np.min(picture[:, :, mixed] - control[mixed]) > .119
    record_property('area', json.dumps(dict(source=digest, coded=[w, h], rotation=turn, canvas=canvas,
                      active=active, bypass=bypass, frames=_COUNT, max_rgb16_error=int(error.max()),
                      mixed_pixels=int(mixed.sum()), linear=float(np.median(expected[mixed])),
                      log=float(np.median(log_mix[mixed])), sdr=float(np.median(sdr_mix[mixed])))))


@pytest.mark.parametrize('turn,canvas', [(0, (214, 194)), (90, (194, 214))])
def test_real_zero_strength_matches_disabled(tmp_path, turn, canvas):
    path, _, _ = _movie(tmp_path, turn, False)
    digest = _sha(path)
    project = _project(path, canvas, bypass=False)
    clip = project.clips[0]
    clip.stabilization.strength = 0.
    engine = RenderEngine(timeout=60)
    try:
        zero = _stage(engine, project)
        clip.stabilization.enabled = False
        clip.stabilization.strength = 1.
        disabled = _stage(engine, project)
    finally:
        engine.close()
    assert np.any(disabled) and _sha(path) == digest
    np.testing.assert_array_equal(zero, disabled)
