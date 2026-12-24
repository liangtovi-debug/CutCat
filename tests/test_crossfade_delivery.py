"""A real, two-source equal-power edit, decoded before and after AAC.

Each source is an independent channel of calibration noise. Its exact sample
history also identifies shifted, duplicated or padded audio at the cut. Video
levels identify the selected span independently of output timestamps.
"""
from contextlib import closing
from fractions import Fraction
import hashlib
import json
import sys

import numpy as np
import pytest

from lumen.audio_mix import compile_audio_mix
from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Editor
from lumen.range_audio_mix import compile_range_audio_mix
from lumen.range_preview import capture_range_preview, verify_range_preview
from lumen.render import RenderEngine, RenderError
from test_audio_analysis import wav
from test_audio_mix import _pcm
from test_range_delivery_media import markers, run


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
FRAME = 2000  # 48 kHz at 24 frames per second
CUT = 36 * FRAME
HALF = 3 * FRAME
WINDOWS = [None, (24, 48), (24, 36), (36, 48)]


def _edit(tmp_path, *, bandlimited):
    p, levels, noise = markers(tmp_path)
    # A broadband, independent AAC encode loses energy at a simultaneous
    # two-channel onset. Limit the source bandwidth for lossy comparisons.
    # Test both noise signals against the same per-sample PCM equations.
    if bandlimited:
        kernel = np.hanning(13)
        noise = np.rint(np.convolve(noise, kernel / kernel.sum(), "same")).astype("<i2")
    # Traverse the same noise forwards and backwards. Keep 12 frames
    # of head and at least 24 frames of tail on either side of the used media.
    p.media = p.media[:1]
    p.clips = p.clips[:1]
    signals = []
    for channel, values in enumerate((noise, noise[::-1])):
        stereo = np.zeros((len(noise), 2), dtype=np.float64)
        stereo[:, channel] = values / 32767.
        media = probe(wav(tmp_path / f'source-{channel}.wav', stereo))
        p.media.append(media)
        p.clips.append(Clip(f'piece-{channel}', media.id, 2, channel * 36, 12, 36))
        signals.append(values.astype(np.float64) / 32768.)
    ed = Editor(p)
    ed.add_audio_crossfade('piece-0', 'piece-1', duration_frames=6, curve='qsin')
    p = ed.project
    assert p.duration_frames == 72
    # Independent, continuous source coordinates. No mixer/timing helper
    # and no synthesis of out-of-bounds source data in the overlap.
    samples = np.zeros((72 * FRAME, 2))
    first, stop = CUT - HALF, CUT + HALF
    samples[:stop, 0] = signals[0][12 * FRAME:12 * FRAME + stop]
    samples[first:, 1] = signals[1][9 * FRAME:48 * FRAME]
    phase = np.arange(2 * HALF) * (np.pi / (4 * HALF))
    samples[first:stop, 0] *= np.cos(phase)
    samples[first:stop, 1] *= np.sin(phase)
    return p, levels, samples


@pytest.fixture
def edit(tmp_path):
    return _edit(tmp_path, bandlimited=True)


def _bounds(window):
    start, end = window or (0, 72)
    return start * FRAME, end * FRAME


@pytest.mark.parametrize('window', WINDOWS)
@pytest.mark.parametrize('bandlimited', [False, True], ids=['broadband', 'bandlimited'])
def test_overlap_pcm_at_original_sample_positions(tmp_path, window, bandlimited, record_property):
    p, _, expected = _edit(tmp_path, bandlimited=bandlimited)
    first, stop = _bounds(window)
    media = {m.id: m for m in p.media}
    mix = (compile_range_audio_mix(p, media, *window) if window
           else compile_audio_mix(p, media))
    raw = _pcm(mix.inputs, mix.graph)
    samples = np.frombuffer(raw, '<f4').reshape(-1, 2)
    assert len(samples) == mix.end_sample == stop - first
    at_cut = min(CUT, stop - 1) - first
    difference = np.abs(samples - expected[first:stop])
    record_property('pcm', json.dumps(dict(
        span=[first, stop], samples=len(samples), sha256=hashlib.sha256(raw).hexdigest(),
        peak=difference.max(axis=0).tolist(), observed=samples[at_cut].tolist(),
        expected=expected[first + at_cut].tolist(), sources=list(mix.source_ids))))
    assert set(mix.source_ids) == {m.id for m in p.media[1:]}
    np.testing.assert_allclose(samples, expected[first:stop], rtol=0, atol=1e-7)


def _check_output(target, edit, window, codec, pix_fmt, record_property):
    p, levels, expected = edit
    start, end = window or (0, 72)
    first, stop = _bounds(window)
    info = json.loads(run(
        ffprobe_binary(), '-v', 'error', '-show_streams', '-show_frames',
        '-show_entries', 'stream=codec_name,pix_fmt,profile,start_pts,duration_ts,time_base,'
        'width,height,channels,sample_rate:frame=pts,media_type,nb_samples',
        '-of', 'json', str(target)))
    v, a = info['streams']
    assert (v['codec_name'], v['pix_fmt']) == (codec, pix_fmt)
    if pix_fmt == 'yuv420p10le':
        assert v['profile'] == 'Main 10'
    assert int(v['start_pts']) == int(a['start_pts']) == 0
    assert Fraction(v['time_base']) * int(v['duration_ts']) == Fraction(end - start, 24)
    assert (a['codec_name'], int(a['sample_rate']), int(a['channels'])) == ('aac', 48000, 2)
    assert Fraction(a['time_base']) == Fraction(1, 48000)
    assert int(a['duration_ts']) == stop - first
    pts = [int(f['pts']) for f in info['frames'] if f['media_type'] == 'video']
    assert [t * Fraction(v['time_base']) for t in pts] == [
        Fraction(i, 24) for i in range(end - start)]
    total = 0
    for frame in info['frames']:
        if frame['media_type'] == 'audio':
            assert int(frame['pts']) == total
            total += int(frame['nb_samples'])
    base = (ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(target))
    raw = run(*base, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
              '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1')
    size = p.width * p.height
    assert (v['width'], v['height']) == (p.width, p.height)
    luma = np.frombuffer(raw, np.uint8).reshape(end - start, size * 3 // 2)[:, :size].mean(axis=1)
    np.testing.assert_allclose(luma, levels[start:end], atol=4, rtol=0)
    pcm = run(*base, '-map', '0:a:0', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1')
    actual = np.frombuffer(pcm, '<f4').reshape(-1, 2)
    assert stop - first <= len(actual) == total < stop - first + 1024
    # AAC is lossy. Fit each 1000-sample segment to its known source in
    # both channels, including the quieter half outside the original clip.
    # A shifted, repeated or substituted source also loses correlation.
    reference = expected[first:stop]
    present = actual[:stop - first]
    corr = [float(np.corrcoef(x, y)[0, 1]) if np.any(x) else 0.
            for x, y in zip(present.T, reference.T)]
    ratios = []
    for pos in range(max(CUT - HALF, first), min(CUT + HALF, stop), 1000):
        w = slice(pos - first, pos - first + 1000)
        ratios.append(((present[w] * reference[w]).sum(axis=0)
                       / np.square(reference[w]).sum(axis=0)).tolist())
    record_property('decoded', json.dumps(dict(
        span=[first, stop], video=v, audio=a, pts=pts, luma=luma.tolist(),
        decoded_samples=len(actual), pcm_sha256=hashlib.sha256(pcm).hexdigest(),
        correlation=corr, relative_gain=ratios)))
    assert all(value > .95 for value in corr)
    np.testing.assert_allclose(ratios, 1., rtol=0, atol=.1)


@pytest.mark.parametrize('window', WINDOWS)
def test_preview_keeps_both_sources(edit, window, record_property):
    p, _, _ = edit
    before = p.to_dict()
    if window:
        with closing(capture_range_preview(p, *window)) as snapshot:
            assert verify_range_preview(snapshot, p)
            _check_output(snapshot.path, edit, window, 'h264', 'yuv420p', record_property)
    else:
        with closing(RenderEngine(timeout=45)) as engine:
            _check_output(engine.preview(p), edit, window, 'h264', 'yuv420p', record_property)
    assert p.to_dict() == before


_PROFILES = [('h264_8bit', 'h264', 'yuv420p'), ('hevc_8bit', 'hevc', 'yuv420p')]
if sys.platform == 'darwin':
    _PROFILES += [('hevc_main10_vt', 'hevc', 'yuv420p10le'),
                  ('hevc_main10_sw', 'hevc', 'yuv420p10le')]


@pytest.mark.parametrize('profile,codec,pix_fmt,window', [
    (*profile, window) for profile in _PROFILES for window in WINDOWS
] + [('prores_422_hq_10bit', 'prores', 'yuv422p10le', None)])
def test_export_keeps_both_sources(edit, tmp_path, profile, codec, pix_fmt, window, record_property):
    p, _, _ = edit
    before = p.to_dict()
    with closing(RenderEngine(timeout=60)) as engine:
        dest = tmp_path / ('edit.mov' if codec == 'prores' else 'edit.mp4')
        if codec == 'prores':
            with pytest.raises(RenderError, match='ProRes exports the whole timeline'):
                engine.render(p, dest, export_profile=profile, frame_window=(24, 48))
            assert not dest.exists()
        target = engine.render(p, dest, export_profile=profile, frame_window=window)
        _check_output(target, edit, window, codec, pix_fmt, record_property)
    assert p.to_dict() == before
