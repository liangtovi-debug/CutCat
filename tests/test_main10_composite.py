"""Both high-depth encoders must preserve the high-depth composite across edits."""
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from lumen.model import Clip, OverlayKeyframe, Project
from lumen.video_transition import VideoTransition
from test_main10_media import engine, launched, profile, pytestmark, _encode, _inspect
from test_overlay_render import sticker
import test_range_delivery_transitions as transition


def test_fractional_opacity_after_preview_cache(engine, profile, launched, tmp_path):
    art, asset = sticker(tmp_path, color=(255, 255, 255, 255), duration=3,
                         keyframes=[OverlayKeyframe(0, 12, 12, 2, .25),
                                    OverlayKeyframe(2, 12, 12, 2, .75)])
    p = Project(width=96, height=64, fps_num=24, fps_den=1, overlays=[art])
    assets = {art.id: asset}
    proxy = engine._overlay_segment(p, assets)
    prior = proxy.read_bytes()
    target = _encode(engine, launched, profile, p, tmp_path / 'opacity.mp4')
    art10 = engine._overlay_segment(p, assets, high_bit=True)
    assert art10 != proxy and proxy.read_bytes() == prior
    assert engine._overlay_segment(p, assets) == proxy
    y, _ = _inspect(target, 96, 64, p.fps, 3)
    measured = y[:, 16:40, 16:40].mean((1, 2))
    print(profile, 'white quarter/half/three-quarter on legal black', measured, flush=True)
    np.testing.assert_allclose(measured, [283, 502, 721], rtol=0, atol=4)
    np.testing.assert_allclose(y[:, 48:].mean((1, 2)), 64, rtol=0, atol=1)


@pytest.mark.parametrize('kind', ['cross_dissolve', 'dip_to_black'])
def test_inside_transition_and_audio_cut(engine, profile, launched, tmp_path, kind):
    t = transition
    a, b = (t._source(tmp_path, index) for index in [0, 1])
    p = Project(width=t.W, height=t.H, fps_num=t.FPS, fps_den=1, media=[a, b],
                clips=[Clip('a', a.id, 0, 0, t.IN_POINTS[0], t.CUT),
                       Clip('b', b.id, 0, t.CUT, t.IN_POINTS[1], t.LENGTH - t.CUT)],
                video_transitions=[VideoTransition('join', 'a', 'b', 9, kind)])
    p.validate()
    before = deepcopy(p.to_dict())
    start, end = 9, 16
    expected, signal = t._expected(kind)
    path = _encode(engine, launched, profile, p, tmp_path / 'cut.mp4', frame_window=(start, end))
    y, audio = _inspect(path, t.W, t.H, p.fps, end - start)
    means = y.mean((1, 2))
    print(profile, kind, 'transition luma', means, flush=True)
    np.testing.assert_allclose(means, expected[start:end] * 4, rtol=0, atol=4)
    n = t.SAMPLES * (end - start)
    assert int(audio['duration_ts']) * Fraction(audio['time_base']) == Fraction(n, 48000)
    samples = t._run(t.ffmpeg_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe', '-i', str(path),
                     '-map', '0:a:0', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1')
    pcm = np.frombuffer(samples, '<f4').reshape(-1, 2)
    assert n <= len(pcm) < n + 1024
    t._check_audio(pcm[:n].reshape(end - start, t.SAMPLES, 2), signal[start:end, :, None])
    assert before == p.to_dict()
