"""Real 48 kHz stereo crossfades against independent absolute sample clocks.

Two distinct calibration channels expose both weights. A third clip plays
the existing 16 kHz pulse fixture through the cut. No production time-map or
gain evaluator supplies reference sample positions or curve coefficients.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import subprocess

import numpy as np
import pytest

from lumen.audio_gain import AudioGainKeyframe as Key
from lumen.audio_mix import compile_audio_mix
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.range_audio_mix import compile_range_audio_mix
from test_audio_analysis import wav
from test_audio_mix import _pcm, pcm_source
from test_movie_music import pulse_file


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
CUT, LEFT, END = 31, 3, 58
NTSC = Fraction(30000, 1001)


def _round(value):
    return int(Fraction(value) + Fraction(1, 2))


def _edge(frame, fps):
    return _round(Fraction(frame) * 48000 / fps)


def _stereo(path):
    data = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-i', str(path), '-map', '0:a:0', '-ac', '2', '-ar', '48000',
        '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1',
    ], timeout=15)
    return np.frombuffer(data, '<f4').reshape(-1, 2)


def _mix(project, window=None):
    media = {m.id: m for m in project.media}
    mix = (compile_range_audio_mix(project, media, *window) if window
           else compile_audio_mix(project, media))
    pcm = np.frombuffer(_pcm(mix.inputs, mix.graph), '<f4').reshape(-1, 2)
    start, end = window or (0, project.duration_frames)
    assert len(pcm) == mix.end_sample == _edge(end, project.fps) - _edge(start, project.fps)
    return pcm


def _curve(name, x):
    if name == 'tri':
        return x
    if name == 'qsin':
        return np.sin(x * (np.pi / 2))
    assert name == 'log'
    # FFmpeg log fades cover 100 dB in amplitude. Zero stays exactly zero.
    return 1 + np.log10(np.maximum(1e-5, x)) / 5


def _pair(tmp_path, pcm_source, fps):
    signals = _stereo(pcm_source.path)
    sources = []
    for ch in (0, 1):
        isolated = np.zeros_like(signals)
        isolated[:, ch] = signals[:, ch]
        source = probe(wav(tmp_path / f'signal-{ch}.wav', isolated))
        sources.append(source)
    # Include a hidden negative key on the incoming clip and a key after the
    # original outgoing end. Their interpolation must retain the local clock.
    length = _edge(CUT, fps) - _edge(LEFT, fps)
    left = Clip('left', sources[0].id, 2, LEFT, 12, CUT - LEFT, gain_db=-4, fade_in=4,
                audio_gain_keyframes=[Key(260, -3), Key(length - 1800, 2), Key(length + 780, -2)])
    right = Clip('right', sources[1].id, 2, CUT, 11, END - CUT, gain_db=-2, fade_out=5,
                 audio_gain_keyframes=[Key(-1700, 1), Key(1600, -4, 'hold'), Key(4600, -1)])
    p = Project(fps_num=fps.numerator, fps_den=fps.denominator,
                media=sources, clips=[left, right])
    p.validate()
    return p


def _reference(p, curve, first, stop):
    cut = _edge(CUT, p.fps)
    idx = np.arange(_edge(END, p.fps))
    t = np.clip((idx - first) / (stop - first), 0, 1)
    weights = np.column_stack((_curve(curve, 1 - t), _curve(curve, t)))
    unmixed = np.zeros((len(idx), 2), np.float32)
    for ch, clip in enumerate(p.clips):
        start = _edge(clip.start, p.fps)
        end = _edge(clip.end, p.fps)
        active = ((idx >= start) & (idx < stop) if ch == 0 else
                  (idx >= first) & (idx < end))
        local = idx[active] - start
        # The source origin is rounded just once, independently of the
        # timeline clock. A one-sample rebase changes this signal.
        source_index = _edge(clip.source_in, p.fps) + local
        samples = _stereo(p.media[ch].path)[source_index, ch]
        signal = samples * np.float32(10 ** (clip.gain_db / 20))
        if ch == 0:
            offsets = np.interp(local, [260, end - start - 1800, end - start + 780], [-3, 2, -2])
            manual = np.minimum(local / (_edge(LEFT + 4, p.fps) - start), 1)
        else:
            offsets = np.interp(local, [-1700, 1600], [1, -4])
            offsets[local >= 4600] = -1
            manual = np.minimum((end - start - local) / (end - _edge(END - 5, p.fps)), 1)
        automated = (signal * 10 ** (offsets / 20)).astype(np.float32)
        unmixed[active, ch] = automated * manual
    assert np.min(np.abs(unmixed[cut])) > .01
    return (unmixed * weights).astype(np.float32), unmixed[cut], weights[cut]


def _with_pulses(tmp_path, p):
    path = tmp_path / 'calibration.wav'
    pulse_file(path)
    p = deepcopy(p)
    m = probe(path)
    # Place a real pulse within one frame of the cut at either rate.
    origin = 11 if p.fps == 24 else 6
    p.media.append(m)
    p.clips.append(Clip('pulses', m.id, 3, 0, origin, END))
    start = _edge(origin, p.fps)
    beats = [12000 + 24000 * n - start for n in range(12)]
    beats = [n for n in beats if 0 <= n < _edge(END, p.fps)]
    frames = [_round(n * p.fps / 48000) for n in beats]
    editor = Editor(p)
    editor.add_beat_markers(frames, 120., soundtrack_clip_id='pulses')
    cue = _stereo(path)[start:start + _edge(END, p.fps)]
    assert all(np.max(np.abs(cue[i:i + 1000])) > .15 for i in beats)
    assert CUT in frames
    return editor, cue, frames


@pytest.mark.parametrize('fps', [Fraction(24), NTSC], ids=['24', '30000-1001'])
@pytest.mark.parametrize('duration', [1, 5, 6])
@pytest.mark.parametrize('curve', ['qsin', 'tri', 'log'])
def test_crossfade_actual_samples_gain_fades_and_pulses(tmp_path, pcm_source, fps, duration,
                                                        curve, record_property):
    first, stop = (_edge(Fraction(2 * CUT + sign * duration, 2), fps) for sign in (-1, 1))
    cut = _edge(CUT, fps)
    p = _pair(tmp_path, pcm_source, fps)
    target, nominal, wanted = _reference(p, curve, first, stop)
    dry = Editor(deepcopy(p))
    without = _mix(dry.project)
    dry.add_audio_crossfade('left', 'right', duration, curve)
    heard = _mix(dry.project)
    wet, cue, frames = _with_pulses(tmp_path, p)
    before = deepcopy(wet.project)
    original = _mix(before)
    np.testing.assert_allclose(original, without + cue, atol=1e-7, rtol=0)
    wet.add_audio_crossfade('left', 'right', duration, curve)
    after = deepcopy(wet.project)
    assert after.clips == before.clips
    assert after.timeline_markers == before.timeline_markers
    assert [m.start_frame for m in after.timeline_markers] == frames
    assert all(m.soundtrack_clip_id == 'pulses' for m in after.timeline_markers)
    mixed = _mix(after)
    ranges = []
    for interval in [(CUT - 6, CUT), (CUT, CUT + 6)]:
        part = _mix(after, interval)
        lo, hi = (_edge(frame, fps) for frame in interval)
        np.testing.assert_array_equal(part, mixed[lo:hi])
        ranges.append(hashlib.sha256(part.tobytes()).hexdigest())
    assert wet.undo() and wet.project == before
    assert wet.redo() and wet.project == after
    outside = np.r_[0:first, stop:len(heard)]
    actual = heard[cut].astype(np.float64) / nominal
    record_property('pcm', json.dumps(dict(
        fps=str(fps), duration=duration, curve=curve, cut=cut, first=first, stop=stop,
        count=len(heard), observed=actual.tolist(), wanted=wanted.tolist(),
        peak=np.abs(heard).max(axis=0).tolist(), mixed_peak=np.abs(mixed).max(axis=0).tolist(),
        peak_error=np.abs(heard - target).max(axis=0).tolist(), beat_frames=frames,
        pulse_sha=hashlib.sha256(cue.tobytes()).hexdigest(), range_sha=ranges,
        outside_changes=int(np.count_nonzero(heard[outside] != without[outside])))))
    np.testing.assert_array_equal(heard[outside], without[outside])
    np.testing.assert_array_equal(mixed[outside], original[outside])
    np.testing.assert_allclose(actual, wanted, atol=1e-7, rtol=0)
    np.testing.assert_allclose(heard, target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mixed, heard + cue, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mixed, target + cue, atol=1e-7, rtol=0)


def test_incoming_handle_respects_original_exclusive_source_tail(tmp_path, pcm_source, record_property):
    # 27 project frames at timeline 34 require 43,244 samples. At source 11
    # the same 27 frames have only 43,243. An inbound handle must not make
    # the last timeline sample read the first sample beyond source_out.
    p = _pair(tmp_path, pcm_source, NTSC)
    p.clips[0].duration = 31
    p.clips[1].start = 34
    p.clips[1].fade_out = 0
    assert _edge(61, NTSC) - _edge(34, NTSC) == 43244
    assert _edge(38, NTSC) - _edge(11, NTSC) == 43243
    assert abs(_stereo(p.media[1].path)[_edge(38, NTSC), 1]) > .01
    editor = Editor(p)
    before = _mix(editor.project)
    editor.add_audio_crossfade('left', 'right', 6, 'qsin')
    after = _mix(editor.project)
    last = _mix(editor.project, (60, 61))
    record_property('tail', json.dumps(dict(
        before=before[-1].tolist(), after=after[-1].tolist(), last=last[-1].tolist())))
    np.testing.assert_array_equal(before[-1], np.zeros(2))
    np.testing.assert_array_equal(after[_edge(37, NTSC):], before[_edge(37, NTSC):])
    np.testing.assert_array_equal(last, before[_edge(60, NTSC):])
