"""Independent numerical calibration, not a test of speech separation quality."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading

import numpy as np
import pytest

from lumen import local_voice_stems as stems
from lumen.audio_media_import import AudioImportError
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip
from lumen.timing import ClipTimeMap


def _write(path, data, rate=48000):
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-n', '-f', 'f32le',
                    '-ar', str(rate), '-ac', '2', '-i', 'pipe:0', '-c:a', 'pcm_f32le', str(path)],
                   input=np.asarray(data, dtype='<f4').tobytes(), timeout=20, check=True)
    return path


def _decode(path, count):
    info = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-show_streams', '-of', 'json', str(path)], timeout=20))
    stream, = info['streams']
    assert stream['codec_type'] == 'audio' and stream['channels'] == 2
    assert int(stream['sample_rate']) == 48000
    assert Fraction(stream['time_base']) * int(stream['duration_ts']) * 48000 == count
    raw = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-xerror', '-nostdin', '-i', str(path),
        '-f', 'f32le', 'pipe:1'], timeout=20)
    data = np.frombuffer(raw, '<f4').reshape(-1, 2)
    assert len(data) == count and np.isfinite(data).all()
    return data


def _calibration(n):
    # Centered non-speech band and sparse full-amplitude transients.
    x = .78 * np.sin(np.arange(n) * (2 * np.pi / 64))
    data = np.column_stack((x, x)).astype('<f4')
    data[::1999, 0] = -1
    data[13::1297, 1] = .999999
    data[-1] = [.123456, -.765432]
    return data


def _case(folder, data, fps=Fraction(30), *, duration=1):
    source = _write(folder/'calibration.wav', data)
    m = probe(source)
    return m, Clip('selected', m.id, 2, 0, 0, duration, gain_db=-24), fps


@pytest.mark.parametrize('mode', ['mid_side', 'spectral_vocal'])
def test_reconstruct_float_stereo_at_peaks_and_block_edges(tmp_path, mode):
    data = _calibration(76800)
    m, clip, fps = _case(tmp_path, data, duration=48)
    before = deepcopy((m, clip)), Path(m.path).read_bytes()
    pair = stems.process_clip_audio(m, clip, fps, tmp_path/'cache', mode)
    a, b = [_decode(p.path, len(data)) for p in pair]
    delta = np.abs(a.astype(float) + b - data)
    print('reconstruction', mode, 'samples', len(data), 'max', delta.max(), 'rms',
          np.sqrt(np.mean(delta ** 2)), 'peaks', np.abs(a).max(), np.abs(b).max())
    assert before == ((m, clip), Path(m.path).read_bytes())
    assert delta.max() <= 1.2e-7
    assert np.array_equal(a[:, 0], a[:, 1])
    if mode == 'mid_side':
        np.testing.assert_array_equal(b[:, 0], -b[:, 1])
        np.testing.assert_allclose(a[:, 0], data.mean(axis=1), atol=6e-8, rtol=0)
    else:
        assert np.max(np.abs(b)) > 1.25  # Never clip or normalize individual stems.
        assert np.max(np.abs(a)) < .90
    for entry in pair:
        assert probe(entry.path).duration == pytest.approx(len(data)/48000, abs=1e-6)


def test_centered_calibration_is_not_identified_as_a_voice(tmp_path):
    x = np.sin(np.arange(48000) * (2 * np.pi / 64)) * .4
    data = np.column_stack((x, x))
    m, c, fps = _case(tmp_path, data, duration=30)
    pair = stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'spectral_vocal')
    center, residual = [_decode(s.path, len(data)) for s in pair]
    active = slice(4096, -4096)
    ratio = np.linalg.norm(center[active]) / np.linalg.norm(data[active])
    print('centered band, non-speech', ratio, 'labels', [s.name for s in pair])
    assert ratio > .99 and np.max(np.abs(residual[active])) < 1e-4
    assert [s.name.split(' · ')[-1] for s in pair] == ['center_band', 'residual']


def test_different_clip_is_rejected_before_extract(tmp_path):
    m, c, fps = _case(tmp_path, _calibration(1600))
    c.media_id = 'other'
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'mid_side')


def test_one_sample_truncation_is_rejected_as_a_pair(tmp_path, monkeypatch):
    m, c, fps = _case(tmp_path, _calibration(1600))
    run = stems._run
    def shorten(args, folder, cancel, **kwargs):
        if Path(args[-1]).name == 'side.wav':
            _write(Path(args[-1]), _calibration(1599))
        else:
            run(args, folder, cancel, **kwargs)
    monkeypatch.setattr(stems, '_run', shorten)
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'mid_side')
    assert not list((tmp_path/'cache').rglob('*.wav'))


def test_detect_replacement_before_publication_even_if_same_size_and_mtime(tmp_path):
    m, c, fps = _case(tmp_path, _calibration(1600))
    original = Path(m.path)
    st = original.stat()
    def switch(fraction):
        if fraction == .9:
            different = _write(tmp_path/'other.wav', np.zeros((1600, 2)))
            assert different.stat().st_size == st.st_size
            os.utime(different, ns=(st.st_atime_ns, st.st_mtime_ns))
            different.replace(original)
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'mid_side', progress=switch)
    assert not list((tmp_path/'cache').rglob('*.wav'))


def _ticks(frame, fps):
    return int(Fraction(frame)*48000 / fps + Fraction(1, 2))


@pytest.mark.parametrize('mode', ['mid_side', 'spectral_vocal', 'fft_denoise'])
@pytest.mark.parametrize(('num', 'den', 'duration'), [(3, 2, 17), (2, 3, 30)])
def test_retime_sample_clock_and_exact_selected_window(tmp_path, mode, num, den, duration):
    fps, speed, origin = Fraction(30000, 1001), Fraction(num, den), Fraction(5, 2)
    data = _calibration(64000)
    m, clip, _ = _case(tmp_path, data, fps)
    start, end = 7, 7 + duration
    count = _ticks(end, fps) - _ticks(start, fps)
    mapping = ClipTimeMap(origin, origin + duration * speed, speed)
    clip = Clip('rate', m.id, 2, start, origin, duration, time_map=mapping, gain_db=-35,
                fade_in=4, fade_out=4)
    before = deepcopy((m, clip))
    assets = stems.process_clip_audio(m, clip, fps, tmp_path/'cache', mode)
    raw = [_decode(s.path, count) for s in assets]
    assert (m, clip) == before
    print(mode, 'fractional project 30000/1001 speed', speed, 'count', count, 'peak',
          np.abs(raw).max())
    assert np.max(np.abs(raw)) > .20
    if mode != 'fft_denoise':
        # Independently cut raw PCM with rational indices *before* applying
        # the fixed renderer time stretcher. No gain, fade or room at either end.
        source = data[_ticks(origin, fps):_ticks(origin + speed * duration, fps)]
        window = 'standard' if speed < 1 else 'short'
        filters = ('aformat=sample_fmts=fltp:channel_layouts=stereo,adelay=512S:all=1,apad=pad_len=12000,'
                   f'rubberband=tempo={float(speed):.17g}:pitch=1:transients=mixed:window={window}:channels=together,'
                   f'atrim=start_sample=512,asetpts=N/SR/TB,apad=whole_len={count},atrim=end_sample={count}')
        # Slow windows use the existing renderer's 960-sample compensation
        # when there is no late source onset. Keep the full original budget.
        if speed < 1 and os.environ.get('LUMEN_DISABLE_SLOW_PHASE_COMPENSATION') != '1':
            filters = filters.replace('apad=whole_len=', 'adelay=960S:all=1,apad=whole_len=')
        pcm = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-nostdin',
            '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', 'pipe:0',
            '-af', filters, '-f', 'f32le', 'pipe:1'], input=source.tobytes(), timeout=15)
        expected = np.frombuffer(pcm, '<f4').reshape(-1, 2)
        np.testing.assert_allclose(raw[0]+raw[1], expected, rtol=0, atol=2.4e-7)


@pytest.mark.parametrize('offset', [-.113, .137])
def test_timestamp_edges_use_first_source_stream_without_gain(tmp_path, offset):
    data = _calibration(48000)
    fps = Fraction(30000, 1001)
    m, c, _ = _case(tmp_path, data, fps, duration=18)
    m.audio_offset = offset
    c.start = 3
    count = _ticks(c.end, fps) - _ticks(c.start, fps)
    n = round(offset * 48000)
    expected = np.zeros((count, 2))
    expected[max(0, n):] = data[max(0, -n):count - n]
    assets = stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'spectral_vocal')
    a, b = [_decode(item.path, count) for item in assets]
    np.testing.assert_allclose(a+b, expected, rtol=0, atol=1.2e-7)


@pytest.mark.parametrize('mode', ['mid_side', 'spectral_vocal', 'fft_denoise'])
def test_silence_has_no_noise_or_shift(tmp_path, mode):
    m, c, fps = _case(tmp_path, np.zeros((1600, 2)))
    assets = stems.process_clip_audio(m, c, fps, tmp_path/'cache', mode)
    assert len(assets) == (1 if mode == 'fft_denoise' else 2)
    for item in assets:
        assert not np.count_nonzero(_decode(item.path, 1600))


@pytest.mark.parametrize('mode', ['mid_side', 'spectral_vocal'])
def test_pure_side_energy_and_no_gain(tmp_path, mode):
    data = _calibration(1600)
    data[:, 1] = -data[:, 0]
    m, c, fps = _case(tmp_path, data)
    pair = stems.process_clip_audio(m, c, fps, tmp_path/'cache', mode)
    a, b = [_decode(s.path, len(data)) for s in pair]
    np.testing.assert_array_equal(a, np.zeros_like(data))
    np.testing.assert_array_equal(b, data)


@pytest.mark.parametrize('phase', [.15, .9, 1.])
def test_cancel_after_processing_removes_only_new_outputs(tmp_path, phase):
    m, c, fps = _case(tmp_path, _calibration(1600))
    target = tmp_path/'cache'
    target.mkdir()
    unrelated = target/'other.wav'
    unrelated.write_bytes(b'not generated here')
    stop = threading.Event()
    with pytest.raises(AudioImportError, match='cancel'):
        stems.process_clip_audio(m, c, fps, target, 'spectral_vocal', cancel=stop,
                                 progress=lambda value: stop.set() if value == phase else None)
    assert list(target.iterdir()) == [unrelated] and unrelated.read_bytes() == b'not generated here'


def test_cancellation_inside_stft(tmp_path, monkeypatch):
    m, c, fps = _case(tmp_path, _calibration(76800), duration=48)
    stop = threading.Event()
    run = np.fft.rfft
    def interrupt(*args, **kwargs):
        stop.set()
        return run(*args, **kwargs)
    monkeypatch.setattr(np.fft, 'rfft', interrupt)
    with pytest.raises(AudioImportError, match='cancel'):
        stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'spectral_vocal', cancel=stop)
    assert not list((tmp_path/'cache').iterdir())


def test_processing_space_includes_stems_and_destination_copies(tmp_path, monkeypatch):
    m, c, fps = _case(tmp_path, _calibration(1600))
    target = tmp_path/'cache'
    target.mkdir()
    original = Path(m.path).read_bytes()
    from lumen.audio_cache import AudioCache
    reserve = AudioCache(target).reserve
    real = shutil.disk_usage(target)
    monkeypatch.setattr(shutil, 'disk_usage', lambda _: real._replace(free=reserve+8*1600*3))
    monkeypatch.setattr(stems, '_run', lambda *a, **k: pytest.fail('should not start'))
    with pytest.raises(AudioImportError, match='space'):
        stems.process_clip_audio(m, c, fps, target, 'mid_side')
    assert not list(target.iterdir()) and Path(m.path).read_bytes() == original


@pytest.mark.parametrize('case', ['over_limit', 'disabled', 'no_span'])
def test_ineligible_selection_rejected_without_decoder(tmp_path, monkeypatch, case):
    m, c, fps = _case(tmp_path, _calibration(1600))
    if case == 'disabled':
        c.source_audio_enabled = False
    elif case == 'no_span':
        m.audio_offset = .5
    else:
        c.duration = 600 * 30 + 1
    monkeypatch.setattr(stems, '_run', lambda *a, **k: pytest.fail('should not start'))
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'spectral_vocal')
    assert not (tmp_path/'cache').exists()



def test_block_edges_match_monolithic_normalized_stft(tmp_path):
    # A partial last block exercises both reflection and overlap normalization.
    data = _calibration(67200)
    m, c, fps = _case(tmp_path, data, duration=42)
    center, _ = stems.process_clip_audio(m, c, fps, tmp_path/'cache', 'spectral_vocal')
    actual = _decode(center.path, len(data))
    win = np.hanning(2048)
    mono = data.astype('f8').mean(axis=1)
    side = (data[:, 0].astype('f8') - data[:, 1]) / 2
    def windows(x):
        padded = np.pad(x, 2048, mode='reflect')
        return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(padded, 2048)[::512] * win)
    a, b = windows(mono), windows(side)
    ratio = np.abs(a)**2 / (np.abs(a)**2 + 1.8 * np.abs(b)**2 + 1e-7)
    frequencies = np.fft.rfftfreq(2048, d=1/48000)
    prior = np.interp(frequencies, [110., 200., 3800., 5200.], [0., 1., 1., 0.])
    weighted = np.fft.irfft(a * prior * ratio**1.6) * win
    accum = np.zeros(len(data)+4096)
    normalization = np.zeros_like(accum)
    for i, block in enumerate(weighted):
        accum[i*512:i*512+2048] += block
        normalization[i*512:i*512+2048] += win*win
    expected = accum[2048:-2048]/normalization[2048:-2048]
    np.testing.assert_allclose(actual[:, 0], expected, rtol=0, atol=6e-8)
    np.testing.assert_array_equal(actual[:, 0], actual[:, 1])


def _fake_model_files(tmp_path, mode):
    payload = b'not a real checkpoint'
    name = 'sample-' + hashlib.sha256(payload).hexdigest()[:8] + '.th'
    model = tmp_path / (name if mode == 'demucs' else 'noise.rnnn')
    model.write_bytes(payload)
    selected = dict(model=model, model_stamp=stems.local_stamp(model))
    if mode == 'demucs':
        executable = tmp_path/'demucs.exe'
        executable.write_bytes(b'test placeholder, not executable')
        selected.update(executable=executable, executable_stamp=stems.local_stamp(executable))
    return selected


@pytest.mark.parametrize('mode', ['rnnoise', 'demucs'])
@pytest.mark.parametrize('event', ['before', 'during', 'missing_stamp', 'redirect', 'not_selected'])
def test_backend_identity_bound_to_explicit_selection(tmp_path, monkeypatch, mode, event):
    m, c, fps = _case(tmp_path, _calibration(1600))
    kw = _fake_model_files(tmp_path, mode)
    key = 'model' if mode == 'rnnoise' else 'executable'
    original = kw[key]
    replacement = tmp_path / ('replacement' + original.suffix)
    replacement.write_bytes(original.read_bytes())
    if event == 'before':
        replacement.replace(original)
    if event == 'not_selected':
        kw[key] = replacement
    if event == 'missing_stamp':
        del kw[key+'_stamp']
    if event == 'redirect':
        kw[key] = tmp_path/'link'
        try:
            kw[key].symlink_to(original)
        except OSError:
            if os.name == 'nt':
                pytest.skip('Symbolic link privilege unavailable on Windows.')
            raise
    run = stems._run
    def only_source(args, *a, **k):
        assert args[0] == ffmpeg_binary() and args[-1] == 'input.wav'
        run(args, *a, **k)
    monkeypatch.setattr(stems, '_run', only_source)
    def progress(value):
        if event == 'during' and value == .15:
            replacement.replace(original)
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m, c, fps, tmp_path/'cache', mode, progress=progress, **kw)
    assert not list((tmp_path/'cache').iterdir())


@pytest.mark.parametrize('scenario', ['rnnoise', 'rate44', 'nan', 'short', 'divergent', 'missing', 'bad_format'])
def test_external_contract_offline_only(tmp_path, monkeypatch, scenario):
    mode = 'rnnoise' if scenario == 'rnnoise' else 'demucs'
    fps = Fraction(30000, 1001)
    count = _ticks(1, fps)
    m, c, _ = _case(tmp_path, _calibration(3200), fps)
    kw = _fake_model_files(tmp_path, mode)
    run = stems._run
    calls = []
    def fake(args, folder, cancel, **kwargs):
        if args[-1] == 'input.wav' and '-map' in args:
            assert args[0] == ffmpeg_binary() and args[args.index('-map')+1] == '0:a:0'
            return run(args, folder, cancel, **kwargs)
        if 'aresample=48000' in ' '.join(args):
            assert args[0] == ffmpeg_binary() and args[args.index('-format_whitelist')+1] == 'wav'
            return run(args, folder, cancel, **kwargs)
        calls.append(mode)
        assert m.path not in args
        if mode == 'rnnoise':
            assert args[args.index('-af')+1].startswith('arnndn=model=noise.rnnn,')
            assert (folder/'noise.rnnn').read_bytes() == kw['model'].read_bytes()
            shutil.copyfile(folder/'input.wav', args[-1])
            return
        assert args[0] == str(kw['executable']) and args[-1] == 'input.wav'
        assert args[args.index('--two-stems')+1] == 'vocals' and '--float32' in args
        assert args[args.index('-n')+1] == 'sample'
        folder_out = folder/'out'/'sample'/'input'
        folder_out.mkdir(parents=True)
        for i, name in enumerate(('vocals.wav', 'no_vocals.wav')):
            if i and scenario == 'missing':
                return
            if i and scenario == 'bad_format':
                (folder_out/name).write_bytes(b'not a wave'*32)
                return
            rate = 44100 if scenario in ('rate44', 'divergent') else 48000
            size = round(count * rate / 48000)
            if scenario == 'short' and i:
                size -= 1
            if scenario == 'divergent' and i:
                size = int(count * rate / 48000)
                assert size != round(count*rate/48000)
            samples = _calibration(size)
            if scenario == 'nan' and i:
                samples[7, 1] = float('nan')
            _write(folder_out/name, samples, rate)
    monkeypatch.setattr(stems, '_run', fake)
    if scenario in ('rnnoise', 'rate44'):
        results = stems.process_clip_audio(m, c, fps, tmp_path/'cache', mode, **kw)
        assert len(results) == (1 if mode == 'rnnoise' else 2)
        for item in results:
            _decode(item.path, count)
    else:
        with pytest.raises(AudioImportError):
            stems.process_clip_audio(m, c, fps, tmp_path/'cache', mode, **kw)
        assert not list((tmp_path/'cache').iterdir())
    assert calls == [mode]


def test_staged_model_not_reused_after_checksum_change(tmp_path, monkeypatch):
    m, c, fps = _case(tmp_path, _calibration(1600))
    kw = _fake_model_files(tmp_path, 'demucs')
    kw['model'].write_bytes(b'different input')
    kw['model_stamp'] = stems.local_stamp(kw['model'])
    run = stems._run
    def source_only(args,*a,**k):
        assert args[0] == ffmpeg_binary() and args[-1] == 'input.wav'
        return run(args,*a,**k)
    monkeypatch.setattr(stems, '_run', source_only)
    with pytest.raises(AudioImportError, match='checksum'):
        stems.process_clip_audio(m,c,fps,tmp_path/'cache','demucs',**kw)
    assert not list((tmp_path/'cache').iterdir())


@pytest.mark.parametrize(('frames','fps'), [(1, Fraction(30)), (1, Fraction(30000, 1001)), (30, Fraction(30))])
def test_fft_alignment_including_first_and_last_impulses(tmp_path, frames, fps):
    n = _ticks(frames,fps)
    data = np.zeros((n,2), dtype='<f4')
    indices = [0, n//2, n-1]
    data[indices] = .75
    m, c, _ = _case(tmp_path, data, fps, duration=frames)
    entry, = stems.process_clip_audio(m,c,fps,tmp_path/'cache','fft_denoise')
    result = _decode(entry.path,n)
    for channel in result.T:
        marks = np.flatnonzero(channel > .04)
        print('FFT expected', indices, 'actual', marks.tolist(), 'length', n)
        np.testing.assert_array_equal(marks,indices)


def test_fft_unknown_latency_fails_closed(tmp_path, monkeypatch):
    m, c, fps = _case(tmp_path, _calibration(1600))
    run = stems._run
    def shifted(args, folder, cancel, **kwargs):
        if Path(args[-1]).name == 'measured.wav':
            args = list(args)
            args[args.index('-af')+1] += ',adelay=1S:all=1,atrim=end_sample=4801'
        return run(args, folder, cancel, **kwargs)
    monkeypatch.setattr(stems, '_run', shifted)
    with pytest.raises(AudioImportError, match='timing'):
        stems.process_clip_audio(m,c,fps,tmp_path/'cache','fft_denoise')
    assert not list((tmp_path/'cache').iterdir())


@pytest.mark.parametrize(('stage', 'name'), [
    (.15, 'input.wav'), (.9, 'center_band.wav'), (.9, 'residual.wav')])
@pytest.mark.parametrize('in_place', [False, True])
def test_progress_cannot_substitute_valid_stereo_wave(tmp_path, monkeypatch, stage, name, in_place):
    from lumen import audio_cache

    m, c, fps = _case(tmp_path, _calibration(1600))
    cache = tmp_path/'cache'
    touched = []
    if in_place:
        # Model a filesystem where metadata does not reveal a same-size edit.
        # The two digest checks must catch this independently.
        def coarse(a, b):
            def fields(s):
                return (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns)
            return fields(a) == fields(b)
        monkeypatch.setattr(audio_cache, 'same_file_state', coarse)
        monkeypatch.setattr(audio_cache, 'path_matches_descriptor', coarse)

    def tamper(progress):
        if progress != stage:
            return
        path, = cache.glob('.voice-*/' + name)
        before = path.stat()
        payload = bytearray(path.read_bytes())
        # One finite sample change that preserves all headers and durations.
        payload[-8:-4] = np.asarray([.375], dtype='<f4').tobytes()
        assert path.read_bytes() != payload
        if in_place:
            path.write_bytes(payload)
        else:
            other = tmp_path/'unrelated.wav'
            other.write_bytes(payload)
            other.replace(path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_size == before.st_size
        assert path.stat().st_mtime_ns == before.st_mtime_ns
        assert (path.stat().st_ino == before.st_ino) == in_place
        touched.append((path, payload))

    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m, c, fps, cache, 'spectral_vocal', progress=tamper)
    (path, payload), = touched
    assert not list(cache.glob('*.wav'))
    if not in_place:
        assert path.read_bytes() == payload


def test_callback_digest_is_checked_even_when_metadata_is_unchanged(tmp_path, monkeypatch):
    # Neither file identity nor timestamps signal this simulated coarse-clock
    # edit. The local handoff must remain safe without an outer cache lease.
    from lumen import audio_cache
    data = _calibration(1600)
    path = _write(tmp_path/'staged.wav', data)
    stamp = stems.local_stamp(path)
    before = path.read_bytes()
    monkeypatch.setattr(audio_cache, 'same_file_state', os.path.samestat)
    monkeypatch.setattr(audio_cache, 'path_matches_descriptor', os.path.samestat)

    def rewrite(_):
        after = bytearray(before)
        after[-8:-4] = np.asarray([.375], dtype='<f4').tobytes()
        path.write_bytes(after)
        os.utime(path, ns=(stamp.info.st_atime_ns, stamp.info.st_mtime_ns))
        assert path.stat().st_size == len(before) and before != after
        stamp.check()

    with pytest.raises(AudioImportError):
        stems._progress(rewrite, .9, [stamp], None)
