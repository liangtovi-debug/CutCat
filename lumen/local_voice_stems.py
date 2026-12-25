"""Selected source stream extraction and local audio splitting before the mixer."""
from __future__ import annotations

import os
from pathlib import Path
import re
import struct
import sys

from . import media_process
from .audio_cache import (
    AudioCache, claim_output, expect_output, file_digest, open_checked,
    report_progress, snapshot_file, staged_writer,
)
from .audio_media_import import AudioImportError, _check_cancel, _INPUT_FLAGS
from .audio_timing import compile_audio_timing, ensure_retime_audio_capability, SAMPLE_RATE
from .media import ffmpeg_binary, probe


_CHANGED = 'Selected audio, model or executable changed. Select it again.'
_INVALID = 'Local audio processing returned invalid samples or timing.'
_FAILED = 'Local audio processing failed. Check the backend, model and file format.'
_MIB = 1024 ** 2
_MAX_SAMPLES = SAMPLE_RATE * 600
_WAV_FLAGS = ('-protocol_whitelist', 'file', '-format_whitelist', 'wav')
_FLOAT = ('-ar', str(SAMPLE_RATE), '-ac', '2', '-map_metadata', '-1', '-c:a', 'pcm_f32le')


def local_stamp(path):
    """Take a cheap local identity at selection time, never auto-discover a backend."""
    if not path:
        raise AudioImportError('Select a trusted local file.')
    try:
        stamp = snapshot_file(path)
        if sys.platform == 'darwin':
            from PySide6.QtCore import QStorageInfo
            volume = QStorageInfo(str(stamp.path))
            if not volume.isReady() or not bytes(volume.device()).startswith(b'/dev/disk'):
                raise AudioImportError('Select a trusted local file.')
        return stamp
    except AudioImportError:
        raise AudioImportError('Select a trusted local file.') from None


def _selected(path, selected, suffix=None):
    if selected is None or (suffix and selected.path.suffix.lower() != suffix):
        raise AudioImportError('Select a trusted local file.')
    selected.check()
    if local_stamp(path).path != selected.path:
        raise AudioImportError(_CHANGED)
    return selected


def _run(args, folder, cancel, *, timeout=300, stdin=None):
    # Never pass application credentials, Python injection paths or download
    # configuration to the explicitly selected third-party program. Not a sandbox.
    env = None
    if '--repo' in args:
        allowed = {'PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'TMPDIR',
                   'SYSTEMDRIVE', 'COMSPEC', 'LANG', 'LC_ALL', 'PROGRAMFILES',
                   'PROGRAMFILES(X86)', 'COMMONPROGRAMFILES'}
        env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(folder / 'torch'),
                   HOME=str(folder), USERPROFILE=str(folder), PYTHONNOUSERSITE='1',
                   PYTHONUTF8='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    _check_cancel(cancel)
    result = media_process.run_cancellable(args, cwd=folder, timeout=timeout,
        check_cancel=lambda: _check_cancel(cancel), env=env, stdin=stdin or media_process.DEVNULL,
        stdout=media_process.DEVNULL, stderr=media_process.DEVNULL)
    if result.returncode:
        raise AudioImportError(_FAILED)


def _copy_model(model, target, limit, cancel):
    if model.size > limit * _MIB:
        raise AudioImportError('Choose a valid Demucs checkpoint up to 512 MiB.' if limit == 512
                               else 'Choose a valid local RNNoise model up to 16 MiB.')
    with staged_writer(expect_output(target)) as output:
        digest = file_digest(model, cancel, consume=output.write)
    staged = snapshot_file(target)
    if file_digest(staged, cancel) != digest:
        raise AudioImportError(_CHANGED)
    return staged, digest


def _demucs(executable, model, folder, cancel, *, executable_stamp, model_stamp):
    binary = _selected(executable, executable_stamp, '.exe' if os.name == 'nt' else None)
    model = _selected(model, model_stamp, '.th')
    # Demucs LocalRepo indexes selected checkpoints by the original signature.
    # A filename checksum can detect damage. It does not establish trust.
    name = model.path.stem.split('-', 1)[0]
    if not re.fullmatch(r'[a-zA-Z0-9_]{1,80}', name):
        raise AudioImportError('Choose a Demucs checkpoint with its original filename.')
    repo = folder / 'models'
    repo.mkdir()
    staged, digest = _copy_model(model, repo / model.path.name, 512, cancel)
    checksum = re.fullmatch(r'[A-Za-z0-9_]+-([a-fA-F0-9]{8,64})', model.path.stem)
    if checksum and not digest.startswith(checksum.group(1).lower()):
        raise AudioImportError('Model checksum mismatch. Choose an intact checkpoint.')
    for entry in repo.iterdir():
        if entry.name == model.path.name:
            continue
        # exFAT carries macOS metadata in a paired AppleDouble file.
        if sys.platform != 'darwin' or entry.name != '._' + model.path.name:
            raise AudioImportError(_CHANGED)
        with open_checked(snapshot_file(entry)) as metadata:
            if metadata.read(4) != bytes.fromhex('00051607'):
                raise AudioImportError(_CHANGED)
    out = folder / 'out' / name / 'input'
    outputs = ((expect_output(out / 'vocals.wav'), 'vocals'),
               (expect_output(out / 'no_vocals.wav'), 'instrumental'))
    staged.check()
    model.check()
    binary.check()
    _run([str(binary.path), '--repo', str(repo), '-n', name, '--two-stems', 'vocals',
          '--float32', '--shifts', '0', '-d', 'cpu', '-o', 'out', 'input.wav'], folder, cancel, timeout=1800)
    staged.check()
    binary.check()
    model.check()
    for path, _ in outputs:
        if path.exists():
            claim_output(path)
    return outputs


def _wav_data(stream, size):
    """Read only the stereo float WAV subset produced by our tools. Reject
    mismatched RIFF/data sizes before using durations or passing files on.
    """
    header = stream.read(12)
    if header != struct.pack('<4sI4s', b'RIFF', size - 8, b'WAVE'):
        raise AudioImportError(_INVALID)
    rate = None
    for _ in range(32):
        tag, n = struct.unpack('<4sI', stream.read(8))
        if n > size - stream.tell():
            raise AudioImportError(_INVALID)
        if tag == b'fmt ':
            if rate is not None or n not in (16, 18, 40):
                raise AudioImportError(_INVALID)
            fmt = stream.read(n)
            code, channels, rate, bandwidth, align, bits = struct.unpack('<HHIIHH', fmt[:16])
            if code == 0xfffe and len(fmt) == 40:
                # WAVE_FORMAT_EXTENSIBLE with stereo IEEE_FLOAT subformat.
                if (struct.unpack('<HHI', fmt[16:24]) not in ((22, 32, 3), (22, 32, 0))
                        or fmt[24:] != bytes.fromhex('0300000000001000800000aa00389b71')):
                    raise AudioImportError(_INVALID)
            elif code != 3:
                raise AudioImportError(_INVALID)
            if (channels, bandwidth, align, bits) != (2, 8 * rate, 8, 32):
                raise AudioImportError(_INVALID)
        elif tag == b'data':
            if rate and n > 0 and n % 8 == 0 and n + stream.tell() == size:
                return rate, n // 8
            raise AudioImportError(_INVALID)
        else:
            stream.seek(n + n % 2, os.SEEK_CUR)
    raise AudioImportError(_INVALID)


def _samples(stream, count):
    import numpy as np
    data = np.frombuffer(stream.read(count * 8), dtype='<f4')
    if len(data) != 2 * count or not np.isfinite(data).all():
        raise AudioImportError(_INVALID)
    return data.reshape(-1, 2)


def _verify_wave(path, count, cancel, *, model_rate=False):
    stamp = snapshot_file(path)
    if not 44 < stamp.size <= 512 * _MIB or stamp.info.st_nlink != 1:
        raise AudioImportError('Local audio processing returned incomplete stems.')
    with open_checked(stamp) as stream:
        rate, length = _wav_data(stream, stamp.size)
        # Allow at most the floor or ceiling of a single clock conversion.
        if not (rate == SAMPLE_RATE and length == count or
                model_rate and rate == 44100 and abs(length * SAMPLE_RATE - count * rate) < SAMPLE_RATE):
            raise AudioImportError(_INVALID)
        for begin in range(0, length, 65536):
            _check_cancel(cancel)
            _samples(stream, min(65536, length - begin))
    return stamp, rate, length


def _header(count):
    # WAVE_FORMAT_IEEE_FLOAT, stereo 32-bit including the decoded sample count.
    return struct.pack('<4sI4s4sIHHIIHHH4sII4sI', b'RIFF', count * 8 + 50, b'WAVE', b'fmt ',
                       18, 3, 2, SAMPLE_RATE, 8 * SAMPLE_RATE, 8, 32, 0,
                       b'fact', 4, count, b'data', count * 8)


def _spectral_vocal_split(input_stamp, folder, cancel):
    """Estimate a centered frequency band. This is not a voice classifier.

    Independent, hop-aligned blocks have one FFT window of context on both
    sides. Only the true ends are reflected. The residual subtracts the exact
    *stored* estimate, not a second inverse transform. Never clip a stem.
    """
    import numpy as np

    n, hop, block = 2048, 512, 65536
    win = np.hanning(n)
    win_sq = win * win
    frequencies = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    prior = (np.clip((frequencies - 110.) / 90., 0., 1.)
             * np.clip((5200. - frequencies) / 1400., 0., 1.))
    center = expect_output(folder / 'center_band.wav')
    residual = expect_output(folder / 'residual.wav')
    with open_checked(input_stamp) as source, staged_writer(center) as main, staged_writer(residual) as rest:
        _, length = _wav_data(source, input_stamp.size)
        offset = source.tell()
        main.write(_header(length))
        rest.write(_header(length))
        for start in range(0, length, block):
            _check_cancel(cancel)
            stop = min(start + block, length)
            lo, hi = max(start - n, 0), min(stop + n, length)
            source.seek(offset + lo * 8)
            audio = _samples(source, hi - lo)
            audio = np.pad(audio, ((n + lo - start, n + stop - hi), (0, 0)), mode='reflect')
            estimate = np.zeros(len(audio))
            weights = np.zeros(len(audio))
            for pos in range(0, len(audio) - n + 1, hop):
                if pos % (32 * hop) == 0:
                    _check_cancel(cancel)
                region = slice(pos, pos + n)
                left, right = np.fft.rfft(audio[region].T * win)
                mid = .5 * (left + right)
                side = .5 * (left - right)
                power = np.abs(mid) ** 2
                ratio = power / (power + 1.8 * np.abs(side) ** 2 + 1e-7)
                estimate[region] += np.fft.irfft(mid * ratio ** 1.6 * prior, n=n) * win
                weights[region] += win_sq
            part = slice(n, n + stop - start)
            band = (estimate[part] / weights[part]).astype('<f4')[:, None]
            main.write(np.repeat(band, 2, axis=1).tobytes())
            rest.write((audio[part] - band).astype('<f4').tobytes())
    return ((center, 'center_band'), (residual, 'residual'))


def _extract(prefix, stamp, plan, folder, cancel):
    # The data model has no per-stream override. Use the first audio stream
    # even if the container prefers a different language (matches probe).
    flags = list(_INPUT_FLAGS)
    name = '/dev/fd/0'
    if os.name == 'nt':
        name = 'fd:'
        flags[flags.index('-protocol_whitelist') + 1] = 'fd'
    elif sys.platform == 'darwin':
        # Reopening /dev/fd/0 on macOS exFAT can hang inside open(2).
        # A pipe cannot seek to a MOV index. Keep a pinned descriptor, check
        # both identities on exit and pass a seekable path on other local disks.
        from PySide6.QtCore import QStorageInfo
        volume = QStorageInfo(str(stamp.path))
        if not volume.isReady() or not bytes(volume.device()).startswith(b'/dev/disk'):
            raise AudioImportError(_CHANGED)
        if bytes(volume.fileSystemType()).lower() != b'apfs':
            name = str(stamp.path)
    expect_output(folder / 'input.wav')
    with open_checked(stamp) as source:
        _run([*prefix, *flags, '-i', name, '-map', '0:a:0', '-vn',
              '-af', ','.join(plan.filters), *_FLOAT, 'input.wav'],
             folder, cancel, stdin=None if name == str(stamp.path) else source)
        claim_output(folder / 'input.wav')


def _fft_filter(count):
    # At 48 kHz the afftdn path measured 25 ms of lookahead. Flush it
    # *before* processing and strip that delay, never discard the last samples.
    delay = SAMPLE_RATE // 40
    return (f'apad=pad_len={delay},highpass=f=80,afftdn=nr=14:nf=-32,'
            'acompressor=threshold=-20dB:ratio=2.2:attack=8:release=90,'
            f'atrim=start_sample={delay}:end_sample={delay+count},asetpts=N/SR/TB')


def _check_fft_clock(prefix, folder, cancel):
    # Probe the actual binary with non-musical, non-periodic test impulses.
    # Unknown filter delays must not produce a successful, shifted import.
    import numpy as np
    count = 4801
    markers = [0, 2003, count - 1]
    samples = np.zeros((count, 2), dtype='<f4')
    samples[markers] = .75
    with staged_writer(expect_output(folder / 'markers.wav')) as output:
        output.write(_header(count))
        output.write(samples.tobytes())
    path = expect_output(folder / 'measured.wav')
    _run([*prefix, *_WAV_FLAGS, '-i', 'markers.wav', '-af', _fft_filter(count),
          *_FLOAT, str(path)], folder, cancel, timeout=15)
    claim_output(path)
    stamp, _, _ = _verify_wave(path, count, cancel)
    with open_checked(stamp) as stream:
        _wav_data(stream, stamp.size)
        for channel in _samples(stream, count).T:
            if not np.array_equal(np.flatnonzero(channel > .04), markers):
                raise AudioImportError(_INVALID)


def _filtered(prefix, mode, model, count, folder, cancel):
    if mode == 'rnnoise':
        staged, _ = _copy_model(model, folder / 'noise.rnnn', 16, cancel)
        staged.check()
        specs = [('denoised', f'arnndn=model=noise.rnnn,apad,atrim=end_sample={count}')]
    elif mode == 'fft_denoise':
        _check_fft_clock(prefix, folder, cancel)
        specs = [('denoised', _fft_filter(count))]
    else:
        specs = [('mid', 'pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1'),
                 ('side', 'pan=stereo|c0=0.5*c0-0.5*c1|c1=0.5*c1-0.5*c0')]
    outputs = []
    for name, filters in specs:
        path = expect_output(folder / (name + '.wav'))
        _run([*prefix, *_WAV_FLAGS, '-i', 'input.wav', '-af', filters,
              *_FLOAT, str(path)], folder, cancel)
        claim_output(path)
        outputs.append((path, name))
    if mode == 'rnnoise':
        staged.check()
    return outputs


def _prepare(outputs, mode, prefix, count, folder, cancel):
    prepared = []
    model_clock = None
    for path, name in outputs:
        stamp, rate, frames = _verify_wave(path, count, cancel, model_rate=mode == 'demucs')
        if model_clock is not None and (rate, frames) != model_clock:
            raise AudioImportError(_INVALID)
        model_clock = rate, frames
        if rate != SAMPLE_RATE:
            normalized = expect_output(folder / (name + '-48k.wav'))
            # Conversion can round by one sample. No general pad-to-duration
            # repair for missing backend output, truncated WAVs or wrong rates.
            _run([*prefix, *_WAV_FLAGS, '-i', str(path), '-af',
                  f'aresample=48000,apad=pad_len=1,atrim=end_sample={count}',
                  *_FLOAT, str(normalized)], folder, cancel)
            claim_output(normalized)
            stamp.check()
            stamp, _, _ = _verify_wave(normalized, count, cancel)
        _check_cancel(cancel)
        result = probe(stamp.path)
        stamp.check()
        if result.has_video or not result.has_audio or abs(result.duration - count / SAMPLE_RATE) > 1e-6:
            raise AudioImportError(_INVALID)
        prepared.append((result, stamp, name))
    return prepared


def _progress(progress, value, stamps, cancel):
    # Invoking arbitrary client code is a boundary. Check both identity and
    # full contents, even on filesystems with coarse or restorable timestamps.
    _check_cancel(cancel)
    if progress is None:
        return
    sealed = [(stamp, file_digest(stamp, cancel)) for stamp in stamps]
    report_progress(progress, value)
    _check_cancel(cancel)
    for stamp, digest in sealed:
        stamp.check()
        if file_digest(stamp, cancel) != digest:
            raise AudioImportError(_CHANGED)


def process_clip_audio(media, clip, fps, cache, mode, *, model=None, executable=None, cancel=None,
                       progress=None, source_stamp=None, model_stamp=None, executable_stamp=None):
    """Process the first audio stream at clip speed, before gain/effects.

    The UI binds each selected path to a stamp before asking for confirmation.
    External models and executables are never selected implicitly.
    """
    _check_cancel(cancel)
    if mode not in ('demucs', 'rnnoise', 'mid_side', 'spectral_vocal', 'fft_denoise'):
        raise AudioImportError('Unknown audio processing mode.')
    if clip.media_id != media.id or not media.has_audio or not clip.source_audio_enabled or media.compound_id:
        raise AudioImportError('Choose a clip with local source audio.')
    plan = compile_audio_timing(clip, fps, media.audio_offset)
    count = plan.sample_count
    if plan.silent or not 0 < count <= _MAX_SAMPLES:
        raise AudioImportError('Choose an audible clip up to ten minutes long.')
    source = _selected(media.path, source_stamp or local_stamp(media.path))
    sources = [source]
    cache = AudioCache(cache, cancel)
    if mode in ('demucs', 'rnnoise'):
        sources.append(_selected(model, model_stamp, '.th' if mode == 'demucs' else '.rnnn'))
    if mode == 'demucs':
        sources.append(_selected(executable, executable_stamp, '.exe' if os.name == 'nt' else None))
    # Plan for input, all output files, optional 44.1 kHz originals, and
    # verified cache copies. The cache rechecks space before publication.
    copies = 7 if mode == 'demucs' else 3 if mode in ('rnnoise', 'fft_denoise') else 5
    cache.require_space(copies * 8 * count + _MIB + (sources[1].size if len(sources) > 1 else 0))
    prefix = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-n', '-xerror']
    try:
        if clip.speed != 1:
            ensure_retime_audio_capability(prefix[0])
        with cache.staging('.voice-') as folder:
            _extract(prefix, source, plan, folder, cancel)
            staged, _, _ = _verify_wave(folder / 'input.wav', count, cancel)
            _progress(progress, .15, [staged, *sources[1:]], cancel)
            for item in (*sources, staged):
                item.check()
            if mode == 'demucs':
                outputs = _demucs(executable, model, folder, cancel, executable_stamp=executable_stamp,
                                  model_stamp=model_stamp)
            elif mode == 'spectral_vocal':
                outputs = _spectral_vocal_split(staged, folder, cancel)
            else:
                outputs = _filtered(prefix, mode, model_stamp, count, folder, cancel)
            staged.check()
            _check_cancel(cancel)
            prepared = _prepare(outputs, mode, prefix, count, folder, cancel)
            _progress(progress, .9, [stamp for _, stamp, _ in prepared], cancel)
            for result, _, name in prepared:
                result.name = f'{Path(media.name).stem} · {name}'
            entries = [(stamp, name + '.wav') for _, stamp, name in prepared]
            paths = cache.publish_group(entries, sources=sources, progress=progress)
            for (result, _, _), path in zip(prepared, paths, strict=True):
                result.path = str(path)
            return [result for result, _, _ in prepared]
    except AudioImportError:
        raise
    except (OSError, ValueError, struct.error, media_process.SubprocessError) as exc:
        raise AudioImportError(_FAILED) from exc
