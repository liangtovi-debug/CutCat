"""Prepare independent audio assets from an explicitly selected local clip."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

from . import media_process
from .audio_media_import import AudioImportError, _check_cancel, _INPUT_FLAGS, _publish
from .audio_timing import compile_audio_timing, SAMPLE_RATE
from .media import ffmpeg_binary, probe


def _local_file(path, suffix=None):
    raw = os.fspath(path or '')
    if not raw or raw.startswith(('//', '\\\\')) or '://' in raw:
        raise AudioImportError('Select a trusted local file.')
    p = Path(raw).expanduser()
    if p.is_symlink() or not p.is_file() or (suffix and p.suffix.lower() != suffix):
        raise AudioImportError('Select a trusted local file.')
    return p.resolve(strict=True)


def _run(args, folder, cancel, *, timeout=300):
    # Do not pass application credentials, Python injection paths or
    # download configuration to the standalone third-party backend.
    env = None
    if '--repo' in args:
        allowed = {'PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'TMPDIR',
                   'USERPROFILE', 'HOME', 'LOCALAPPDATA', 'APPDATA', 'SYSTEMDRIVE', 'COMSPEC',
                   'LANG', 'LC_ALL', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'COMMONPROGRAMFILES'}
        env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(folder / 'torch'),
                   PYTHONNOUSERSITE='1', PYTHONUTF8='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    result = media_process.run_cancellable(args, cwd=folder, timeout=timeout,
        check_cancel=lambda: _check_cancel(cancel), env=env,
        stdout=media_process.DEVNULL, stderr=media_process.DEVNULL)
    if result.returncode:
        raise AudioImportError('Local audio processing failed. Check the backend, model and file format.')


def _demucs(executable, model, folder, cancel):
    binary = _local_file(executable, '.exe' if os.name == 'nt' else None)
    model = _local_file(model, '.th')
    # LocalRepo indexes single checkpoints by signature (before the checksum).
    # Only provide the selected file. Do not consult a remote bag definition.
    name = model.stem.split('-', 1)[0]
    if not re.fullmatch(r'[a-zA-Z0-9_]{1,80}', name):
        raise AudioImportError('Choose a Demucs checkpoint with its original filename.')
    repo = folder / 'models'
    repo.mkdir()
    if not 0 < model.stat().st_size <= 512 * 1024 ** 2:
        raise AudioImportError('Choose a valid Demucs checkpoint up to 512 MiB.')
    staged = repo / model.name
    shutil.copyfile(model, staged)
    checksum = re.fullmatch(r'[A-Za-z0-9_]+-([a-fA-F0-9]{8,64})', model.stem)
    if checksum:
        with staged.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if not actual.startswith(checksum.group(1).lower()):
            raise AudioImportError('Model checksum mismatch. Choose an intact checkpoint.')
    _run([str(binary), '--repo', str(repo), '-n', name, '--two-stems', 'vocals',
          '--float32', '--shifts', '0', '-d', 'cpu', '-o', 'out', 'input.wav'], folder, cancel, timeout=1800)
    out = folder / 'out' / name / 'input'
    return ((out / 'vocals.wav', 'vocals'), (out / 'no_vocals.wav', 'instrumental'))


def _spectral_vocal_split(input_wav: Path, folder: Path, cancel) -> tuple[tuple[Path, str], ...]:
    """Built-in clean-room STFT center-pan + vocal-band soft Wiener stem separator.

    Separates center-panned vocal energy (180 Hz - 4.2 kHz) from stereo accompaniment
    in float32 using Hann-windowed overlap-add STFT. Always preserves exact sample length
    and sums cleanly back to the input signal without external neural model dependencies.
    """
    import wave
    import numpy as np

    _check_cancel(cancel)
    with wave.open(str(input_wav), 'rb') as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if nch != 2 or sampwidth != 2 or sr <= 0 or nframes == 0:
        raise AudioImportError('Spectral vocal separation requires 16-bit stereo PCM input.')
    samples = np.frombuffer(raw, dtype='<i2').reshape(-1, 2).astype(np.float32) / 32768.0
    n_fft = 2048
    hop = n_fft // 4
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    padded = np.pad(samples, ((pad, pad), (0, 0)), mode='reflect')
    total = padded.shape[0]
    n_hops = max(1, (total - n_fft) // hop + 1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    # Smooth vocal formant frequency prior (150 Hz - 4800 Hz)
    low_pass = np.clip((freqs - 110.0) / 90.0, 0.0, 1.0)
    high_pass = np.clip((5200.0 - freqs) / 1400.0, 0.0, 1.0)
    vocal_prior = (low_pass * high_pass).astype(np.float32)

    out_v = np.zeros((total, 2), dtype=np.float32)
    out_i = np.zeros((total, 2), dtype=np.float32)
    win_acc = np.zeros(total, dtype=np.float32)
    win_sq = win * win
    eps = np.float32(1e-7)

    for idx in range(n_hops):
        if (idx & 63) == 0:
            _check_cancel(cancel)
        s = idx * hop
        frame = padded[s:s + n_fft]
        L = np.fft.rfft(frame[:, 0] * win)
        R = np.fft.rfft(frame[:, 1] * win)
        mid = 0.5 * (L + R)
        side = 0.5 * (L - R)
        mid_p = np.abs(mid) ** 2
        side_p = np.abs(side) ** 2
        # Soft Wiener ratio: center-dominant energy inside vocal band -> vocals
        center_ratio = mid_p / (mid_p + 1.8 * side_p + eps)
        mask_v = np.clip((center_ratio ** 1.6) * vocal_prior, 0.0, 1.0).astype(np.float32)
        v_mono = np.fft.irfft(mid * mask_v, n=n_fft).astype(np.float32) * win
        v_pair = np.stack((v_mono, v_mono), axis=1)
        orig_w = frame * win[:, None]
        out_v[s:s + n_fft] += v_pair
        out_i[s:s + n_fft] += (orig_w - v_pair)
        win_acc[s:s + n_fft] += win_sq

    norm = np.maximum(win_acc, np.float32(1e-6))[:, None]
    vocals = np.clip(out_v[pad:pad + nframes] / norm[pad:pad + nframes], -1.0, 1.0)
    inst = np.clip(out_i[pad:pad + nframes] / norm[pad:pad + nframes], -1.0, 1.0)

    def _write_wav(dest: Path, arr: np.ndarray) -> Path:
        pcm = np.rint(np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2')
        with wave.open(str(dest), 'wb') as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return dest

    return (
        (_write_wav(folder / 'vocals.wav', vocals), 'vocals'),
        (_write_wav(folder / 'instrumental.wav', inst), 'instrumental'),
    )


def process_clip_audio(media, clip, fps, cache, mode, *, model=None, executable=None, cancel=None, progress=None):
    """Process the raw source selection at project speed, before gain and mix.

    Only staged, verified WAV files are promoted to reusable library sources.
    Third-party tools receive a private audio extract, never the source movie.
    """
    _check_cancel(cancel)
    if mode not in ('demucs', 'rnnoise', 'mid_side', 'spectral_vocal', 'fft_denoise'):
        raise AudioImportError('Unknown audio processing mode.')
    if not media.has_audio or not clip.source_audio_enabled or media.compound_id:
        raise AudioImportError('Choose a clip with local source audio.')
    plan = compile_audio_timing(clip, fps, media.audio_offset)
    if plan.silent or plan.sample_count > SAMPLE_RATE * 600:
        raise AudioImportError('Choose an audible clip up to ten minutes long.')
    source = _local_file(media.path)
    root = Path(cache).resolve()
    root.mkdir(exist_ok=True, parents=True)
    prefix = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-n', '-xerror']
    with tempfile.TemporaryDirectory(dir=root, prefix='.voice-') as work:
        folder = Path(work)
        pcm_codec = 'pcm_s16le' if mode == 'spectral_vocal' else 'pcm_s24le'
        _run([*prefix, *_INPUT_FLAGS, '-i', str(source), '-map', '0:a:0', '-vn',
              '-map_metadata', '-1', '-af', ','.join(plan.filters),
              '-ar', '48000', '-ac', '2', '-c:a', pcm_codec, 'input.wav'], folder, cancel)
        if progress:
            progress(.15)
        if mode == 'demucs':
            outputs = _demucs(executable, model, folder, cancel)
        elif mode == 'spectral_vocal':
            outputs = _spectral_vocal_split(folder / 'input.wav', folder, cancel)
        else:
            if mode == 'rnnoise':
                weights = _local_file(model, '.rnnn')
                if not 0 < weights.stat().st_size <= 16 * 1024 ** 2:
                    raise AudioImportError('Choose a valid local RNNoise model up to 16 MiB.')
                shutil.copyfile(weights, folder / 'noise.rnnn')
                specs = [('denoised', f'arnndn=model=noise.rnnn,apad,atrim=end_sample={plan.sample_count}')]
            elif mode == 'fft_denoise':
                specs = [('denoised', f'highpass=f=80,afftdn=nr=14:nf=-32,acompressor=threshold=-20dB:ratio=2.2:attack=8:release=90,apad,atrim=end_sample={plan.sample_count}')]
            else:
                # Mid + side reconstruct the original stereo signal. This
                # is explicitly a channel operation, not a vocal classifier.
                specs = [('mid', 'pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1'),
                         ('side', 'pan=stereo|c0=0.5*c0-0.5*c1|c1=0.5*c1-0.5*c0')]
            outputs = []
            for name, filters in specs:
                path = folder / (name + '.wav')
                _run([*prefix, '-protocol_whitelist', 'file', '-i', 'input.wav',
                      '-af', filters, '-c:a', 'pcm_s24le', str(path)], folder, cancel)
                outputs.append((path, name))
        _check_cancel(cancel)
        if progress:
            progress(.9)
        prepared = []
        for path, name in outputs:
            if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(folder)
                    or path.stat().st_size > 512 * 1024 ** 2):
                raise AudioImportError('Local audio processing returned incomplete stems.')
            result = probe(path)
            if (result.has_video or not result.has_audio
                    or abs(result.duration - plan.sample_count / SAMPLE_RATE) > .03):
                raise AudioImportError('Local audio processing returned incomplete stems.')
            if mode == 'demucs':
                # Restore the exact project sample clock after the backend's
                # model-rate resampling, including fractional-frame selections.
                normalized = folder / (name + '-48k.wav')
                _run([*prefix, '-protocol_whitelist', 'file', '-i', str(path),
                      '-af', f'aresample=48000,apad,atrim=end_sample={plan.sample_count}',
                      '-ac', '2', '-c:a', 'pcm_f32le', str(normalized)], folder, cancel)
                path = normalized
                result = probe(path)
            prepared.append((result, path, name))
        for result, path, name in prepared:
            result.path = str(_publish(path, root, name + '.wav', cancel))
            result.name = f'{Path(media.name).stem} · {name}'
        if progress:
            progress(1.)
        return [result for result, _, _ in prepared]
