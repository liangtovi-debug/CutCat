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


def process_clip_audio(media, clip, fps, cache, mode, *, model=None, executable=None, cancel=None, progress=None):
    """Process the raw source selection at project speed, before gain and mix.

    Only staged, verified WAV files are promoted to reusable library sources.
    Third-party tools receive a private audio extract, never the source movie.
    """
    _check_cancel(cancel)
    if mode not in ('demucs', 'rnnoise', 'mid_side'):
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
        _run([*prefix, *_INPUT_FLAGS, '-i', str(source), '-map', '0:a:0', '-vn',
              '-map_metadata', '-1', '-af', ','.join(plan.filters),
              '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s24le', 'input.wav'], folder, cancel)
        if progress:
            progress(.15)
        if mode == 'demucs':
            outputs = _demucs(executable, model, folder, cancel)
        else:
            if mode == 'rnnoise':
                weights = _local_file(model, '.rnnn')
                if not 0 < weights.stat().st_size <= 16 * 1024 ** 2:
                    raise AudioImportError('Choose a valid local RNNoise model up to 16 MiB.')
                shutil.copyfile(weights, folder / 'noise.rnnn')
                specs = [('denoised', f'arnndn=model=noise.rnnn,apad,atrim=end_sample={plan.sample_count}')]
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
