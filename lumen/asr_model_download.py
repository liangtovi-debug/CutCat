from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import threading
import shutil
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

from .asr import ASRError, ASRCancelled, _cancelled
from .asr_builtin import (_MODELS, _RUNTIME, _verified_config, configured_root,
                          packaged_asr_config, ranked_models)

RUNTIME_URL = 'https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.2/whisper-bin-x64.zip'
RUNTIME_SIZE = 8194445
RUNTIME_HASH = '49dcc16de826f20bd53d44f947a1ae49dfa81f86cad67a64d80820cb192d674a'
_MODEL_REPO = 'https://huggingface.co/ggerganov/whisper.cpp/resolve/'


@dataclass(frozen=True)
class Pack:
    name: str
    revision: str
    size: int
    label: str

    @property
    def url(self):
        return f'{_MODEL_REPO}{self.revision}/{self.name}'

    @property
    def target(self):
        return 'managed-v1-' + self.name.removesuffix('.bin')


PACKS = {
    'ggml-base-q5_1.bin': Pack('ggml-base-q5_1.bin', 'f281eb45af861ab5e5297d23694b7d46e090c02c',
                              59707625, 'Lightweight'),
    'ggml-small-q5_1.bin': Pack('ggml-small-q5_1.bin', '0b364b566045a405be7225ee1e415a073e04da77',
                               190085487, 'Balanced'),
}


class InstallCancellation(threading.Event):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._installing = False

    def set(self):
        with self._lock:
            if not self._installing:
                super().set()

    def begin_install(self):
        with self._lock:
            _cancelled(self)
            self._installing = True


def supported():
    return os.name == 'nt' and platform.machine().lower() in {'amd64', 'x86_64'}


def _https_host(url):
    parts = urlsplit(url)
    return (parts.scheme == 'https' and not (parts.username or parts.password)
            and parts.port in (443, None) and (
                parts.hostname in {'github.com', 'release-assets.githubusercontent.com', 'huggingface.co'}
                or parts.hostname in {'cas-bridge.xethub.hf.co', 'cdn-lfs.huggingface.co',
                                      'cdn-lfs-us-1.hf.co', 'cdn-lfs-eu-1.hf.co',
                                      'us.aws.cdn.hf.co', 'us.gcp.cdn.hf.co'}))


class TrustedRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _https_host(newurl):
            raise ASRError('An unexpected download address was blocked.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, target, size, sha, *, cancel, progress, output_stream=None):
    if not _https_host(url):
        raise ASRError('An unexpected download address was blocked.')
    opener = build_opener(TrustedRedirects())
    request = Request(url, headers={'User-Agent': 'CutCat/LocalModels', 'Accept-Encoding': 'identity'})
    done = 0
    digest = hashlib.sha256()
    deadline = time.monotonic() + 20 * 60
    _cancelled(cancel)
    # The library manager owns its staged descriptor through rollback.
    # The Windows pack installer still exclusively creates its own target.
    with (opener.open(request, timeout=15) as source,
          (target.open('xb') if output_stream is None else nullcontext(output_stream)) as output):
        while True:
            _cancelled(cancel)
            if time.monotonic() > deadline:
                raise ASRError('The download took too long. Please try again.')
            block = source.read1(1024 * 1024)
            if not block:
                break
            done += len(block)
            if done > size:
                raise ASRError('The downloaded component did not pass verification.')
            digest.update(block)
            output.write(block)
            progress(done / size)
    _cancelled(cancel)
    if done != size or digest.hexdigest() != sha:
        raise ASRError('The downloaded component did not pass verification.')


def install_recommended(pack, cancel, progress):
    """Install only the pinned local ASR pack, never upload project information."""
    if not supported():
        raise ASRError('Automatic model downloads are currently available on Windows x64.')
    if pack not in PACKS.values():
        raise ASRError('The selected component is not available.')
    _cancelled(cancel)
    root = configured_root()
    # Use exactly the same verification as inference, including a working
    # alternate, instead of forcing another download to satisfy the ranking.
    try:
        packaged_asr_config(cancel)
    except ASRCancelled:
        raise
    except ASRError:
        pass
    else:
        progress(1)
        return False
    target = root / pack.target
    if target.exists() or target.is_symlink():
        raise ASRError('The installed model did not pass verification. Contact support to repair the existing copy.')
    if root.resolve() != root:
        raise ASRError('The local AI folder could not be verified.')
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve(strict=True) != root:
        raise ASRError('The local AI folder could not be verified.')
    if shutil.disk_usage(root).free < pack.size + 32 * 1024**2:
        raise ASRError('Not enough free storage to download the local subtitle model.')
    total = pack.size + RUNTIME_SIZE
    # A delayed Windows scanner must not hide an already published pack
    # or replace an earlier transfer error with a temporary cleanup error.
    with tempfile.TemporaryDirectory(prefix='.download-', dir=root, ignore_cleanup_errors=True) as tempname:
        temp = Path(tempname)
        archive = temp / 'runtime.zip'
        staged = temp / 'verified'
        staged.mkdir()
        fetch(RUNTIME_URL, archive, RUNTIME_SIZE, RUNTIME_HASH, cancel=cancel,
              progress=lambda value: progress(.95 * value * RUNTIME_SIZE / total))
        with ZipFile(archive) as bundle:
            for name in _RUNTIME:
                _cancelled(cancel)
                # Do not unzip any archive path. Publish only the whitelist.
                with bundle.open('Release/' + name) as source, (staged / name).open('xb') as destination:
                    shutil.copyfileobj(source, destination, length=256 * 1024)
        fetch(pack.url, staged / pack.name, pack.size, _MODELS[pack.name], cancel=cancel,
              progress=lambda value: progress(.95 * (RUNTIME_SIZE + value * pack.size) / total))
        _verified_config(staged, pack.name, cancel)
        if isinstance(cancel, InstallCancellation):
            cancel.begin_install()
        else:
            _cancelled(cancel)
        staged.rename(target)  # Windows: no clobber, same-volume publication.
    progress(1)
    return True


def recommended_pack():
    return PACKS[ranked_models()[0]]
