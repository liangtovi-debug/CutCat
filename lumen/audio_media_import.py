"""External audio-library imports.

The regular Media Bin import intentionally accepts local files only.  Audio
library imports have a separate, explicit path so a user can choose an audio
file, provide a direct HTTP(S) media URL, or select a video and extract its
first audio stream.  Every result is probed before it is returned to the UI.
"""
from __future__ import annotations

import hashlib
import mimetypes
import os
from pathlib import Path
import re
import uuid
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

from . import media_process as subprocess
from .media import ffmpeg_binary, probe


MAX_DOWNLOAD_BYTES = 768 * 1024 * 1024
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_AUDIO_EXTENSIONS = frozenset({'.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.aif', '.aiff', '.wma'})
_VIDEO_EXTENSIONS = frozenset({'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.ts', '.m2ts', '.mts', '.flv', '.wmv', '.mxf', '.mpg', '.mpeg', '.3gp'})


class AudioImportError(ValueError):
    pass


def is_media_url(value: str) -> bool:
    return isinstance(value, str) and bool(_URL_RE.match(value.strip()))


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise AudioImportError('Audio import cancelled.')


def _safe_name(value: str, fallback: str) -> str:
    value = unquote(str(value or '')).strip().replace('\\', '/').rsplit('/', 1)[-1]
    value = re.sub(r'[^A-Za-z0-9._()\-\u4e00-\u9fff ]+', '_', value).strip(' .')
    return value[:160] or fallback


def _url_name(url: str, content_type: str = '') -> str:
    path_name = Path(urlsplit(url).path).name
    name = _safe_name(path_name, '')
    if Path(name).suffix.lower() in _AUDIO_EXTENSIONS | _VIDEO_EXTENSIONS:
        return name
    ext = mimetypes.guess_extension((content_type or '').split(';', 1)[0].strip().lower()) or '.bin'
    if ext == '.oga':
        ext = '.ogg'
    return (Path(name).stem if name else 'external-audio') + ext


def _download(url: str, cache_dir: Path, cancel, progress) -> Path:
    if not is_media_url(url):
        raise AudioImportError('Audio URL must use HTTP or HTTPS.')
    parsed = urlsplit(url.strip())
    if parsed.username or parsed.password:
        raise AudioImportError('Audio URL credentials are not supported.')
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.strip().encode('utf-8')).hexdigest()[:20]
    temp = cache_dir / f'.{key}-{uuid.uuid4().hex}.part'
    _check_cancel(cancel)
    request = Request(url.strip(), headers={'User-Agent': 'CutCat-Studio/1 audio-import'})
    try:
        with urlopen(request, timeout=45) as response:
            content_type = str(response.headers.get('Content-Type', ''))
            declared = response.headers.get('Content-Length')
            try:
                expected = int(declared) if declared else 0
            except (TypeError, ValueError):
                expected = 0
            if expected > MAX_DOWNLOAD_BYTES:
                raise AudioImportError('The linked media is larger than the 768 MiB import limit.')
            name = _url_name(url, content_type)
            target = cache_dir / f'{key}-{name}'
            total = 0
            with temp.open('wb') as output:
                while True:
                    _check_cancel(cancel)
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise AudioImportError('The linked media is larger than the 768 MiB import limit.')
                    output.write(chunk)
                    if progress:
                        progress(min(0.8, total / expected * 0.8) if expected else 0.05)
        _check_cancel(cancel)
        os.replace(temp, target)
        return target
    except AudioImportError:
        raise
    except Exception as exc:
        raise AudioImportError(f'Could not download linked media: {exc}') from exc
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def _extract_audio(source: Path, cache_dir: Path, cancel, progress) -> Path:
    target = cache_dir / f'{source.stem}-audio-{uuid.uuid4().hex[:10]}.wav'
    command = [ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin', '-y',
               '-i', str(source), '-map', '0:a:0', '-vn', '-ac', '2', '-ar', '48000',
               '-c:a', 'pcm_s16le', str(target)]
    def check():
        _check_cancel(cancel)
    result = subprocess.run_cancellable(command, check_cancel=check, timeout=300,
                                        capture_output=True)
    _check_cancel(cancel)
    if result.returncode or not target.is_file() or target.stat().st_size <= 44:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        error = (result.stderr or b'').decode('utf-8', errors='replace').strip()
        raise AudioImportError(f'Could not extract an audio stream{": " + error[-240:] if error else "."}')
    if progress:
        progress(0.9)
    return target


def prepare_audio_media(source: str | os.PathLike, cache_dir: str | os.PathLike, cancel=None, progress=None):
    """Download/copy a source, extract video audio when needed, and probe it.

    Returns ``(media, source_kind)`` where source_kind is ``local-audio``,
    ``url-audio`` or ``video-extracted``.  The returned Media always has an
    audio-only path, which makes it safe to drop directly onto an audio track.
    """
    raw = os.fspath(source)
    path = _download(raw, Path(cache_dir), cancel, progress) if is_media_url(raw) else Path(raw).expanduser().resolve(strict=True)
    _check_cancel(cancel)
    media = probe(path)
    if not media.has_audio:
        raise AudioImportError('The selected media has no audio stream.')
    kind = 'url-audio' if is_media_url(raw) else 'local-audio'
    if media.has_video:
        path = _extract_audio(path, Path(cache_dir), cancel, progress)
        media = probe(path)
        kind = 'video-extracted'
    media.path = str(path)
    media.name = Path(path).name
    media.width = 0
    media.height = 0
    media.has_video = False
    media.has_audio = True
    media.compound_id = ''
    if progress:
        progress(1.0)
    return media, kind
