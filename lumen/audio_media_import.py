"""External audio-library imports.

The regular Media Bin import intentionally accepts local files only.  Audio
library imports have a separate, explicit path so a user can choose an audio
file, provide an HTTP(S) file or a supported share page, or extract a video's
first audio stream. Every result is probed before it is returned to the UI.
"""
from __future__ import annotations

import errno
import hashlib
from http.client import HTTPException, IncompleteRead, InvalidURL, RemoteDisconnected
from http.cookiejar import CookieJar, DefaultCookiePolicy
import socket
import ssl
from urllib.error import HTTPError, URLError
import json
import mimetypes
import time
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from uuid import uuid4
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, Request, build_opener

from . import media_process as subprocess
from .media import ffmpeg_binary, ffprobe_binary, probe
from .audio_cache import (
    CHANGED, AudioCache, claim_output, expect_output, file_digest, make_candidate_dir,
    report_progress, retain_local, snapshot_file, staged_writer,
)
from .audio_links import (
    AudioImportError, LinkHTTPHandler, LinkHTTPSHandler, check_destination,
    is_media_url, normalize_link, pasted_link,
)


MAX_DOWNLOAD_BYTES = 768 * 1024 * 1024
_AUDIO_EXTENSIONS = frozenset({'.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.aif', '.aiff', '.wma'})
_VIDEO_EXTENSIONS = frozenset({'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.ts', '.m2ts', '.mts', '.flv', '.wmv', '.mxf', '.mpg', '.mpeg', '.3gp'})


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise AudioImportError('Audio import cancelled.')


def _safe_name(value: str, fallback: str) -> str:
    value = unquote(str(value or '')).strip().replace('\\', '/').rsplit('/', 1)[-1]
    value = re.sub(r'[^A-Za-z0-9._()\-\u4e00-\u9fff ]+', '_', value).strip(' .')
    return value[:160].encode('utf-8')[:200].decode('utf-8', errors='ignore').rstrip(' .') or fallback


def _url_name(url: str, content_type: str = '') -> str:
    path_name = Path(urlsplit(url).path).name
    name = _safe_name(path_name, '')
    if Path(name).suffix.lower() in _AUDIO_EXTENSIONS | _VIDEO_EXTENSIONS:
        return name
    mime = (content_type or '').split(';', 1)[0].strip().lower()
    # macOS may only register audio/x-wav. This is a filename hint;
    # publication still requires probing the actual local media.
    ext = '.wav' if mime in ('audio/wav', 'audio/x-wav') else mimetypes.guess_extension(mime) or '.bin'
    if ext == '.oga':
        ext = '.ogg'
    if ext not in _AUDIO_EXTENSIONS | _VIDEO_EXTENSIONS:
        ext = '.bin'
    return (Path(name).stem if name else 'external-audio') + ext


def _check_link(url: str):
    normalize_link(url)


class _MediaRedirect(HTTPRedirectHandler):
    max_redirections = 6
    max_repeats = 2

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            target = normalize_link(newurl)
            check_destination(req.full_url, target)
            return super().redirect_request(req, fp, code, msg, headers, target)
        except Exception:
            fp.close()
            raise


def _download_error(exc):
    """Classify network errors without leaking the address, query or server reply."""
    if isinstance(exc, HTTPError):
        code = exc.code
        exc.close()
        if code in (401, 403, 451):
            message = 'Access denied (HTTP {status}). Use a public media link or import the downloaded file.'
        elif code in (404, 410):
            message = 'Link unavailable or expired (HTTP {status}). Copy a fresh link.'
        elif code == 429:
            message = 'The media site is rate limiting requests (HTTP {status}). Try again later.'
        elif code == 407:
            message = 'The network proxy requires authentication (HTTP {status}). Check the system proxy.'
        elif 300 <= code < 400:
            message = 'The media site redirected the request too many times (HTTP {status}).'
        else:
            message = 'The media server returned HTTP {status}. Try again or import a local file.'
        return AudioImportError(message, status=code)
    reason = exc.reason if isinstance(exc, URLError) else exc
    if isinstance(reason, ssl.SSLCertVerificationError):
        return AudioImportError('The media site certificate could not be verified. Check the system clock and certificate.')
    if isinstance(reason, ssl.SSLError):
        return AudioImportError('A secure connection to the media site could not be established.')
    if isinstance(reason, socket.gaierror):
        return AudioImportError('Could not resolve the media host. Check the address or DNS.')
    if isinstance(reason, TimeoutError):
        return AudioImportError('Media download timed out. Try again or import a local file.')
    if isinstance(reason, (IncompleteRead, ConnectionResetError, RemoteDisconnected)):
        return AudioImportError('Linked media download was incomplete.')
    if isinstance(reason, (InvalidURL, UnicodeError)):
        return AudioImportError('Invalid audio link.')
    if isinstance(reason, OSError) and reason.errno in (errno.EACCES, errno.ENOSPC, errno.EROFS, errno.ENAMETOOLONG):
        return AudioImportError('Cannot save the audio file. Check available disk space and cache permissions.')
    if isinstance(reason, (OSError, URLError)) or isinstance(exc, URLError):
        return AudioImportError('Could not connect to the media site. Check the network or system proxy.')
    return AudioImportError('Could not download the linked media.')


_PAGE_LIMIT = 2 * 1024 * 1024
_PLAYLIST_TYPES = {'application/vnd.apple.mpegurl', 'application/x-mpegurl',
                   'audio/mpegurl', 'audio/x-mpegurl', 'application/dash+xml'}


def _read_response(response, target, budget, cancel, progress):
    """Bound cumulative bytes, including failed candidates from the same page."""
    content_type = str(response.headers.get('Content-Type', '')).partition(';')[0].strip().lower()
    if content_type in _PLAYLIST_TYPES:
        raise AudioImportError('Streaming playlists cannot be imported. Choose an audio or video file.')
    if content_type in ('application/json','application/xml','application/problem+json'):
        raise AudioImportError('Please paste a direct audio or video file link.')
    try:
        expected = int(response.headers.get('Content-Length') or 0)
        if expected < 0:
            raise ValueError
    except ValueError:
        raise AudioImportError('Linked media download was incomplete.') from None
    if expected > budget['bytes']:
        raise AudioImportError('The linked media is larger than the 768 MiB import limit.')
    read = getattr(response,'read1',None) or response.read
    total = 0
    page = content_type in ('text/html','application/xhtml+xml')
    storage = AudioCache(target.parent, cancel)
    storage.require_space(min(expected, _PAGE_LIMIT) if page else expected)
    payload = hashlib.sha256()
    with staged_writer(expect_output(target)) as output:
        owner = None
        while True:
            _check_cancel(cancel)
            if time.monotonic() >= budget['deadline']:
                raise TimeoutError
            amount = min(256*1024, budget['bytes']+1)
            if page:
                amount = min(amount, _PAGE_LIMIT-total)
                if amount <= 0:
                    break
            chunk = read(amount)
            if not chunk:
                break
            if len(chunk) > budget['bytes']:
                raise AudioImportError('The linked media is larger than the 768 MiB import limit.')
            budget['bytes'] -= len(chunk)
            if total == 0:
                head = chunk.lstrip(b'\xef\xbb\xbf \r\n\t').lower()
                if head.startswith(b'#extm3u'):
                    raise AudioImportError('Streaming playlists cannot be imported. Choose an audio or video file.')
                page = page or head.startswith((b'<!doctype html', b'<html', b'<head', b'<audio', b'<video'))
                if not page and content_type.startswith('text/'):
                    raise AudioImportError('Please paste a direct audio or video file link.')
            total += len(chunk)
            storage.require_space(len(chunk))
            output.write(chunk)
            if owner is None:
                # exFAT can replace a provisional inode at first allocation.
                # Compare the *same* open writer to its name after the flush.
                output.flush()
                os.fsync(output.fileno())
                owner = os.fstat(output.fileno())
                if not os.path.samestat(owner, target.lstat()):
                    raise AudioImportError(CHANGED)
            payload.update(chunk)
            if progress and expected and not page:
                report_progress(progress, min(.8, total/expected*.8))
        _check_cancel(cancel)
    if not total or (expected and total != expected and not (page and total==_PAGE_LIMIT)):
        raise AudioImportError('Linked media download was incomplete.')
    stamp = snapshot_file(target)
    if not os.path.samestat(owner, stamp.info) or file_digest(stamp, cancel) != payload.hexdigest():
        raise AudioImportError(CHANGED)
    return page


def _fetch(url, staging, budget, cancel, progress, *, page_url=None):
    _check_cancel(cancel)
    request = Request(url, headers={'User-Agent':'CutCat-Studio/1 audio-import',
                                    'Accept':'audio/*,video/*,application/octet-stream,text/html;q=0.8,*/*;q=0.5',
                                    'Accept-Encoding':'identity'})
    if page_url is not None:
        check_destination(page_url,url)
    remaining = budget['deadline']-time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    with budget['opener'].open(request, timeout=min(15,remaining)) as response:
        _check_cancel(cancel)
        final_url = response.geturl() if hasattr(response,'geturl') else url
        mime = str(response.headers.get('Content-Type', ''))
        # Never derive the project label from a redirected URL or signed CDN path.
        name = _url_name(url, mime)
        if page_url is not None:
            name = 'external-audio' + Path(name).suffix
        path = staging / ('linked-' + name)
        is_page = _read_response(response,path,budget,cancel,progress)
        if not is_page:
            return path, None, None
        if page_url is not None:
            raise AudioImportError('This page does not expose a public media file. Import the downloaded file instead.')
        html = path.read_bytes().decode('utf-8-sig',errors='replace')
        return None, html, final_url


def _download(url: str, staging: Path, cancel, progress) -> tuple[Path, str]:
    url = normalize_link(url)
    _check_cancel(cancel)
    from .audio_page import media_candidates
    from . import audio_douyin
    try:
        # Keep site-managed redirect sessions for this import only.
        cookies = CookieJar(DefaultCookiePolicy(strict_ns_domain=DefaultCookiePolicy.DomainStrict))
        budget = {'bytes':MAX_DOWNLOAD_BYTES,'deadline':time.monotonic()+300,
                  'opener':build_opener(_MediaRedirect(), HTTPCookieProcessor(cookies),
                                        LinkHTTPHandler(url),LinkHTTPSHandler(url))}
        identity = audio_douyin.music_id(url)
        page_url = url
        if not identity:
            path,html,page_url = _fetch(url,staging,budget,cancel,progress)
            if path is not None:
                return path, path.name
            if audio_douyin.is_share(url):
                identity = audio_douyin.music_id(page_url)
        _check_cancel(cancel)
        if identity:
            if progress:
                report_progress(progress, .05)
            title,author,duration,candidates = audio_douyin.lookup(identity,lambda:_check_cancel(cancel))
            if progress:
                report_progress(progress, .25)
            # Reopen the public CDN file without the page session.
            cookies.clear()
        else:
            candidates = media_candidates(html,page_url)
        failure = None
        for candidate in candidates:
            _check_cancel(cancel)
            try:
                # Keep each candidate private until the outer staging context
                # closes. The display label never authorizes a filesystem move.
                tmp = staging / ('candidate-' + uuid4().hex)
                make_candidate_dir(tmp)
                report = progress
                if identity and progress:
                    report = lambda value: progress(.25+value*.6875)
                path, _, _ = _fetch(normalize_link(candidate), tmp, budget, cancel, report,
                                    page_url=page_url)
                original = snapshot_file(path)
                video = _contains_video(path, cancel)
                if identity:
                    if video or abs(probe(path).duration-duration)>1.5:
                        raise AudioImportError('The audio file does not match the selected track.')
                    label = _safe_name(' - '.join(v for v in (title,author) if v),'Douyin')[:92]
                    original.check()
                    return path, label + path.suffix
                original.check()
                return path, path.name
            except AudioImportError as error:
                _check_cancel(cancel)
                failure = error
            except (OSError,HTTPException,URLError,UnicodeError) as error:
                failure = _download_error(error)
            if time.monotonic() >= budget['deadline'] or not budget['bytes']:
                break
        if failure is not None:
            raise failure
        raise AudioImportError('This page does not expose a public media file. Import the downloaded file instead.')
    except AudioImportError:
        raise
    except Exception as error:
        _check_cancel(cancel)
        raise _download_error(error) from None


# No playlists, script demuxers or further network reads from downloaded data.
_FORMATS = 'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,asf,mxf,wav,mp3,aac,flac,ogg,aiff,ac3,eac3,wv,ape'
_INPUT_FLAGS = ['-protocol_whitelist', 'file', '-format_whitelist', _FORMATS]


def _contains_video(path, cancel):
    # Audio import must work even when the video transfer function is not
    # supported by the SDR grading pipeline (Log, HDR or an unknown camera).
    result = subprocess.run_cancellable(
        [ffprobe_binary(), '-v', 'error', *_INPUT_FLAGS,
         '-show_entries', 'stream=codec_type:stream_disposition=attached_pic',
         '-of', 'json', str(path)], check_cancel=lambda: _check_cancel(cancel),
        timeout=30, capture_output=True)
    if result.returncode:
        raise AudioImportError('Unsupported or damaged audio or video file.')
    streams = json.loads(result.stdout).get('streams', [])
    if not any(s.get('codec_type') == 'audio' for s in streams):
        raise AudioImportError('The selected media has no audio stream.')
    return any(s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')
               for s in streams)


def _extract_audio(source: Path, staging: Path, cancel, progress) -> Path:
    target = expect_output(staging / 'extracted.wav')
    storage = AudioCache(staging, cancel)
    # Reserve room for both the staged PCM and its exclusive copy. FFmpeg
    # can exit successfully at -fs; never promote a limit-truncated file.
    limit = storage.require_space(2 * 1024**2) // 2
    command = [ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin', '-n', '-xerror',
               *_INPUT_FLAGS, '-i', str(source), '-map', '0:a:0', '-vn', '-ac', '2', '-ar', '48000',
               '-map_metadata', '-1', '-c:a', 'pcm_s16le', '-rf64', 'auto', '-fs', str(limit), str(target)]
    result = subprocess.run_cancellable(command, check_cancel=lambda: storage.require_space(0),
                                        timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not result.returncode and target.exists():
        claim_output(target)
    if result.returncode or not target.is_file() or target.stat().st_size <= 44:
        raise AudioImportError('Could not extract the audio stream.')
    if target.stat().st_size >= limit - 65536:
        from .audio_cache import SPACE
        raise AudioImportError(SPACE)
    if progress:
        staged = snapshot_file(target)
        expected = file_digest(staged, cancel)
        report_progress(progress, .9)
        if file_digest(staged, cancel) != expected:
            raise AudioImportError(CHANGED)
    return target


def _publish(path, cache, name, cancel):
    (published,) = AudioCache(cache, cancel).publish_group([(snapshot_file(path), name)])
    return published


def prepare_audio_media(source: str | os.PathLike, cache_dir: str | os.PathLike, cancel=None, progress=None):
    """Return verified audio-only Media, retaining local music in place."""
    raw = os.fspath(source)
    linked = is_media_url(raw)
    _check_cancel(cancel)
    if linked:
        raw = pasted_link(raw)
    elif raw.startswith(('\\\\', '//')) or (':' in raw and not re.match(r'^[a-zA-Z]:[/\\]', raw)):
        raise AudioImportError('Import supports local files only, not URLs or network shares.')
    original = None if linked else snapshot_file(raw)
    video = original is not None and _contains_video(original.path, cancel)
    if original is not None:
        original.check()
        if not video:
            media = probe(original.path)
            if progress:
                progress(1.)
            _check_cancel(cancel)
            original.check()
            retain_local(original, cache_dir, cancel)
            return media, 'local-audio'

    cache = AudioCache(cache_dir, cancel)
    with cache.staging('.import-') as staging:
        if linked:
            path, name = _download(raw, staging, cancel, progress)
            download = snapshot_file(path)
            video = _contains_video(path, cancel)
            download.check()
        else:
            path, name = original.path, original.path.name
        if video:
            path = _extract_audio(path, staging, cancel, progress)
            name = _safe_name(Path(name).stem, 'source') + '-audio.wav'
        if linked:
            download.check()
        staged = snapshot_file(path)
        media = probe(path)
        if not media.has_audio or media.has_video:
            raise AudioImportError('Could not extract the audio stream.')
        staged.check()
        published, = cache.publish_group([(staged, name)],
            sources=[original] if original is not None else (), progress=progress)
        media.path = str(published)
        media.name = name
        return media, 'video-extracted' if video else 'url-audio'
