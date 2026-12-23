"""A single, anonymous Douyin music-detail lookup for an explicit link import."""
from __future__ import annotations

import json
import os
import re
import sys
from urllib.parse import urlsplit

from . import media_process
from .audio_links import AudioImportError, normalize_link


_HOSTS = {'v.douyin.com','www.douyin.com','douyin.com','www.iesdouyin.com'}
_CDNS = ('douyinstatic.com','douyincdn.com','douyin.com')
_ID = re.compile(r'[0-9]{10,22}')
_PATH = re.compile(r'/(?:share/)?music/([0-9]{10,22})/?')
_UNAVAILABLE = 'Douyin did not provide a public audio file. Use an available public link or import a local file.'
_RESTRICTED = 'This Douyin track requires permission or does not allow downloads.'
_BROWSER_UNAVAILABLE = 'Douyin public-link lookup requires the optional QtWebEngine module. Download the audio locally and import the file.'


def is_share(url: str) -> bool:
    try:
        parts=urlsplit(normalize_link(url))
        return parts.scheme=='https' and parts.hostname in _HOSTS and parts.port in (None,443)
    except ValueError:
        return False


def music_id(url: str) -> str | None:
    if not is_share(url):
        return None
    match=_PATH.fullmatch(urlsplit(url).path)
    return match.group(1) if match else None


def _audio_urls(values):
    if not isinstance(values,list):
        return []
    matches=[]
    for value in values[:6]:
        if not isinstance(value,str):
            continue
        try:
            url=normalize_link(value)
            dest=urlsplit(url)
            if (dest.scheme=='https' and dest.port in (None,443) and
                    any(dest.hostname.endswith('.'+suffix) for suffix in _CDNS)
                    and not dest.path.lower().endswith(('.m3u8','.mpd','.html'))
                    and url not in matches):
                matches.append(url)
        except (ValueError,UnicodeError):
            continue
    return matches[:3]


def public_track(item, identity):
    """Use a matching public track only. Never substitute a related video."""
    if not isinstance(identity,str) or not _ID.fullmatch(identity) or not isinstance(item,dict):
        return None
    if (item.get('id_str') or item.get('mid')) != identity:
        return None
    if item.get('mid') not in (None, identity):
        return None
    if (any(type(item.get(k)) is not int for k in ('status','music_status','prevent_item_download_status'))
            or item.get('status') != 1 or item.get('music_status') != 1
            or item.get('prevent_download') is not False or item.get('is_restricted') is not False
            or item.get('is_audio_url_with_cookie') is not False
            or item.get('prevent_item_download_status') != 0 or item.get('mute_share')
            or item.get('is_video_self_see') or item.get('offline_desc')):
        raise AudioImportError(_RESTRICTED)
    duration = item.get('duration')
    if type(duration) not in (int,float) or not 0<duration<=86400:
        return None
    preview=item.get('audition_duration')
    if preview is not None and (type(preview) not in (int,float) or preview!=duration):
        raise AudioImportError(_RESTRICTED)
    urls=_audio_urls(item.get('urls'))
    if not urls:
        return None
    def label(key):
        value=item.get(key)
        return value.strip()[:80] if isinstance(value,str) and '://' not in value else ''
    return label('title'),label('author'),duration,urls


def lookup(identity: str, check_cancel):
    if not isinstance(identity,str) or not _ID.fullmatch(identity):
        raise AudioImportError('Invalid audio link.')
    check_cancel()
    # Only the numeric public ID reaches the command line. Signed addresses
    # travel over a short-lived anonymous pipe, never a file or a log.
    command=([sys.executable,'--lumen-public-music'] if getattr(sys,'frozen',False)
             else [sys.executable,'-B','-m','lumen.audio_music_worker'])
    env=os.environ.copy()
    for key in ('QTWEBENGINE_REMOTE_DEBUGGING','QTWEBENGINE_CHROMIUM_FLAGS',
                'QTWEBENGINE_DISABLE_SANDBOX','QTWEBENGINEPROCESS_PATH'):
        env.pop(key,None)
    try:
        reply=media_process.run_cancellable([*command,identity],timeout=48,check_cancel=check_cancel,
                                            stdout=media_process.PIPE,stderr=media_process.DEVNULL,env=env)
        if reply.returncode==3:
            raise AudioImportError(_RESTRICTED)
        if reply.returncode==4:
            raise AudioImportError(_BROWSER_UNAVAILABLE)
        if reply.returncode or not reply.stdout or len(reply.stdout)>65536:
            raise AudioImportError(_UNAVAILABLE)
        track=public_track(json.loads(reply.stdout),identity)
        if track is None:
            raise AudioImportError(_UNAVAILABLE)
        return track
    except AudioImportError:
        raise
    except (OSError,ValueError,media_process.SubprocessError):
        check_cancel()
        raise AudioImportError(_UNAVAILABLE) from None
