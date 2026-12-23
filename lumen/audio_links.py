"""Normalize user-pasted audio links without rewriting signed URL parameters."""
from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import HTTPHandler, HTTPSHandler

_SCHEME = re.compile(r'https?://', re.I)
_DUPLICATE = re.compile(r'^https?://(?=https?://)', re.I)
_INVALID_ESC = re.compile(r'%(?![a-f0-9]{2})', re.I)
_BAD_HOST = re.compile(r'[\s\\%/?#@]')


class AudioImportError(ValueError):
    """A translatable, secret-free message and an optional HTTP status."""
    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


def is_media_url(value: str) -> bool:
    return isinstance(value, str) and bool(_SCHEME.match(value.strip()))


def pasted_link(text: str) -> str:
    """Take one URL from a share message or keep a complete file URL intact."""
    raw = text.strip().strip('\ufeff\u200b').strip()
    if len(raw) > 16384:
        raise AudioImportError('Invalid audio link.')
    raw = _DUPLICATE.sub('', raw, count=1)
    match = _SCHEME.search(raw)
    if not match:
        raise AudioImportError('Audio URL must use HTTP or HTTPS.')
    if re.search(r'\s+https?://', raw[match.end():], re.I):
        raise AudioImportError('Paste one audio or video link at a time.')
    value = raw[match.start():]
    # A standalone URL may contain real spaces in its path. For copied
    # prose the end of the token is a delimiter, not part of a signature.
    # Douyin's copy action appends a user/share code after a whitespace
    # delimiter even when the short link is the first part of the message.
    if match.start() or re.match(r'https?://(?:v|www)\.(?:ies)?douyin\.com/',value,re.I):
        value = re.split(r'[\s\u200b]', value, 1)[0].rstrip("，。；！、》】）>”’\"'")
    else:
        value = re.split(r'[\r\n\u200b]|\s+(?=(?:复制|打开|点击|快来|来自|分享|长按|下载后))',
                         value, 1)[0].rstrip('，。；！、》】”’')
    return normalize_link(value)


def normalize_link(url: str) -> str:
    """Produce an ASCII HTTP request target. Keep existing escapes, + and ordering."""
    if (not is_media_url(url) or len(url) > 8192 or
            any(ord(c) < 32 or ord(c) == 127 for c in url)):
        raise AudioImportError('Invalid audio link.')
    try:
        parts = urlsplit(url.strip())
        if parts.username is not None or parts.password is not None:
            raise AudioImportError('Audio URL credentials are not supported.')
        host = parts.hostname
        if not host or _BAD_HOST.search(host) or parts.port == 0 or parts.netloc.endswith(':'):
            raise ValueError
        if ':' in host:
            host = '[' + str(ipaddress.IPv6Address(host)) + ']'
        else:
            host = host.encode('idna').decode('ascii')
            if _BAD_HOST.search(host) or ':' in host:
                raise ValueError
        if parts.port is not None:
            host += f':{parts.port}'
        def encode(value, safe):
            return quote(_INVALID_ESC.sub('%25', value), safe=safe)
        safe = "/%:@!$&'()*+,;=-._~"
        path = encode(parts.path, safe)
        query = encode(parts.query, safe+'?[]')
        result = urlunsplit((parts.scheme,host,path,query,''))
        if len(result) > 8192:
            raise ValueError
        return result
    except AudioImportError:
        raise
    except (ValueError, UnicodeError):
        raise AudioImportError('Invalid audio link.') from None


def check_destination(source: str, target: str) -> None:
    """Do not let page markup or a redirect select a local service implicitly."""
    old,new = urlsplit(source),urlsplit(target)
    if old.scheme == 'https' and new.scheme != 'https':
        raise AudioImportError('The media link redirected to an insecure connection.')
    if (old.scheme,old.netloc)==(new.scheme,new.netloc):
        return
    if new.port not in (None,80,443):
        raise AudioImportError('The page points to an unsupported media address.')
    records = socket.getaddrinfo(new.hostname,new.port or (443 if new.scheme=='https' else 80),
                                 type=socket.SOCK_STREAM)
    if not records:
        raise AudioImportError('Could not resolve the media host. Check the address or DNS.')
    for *_, address in records:
        _check_peer(address[0])


def _check_peer(value):
    ip = ipaddress.ip_address(value)
    ip = getattr(ip,'ipv4_mapped',None) or ip
    if not ip.is_global or ip.is_multicast or ip.is_reserved:
        raise AudioImportError('The page points to an unsupported media address.')


class _PublicPeer:
    def __init__(self, user_url):
        self.explicit = urlsplit(user_url).netloc
        super().__init__()

    def do_open(self, http_class, req, **options):
        # A redirect can resolve differently on the second DNS lookup.
        # Check the actual peer before sending HTTP headers. A configured
        # system proxy is itself the peer, so keep the URL checks there.
        if (urlsplit(req.full_url).netloc == self.explicit or req.has_proxy()
                or getattr(req,'_tunnel_host',None)):
            return super().do_open(http_class,req,**options)

        def checked_connection(*args,**kwargs):
            connection = http_class(*args,**kwargs)
            connect = connection.connect
            def checked_connect():
                connect()
                try:
                    _check_peer(connection.sock.getpeername()[0])
                except Exception:
                    connection.close()
                    raise
            connection.connect = checked_connect
            return connection

        return super().do_open(checked_connection,req,**options)


class LinkHTTPHandler(_PublicPeer, HTTPHandler):
    pass


class LinkHTTPSHandler(_PublicPeer, HTTPSHandler):
    pass
