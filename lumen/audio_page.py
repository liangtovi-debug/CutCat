"""Bounded extraction of explicit media declarations. No fetch or JavaScript.

Resolve against the caller-supplied page, never a document-controlled <base>.
These syntactic checks cannot establish where a DNS name resolves. The network
layer must check every connection and redirect and probe the returned media.
"""
from __future__ import annotations

from html.parser import HTMLParser
from ipaddress import ip_address, ip_network
import re
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit


_LIMIT = 6
_PAGE_LIMIT = 2 * 1024 * 1024
_URL_LIMIT = 8192
_PORT = {'http': 80, 'https': 443}
_LOCAL = tuple(ip_network(net) for net in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', 'fc00::/7'))
_LOCAL_NAMES = ('localhost', 'local', 'localdomain', 'internal', 'lan', 'home', 'home.arpa', 'corp', 'intranet')
_LABEL = re.compile(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?')
_UNSAFE = re.compile(r'[\x00-\x1f\x7f-\x9f\\]')
_IGNORE = frozenset(('script', 'style', 'noscript', 'iframe', 'template', 'textarea', 'title',
                     'object', 'picture', 'svg', 'math', 'xmp', 'noembed'))
_META = {f'og:{medium}{field}': medium for medium in ('audio', 'video')
         for field in ('', ':url', ':secure_url')}
_META['twitter:player:stream'] = 'stream'
_PLAYLISTS = ('.m3u', '.m3u8', '.mpd', '.pls', '.xspf', '.ism', '.isml')
_AUDIO = ('.mp3', '.aac', '.wav', '.m4a', '.flac', '.opus', '.ogg', '.oga', '.aif', '.aiff', '.wma')


def _host(host):
    """Return a canonical authority host and whether it is local-only."""
    if not host or '%' in host:
        raise ValueError
    if ':' not in host:
        host = host.encode('idna').decode('ascii').lower().removesuffix('.')
    try:
        address = ip_address(host)
    except ValueError:
        labels = host.split('.')
        # Some resolvers accept shortened, integer, octal and hex IPv4
        # spellings that are deliberately rejected by ipaddress.
        if (len(host) > 253 or not all(_LABEL.fullmatch(s) for s in labels)
                or re.fullmatch(r'(?:[0-9]+|0x[0-9a-f]+)', labels[-1])
                or labels[-1] == 'onion'):
            raise ValueError from None
        local = len(labels) == 1 or any(host.endswith('.' + s) or host == s for s in _LOCAL_NAMES)
        return host, local
    if address.version == 6 and (address.ipv4_mapped or address.sixtofour or address.teredo):
        raise ValueError
    local = address.is_loopback or any(address in net for net in _LOCAL)
    if not local and (not address.is_global or address.is_multicast or address.is_reserved):
        raise ValueError
    return (f'[{address}]' if address.version == 6 else str(address)), local


def _absolute(url):
    if not url or len(url) > _URL_LIMIT or _UNSAFE.search(url):
        raise ValueError
    bits = urlsplit(url)
    if (bits.scheme not in _PORT or not bits.hostname or '@' in bits.netloc
            or bits.netloc.endswith(':') or bits.port == 0):
        raise ValueError
    if '[' in bits.netloc and not re.fullmatch(r'\[[0-9a-fA-F:.]+\](?::[0-9]+)?', bits.netloc):
        raise ValueError
    host, local = _host(bits.hostname)
    port = bits.port or _PORT[bits.scheme]
    authority = host if port == _PORT[bits.scheme] else f'{host}:{port}'
    path = quote(bits.path or '/', safe="/:@!$&'()*+,;=-._~%")
    query = quote(bits.query, safe="/?:@!$&'()*+,;=-._~%")
    value = urlunsplit((bits.scheme, authority, path, query, ''))
    if len(value) > _URL_LIMIT:
        raise ValueError
    return value, (bits.scheme, host, port), local


class _Declarations(HTMLParser):
    def __init__(self, page_url):
        super().__init__(convert_charrefs=True)
        self.base, self.origin, self.local = _absolute(page_url)
        self.audio = {}
        self.video = {}
        self.medium = None
        self.skip = None
        self.depth = 0

    def parse_html_declaration(self, i):
        # Python versions disagree about malformed marked sections: some
        # raise, others consume them as comments and return subsequent URLs.
        # This bounded HTML reader doesn't support SGML marked sections.
        if self.rawdata.startswith('<![', i):
            raise ValueError('Unsupported marked section')
        return super().parse_html_declaration(i)

    def _add(self, medium, raw, mime):
        if (not raw or len(raw) > _URL_LIMIT or _UNSAFE.search(raw)
                or len(self.audio) >= _LIMIT):
            return
        raw = raw.strip(' ')
        if not raw or raw.startswith(('#', '///')):
            return
        try:
            reference = urlsplit(raw)
            if self.local and (reference.scheme or reference.netloc or raw.startswith('//')):
                return
            if reference.scheme and (reference.scheme not in _PORT or not reference.netloc):
                return
            url, origin, local = _absolute(urljoin(self.base, raw))
            if local and not self.local or url == self.base:
                return
            if origin != self.origin and (self.local or origin[2] != _PORT[origin[0]]):
                return
            if self.origin[0] == 'https' and origin[0] != 'https':
                return
        except ValueError:
            return
        path = unquote(urlsplit(url).path).lower()
        mime = (mime or '').partition(';')[0].strip().lower()
        if (path.endswith(_PLAYLISTS + ('.html', '.htm', '.js', '.mjs'))
                or mime.startswith(('text/', 'image/')) or 'mpegurl' in mime
                or mime in ('application/dash+xml', 'application/vnd.ms-sstr+xml')):
            return
        audio = (medium == 'audio' or mime.startswith('audio/')
                 or (medium == 'stream' and path.endswith(_AUDIO)))
        dest = self.audio if audio else self.video
        if len(dest) < _LIMIT:
            dest[url] = None

    def handle_starttag(self, tag, attrs):
        if self.skip:
            self.depth += tag == self.skip
            return
        if tag in _IGNORE:
            self.skip, self.depth = tag, 1
            return
        if tag not in ('audio', 'video', 'source', 'meta'):
            return
        values = dict(reversed(attrs))  # browsers use the first duplicate attribute
        if tag == 'meta':
            key = (values.get('property') or values.get('name') or '').strip().lower()
            if key in _META:
                self._add(_META[key], values.get('content'), values.get('type'))
            return
        if tag in ('audio', 'video'):
            self.medium = tag
        if self.medium:
            self._add(self.medium, values.get('src'), values.get('type'))

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip:
                self.depth -= 1
                if not self.depth:
                    self.skip = None
        elif tag == self.medium:
            self.medium = None


def media_candidates(html: str, page_url: str) -> list[str]:
    """Up to six unique sources, audio first and in document order per group."""
    if not isinstance(html, str) or not isinstance(page_url, str):
        return []
    try:
        parser = _Declarations(page_url)
        parser.feed(html[:_PAGE_LIMIT])
        parser.close()
    except (ValueError, AssertionError):
        # Malformed declarations can raise AssertionError in HTMLParser.
        return []
    return list(dict.fromkeys((*parser.audio, *parser.video)))[:_LIMIT]
