"""Link import regression: direct parser, loopback I/O and the real Qt worker."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import ssl
import threading
from types import SimpleNamespace
from urllib.error import URLError
from urllib.parse import quote
import wave

import pytest

from lumen import audio_media_import as backend
from lumen import media_process
from lumen.audio_links import AudioImportError, check_destination, normalize_link, pasted_link
from lumen.media import ffmpeg_available, ffmpeg_binary
from lumen.ui_media_bins import AUDIO_MEDIA
from test_audio_media_import import _movie, _wav
from test_ui import app, window, pump_until

requires_decoder = pytest.mark.skipif(not ffmpeg_available(), reason='Local FFmpeg and FFprobe required')
SECRET = 'PRIVATE_TEST_TOKEN'


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    # Keep even a misclassified candidate or a configured system proxy offline.
    monkeypatch.setenv('NO_PROXY', '*')
    monkeypatch.setenv('no_proxy', '*')
    monkeypatch.setattr(socket, 'getfqdn', lambda name='': name)
    resolve = socket.getaddrinfo
    connect = socket.socket.connect
    allowed_ports = set()

    def limited_resolve(host, *args, **kwargs):
        if host != '127.0.0.1':
            pytest.fail('Unexpected hostname lookup')
        return resolve(host, *args, **kwargs)

    def limited_connect(sock, address):
        if address[0] != '127.0.0.1' or address[1] not in allowed_ports:
            pytest.fail('Unexpected non-loopback connection')
        return connect(sock, address)

    monkeypatch.setattr(socket, 'getaddrinfo', limited_resolve)
    monkeypatch.setattr(socket.socket, 'connect', limited_connect)
    return allowed_ports


@pytest.fixture
def site(local_only):
    routes, seen = {}, []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(self.path)
            response = routes.get(self.path, 404)
            if isinstance(response, str):
                self.send_response(302)
                self.send_header('Location', response)
                self.end_headers()
                return
            if isinstance(response, int):
                self.send_response(response, SECRET)
                mime, data = 'text/html', SECRET.encode('ascii')
            else:
                self.send_response(200)
                mime, data = response
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        local_only.add(server.server_port)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        thread.start()
        try:
            yield SimpleNamespace(origin=f'http://127.0.0.1:{server.server_port}', routes=routes, seen=seen)
        finally:
            server.shutdown()
            thread.join(timeout=2)
            assert not thread.is_alive()


@pytest.mark.parametrize('paste, expected', [
    ('  https://cdn.example.org/音乐 测试.mp3?q=声 道  ',
     'https://cdn.example.org/' + quote('音乐 测试.mp3?q=声 道', safe='?=')),
    ('https://https://cdn.example.org/x%20y.mp3', 'https://cdn.example.org/x%20y.mp3'),
    ('HTTP://HTTPS://CDN.example.org/track.wav#listen', 'https://cdn.example.org/track.wav'),
    ('\ufeff\u200bhttps://example.org/music.mp3\u200b复制链接', 'https://example.org/music.mp3'),
    ('https://v.douyin.com/AbCd123/ 7@x.Z 07/09', 'https://v.douyin.com/AbCd123/'),
    ('2.76 复制打开抖音，看看这个视频 https://v.douyin.com/AbCd123/ Xy.Z 11/27',
     'https://v.douyin.com/AbCd123/'),
    ('分享《https://www.iesdouyin.com/share/video/123?x=1+2&v=%2f》 打开看看',
     'https://www.iesdouyin.com/share/video/123?x=1+2&v=%2f'),
    ('https://例子.测试/音乐.wav', 'https://xn--fsqu00a.xn--0zwm56d/' + quote('音乐.wav')),
    ('https://cdn.example.org/100% real%2Fclip.wav?p=0&sig=A+b%2Fc%3D&x=&p=1#ignore',
     'https://cdn.example.org/100%25%20real%2Fclip.wav?p=0&sig=A+b%2Fc%3D&x=&p=1'),
])
def test_pasted_link_preserves_signed_targets_and_strips_share_text(paste, expected):
    assert pasted_link(paste) == expected
    assert normalize_link(expected) == expected
    assert pasted_link(expected) == expected


@pytest.mark.parametrize('text', [
    'no link', 'file:///tmp/clip.wav', 'https://user:PRIVATE_TEST_TOKEN@music.example/track',
    'https://bad host.example/audio', 'https://example.org:0/y', 'https://example.org:70000/y',
    'https://a.example/x https://b.example/y', 'https://a.example/x\nhttps://b.example/y',
])
def test_bad_or_multiple_links_are_rejected_without_echoing_credentials(text):
    with pytest.raises(AudioImportError) as exc:
        pasted_link(text)
    assert SECRET not in str(exc.value) and 'https://' not in str(exc.value)


@pytest.mark.parametrize('status, phrase', [
    (403, 'Access denied'), (404, 'unavailable or expired'), (429, 'rate limiting'),
])
def test_http_status_is_actionable_and_server_reply_is_not_exposed(site, tmp_path, status, phrase):
    route = f'/resource?ticket={SECRET}'
    site.routes[route] = status
    with pytest.raises(AudioImportError) as exc:
        backend.prepare_audio_media(site.origin+route, tmp_path)
    assert exc.value.status == status and phrase in str(exc.value)
    assert SECRET not in str(exc.value) and site.origin not in str(exc.value)
    assert site.seen == [route] and not list(tmp_path.iterdir())


@pytest.mark.parametrize('failure, phrase', [
    (ssl.SSLCertVerificationError(1, SECRET), 'certificate'),
    (ssl.SSLError(1, SECRET), 'secure connection'),
    (socket.gaierror(socket.EAI_NONAME, SECRET), 'DNS'),
    (socket.timeout(SECRET), 'timed out'),
    (ConnectionResetError(SECRET), 'incomplete'),
])
def test_wrapped_transport_errors_hide_tokens_and_hosts(tmp_path, monkeypatch, failure, phrase):
    def unavailable(request, timeout):
        assert 0 < timeout <= 15
        raise URLError(failure)

    monkeypatch.setattr(backend, 'build_opener', lambda *handlers: SimpleNamespace(open=unavailable))
    with pytest.raises(AudioImportError) as exc:
        backend.prepare_audio_media(f'https://secret.example/clip.wav?auth={SECRET}', tmp_path)
    assert phrase in str(exc.value) and exc.value.status is None
    assert SECRET not in str(exc.value) and 'secret.example' not in str(exc.value)
    assert not list(tmp_path.iterdir())


def test_mixed_public_and_private_dns_answers_are_rejected(monkeypatch):
    replies = [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('8.8.8.8', 443))]
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *args, **kwargs: replies)
    check_destination('https://video.example/p', 'https://cdn.example/a')
    replies.append((socket.AF_INET6, socket.SOCK_STREAM, 6, '', ('::ffff:127.0.0.1', 443, 0, 0)))
    with pytest.raises(AudioImportError, match='unsupported'):
        check_destination('https://video.example/p', 'https://cdn.example/a')
    with pytest.raises(AudioImportError, match='insecure'):
        check_destination('https://video.example/p', 'http://video.example/a')


def test_redirect_cannot_switch_to_untrusted_port(site, tmp_path):
    site.routes['/start'] = f'http://127.0.0.1:9876/media?key={SECRET}'
    with pytest.raises(AudioImportError, match='unsupported') as exc:
        backend.prepare_audio_media(site.origin+'/start', tmp_path)
    assert SECRET not in str(exc.value)
    assert site.seen == ['/start'] and not list(tmp_path.iterdir())


def test_redirect_loop_stops_with_safe_status(site, tmp_path):
    route = '/repeat?sig=' + SECRET
    site.routes[route] = route
    with pytest.raises(AudioImportError) as exc:
        backend.prepare_audio_media(site.origin+route, tmp_path)
    assert exc.value.status == 302 and 'too many' in str(exc.value)
    assert SECRET not in str(exc.value) and site.origin not in str(exc.value)
    assert 2 <= len(site.seen) <= 7 and not list(tmp_path.iterdir())


def test_nested_pages_and_playlist_indirection_are_not_followed(site, tmp_path):
    site.routes.update({
        '/start': ('text/html', b'<audio src="/other"></audio><audio src="/list"></audio>'),
        '/other': ('text/html', b'<audio src="/third"></audio>'),
        '/list': ('application/octet-stream', b'#EXTM3U\n/never\n'),
    })
    with pytest.raises(AudioImportError, match='playlists'):
        backend.prepare_audio_media(site.origin+'/start', tmp_path)
    assert site.seen == ['/start', '/other', '/list'] and not list(tmp_path.iterdir())


def test_cross_origin_redirect_rechecks_private_dns_before_connecting(site, tmp_path, monkeypatch):
    resolve = socket.getaddrinfo
    blocked = []

    def dns(host, *args, **kwargs):
        if host == 'cdn.example.org':
            blocked.append(host)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('192.168.10.10', 443))]
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, 'getaddrinfo', dns)
    site.routes['/start'] = f'https://cdn.example.org/item?authorization={SECRET}'
    with pytest.raises(AudioImportError, match='unsupported') as exc:
        backend.prepare_audio_media(site.origin+'/start', tmp_path)
    assert blocked == ['cdn.example.org'] and SECRET not in str(exc.value)
    assert site.seen == ['/start'] and not list(tmp_path.iterdir())


def test_ui_extracts_short_share_url_without_contacting_a_platform(window, monkeypatch):
    values = []
    monkeypatch.setattr(window, 'import_audio_sources', lambda sources: values.extend(sources))
    monkeypatch.setattr('lumen.ui_media_bins.QInputDialog.getText',
                        lambda *a, **kw: ('复制打开抖音 https://v.douyin.com/AbC12/ X@1.K 02/13', True))
    window.import_audio_url_dialog()
    assert values == ['https://v.douyin.com/AbC12/']
    assert not window.test_warnings and not window.project.media


def _import_link(window, app, monkeypatch, cache, text):
    monkeypatch.setattr(window, '_audio_import_cache_dir', lambda: cache)
    monkeypatch.setattr('lumen.ui_media_bins.QInputDialog.getText', lambda *a, **kw: (text, True))
    window.import_audio_url_dialog()
    pump_until(app, lambda: not window.jobs, 15)


@requires_decoder
def test_ui_imports_encoded_chinese_path_and_signature_from_duplicate_prefix(window, app, monkeypatch, site, tmp_path):
    path = '/片头 音乐.wav'
    signature = '?p=2&sig=A%2Bb+/9%3D&p=1&token=' + SECRET
    data = _wav()
    site.routes[quote(path)+signature] = ('audio/wav', data)
    cache = tmp_path / 'linked-audio'
    _import_link(window, app, monkeypatch, cache, 'http://'+site.origin+path+signature)
    assert site.seen == [quote(path)+signature]
    assert not window.test_warnings and window.media_scope == AUDIO_MEDIA
    asset, = window.project.media
    assert Path(asset.path).read_bytes() == data
    assert '片头 音乐' in asset.name and SECRET not in str(window.project.to_dict())


@requires_decoder
def test_redirected_page_uses_final_base_and_falls_back_to_working_audio(window, app, monkeypatch, site, tmp_path):
    token = '/listen?auth=' + SECRET
    data = _wav()
    site.routes.update({
        token: '/programs/episode.html',
        '/programs/episode.html': ('text/html; charset=utf-8', b"""
            <video src="/never.mp4"></video>
            <audio>
              <source src="expired.wav">
              <source src="broken.wav">
              <source src="more.html?link=1">
              <source src="valid.wav?a=1&amp;b=2">
            </audio>"""),
        '/programs/expired.wav': 404,
        '/programs/broken.wav': ('audio/wav', b'not media'),
        '/programs/valid.wav?a=1&b=2': ('audio/wav', data),
    })
    cache = tmp_path/'cache'
    _import_link(window, app, monkeypatch, cache, '分享音乐 '+site.origin+token+' 复制打开')
    assert site.seen == [token, '/programs/episode.html', '/programs/expired.wav',
                         '/programs/broken.wav', '/programs/valid.wav?a=1&b=2']
    assert not window.test_warnings and window.media_scope == AUDIO_MEDIA
    asset, = window.project.media
    assert Path(asset.path).parent == cache and Path(asset.path).read_bytes() == data
    assert len(list(cache.iterdir())) == 1
    saved = str(window.project.to_dict())
    assert SECRET not in saved and site.origin not in saved and 'valid.wav' not in saved
    window.undo()
    assert not window.project.media


@requires_decoder
def test_page_video_source_extracts_audio_only_from_real_movie(site, tmp_path):
    cache = tmp_path / 'audio'
    site.routes['/share'] = ('text/html', b'<video><source src="/music.mov" type="video/quicktime"></video>')
    site.routes['/music.mov'] = ('video/quicktime', _movie(tmp_path).read_bytes())
    asset, kind = backend.prepare_audio_media(site.origin+'/share', cache)
    assert site.seen == ['/share', '/music.mov']
    assert kind == 'video-extracted' and asset.has_audio and not asset.has_video
    with wave.open(asset.path, 'rb') as extracted:
        assert extracted.getnchannels() == 2 and extracted.getframerate() == 48000
        assert any(extracted.readframes(48000))
    assert len(list(cache.iterdir())) == 1


@requires_decoder
def test_page_without_an_audio_stream_cannot_publish_silent_video(site, tmp_path):
    cache = tmp_path/'cache'
    path = tmp_path/'silent.mp4'
    media_process.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-n',
                       '-f', 'lavfi', '-i', 'color=s=64x48:r=25:d=1', '-an',
                       '-c:v', 'libx264', str(path)], capture_output=True, check=True, timeout=20)
    site.routes['/watch'] = ('text/html', b'<meta property="og:video" content="/silent.mp4">')
    site.routes['/silent.mp4'] = ('video/mp4', path.read_bytes())
    with pytest.raises(AudioImportError, match='no audio stream'):
        backend.prepare_audio_media(site.origin+'/watch', cache)
    assert site.seen == ['/watch', '/silent.mp4'] and not list(cache.iterdir())


@pytest.mark.parametrize('status, expected', [
    (403, 'HTTP 403'), (404, 'HTTP 404'), (429, 'HTTP 429'), (200, 'does not expose'),
])
def test_actual_link_dialog_errors_never_show_private_server_content(site, window, app, tmp_path, monkeypatch, status, expected):
    route = f'/watch?token={SECRET}'
    html = f'<html><iframe src="/login"></iframe><script>let key="{SECRET}"</script></html>'
    site.routes[route] = status if status != 200 else ('text/html', html.encode())
    cache = tmp_path/'cache'
    before = window.project.to_dict()
    _import_link(window, app, monkeypatch, cache, site.origin+route)
    assert site.seen == [route]
    assert window.project.to_dict() == before and not list(cache.iterdir())
    warning, = window.test_warnings
    assert expected in warning and '{status}' not in warning
    assert SECRET not in warning and site.origin not in warning and '/watch' not in warning
