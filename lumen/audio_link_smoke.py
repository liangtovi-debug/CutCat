"""Opt-in packaged audio-link verification, using only the generated smoke MP4."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import secrets
from socketserver import TCPServer
from tempfile import TemporaryDirectory
from threading import Event, Thread
from urllib.parse import quote
import wave

from .audio_media_import import AudioImportError, prepare_audio_media

_HOST = '127.0.0.1'
_THREAD = 'cutcat-audio-link-smoke'


class _LoopbackServer(HTTPServer):
    """Single request thread. Avoid HTTPServer's reverse-DNS lookup."""
    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def get_request(self):
        connection, client = super().get_request()
        connection.settimeout(2.)
        return connection, client

    def handle_error(self, request, client_address):
        # Do not let a server-side traceback expose the raw request line.
        self.failed = True


@contextmanager
def _loopback(handler):
    # A configured system proxy must never receive even the synthetic URL.
    # These are temporary process variables, not persistent network settings.
    previous = {key: os.environ.get(key) for key in ('NO_PROXY', 'no_proxy')}
    try:
        for key in previous:
            os.environ[key] = _HOST
        with _LoopbackServer((_HOST, 0), handler) as server:
            server.failed = False
            thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .025}, name=_THREAD)
            thread.start()
            try:
                yield f'http://{_HOST}:{server.server_port}'
            finally:
                server.shutdown()
                thread.join(timeout=3.)
            if thread.is_alive() or server.failed:
                raise RuntimeError('Audio smoke server did not finish cleanly.')
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _pcm(path):
    with wave.open(str(path), 'rb') as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth(),
                stream.getcomptype()) != (2, 48000, 2, 'NONE'):
            raise RuntimeError('Invalid extracted WAV format.')
        frames = stream.getnframes()
        data = stream.readframes(frames)
        if len(data) != frames*4 or not any(data):
            raise RuntimeError('Empty or truncated audio fixture.')
        return data


def verify_audio_link(folder, source, extracted):
    """Return aggregate evidence only, without addresses or query parameters."""
    payload = Path(source).read_bytes()
    token = secrets.token_hex(16)
    query = '?sig=' + token + '%2F%2b%3D&part=1&part=2&label=one+two'
    entry = '/试听 片段.mp4'
    redirect = quote('/视频 素材/短片 01.mp4') + query
    forbidden = quote('/拒绝 访问.mp4') + query
    visits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            body = b''
            if self.path == quote(entry) + query:
                visits.append('redirect')
                self.send_response(302)
                self.send_header('Location', redirect)
            elif self.path == redirect:
                visits.append('video')
                self.send_response(200)
                self.send_header('Content-Type', 'video/mp4')
                body = payload
            elif self.path == forbidden:
                visits.append('forbidden')
                self.send_response(403)
                self.send_header('Content-Type', 'text/plain')
                body = token.encode('ascii')
            else:
                self.send_response(404)
            self.send_header('Connection', 'close')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    stage = 'startup'
    try:
        with TemporaryDirectory(dir=folder, prefix='audio-link-') as cache, _loopback(Handler) as origin:
            stage = 'signed redirect'
            media, kind = prepare_audio_media(origin + entry + query, cache, Event())
            stage = 'WAV comparison'
            wav = Path(media.path)
            if (kind != 'video-extracted' or media.has_video or not media.has_audio
                    or wav.suffix.lower() != '.wav' or wav.parent != Path(cache).resolve()
                    or token in media.name or token in media.path or origin in repr(media)):
                raise ValueError
            pcm = _pcm(wav)
            if pcm != _pcm(extracted):
                raise ValueError
            stage = 'HTTP rejection'
            try:
                prepare_audio_media(origin + forbidden, cache, Event())
            except AudioImportError as exc:
                diagnostic = repr((str(exc), exc.args, vars(exc)))
                if exc.status != 403 or any(s in diagnostic for s in (token, origin, 'sig=')):
                    raise ValueError
            else:
                raise ValueError
            stage = 'cleanup'
            if visits != ['redirect', 'video', 'forbidden'] or list(Path(cache).iterdir()) != [wav]:
                raise ValueError
    except Exception:
        # Even an unexpected transport exception may contain a signed URL.
        raise RuntimeError(f'Local audio link smoke failed during {stage}.') from None
    return {'redirected': True, 'signed_query_preserved': True, 'wav_matches_local': True,
            'wav_frames': len(pcm)//4, 'sample_rate': 48000, 'channels': 2,
            'denied_status': 403, 'error_redacted': True, 'server_stopped': True}
