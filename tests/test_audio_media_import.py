"""Audio-library source preparation and virtual Media Bin coverage."""
from pathlib import Path
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import threading
from types import SimpleNamespace
import wave

import pytest

from test_ui import app, window, pump_until
from lumen.media import ffmpeg_binary
from lumen import audio_media_import as backend

from lumen.audio_media_import import (
    _url_name, is_media_url, prepare_audio_media,
)
from lumen.model import Media, Project
from lumen.ui_media_bins import AUDIO_MEDIA, visible_media


def test_audio_url_detection_and_name_inference():
    assert is_media_url('https://cdn.example/music.mp3?download=1')
    assert not is_media_url('file:///music.mp3')
    assert _url_name('https://cdn.example/track', 'audio/mpeg') == 'track.mp3'
    assert _url_name('https://cdn.example/track', 'audio/wav') == 'track.wav'


@pytest.mark.parametrize('mime', ['audio/wav', ' Audio/WAV ; charset=binary', 'audio/x-wav'])
def test_wave_name_does_not_depend_on_host_mime_database(monkeypatch, mime):
    monkeypatch.setattr(backend.mimetypes, 'guess_extension', lambda _mime: None)
    assert _url_name('https://cdn.example/clip?sig=private', mime) == 'clip.wav'
    assert _url_name('https://cdn.example/already.mp3', mime) == 'already.mp3'
    assert _url_name('https://cdn.example/clip', 'audio/wav-invalid') == 'clip.bin'


def test_prepare_local_audio_probes_and_normalizes_metadata(tmp_path, monkeypatch):
    source = tmp_path / 'outside-name.mp3'
    source.write_bytes(b'audio')
    monkeypatch.setattr(backend, '_contains_video', lambda path, cancel: False)
    original = Media('raw', str(source), source.name, 4.0, 0, 0, False, True)
    monkeypatch.setattr('lumen.audio_media_import.probe', lambda path: original)
    media, kind = prepare_audio_media(source, tmp_path / 'cache')
    assert kind == 'local-audio'
    assert media.path == str(source.resolve())
    assert media.name == source.name
    assert media.has_video is False and media.has_audio is True
    assert media.width == 0 and media.height == 0


def test_prepare_video_extracts_first_audio_stream_and_reprobes(tmp_path, monkeypatch):
    source = tmp_path / 'camera.mov'
    source.write_bytes(b'video')
    extracted = tmp_path / 'cache' / 'camera-audio.wav'
    extracted.parent.mkdir()
    extracted.write_bytes(b'wav')
    seen = []
    def stream_info(path, cancel):
        seen.append(Path(path).name)
        return True
    def fake_probe(path):
        seen.append(Path(path).name)
        return Media('audio', str(extracted), extracted.name, 8.0, 0, 0, False, True)
    monkeypatch.setattr(backend, '_contains_video', stream_info)
    monkeypatch.setattr(backend, 'probe', fake_probe)
    monkeypatch.setattr(backend, '_extract_audio', lambda path, cache, cancel, progress: extracted)
    media, kind = prepare_audio_media(source, tmp_path / 'cache')
    assert kind == 'video-extracted'
    assert seen == [source.name, extracted.name]
    assert Path(media.path).read_bytes() == b'wav'
    assert media.has_video is False and media.has_audio is True


def test_audio_virtual_scope_contains_audio_only_media():
    audio = Media('a', '/tmp/song.wav', 'song.wav', 3.0, 0, 0, False, True)
    video = Media('v', '/tmp/movie.mp4', 'movie.mp4', 3.0, 640, 360, True, True)
    project = Project(media=[audio, video])
    assert [m.id for m in visible_media(project, AUDIO_MEDIA)] == ['a']


def _wav():
    data = io.BytesIO()
    with wave.open(data, 'wb') as f:
        f.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        f.writeframes(bytes(96000))
    return data.getvalue()


def _fake_url(monkeypatch, payload, mime='audio/wav', declared=None):
    def open_response(request, timeout):
        response = io.BytesIO(payload)
        response.headers = {'Content-Type': mime, 'Content-Length': str(len(payload) if declared is None else declared)}
        return response
    monkeypatch.setattr(backend, 'build_opener', lambda *_: SimpleNamespace(open=open_response))


def _movie(tmp_path):
    path = tmp_path / '测试.mov'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-n',
                    '-f', 'lavfi', '-i', 'color=s=64x48:r=25:d=1',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1',
                    '-c:v', 'libx264', '-color_trc', 'smpte2084', '-c:a', 'aac', str(path)],
                   check=True, timeout=30)
    return path


def test_special_import_reaches_actual_bin_and_can_undo(window, app, tmp_path, monkeypatch):
    local = tmp_path / '本地.wav'
    local.write_bytes(_wav())
    _fake_url(monkeypatch, _wav())
    monkeypatch.setattr(window, '_audio_import_cache_dir', lambda: tmp_path / 'cache')
    window.media_search.setText('unmatched')
    window.media_type_filter.setCurrentIndex(1)
    url = 'https://example.invalid/song?token=PRIVATE'
    window.import_audio_sources([local, local, url])
    assert window.import_job._is_current()
    pump_until(app, lambda: not window.jobs, 12)
    assert window.media_scope == AUDIO_MEDIA
    assert len(window.selected_media_ids()) == len(window.project.media) == 2
    assert all(m.has_audio and not m.has_video and Path(m.path).is_file() for m in window.project.media)
    assert 'PRIVATE' not in str(window.project.to_dict())
    assert not window.test_warnings
    window.undo()
    assert not window.project.media


def test_audio_category_normal_import_extracts_video_preserves_original(window, app, tmp_path, monkeypatch):
    movie = _movie(tmp_path)
    original = movie.read_bytes()
    cache = tmp_path / 'fresh-cache'
    monkeypatch.setattr(window, '_audio_import_cache_dir', lambda: cache)
    window.media_scope = AUDIO_MEDIA
    window.refresh_media_browser()
    window.import_paths([str(movie)])
    pump_until(app, lambda: not window.jobs, 12)
    assert not window.test_warnings
    asset, = window.project.media
    assert not asset.has_video and asset.has_audio
    assert Path(asset.path).parent == cache
    with wave.open(asset.path) as wavefile:
        assert (wavefile.getframerate(), wavefile.getnchannels()) == (48000, 2)
    assert movie.read_bytes() == original


def test_video_link_has_only_one_published_wav(tmp_path, monkeypatch):
    cache = tmp_path / 'cache'
    _fake_url(monkeypatch, _movie(tmp_path).read_bytes(), 'video/quicktime')
    media, kind = prepare_audio_media('https://cdn.example/song?a=SECRET', cache)
    assert kind == 'video-extracted'
    assert media.has_audio and not media.has_video
    assert [Path(media.path)] == list(cache.iterdir())
    assert 'SECRET' not in media.path


@pytest.mark.parametrize('mime,declared', [('text/html', 4), ('audio/wav', 2000),
                                            ('audio/wav', backend.MAX_DOWNLOAD_BYTES + 1)])
def test_invalid_link_does_not_publish_or_echo_token(tmp_path, monkeypatch, mime, declared):
    _fake_url(monkeypatch, b'html', mime, declared)
    with pytest.raises(backend.AudioImportError) as exc:
        prepare_audio_media('https://cdn.example/music?key=PRIVATE', tmp_path)
    assert 'PRIVATE' not in str(exc.value) and not list(tmp_path.iterdir())


def test_cancelled_download_removes_staging_files(tmp_path, monkeypatch):
    cancel = threading.Event()
    _fake_url(monkeypatch, _wav())
    with pytest.raises(backend.AudioImportError):
        prepare_audio_media('https://cdn.example/music', tmp_path, cancel, lambda _: cancel.set())
    assert not list(tmp_path.iterdir())


def test_no_network_on_plain_audio_category_drop(window, app, monkeypatch):
    monkeypatch.setattr(backend, 'build_opener', lambda *_: pytest.fail('network attempted'))
    window.media_scope = AUDIO_MEDIA
    window.import_paths(['https://example.invalid/private?key=TOKEN'])
    pump_until(app, lambda: not window.jobs)
    assert window.test_warnings and 'TOKEN' not in str(window.test_warnings)
    assert not window.project.media


def test_real_loopback_link_dialog_redirect_and_source_privacy(window, app, tmp_path, monkeypatch):
    data = _wav()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith('/listen'):
                self.send_response(302)
                self.send_header('Location', '/media')
            else:
                self.send_response(200)
                self.send_header('Content-Type', 'audio/wav')
                self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            if self.path == '/media':
                self.wfile.write(data)

    cache = tmp_path / 'from-link'
    monkeypatch.setattr(window, '_audio_import_cache_dir', lambda: cache)
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        url = f'http://127.0.0.1:{server.server_port}/listen?token=SECRET'
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
        thread.start()
        try:
            monkeypatch.setattr('lumen.ui_media_bins.QInputDialog.getText', lambda *a, **kw: (url, True))
            window.import_audio_url_dialog()
            pump_until(app, lambda: not window.jobs, 15)
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert not window.test_warnings
    asset, = window.project.media
    assert Path(asset.path).read_bytes() == data and asset.duration == 1.0
    assert Path(asset.path).parent == cache and 'SECRET' not in str(window.project.to_dict())
