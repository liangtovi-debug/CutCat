"""Offline opt-in audio URL package check with no GUI or remote host."""
import json
import os
from pathlib import Path
import socket
import threading
import traceback
from threading import Event

import pytest

from lumen import audio_link_smoke as smoke, media_process
from lumen.audio_media_import import AudioImportError, prepare_audio_media
from lumen.media import ffmpeg_binary


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    folder = tmp_path_factory.mktemp('audio-link-source')
    source = folder / 'source.mp4'
    media_process.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-n', '-filter_threads', '1',
                       '-f', 'lavfi', '-i', 'color=red:size=320x180:rate=24',
                       '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=1',
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads:v', '1',
                       '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                       '-c:a', 'aac', '-t', '1', str(source)], check=True, capture_output=True, timeout=30)
    audio, kind = prepare_audio_media(source, folder/'local', Event())
    assert kind == 'video-extracted'
    return source, Path(audio.path)


@pytest.fixture
def loopback_only(monkeypatch):
    connect = socket.socket.connect
    def checked(self, address):
        assert address[0] == '127.0.0.1'
        return connect(self, address)
    monkeypatch.setattr(socket.socket, 'connect', checked)
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY', 'example.invalid')
    monkeypatch.delenv('no_proxy', raising=False)
    before = {key: os.environ.get(key) for key in ('NO_PROXY','no_proxy')}
    yield
    assert before == {key: os.environ.get(key) for key in before}
    assert not any(thread.name == smoke._THREAD for thread in threading.enumerate())


def test_real_signed_redirect_pcm_and_403_are_private(generated, tmp_path, monkeypatch, loopback_only, capsys):
    marker = 'smoke-secret'
    monkeypatch.setattr(smoke.secrets, 'token_hex', lambda _: marker)
    result = smoke.verify_audio_link(tmp_path, *generated)
    assert result['redirected'] and result['signed_query_preserved']
    assert result['sample_rate'] == 48000 and result['channels'] == 2
    assert 48000 <= result['wav_frames'] <= 49024 and result['wav_matches_local']
    assert result['denied_status'] == 403 and result['error_redacted'] and result['server_stopped']
    assert not list(tmp_path.iterdir())
    captured = capsys.readouterr()
    message = captured.out + captured.err + json.dumps(result)
    assert all(secret not in message for secret in (marker, 'sig=', 'http://', '127.0.0.1'))


@pytest.mark.parametrize('condition', ['transport', 'leaked_query', 'wrong_status'])
def test_failure_is_redacted_and_loopback_server_reaped(generated, tmp_path, monkeypatch,
                                                       loopback_only, capsys, condition):
    def bad(source, cache, cancel):
        if condition == 'transport':
            raise OSError(source)
        if not source.startswith('http://') or 'part=1' not in source:
            pytest.fail('Expected the current smoke fixture')
        try:
            return prepare_audio_media(source, cache, cancel)
        except AudioImportError:
            if condition == 'leaked_query':
                raise AudioImportError(source, status=403)
            raise AudioImportError('Denied', status=404)
    monkeypatch.setattr(smoke, 'prepare_audio_media', bad)
    with pytest.raises(RuntimeError, match='Local audio link smoke failed') as error:
        smoke.verify_audio_link(tmp_path, *generated)
    diagnostic = ''.join(traceback.format_exception(error.value))
    captured = capsys.readouterr()
    assert not any(key in diagnostic+captured.out+captured.err for key in ('sig=', 'http://127.0.0.1'))
    assert not list(tmp_path.iterdir())
