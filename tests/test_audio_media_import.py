"""Audio-library source preparation and virtual Media Bin coverage."""
from pathlib import Path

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


def test_prepare_local_audio_probes_and_normalizes_metadata(tmp_path, monkeypatch):
    source = tmp_path / 'outside-name.mp3'
    source.write_bytes(b'audio')
    original = Media('raw', str(source), 'raw', 4.0, 0, 0, False, True)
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
    video = Media('video', str(source), source.name, 8.0, 1280, 720, True, True)
    audio = Media('audio', str(extracted), extracted.name, 8.0, 0, 0, False, True)
    seen = []
    def fake_probe(path):
        seen.append(Path(path).name)
        return video if len(seen) == 1 else audio
    monkeypatch.setattr('lumen.audio_media_import.probe', fake_probe)
    monkeypatch.setattr('lumen.audio_media_import._extract_audio', lambda path, cache, cancel, progress: extracted)
    media, kind = prepare_audio_media(source, tmp_path / 'cache')
    assert kind == 'video-extracted'
    assert seen == [source.name, extracted.name]
    assert media.path == str(extracted)
    assert media.has_video is False and media.has_audio is True


def test_audio_virtual_scope_contains_audio_only_media():
    audio = Media('a', '/tmp/song.wav', 'song.wav', 3.0, 0, 0, False, True)
    video = Media('v', '/tmp/movie.mp4', 'movie.mp4', 3.0, 640, 360, True, True)
    project = Project(media=[audio, video])
    assert [m.id for m in visible_media(project, AUDIO_MEDIA)] == ['a']
