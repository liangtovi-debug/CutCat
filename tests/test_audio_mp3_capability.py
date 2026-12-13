"""Check the exact audio encoder and output format before processing sources."""
import errno
from types import SimpleNamespace

import pytest

from lumen import audio_export
from lumen.i18n import get_locale, set_locale, tr_error
from lumen.model import Editor, Media
from lumen.render import ExportCancellation


def make_project(tmp_path):
    editor = Editor()
    media = editor.add_media(Media(id='tone', name='tone', path=str(tmp_path / 'tone.wav'),
                                   duration=2, width=0, height=0, has_video=False, has_audio=True))
    editor.add_clip(media.id, track=editor.add_audio_track(), start=0)
    return editor.project


def prohibit(*args, **kwargs):
    pytest.fail('unexpected media work')


@pytest.mark.parametrize('encoders,muxers,err', [
    (' A....D libmp3lameplus description', ' E mp3 description', None),
    (' V..... libmp3lame description', ' E mp3 description', None),
    (' A....D libmp3lame description', ' D mp3 description', None),
    (' A....D libmp3lame description', ' E mp3plus description', None),
    (' A....D libmp3lame description', ' E mp3 description', '-encoders'),
    (' A....D libmp3lame description', ' E mp3 description', '-muxers'),
])
def test_missing_mp3_capabilities_fail_before_source_or_output(tmp_path, monkeypatch, encoders, muxers, err):
    seen = []
    monkeypatch.setattr(audio_export, 'ffmpeg_binary', lambda: '/selected/runtime/ffmpeg')

    def listing(args, *, check_cancel, timeout, capture_output, text):
        assert args[0] == '/selected/runtime/ffmpeg'
        assert 0 < timeout <= 5 and capture_output and text
        check_cancel()
        seen.append(args[-1])
        return SimpleNamespace(returncode=int(args[-1] == err),
                               stdout=encoders if args[-1] == '-encoders' else muxers)

    monkeypatch.setattr(audio_export.subprocess, 'run_cancellable', listing)
    monkeypatch.setattr(audio_export, 'verify_generated_sources', prohibit)
    monkeypatch.setattr(audio_export, 'probe', prohibit)
    monkeypatch.setattr(audio_export, '_encode_audio', prohibit)
    with pytest.raises(RuntimeError, match='Choose WAV') as error:
        audio_export.export_project_audio(make_project(tmp_path), tmp_path / 'mix.mp3')
    assert seen[0] == '-encoders'
    if encoders.startswith(' A....D libmp3lame ') and err != '-encoders':
        assert seen == ['-encoders', '-muxers']
    else:
        assert seen == ['-encoders']
    old = get_locale()
    try:
        set_locale('zh-CN')
        assert tr_error(error.value).startswith('当前 FFmpeg 不支持导出 MP3。请选择 WAV')
    finally:
        set_locale(old)
    assert list(tmp_path.iterdir()) == []


def test_probe_and_export_use_a_single_binary_even_if_runtime_selection_changes(tmp_path, monkeypatch):
    project = make_project(tmp_path)
    original = project.media[0]
    (tmp_path / 'tone.wav').write_bytes(b'test source')
    chosen = iter(('/original', '/unexpected'))
    monkeypatch.setattr(audio_export, 'ffmpeg_binary', lambda: next(chosen))
    trace = []

    def listing(args, **kwargs):
        trace.append((args[0], args[-1]))
        return SimpleNamespace(returncode=0, stdout={
            '-encoders': ' A....D libmp3lame LAME',
            '-muxers': '  E  mp3             MP3',
        }[args[-1]])

    def encode(args, **kwargs):
        trace.append((args[0], 'encode'))
        assert args[-3:-1] == ['-f', 'mp3']
        from pathlib import Path
        Path(args[-1]).write_bytes(b'encoded fixture')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audio_export.subprocess, 'run_cancellable', listing)
    monkeypatch.setattr(audio_export, 'probe', lambda *a, **kw: original)
    monkeypatch.setattr(audio_export, '_encode_audio', encode)
    result = audio_export.export_project_audio(project, tmp_path / 'selected.MP3')
    assert result.read_bytes() == b'encoded fixture'
    assert trace == [('/original', '-encoders'), ('/original', '-muxers'), ('/original', 'encode')]
    assert next(chosen) == '/unexpected'


@pytest.mark.parametrize('mode', ['before', 'during', 'destination', 'exists', 'wav'])
def test_mp3_check_respects_cancel_and_paths(tmp_path, monkeypatch, mode):
    project = make_project(tmp_path)
    cancel = ExportCancellation()
    out = tmp_path / ('mix.wav' if mode == 'wav' else 'mix.mp3')
    if mode == 'before':
        cancel.set()
    if mode == 'exists':
        out.write_bytes(b'existing')
    if mode == 'destination':
        monkeypatch.setattr(audio_export, 'sys', SimpleNamespace(platform='darwin'))
        def reject(*args, **kwargs):
            raise OSError(errno.ENOTSUP, 'fixture disk')
        monkeypatch.setattr(audio_export, '_link_without_replacing', reject)
    def listing(args, *, check_cancel, **kwargs):
        assert mode == 'during' and args[-1] == '-encoders'
        cancel.set()
        check_cancel()
    def reach_source(*args, **kwargs):
        assert mode == 'wav'
        raise LookupError('Reached WAV source without an MP3 check')

    monkeypatch.setattr(audio_export.subprocess, 'run_cancellable', listing)
    monkeypatch.setattr(audio_export, 'verify_generated_sources', reach_source)
    monkeypatch.setattr(audio_export, '_encode_audio', prohibit)
    expected = {'before': (RuntimeError, 'cancelled'), 'during': (RuntimeError, 'cancelled'),
                'destination': (RuntimeError, 'Choose an APFS'),
                'exists': (FileExistsError, 'already exists'), 'wav': (LookupError, 'Reached WAV')}
    exc, message = expected[mode]
    with pytest.raises(exc, match=message):
        audio_export.export_project_audio(project, out, cancel=cancel)
    if mode == 'exists':
        assert out.read_bytes() == b'existing'
    else:
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('exc', [FileNotFoundError(), audio_export.subprocess.TimeoutExpired('ffmpeg', 5)])
def test_unreadable_or_stalled_listing_is_bounded_and_explains_fallback(tmp_path, monkeypatch, exc):
    def unavailable(*a, **kw):
        assert kw['timeout'] <= 5
        raise exc
    monkeypatch.setattr(audio_export.subprocess, 'run_cancellable', unavailable)
    monkeypatch.setattr(audio_export, 'verify_generated_sources', prohibit)
    with pytest.raises(RuntimeError, match='Choose WAV'):
        audio_export.export_project_audio(make_project(tmp_path), tmp_path / 'mix.mp3')
