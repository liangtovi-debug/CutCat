"""The macOS audio exporter checks destination capability before media I/O."""
import errno
from types import SimpleNamespace

import pytest

from lumen import audio_export
from lumen.i18n import get_locale, set_locale, tr_error
from lumen.model import Editor, Media
from lumen.render import ExportCancellation


def make_project(tmp_path):
    editor = Editor()
    item = editor.add_media(Media(id='source', name='sound', path=str(tmp_path / 'source.wav'),
                                  duration=2, width=0, height=0, has_video=False, has_audio=True))
    editor.add_clip(item.id, track=editor.add_audio_track(), start=0)
    return editor.project


def prohibit(*a, **kw):
    pytest.fail('unexpected audio export work')


@pytest.mark.parametrize('err', [errno.ENOTSUP, errno.EXDEV])
def test_bad_mac_destination_is_rejected_before_any_media_io(tmp_path, monkeypatch, err):
    project = make_project(tmp_path)
    output = tmp_path / 'chosen.wav'
    checked = []

    def reject(staged, published):
        assert staged.parent.parent == tmp_path
        assert staged.parent == published.parent and staged != published
        assert staged.read_bytes() == b'' and not published.exists()
        assert not output.exists()
        checked.append(staged.parent)
        raise OSError(err, 'fixture unsupported')

    monkeypatch.setattr(audio_export, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(audio_export, '_link_without_replacing', reject)
    for name in ('verify_generated_sources', 'probe', 'compile_audio_mix', '_encode_audio'):
        monkeypatch.setattr(audio_export, name, prohibit)
    with pytest.raises(RuntimeError, match='Choose an APFS drive') as error:
        audio_export.export_project_audio(project, output)
    old = get_locale()
    try:
        set_locale('zh-CN')
        assert tr_error(error.value) == '此磁盘不支持安全导出音频。请选择 APFS 格式的磁盘或其他位置。'
    finally:
        set_locale(old)
    assert len(checked) == 1 and list(tmp_path.iterdir()) == []


def test_cancel_during_probe_stops_without_encoding_or_temp_files(tmp_path, monkeypatch):
    cancel = ExportCancellation()

    def link(staged, published):
        published.write_bytes(staged.read_bytes())
        cancel.set()

    monkeypatch.setattr(audio_export, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(audio_export, '_link_without_replacing', link)
    monkeypatch.setattr(audio_export, 'verify_generated_sources', prohibit)
    monkeypatch.setattr(audio_export, '_encode_audio', prohibit)
    with pytest.raises(RuntimeError, match='cancelled'):
        audio_export.export_project_audio(make_project(tmp_path), tmp_path / 'mix.wav', cancel=cancel)
    assert list(tmp_path.iterdir()) == []


def test_existing_file_and_pre_cancel_do_not_probe(tmp_path, monkeypatch):
    out = tmp_path / 'mix.wav'
    out.write_bytes(b'outside recording')
    monkeypatch.setattr(audio_export, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(audio_export, '_preflight_mac_audio_export', prohibit)
    project = make_project(tmp_path)
    with pytest.raises(FileExistsError, match='already exists'):
        audio_export.export_project_audio(project, out)
    cancel = ExportCancellation()
    cancel.set()
    with pytest.raises(RuntimeError, match='cancelled'):
        audio_export.export_project_audio(project, tmp_path / 'other.wav', cancel=cancel)
    assert out.read_bytes() == b'outside recording' and list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize('platform', ['win32', 'linux'])
def test_only_mac_probes_destination(tmp_path, monkeypatch, platform):
    monkeypatch.setattr(audio_export, 'sys', SimpleNamespace(platform=platform))
    monkeypatch.setattr(audio_export, '_preflight_mac_audio_export', prohibit)

    def stop_here(*a, **kw):
        raise LookupError('source verification reached')

    monkeypatch.setattr(audio_export, 'verify_generated_sources', stop_here)
    with pytest.raises(LookupError, match='source verification reached'):
        audio_export.export_project_audio(make_project(tmp_path), tmp_path / 'mix.wav')
    assert list(tmp_path.iterdir()) == []


def test_permission_error_is_not_mislabeled_as_filesystem_incompatibility(tmp_path, monkeypatch):
    def reject(*a, **kw):
        raise PermissionError(errno.EACCES, 'fixture denied')

    monkeypatch.setattr(audio_export, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(audio_export, '_link_without_replacing', reject)
    monkeypatch.setattr(audio_export, 'verify_generated_sources', prohibit)
    with pytest.raises(PermissionError, match='fixture denied'):
        audio_export.export_project_audio(make_project(tmp_path), tmp_path / 'mix.wav')
    assert list(tmp_path.iterdir()) == []
