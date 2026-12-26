import importlib.util
import os
from pathlib import Path
import tarfile
import zipfile

import pytest

spec = importlib.util.spec_from_file_location("archive_native", Path(__file__).parents[1] / "scripts" / "archive_native.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.skipif(os.name != "posix", reason="macOS archive modes require POSIX executable bits")
def test_mac_archive_keeps_executable_and_symlink(tmp_path):
    app = tmp_path / "LumenEdit-Draft.app"
    exe = app / "Contents" / "MacOS" / "LumenEdit-Draft"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"fixture executable")
    exe.chmod(0o755)
    link = app / "Contents" / "runtime-link"
    try:
        link.symlink_to("MacOS/LumenEdit-Draft")
    except OSError:
        pytest.skip("Test host cannot create symlinks")
    target = module.archive_native(tmp_path, "darwin")
    with tarfile.open(target) as archive:
        assert archive.getmember("LumenEdit-Draft.app/Contents/MacOS/LumenEdit-Draft").mode & 0o111
        assert archive.getmember("LumenEdit-Draft.app/Contents/runtime-link").issym()
        archive.extractall(tmp_path / 'unpacked', filter='data')
    extracted = tmp_path / 'unpacked' / app.name / 'Contents' / 'runtime-link'
    assert extracted.readlink() == Path('MacOS/LumenEdit-Draft')
    assert os.access(extracted, os.X_OK) and extracted.read_bytes() == exe.read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="macOS archive modes require POSIX executable bits")
@pytest.mark.parametrize('bad_link', ['absolute', 'outside', 'dangling'])
def test_mac_archive_requires_relocatable_links(tmp_path, bad_link):
    contents = tmp_path / 'LumenEdit-Draft.app' / 'Contents'
    exe = contents / 'MacOS' / 'LumenEdit-Draft'
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b'fixture executable')
    exe.chmod(0o755)
    (contents / 'Frameworks').mkdir()
    (contents / 'Resources/lumen').mkdir(parents=True)
    (contents / 'Frameworks/lumen').symlink_to('../Resources/lumen')
    target = module.archive_native(tmp_path, 'darwin')
    previous = target.read_bytes()
    (tmp_path / 'outside').touch()
    (contents / 'lost').symlink_to({'absolute': str(exe), 'outside': '../../outside',
                                    'dangling': 'absent'}[bad_link])
    with pytest.raises(ValueError, match='link'):
        module.archive_native(tmp_path, 'darwin')
    assert target.read_bytes() == previous


def test_windows_archive_rejects_private_decoder_qa(tmp_path):
    source = tmp_path / "LumenEdit-Draft"
    (source / "_internal").mkdir(parents=True)
    (source / "LumenEdit-Draft.exe").write_bytes(b"fixture")
    (source / "_internal" / "PYAV-QA-ONLY.txt").write_bytes(b"test fixture")
    with pytest.raises(ValueError, match="PyAV QA"):
        module.archive_native(tmp_path, "win32")
    assert not (tmp_path / "LumenEdit-Draft-Windows.zip").exists()


def test_windows_archive_roundtrip(tmp_path):
    source = tmp_path / "LumenEdit-Draft"
    source.mkdir()
    (source / "LumenEdit-Draft.exe").write_bytes(b"synthetic fixture")
    target = module.archive_native(tmp_path, "win32")
    with zipfile.ZipFile(target) as archive:
        assert archive.read("LumenEdit-Draft/LumenEdit-Draft.exe") == b"synthetic fixture"


@pytest.mark.parametrize("platform", ["win32", "darwin", "linux"])
def test_archive_rejects_missing_or_unsupported(tmp_path, platform):
    with pytest.raises(ValueError):
        module.archive_native(tmp_path, platform)


@pytest.mark.skipif(os.name != "posix", reason="macOS archive modes require POSIX executable bits")
def test_mac_archive_rejects_sidecar_without_replacing_existing_archive(tmp_path):
    app = tmp_path / 'LumenEdit-Draft.app'
    exe = app / 'Contents' / 'MacOS' / 'LumenEdit-Draft'
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b'fixture executable')
    exe.chmod(0o755)
    target = module.archive_native(tmp_path, 'darwin')
    old_archive = target.read_bytes()
    sidecar = app / 'Contents' / '._ordinary'
    sidecar.write_bytes(b'real bytes, but still ambiguous for BSD tar')
    with pytest.raises(ValueError, match=r'\._ordinary'):
        module.archive_native(tmp_path, 'darwin')
    assert target.read_bytes() == old_archive
    assert sidecar.read_bytes() == b'real bytes, but still ambiguous for BSD tar'
    assert not list(tmp_path.glob('.native-archive-*'))
