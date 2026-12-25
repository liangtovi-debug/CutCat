"""No test may run a file made by an untrusted fixture."""
import json
import os
from pathlib import Path
import subprocess
import threading
import io
import struct
import sys
from dataclasses import replace

import pytest

from lumen import ffmpeg_setup as setup, ffmpeg_check, ffmpeg_identity as identity


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, 'FFMPEG_CONFIG_PATH', tmp_path / 'settings' / 'pair.json')
    monkeypatch.setattr(setup, '_PRIVATE_BIN', tmp_path / 'private')
    monkeypatch.setattr(setup, '_BREW_PREFIXES', ())
    monkeypatch.delenv('LUMEN_FFMPEG', raising=False)
    monkeypatch.delenv('LUMEN_FFPROBE', raising=False)
    for key in ('LUMEN_FFMPEG_SHA256', 'LUMEN_FFPROBE_SHA256'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('PATH', str(tmp_path / 'empty'))
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: pytest.fail('Unexpected execution'))
    p = setup.FFMPEG_CONFIG_PATH
    p.parent.mkdir(mode=0o700)
    return p


def inert(directory, name='ffmpeg'):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    file = directory / name
    file.write_bytes(b'inert fixture')
    file.chmod(0o755)
    return str(file)


@pytest.mark.parametrize('bad', ['same', 'separate', 'symlink', 'missing', 'directory'])
def test_refuse_unverified_pair_and_preserve_config_and_environment(offline, tmp_path, bad):
    offline.write_bytes(b'known-good')
    ff = inert(tmp_path, 'inert fixture' if bad == 'same' else 'ffmpeg')
    fp = tmp_path / 'ffprobe'
    if bad == 'same':
        fp = Path(ff)
    elif bad == 'separate':
        inert(tmp_path, 'ffprobe')
    elif bad == 'symlink':
        try:
            fp.symlink_to(ff)
        except OSError:
            pytest.skip('Link not permitted on this volume')
    elif bad == 'directory':
        fp.mkdir()
    old = dict(os.environ)
    try:
        with pytest.raises(ValueError):
            setup.save_custom_ffmpeg_paths(ff, str(fp))
    finally:
        assert offline.read_bytes() == b'known-good'
        assert os.environ.copy() == old


@pytest.mark.parametrize('problem', ['missing', 'different-roots', 'invalid-config', 'one-env', 'legacy'])
def test_unapproved_paths_cannot_silently_launch(offline, tmp_path, problem, monkeypatch):
    import shutil
    ff = inert(tmp_path)
    fp = inert(tmp_path / 'other' if problem == 'different-roots' else tmp_path, 'ffprobe')
    if problem == 'one-env':
        monkeypatch.setenv('LUMEN_FFMPEG', ff)
        monkeypatch.setenv('PATH', str(tmp_path))
    elif problem == 'invalid-config':
        offline.write_text('invalid')
        monkeypatch.setenv('PATH', str(tmp_path))
    else:
        offline.write_text(json.dumps({'ffmpeg': ff, 'ffprobe': fp if problem != 'missing' else ''}))
    for name in ('ffmpeg', 'ffprobe'):
        assert not shutil.which(setup.media_tool(name))


def macho(cpu=0x100000c):
    data = bytearray(4096)
    struct.pack_into('<6I', data, 0, 0xfeedfacf, cpu, 0, 2, 2, 48)
    struct.pack_into('<IIQ', data, 32, 0x80000028, 24, 128)
    struct.pack_into('<III', data, 56, 0x32, 24, 1)
    return data


def pe(cpu=0x8664):
    data = bytearray(4096)
    data[:2] = b'MZ'
    struct.pack_into('<I', data, 60, 64)
    struct.pack_into('<4sH', data, 64, b'PE\0\0', cpu)
    struct.pack_into('<HH', data, 86, 2, 0x20b)
    struct.pack_into('<I', data, 104, 1024)
    return data


def test_architecture_platform_and_entry_point_are_checked():
    def valid(data, platform='darwin', arch='arm64'):
        return identity._native_header(io.BytesIO(data), len(data), platform, arch)
    assert valid(macho()) and not valid(macho(), arch='x86_64')
    assert valid(macho(0x1000007), arch='x86_64')
    assert not valid(macho(0x1000007))
    data = bytearray(4096) + macho()
    struct.pack_into('>7I', data, 0, 0xcafebabe, 1, 0x100000c, 0, 4096, 4096, 12)
    assert valid(data)
    assert not valid(data[:-1])
    for i, value in [(12, 6), (36, 0), (40, 5000), (64, 2)]:
        bad = macho()
        struct.pack_into('<I', bad, i, value)
        assert not valid(bad)
    assert not valid(pe()) and not valid(macho(), 'win32')
    assert valid(pe(), 'win32', 'amd64') and not valid(pe(), 'win32')
    assert valid(pe(0xaa64), 'win32')
    dll = pe()
    struct.pack_into('<H', dll, 86, 0x2002)
    assert not valid(dll, 'win32', 'amd64')


@pytest.mark.parametrize('value', [r'C:ffmpeg.exe', r'\\server\share\app.exe', r'\\?\C:\app.exe',
                                   r'Z:\dir\app.exe:data', r'X:\..\app.exe', r'C:\dir.\app.exe',
                                   r'C:\bin\NUL.exe', r'C:\bin\tool*.exe'])
def test_windows_rejects_ambiguous_paths(value):
    assert identity.windows_path(r'C:\工具 folder\ffmpeg.exe')
    assert not identity.windows_path(value)


@pytest.fixture
def mock_pair(offline, tmp_path, monkeypatch):
    # Valid-looking headers can be supplied by anyone. Popen remains forbidden.
    pair = []
    for i, name in enumerate(identity.ROLES):
        p = Path(inert(tmp_path / '工具 bin', name + ('.exe' if os.name == 'nt' else '')))
        data = pe() if os.name == 'nt' else macho()
        data[-1] = i
        p.write_bytes(data)
        pair.append(str(p))
    monkeypatch.setattr(identity.platform, 'machine', lambda: 'amd64' if os.name == 'nt' else 'arm64')
    if sys.platform.startswith('linux'):
        # The Linux developer harness never launches these synthetic files.
        monkeypatch.setattr(identity, '_native_header', lambda *args: True)
    calls = []

    def check_pair(ff, fp, *, check):
        check()
        calls.append((ff, fp))
        return setup.FFmpegStatus(True, ff, fp, 'ffmpeg version 7.1.5', 7, True, False, False, False, False)
    monkeypatch.setattr(ffmpeg_check, 'check_pair', check_pair)
    return tuple(pair), calls


def test_pair_consent_custom_restart_and_automatic_restore(offline, mock_pair, monkeypatch):
    pair, calls = mock_pair
    monkeypatch.setenv('PATH', str(Path(pair[0]).parent))
    assert setup.passive_pair() == pair
    assert not setup.inspect_ffmpeg_environment().available
    with pytest.raises(ValueError, match='Confirm'):
        setup.save_custom_ffmpeg_paths(*pair)
    assert not calls and not offline.exists()
    original = os.environ.copy()
    assert setup.save_custom_ffmpeg_paths(*pair, authorized=True) == offline
    assert calls == [pair]
    with pytest.raises(ValueError, match='Confirm'):
        setup.save_custom_ffmpeg_paths(*pair)
    assert setup.load_saved_ffmpeg_paths() == pair
    monkeypatch.setattr(setup, '_CACHE', None)
    assert tuple(setup.media_tool(n) for n in identity.ROLES) == pair
    assert setup.inspect_ffmpeg_environment().available
    req = setup.prepare_pair(mode='auto')
    setup.commit_verified_pair(setup.verify_pair(req, authorized=True))
    assert json.loads(offline.read_bytes())['mode'] == 'auto'
    assert setup.media_tool('ffmpeg') == pair[0]
    assert os.environ.copy() == original
    monkeypatch.setenv('PATH', '')
    assert setup.media_tool('ffmpeg') != pair[0]


def test_no_approval_from_environment_or_a_single_hash(offline, mock_pair, monkeypatch):
    pair, calls = mock_pair
    token = setup.prepare_pair(*pair)
    for name, raw in zip(identity.ROLES, pair):
        monkeypatch.setenv('LUMEN_' + name.upper(), raw)
    assert not setup.inspect_ffmpeg_environment().available and not calls
    monkeypatch.setenv('LUMEN_FFMPEG_SHA256', token.digests[0])
    assert not setup.inspect_ffmpeg_environment().available and not calls
    monkeypatch.setenv('LUMEN_FFPROBE_SHA256', token.digests[1])
    assert setup.media_tool('ffmpeg') == pair[0]
    monkeypatch.setenv('LUMEN_FFPROBE_SHA256', '0'*64)
    assert setup.media_tool('ffmpeg') != pair[0]
    assert not calls


@pytest.mark.parametrize('fault', ['modified', 'replaced-identical', 'duplicate-json', 'old-schema',
                                   'missing-version', 'same-digest', 'cfg-symlink', 'allow-acl',
                                   'hardlink', 'parent-symlink', 'permissions', 'nested-reparse'])
def test_reject_changed_or_redirected_identity(offline, mock_pair, fault, monkeypatch):
    pair, calls = mock_pair
    setup.save_custom_ffmpeg_paths(*pair, authorized=True)
    assert setup.media_tool('ffprobe') == pair[1]
    ff = Path(pair[0])
    if fault == 'modified':
        old = ff.stat()
        ff.write_bytes(ff.read_bytes()[:-1]+b'Z')
        os.utime(ff, ns=(old.st_atime_ns, old.st_mtime_ns))
    elif fault == 'replaced-identical':
        clone = ff.with_name('clone')
        clone.write_bytes(ff.read_bytes())
        clone.chmod(0o755)
        clone.replace(ff)
    elif fault == 'duplicate-json':
        offline.write_bytes(b'{"schema":2,' + offline.read_bytes()[1:])
    elif fault == 'old-schema':
        offline.write_text(json.dumps(dict(zip(identity.ROLES, pair))))
    elif fault == 'missing-version':
        data = json.loads(offline.read_bytes())
        del data['version']
        offline.write_text(json.dumps(data))
    elif fault == 'same-digest':
        Path(pair[1]).write_bytes(ff.read_bytes())
    elif fault == 'allow-acl':
        if sys.platform != 'darwin':
            pytest.skip('Darwin ACL')
        access = identity._darwin_acl
        def unsafe(p):
            if p == ff.parent:
                raise ValueError(identity.ACCESS)
            return access(p)
        monkeypatch.setattr(identity, '_darwin_acl', unsafe)
    elif fault == 'hardlink':
        os.link(ff, ff.with_suffix('.alias'))
    elif fault == 'permissions':
        if os.name == 'nt':
            pytest.skip('POSIX permission bits')
        ff.chmod(0o777)
    elif fault == 'nested-reparse':
        from types import SimpleNamespace
        original = Path.lstat
        def redirect(p):
            return (SimpleNamespace(st_mode=original(p).st_mode, st_file_attributes=0x400)
                    if p == ff.parent else original(p))
        monkeypatch.setattr(Path, 'lstat', redirect)
    else:
        target = offline if fault == 'cfg-symlink' else ff.parent
        original = target.rename(target.with_name('backup'))
        try:
            target.symlink_to(original, target_is_directory=original.is_dir())
        except OSError:
            pytest.skip('Symlinks unavailable')
    assert setup.media_tool('ffprobe') != pair[1]
    assert setup.load_saved_ffmpeg_paths() == ('', '')
    assert not setup.inspect_ffmpeg_environment().available
    assert calls == [pair]


@pytest.mark.parametrize('fault', ['cancel', 'changed-after-approval', 'changed-before-commit',
                                   'settings', 'concurrent', 'moved-env', 'replace', 'sync',
                                   'missing', 'wrong-status', 'bad-version', 'incomplete', 'mode-check'])
def test_atomic_failure_or_stale_approval(offline, mock_pair, fault, monkeypatch):
    pair, calls = mock_pair
    expected = b'known-good'
    offline.write_bytes(expected)
    cancel = threading.Event()
    request = setup.prepare_pair(*pair)
    if fault == 'changed-after-approval':
        Path(pair[1]).write_bytes(b'changed')
        with pytest.raises(ValueError):
            setup.verify_pair(request, authorized=True)
        assert not calls and offline.read_bytes() == expected
        return
    verified = setup.verify_pair(request, authorized=True)
    if fault == 'cancel':
        cancel.set()
    elif fault == 'changed-before-commit':
        Path(pair[0]).write_bytes(b'changed')
    elif fault == 'settings':
        expected = b'saved outside'
        offline.write_bytes(expected)
    elif fault == 'concurrent':
        setup.commit_verified_pair(verified)
        expected = offline.read_bytes()
    elif fault == 'moved-env':
        monkeypatch.setenv('LUMEN_FFMPEG', pair[1])
    elif fault in ('replace', 'sync'):
        def error(*args):
            raise OSError('Injected write failure')
        monkeypatch.setattr(os, 'replace' if fault == 'replace' else 'fsync', error)
    elif fault == 'mode-check':
        verified = replace(verified, request=replace(request, mode='check'))
    else:
        changes = {'missing': dict(missing=('aac',)), 'bad-version': dict(version_line='other'),
                   'incomplete': dict(has_x264=False), 'wrong-status': dict(ffmpeg_path=pair[1])}
        verified = replace(verified, status=replace(verified.status, **changes[fault]))
    with pytest.raises((InterruptedError, ValueError)):
        setup.commit_verified_pair(verified, cancel=cancel)
    assert offline.read_bytes() == expected
    assert not list(offline.parent.glob('.ffmpeg-*'))


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS local aliases')
def test_brew_keg_canonical_approval_rejects_retargeting(offline, mock_pair, tmp_path, monkeypatch):
    pair, calls = mock_pair
    root = tmp_path / 'brew'
    keg = root / 'Cellar/ffmpeg/7.1/bin'
    keg.parent.mkdir(parents=True)
    Path(pair[0]).parent.rename(keg)
    (root / 'bin').mkdir()
    for role in identity.ROLES:
        (root / 'bin' / role).symlink_to(keg / role)
    monkeypatch.setattr(setup, '_BREW_PREFIXES', (root,))
    assert setup.passive_pair() == tuple(str(root / 'bin' / role) for role in identity.ROLES)
    req = setup.prepare_pair(mode='auto')
    assert req.paths == tuple(str(keg / role) for role in identity.ROLES)
    assert not req.active
    (root / 'bin/ffmpeg').unlink()
    (root / 'bin/ffmpeg').symlink_to(keg / 'ffprobe')
    with pytest.raises(ValueError):
        setup.verify_pair(req, authorized=True)
    assert not calls and not offline.exists()


@pytest.mark.skipif(sys.platform != 'darwin', reason='private Apple Silicon tools')
def test_private_pair_cannot_escape_manifest_or_be_copied(offline, mock_pair, monkeypatch):
    pair, calls = mock_pair
    digests = setup.prepare_pair(*pair).digests
    monkeypatch.setattr(setup, 'PRIVATE_DIGESTS', digests)
    with pytest.raises(ValueError, match='changed'):
        setup.prepare_pair(*pair)
    target = offline.parent / 'private' / '7' / 'bin'
    target.parent.mkdir(parents=True)
    Path(pair[0]).parent.rename(target)
    for item in (target, *target.parents[:3]):
        item.chmod(0o700)
    monkeypatch.setattr(setup, '_PRIVATE_BIN', target)
    (target.parent / 'verification.json').write_text('{}')
    assert not setup.inspect_ffmpeg_environment().available
    with pytest.raises(ValueError, match='changed'):
        setup.prepare_pair(mode='auto')
    assert not calls and not offline.exists()


def test_never_create_when_external_settings_appear_during_first_save(offline, mock_pair, monkeypatch):
    from lumen import archive_publish
    pair, calls = mock_pair
    move = archive_publish._move
    def competing_move(src, dst):
        dst.write_bytes(b'concurrent')
        move(src, dst)
    monkeypatch.setattr(archive_publish, '_move', competing_move)
    with pytest.raises(ValueError):
        setup.save_custom_ffmpeg_paths(*pair, authorized=True)
    assert offline.read_bytes() == b'concurrent' and calls == [pair]
    assert not list(offline.parent.glob('.ffmpeg-*'))
