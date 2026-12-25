"""Local work-cache contracts. Exercise real descriptors, including closure."""
from __future__ import annotations

import errno
import os
from pathlib import Path
import stat
import sys

import pytest

from lumen import work_cache as wc
from lumen.work_cache import WorkCacheError, WorkspaceRoot


@pytest.fixture
def root(tmp_path):
    if sys.platform not in ('darwin', 'linux'):
        pytest.skip('Only POSIX workspaces with verifiable local mount identity are enabled')
    folder = tmp_path.resolve() / '缓存 work'
    folder.mkdir()
    return WorkspaceRoot.capture(folder)


def test_round_trip_matches_descriptor_and_free_space(root):
    raw = root.dump()
    assert WorkspaceRoot.display_path(raw) == root.path
    assert WorkspaceRoot.load(raw) == root
    info = root.path.stat()
    assert (root.device, root.inode) == (info.st_dev, info.st_ino)
    assert root.check() > 0
    assert not list(root.path.iterdir())


@pytest.mark.parametrize('text', [None, b'{}', '[]', '[true]', '"oops"', '{"path":"/"}',
                                  ' ' * 32769, '[' * 1500 + ']' * 1500],
                         ids=('none','bytes','empty','short','quoted','dict','oversize','deep'))
def test_reject_invalid_saved_values(text):
    for method in (WorkspaceRoot.display_path, WorkspaceRoot.load):
        with pytest.raises(WorkCacheError) as caught:
            method(text)
        assert caught.value.code == 'unsafe'


@pytest.mark.parametrize('path', ['.', '/', '../cache', '/missing/../cache',
                                  '//host/share/work', r'\\server\cache', '/unsafe\0name'])
def test_reject_ambiguous_or_network_paths(path):
    with pytest.raises(WorkCacheError) as caught:
        WorkspaceRoot.capture(path)
    assert caught.value.code == 'unsafe'


def test_disconnect_and_replacement_never_recreate_or_fallback(root):
    pinned = root.dump()
    old = root.path.rename(root.path.with_name('disconnected'))
    assert WorkspaceRoot.display_path(pinned) == root.path
    with pytest.raises(WorkCacheError):
        WorkspaceRoot.load(pinned)
    with pytest.raises(WorkCacheError):
        root.temporary()
    assert not root.path.exists()
    root.path.mkdir()
    with pytest.raises(WorkCacheError) as exc:
        root.check()
    assert exc.value.code == 'changed' and str(root.path) not in str(exc.value)
    assert list(root.path.iterdir()) == list(old.iterdir()) == []


def test_volume_identity_must_match_even_if_device_and_inode_match(root, monkeypatch):
    raw = root.dump()
    monkeypatch.setattr(wc, '_volume', lambda fd: ('0' * 64, False))
    for operation in (root.check, root.temporary, lambda: WorkspaceRoot.load(raw)):
        with pytest.raises(WorkCacheError) as exc:
            operation()
        assert exc.value.code == 'changed'
    assert list(root.path.iterdir()) == []


def test_read_only_missing_regular_file_and_linked_ancestors(root):
    readonly = root.path / 'readonly'
    readonly.mkdir()
    readonly.chmod(0o500)
    try:
        with pytest.raises(WorkCacheError):
            WorkspaceRoot.capture(readonly)
    finally:
        readonly.chmod(0o700)
    regular = root.path / 'file'
    regular.write_bytes(b'unchanged')
    alias = root.path.parent / 'alias'
    alias.symlink_to(root.path, target_is_directory=True)
    for path in (alias, alias / readonly.name, regular, root.path / 'missing'):
        with pytest.raises(WorkCacheError):
            WorkspaceRoot.capture(path)
    assert regular.read_bytes() == b'unchanged'


def test_parent_replaced_by_symlink_to_original(root):
    session = root.temporary()
    old = root.path.rename(root.path.with_name('moved'))
    root.path.symlink_to(old, target_is_directory=True)
    for operation in (session.check, session.cleanup, root.check):
        with pytest.raises(WorkCacheError):
            operation()
    assert (old / Path(session.name).name).is_dir()


def test_free_space_honors_reserved_blocks_and_stops_before_mkdir(root, monkeypatch):
    from types import SimpleNamespace
    fake = SimpleNamespace(f_flag=0, f_bsize=8192, f_frsize=4096, f_bavail=5, f_bfree=100)
    monkeypatch.setattr(wc.os, 'fstatvfs', lambda fd: fake)
    assert root.check(min_free=20480) == 20480
    with pytest.raises(WorkCacheError) as caught:
        root.temporary(min_free=20481)
    assert caught.value.code == 'space'
    assert not list(root.path.iterdir())
    fake.f_flag = os.ST_RDONLY
    with pytest.raises(WorkCacheError):
        root.check()


def test_space_lost_at_creation_preserves_prior_files(root, monkeypatch):
    keep = root.path / 'range.mp4'
    keep.write_bytes(b'other project')
    original = wc._bytes_free
    def space(fd, min_free):
        if os.fstat(fd).st_ino == root.inode and min_free and any(root.path.glob('work-*')):
            raise WorkCacheError('space')
        return original(fd, min_free)
    monkeypatch.setattr(wc, '_bytes_free', space)
    with pytest.raises(WorkCacheError) as caught:
        root.temporary(prefix='work-', min_free=1)
    assert caught.value.code == 'space'
    assert not list(root.path.glob('work-*'))
    assert keep.read_bytes() == b'other project'


@pytest.mark.parametrize('prefix', ('../', 'nested/name', r'a\b', '.', '._side', ' ' * 8, '\0'))
def test_invalid_prefix_cannot_escape(root, prefix):
    with pytest.raises(WorkCacheError):
        root.temporary(prefix=prefix)
    assert not list(root.path.iterdir())


def test_same_name_and_orphan_sidecar_conflicts_not_adopted(root, monkeypatch):
    tokens = iter(('a' * 32, 'b' * 32, 'c' * 32))
    existing = root.path / ('job-' + 'a' * 32)
    existing.mkdir()
    side = root.path / ('._job-' + 'b' * 32)
    side.write_bytes(b'prior')
    monkeypatch.setattr(wc.secrets, 'token_hex', lambda count: next(tokens))
    with root.temporary(prefix='job-') as name:
        assert Path(name) == root.path / ('job-' + 'c' * 32)
    assert not Path(name).exists() and existing.is_dir() and side.read_bytes() == b'prior'


def test_private_directory_and_dup_is_closed_after_use(root):
    first, second = root.temporary(), root.temporary()
    assert first.root is root and first.name != second.name
    with first as path:
        assert isinstance(path, str)
        assert Path(path).parent == root.path
        assert stat.S_IMODE(Path(path).stat().st_mode) == 0o700
        with first.open_fd() as fd:
            assert os.path.samestat(os.fstat(fd), Path(path).lstat())
            with pytest.raises(WorkCacheError):
                first.cleanup()
        with pytest.raises(OSError) as exc:
            os.fstat(fd)
        assert exc.value.errno == errno.EBADF
        first.check(contents=True)
    assert not Path(first.name).exists()
    with pytest.raises(WorkCacheError):
        first.check()
    first.cleanup()
    assert Path(second.name).is_dir()
    second.cleanup()
    assert list(root.path.iterdir()) == []


def test_abandon_never_cleans_even_while_fd_is_held(root):
    session = root.temporary()
    with session.open_fd() as fd:
        session.abandon()
        assert os.path.samestat(os.fstat(fd), Path(session.name).lstat())
    session.abandon()
    session.cleanup()
    assert Path(session.name).is_dir()
    with pytest.raises(WorkCacheError):
        session.check()


@pytest.mark.parametrize('replacement', ('directory', 'symlink'))
def test_session_replaced_before_check_or_cleanup(root, replacement):
    session = root.temporary(allowed=lambda rel: rel == 'range.mp4')
    name = Path(session.name)
    moved = name.rename(root.path / 'moved')
    (moved / 'range.mp4').write_bytes(b'original')
    if replacement == 'directory':
        name.mkdir()
        (name / 'range.mp4').write_bytes(b'other project')
    else:
        name.symlink_to(moved, target_is_directory=True)
    for method in (session.check, session.cleanup):
        with pytest.raises(WorkCacheError):
            method()
    assert (moved / 'range.mp4').read_bytes() == b'original'
    if replacement == 'directory':
        assert (name / 'range.mp4').read_bytes() == b'other project'
    else:
        assert name.is_symlink()


def test_owned_tree_with_relative_allowlist(root):
    reserved = {'range.mp4', 'snapshots', 'snapshots/part.bin'}
    session = root.temporary(allowed=reserved.__contains__)
    where = Path(session.name)
    (where / 'snapshots').mkdir()
    (where / 'snapshots/part.bin').write_bytes(b'partial')
    (where / 'range.mp4').write_bytes(b'temporary')
    session.check(contents=True)
    session.cleanup()
    assert not list(root.path.iterdir())


@pytest.mark.parametrize('bad', ('unknown', 'orphan', 'symlink', 'hardlink', 'fifo', 'fake-pair'))
def test_foreign_entry_preserves_every_sibling(root, bad):
    external = root.path / 'source.bin'
    external.write_bytes(b'do not delete')
    session = root.temporary(allowed={'valid', 'work', 'work/data'}.__contains__)
    temp = Path(session.name)
    good = temp / 'valid'
    good.write_bytes(b'owned')
    (temp / 'work').mkdir()
    entry = temp / 'work/data'
    if bad == 'unknown':
        entry = temp / 'work/notes'
        entry.write_bytes(b'project')
    elif bad == 'orphan':
        entry = temp / 'work/._notes'
        entry.write_bytes(b'custom')
    elif bad == 'fake-pair':
        entry.write_bytes(b'cache')
        entry = entry.with_name('._data')
        entry.write_bytes(b'not metadata')
    elif bad == 'symlink':
        entry.symlink_to(external)
    elif bad == 'hardlink':
        os.link(external, entry)
    else:
        os.mkfifo(entry)
    with pytest.raises(WorkCacheError):
        session.check(contents=True)
    with pytest.raises(WorkCacheError):
        session.cleanup()
    assert entry.lstat() and good.read_bytes() == b'owned'
    assert external.read_bytes() == b'do not delete'


def test_default_only_cleans_an_empty_directory_and_preserves_error(root):
    with pytest.raises(RuntimeError, match='cancelled') as exc:
        with root.temporary() as name:
            saved = Path(name) / 'notes.txt'
            saved.write_text('preserve')
            raise RuntimeError('cancelled')
    assert saved.read_text() == 'preserve'
    assert exc.value.__notes__ == [str(WorkCacheError('cleanup'))]
