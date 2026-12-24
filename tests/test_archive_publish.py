"""Exercise exclusive publication using temporary, synthetic files only."""
import errno
import os
import sys
from pathlib import Path

import pytest

from lumen import archive_publish as publish


def _stage(root):
    stage = root / 'stage'
    (stage / 'media').mkdir(parents=True)
    (stage / 'media/clip').write_bytes(b'clip')
    (stage / 'a.lumen').write_bytes(b'project')
    return stage


@pytest.mark.parametrize('zipped', [True, False])
def test_new_archive_tries_one_exclusive_move(tmp_path, monkeypatch, zipped):
    stage = tmp_path / 'stage.zip' if zipped else _stage(tmp_path)
    if zipped:
        stage.write_bytes(b'zip')
    dest = tmp_path / '剪辑猫 1'
    original, moves, successful = publish._move, [], []

    def observe(src, dst, **kw):
        moves.append((src, dst))
        original(src, dst, **kw)
        successful.append(dst)

    monkeypatch.setattr(publish, '_move', observe)
    publish.publish_archive(stage, dest, as_zip=zipped)
    assert moves == [(stage, dest)]
    if successful:
        assert not stage.exists()
    else:
        assert sys.platform == 'darwin' and stage.exists()
    assert (dest.read_bytes() if zipped else (dest / 'a.lumen').read_bytes()) == (b'zip' if zipped else b'project')


def test_selected_empty_folder_keeps_identity_and_receives_project_last(tmp_path, monkeypatch):
    stage, dest = _stage(tmp_path), tmp_path / 'selected'
    dest.mkdir()
    before = dest.lstat()
    original, order, moved = publish._move, [], []

    def observe(src, dst, **kw):
        order.append(Path(src).name)
        original(src, dst, **kw)
        moved.append(dst)

    monkeypatch.setattr(publish, '_move', observe)
    publish.publish_archive(stage, dest, as_zip=False)
    assert os.path.samestat(before, dest.lstat())
    assert order == ['media', 'a.lumen']
    assert not stage.exists() if moved else sys.platform == 'darwin' and stage.exists()
    assert (dest / 'media/clip').read_bytes() == b'clip'


@pytest.mark.parametrize('zipped', [True, False])
@pytest.mark.parametrize('late', [True, False])
def test_never_replace_an_existing_output(tmp_path, monkeypatch, zipped, late):
    stage = tmp_path / 'stage.zip' if zipped else _stage(tmp_path)
    if zipped:
        stage.write_bytes(b'zip')
    dest = tmp_path / 'target'
    original = publish._move

    def insert():
        if zipped:
            dest.write_bytes(b'owner')
        else:
            dest.mkdir()
            if not late:
                (dest / 'owner').touch()

    def race(src, dst, **kw):
        insert()
        original(src, dst, **kw)

    if late:
        monkeypatch.setattr(publish, '_move', race)
    else:
        insert()
    with pytest.raises(FileExistsError):
        publish.publish_archive(stage, dest, as_zip=zipped)
    assert stage.exists()
    if zipped:
        assert dest.read_bytes() == b'owner'
    else:
        assert sorted(p.name for p in publish._children(dest)) == ([] if late else ['owner'])


@pytest.mark.parametrize('collision', ['a.lumen', 'unrelated', None])
def test_selected_folder_failure_preserves_external_entries(tmp_path, monkeypatch, collision):
    stage, dest = _stage(tmp_path), tmp_path / 'selected'
    dest.mkdir()
    original = publish._move

    def fail(src, dst, **kw):
        if src == stage / 'a.lumen':
            if collision is None:
                raise OSError('simulated disk failure')
            (dest / collision).write_bytes(b'owner')
        original(src, dst, **kw)

    monkeypatch.setattr(publish, '_move', fail)
    with pytest.raises(OSError):
        publish.publish_archive(stage, dest, as_zip=False)
    assert (stage / 'media/clip').read_bytes() == b'clip'
    assert (stage / 'a.lumen').read_bytes() == b'project'
    assert list(publish._children(dest)) == ([dest / collision] if collision else [])
    if collision:
        assert (dest / collision).read_bytes() == b'owner'


@pytest.mark.skipif(os.name == 'nt', reason='Creating Windows symlinks requires developer mode')
@pytest.mark.parametrize('where', ['target', 'dangling', 'staged'])
def test_archive_rejects_links(tmp_path, where):
    stage, dest, external = _stage(tmp_path), tmp_path / 'selected', tmp_path / 'external'
    if where != 'dangling':
        external.mkdir()
    link = stage / 'media/link' if where == 'staged' else dest
    link.symlink_to(external, target_is_directory=True)
    with pytest.raises((ValueError, FileExistsError)):
        publish.publish_archive(stage, dest, as_zip=False)
    assert link.is_symlink() and stage.is_dir()
    if where != 'dangling':
        assert not list(external.iterdir())


def test_rollback_never_moves_a_substituted_directory(tmp_path, monkeypatch):
    stage, dest = _stage(tmp_path), tmp_path / 'selected'
    dest.mkdir()
    original = publish._move

    def change(src, dst, **kw):
        if src == stage / 'a.lumen':
            (dest / 'media').rename(tmp_path / 'moved')
            (dest / 'media').mkdir()
            (dest / 'media/owner').write_bytes(b'owner')
        original(src, dst, **kw)

    monkeypatch.setattr(publish, '_move', change)
    with pytest.raises(FileExistsError):
        publish.publish_archive(stage, dest, as_zip=False)
    assert (dest / 'media/owner').read_bytes() == b'owner'
    assert (tmp_path / 'moved/clip').read_bytes() == b'clip'
    assert (stage / 'a.lumen').read_bytes() == b'project'


@pytest.fixture
def unsupported(monkeypatch):
    if os.name == 'nt':
        pytest.skip('Darwin-only copy fallback')
    def unavailable(*args, **kwargs):
        raise OSError(errno.ENOTSUP, 'exclusive rename unavailable')
    monkeypatch.setattr(publish, '_move', unavailable)
    monkeypatch.setattr(publish.sys, 'platform', 'darwin')


@pytest.mark.parametrize('mode', ['zip', 'new', 'existing'])
def test_fallback_cancels_between_chunks_and_rolls_back_only_own_entries(tmp_path, unsupported, mode):
    stage, dest = _stage(tmp_path), tmp_path / 'target'
    if mode == 'existing':
        dest.mkdir()
    data = b'a' * (3 * 1024 * 1024)
    (stage / 'media/clip').write_bytes(data)
    if mode == 'zip':
        stage = stage / 'media/clip'
    target = dest if mode == 'zip' else dest / 'media/clip'

    def cancel():
        if target.exists() and 0 < target.stat().st_size < len(data):
            if mode == 'existing':
                (dest / 'owner').write_bytes(b'external')
            raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        publish.publish_archive(stage, dest, as_zip=mode == 'zip', check=cancel)
    if mode == 'existing':
        assert list(publish._children(dest)) == [dest / 'owner']
        assert (dest / 'owner').read_bytes() == b'external'
    else:
        assert not dest.exists()


def test_fallback_checks_extra_space_before_creating_output(tmp_path, unsupported, monkeypatch):
    usage = publish.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(publish.shutil, 'disk_usage', lambda path: usage._replace(free=0))
    stage, dest = _stage(tmp_path), tmp_path / 'target'
    with pytest.raises(OSError) as caught:
        publish.publish_archive(stage, dest, as_zip=False)
    assert caught.value.errno == errno.ENOSPC and not dest.exists()


def test_access_denial_does_not_trigger_copy(tmp_path, monkeypatch):
    stage, dest = _stage(tmp_path), tmp_path / 'target'
    def deny(*args, **kwargs):
        raise PermissionError(errno.EACCES, 'denied')
    monkeypatch.setattr(publish, '_move', deny)
    with pytest.raises(PermissionError):
        publish.publish_archive(stage, dest, as_zip=False)
    assert not dest.exists()


def test_injected_nested_child_survives_rollback(tmp_path, monkeypatch):
    stage, dest = _stage(tmp_path), tmp_path / 'target'
    dest.mkdir()
    (stage / 'media/nested').mkdir()
    original = publish._move

    def inject(src, dst, **kw):
        if src == stage / 'a.lumen':
            (dest / 'media/nested/external').write_bytes(b'owner')
            raise OSError('interrupted')
        original(src, dst, **kw)

    monkeypatch.setattr(publish, '_move', inject)
    with pytest.raises(OSError):
        publish.publish_archive(stage, dest, as_zip=False)
    assert (dest / 'media/nested/external').read_bytes() == b'owner'


def test_fallback_replaced_file_survives_cancel(tmp_path, unsupported):
    stage = tmp_path / 'stage.zip'
    stage.write_bytes(b'a' * (3 * 1024 * 1024))
    dest = tmp_path / 'target.zip'
    foreign = tmp_path / 'incoming'
    foreign.write_bytes(b'external')

    def cancel():
        if dest.exists() and dest.stat().st_size:
            foreign.replace(dest)
            raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        publish.publish_archive(stage, dest, as_zip=True, check=cancel)
    assert dest.read_bytes() == b'external'


def test_fallback_does_not_replace_an_existing_appledouble(tmp_path, unsupported):
    stage = tmp_path / 'stage.zip'
    stage.write_bytes(b'data')
    dest = tmp_path / 'target.zip'
    metadata = tmp_path / '._target.zip'
    metadata.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        publish.publish_archive(stage, dest, as_zip=True)
    assert metadata.read_bytes() == b'existing' and not dest.exists()
