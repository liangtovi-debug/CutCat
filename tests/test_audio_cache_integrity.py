"""Real file publications. Never touch a user's cache or launch a backend."""
import hashlib
import os
from pathlib import Path
import sys
import threading

import pytest

from lumen import audio_media_import as imp
from lumen.audio_links import AudioImportError


DATA = b'authorized fixture bytes'


def target(root, name='clip.wav', data=DATA):
    return root / (hashlib.sha256(data).hexdigest()[:24] + '-' + name)


def fixture(root):
    source = root / 'staged.wav'
    source.write_bytes(DATA)
    cache = root / 'cache'
    cache.mkdir()
    return source, cache, target(cache)


@pytest.mark.parametrize('wrong', [b'corrupted fixture', b'x' * len(DATA), b''])
def test_corrupt_cache_is_never_reused_or_overwritten(tmp_path, wrong):
    src, cache, dst = fixture(tmp_path)
    dst.write_bytes(wrong)
    before = dst.stat()
    with pytest.raises(AudioImportError):
        imp._publish(src, cache, 'clip.wav', None)
    assert dst.read_bytes() == wrong and os.path.samestat(before, dst.stat())
    assert src.read_bytes() == DATA


@pytest.mark.parametrize('kind', ['link', 'matching-link', 'broken', 'folder', 'hardlink'])
def test_refuse_ambiguous_entry(tmp_path, kind):
    src, cache, dst = fixture(tmp_path)
    other = tmp_path / 'other'
    value = DATA if kind in ('matching-link', 'hardlink') else b'unrelated fixture'
    if kind != 'broken':
        other.write_bytes(value)
    if kind == 'folder':
        dst.mkdir()
    elif kind == 'hardlink':
        os.link(other, dst)
    else:
        try:
            dst.symlink_to(other)
        except OSError as exc:
            if sys.platform == 'win32' and exc.winerror == 1314:
                pytest.skip('Symbolic link privilege unavailable')
            raise
    before = dst.lstat()
    with pytest.raises(AudioImportError):
        imp._publish(src, cache, 'clip.wav', None)
    assert os.path.samestat(before, dst.lstat()) and src.read_bytes() == DATA
    assert not other.exists() if kind == 'broken' else other.read_bytes() == value


def test_verified_reuse_is_read_only(tmp_path):
    src, cache, dst = fixture(tmp_path)
    dst.write_bytes(DATA)
    before = dst.stat()
    assert imp._publish(src, cache, 'clip.wav', None) == dst
    assert dst.read_bytes() == DATA and src.read_bytes() == DATA
    assert os.path.samestat(before, dst.stat()) and dst.stat().st_mtime_ns == before.st_mtime_ns
    assert list(cache.iterdir()) == [dst]


def test_conflict_arriving_during_vacancy_check_wins(tmp_path, monkeypatch):
    src, cache, dst = fixture(tmp_path)
    real = os.stat
    def intercept(path, *args, **kwargs):
        try:
            return real(path, *args, **kwargs)
        except FileNotFoundError:
            if path in (dst, str(dst), dst.name):
                with dst.open('xb') as stream:
                    stream.write(b'competing writer')
            raise
    monkeypatch.setattr(os, 'stat', intercept)
    with pytest.raises(AudioImportError):
        imp._publish(src, cache, 'clip.wav', None)
    assert dst.read_bytes() == b'competing writer' and src.read_bytes() == DATA


def pair(tmp_path, cancel=None):
    from lumen.audio_cache import AudioCache, snapshot_file
    cache = AudioCache(tmp_path / 'cache', cancel)
    group = []
    for label in ('first.wav', 'second.wav'):
        src = tmp_path / label
        src.write_bytes(DATA)
        group.append((snapshot_file(src), label))
    return cache, group


@pytest.mark.parametrize('label', ['../other', 'x/../../other', r'a\..\b', 'x:stream', 'x.wav ', 'x.', 'a\nb', ''])
def test_cache_name_never_escapes_or_becomes_an_alternate_stream(tmp_path, label):
    src, cache, _ = fixture(tmp_path)
    with pytest.raises(AudioImportError):
        imp._publish(src, cache, label, None)
    assert src.read_bytes() == DATA and not list(cache.iterdir())


def test_cannot_publish_a_link_or_use_a_linked_root(tmp_path):
    src, cache, _ = fixture(tmp_path)
    link = tmp_path / 'alias'
    try:
        link.symlink_to(cache, target_is_directory=True)
    except OSError as exc:
        if sys.platform == 'win32' and exc.winerror == 1314:
            pytest.skip('Symbolic link privilege unavailable')
        raise
    with pytest.raises(AudioImportError):
        imp._publish(src, link, 'a.wav', None)
    staged = tmp_path / 'alias.wav'
    staged.symlink_to(src)
    with pytest.raises(AudioImportError):
        imp._publish(staged, cache, 'a.wav', None)
    assert src.read_bytes() == DATA and not list(cache.iterdir())


@pytest.mark.parametrize('failure', ['cancel', 'foreign', 'space', 'corruption', 'io'])
@pytest.mark.parametrize('existing', [False, True])
def test_second_failure_preserves_existing_and_never_returns_partial_group(
        tmp_path, monkeypatch, existing, failure):
    import errno
    from lumen.png_publish import _Folder
    stop = threading.Event()
    cache, entries = pair(tmp_path, stop)
    a, b = [target(cache.root, name) for _, name in entries]
    if existing:
        a.write_bytes(DATA)
        saved = a.stat()
    real = _Folder.write

    def write(folder, name, chunks, check):
        if name == b.name:
            assert a.read_bytes() == DATA
            if failure == 'cancel':
                stop.set()
            elif failure == 'space':
                raise OSError(errno.ENOSPC, 'full')
            elif failure == 'foreign':
                b.write_bytes(b'unrelated')
            elif failure == 'corruption':
                real(folder, name, chunks, check)
                b.write_bytes(b'changed in place')
                return
            elif failure == 'io':
                def broken(source):
                    yield from source
                    raise OSError(errno.EIO, 'failed to read')
                chunks = broken(chunks)
        real(folder, name, chunks, check)

    monkeypatch.setattr(_Folder, 'write', write)
    with pytest.raises(AudioImportError):
        cache.publish_group(entries)
    if existing:
        assert a.read_bytes() == DATA and os.path.samestat(saved, a.stat())
    else:
        assert not a.exists()
    if failure in ('foreign', 'corruption'):
        assert b.read_bytes() == (b'unrelated' if failure == 'foreign' else b'changed in place')
    else:
        assert not b.exists()
    assert all(stamp.path.read_bytes() == DATA for stamp, _ in entries)


@pytest.mark.parametrize('phase', ['full', 'cancel', 'source', 'replacement', 'progress'])
def test_group_rechecks_both_outputs_and_original_at_last_progress(tmp_path, phase):
    from lumen.audio_cache import snapshot_file
    stop = threading.Event()
    cache, group = pair(tmp_path, stop)
    src = tmp_path / 'input.mkv'
    src.write_bytes(DATA)
    a, b = [target(cache.root, name) for _, name in group]

    def late(value):
        assert value == 1. and a.exists() and b.exists()
        if phase == 'cancel':
            stop.set()
        elif phase == 'source':
            src.rename(tmp_path / 'old')
            src.write_bytes(DATA)
        elif phase == 'replacement':
            a.rename(tmp_path / 'original')
            a.write_bytes(DATA)
        elif phase == 'full':
            old = a.stat()
            a.write_bytes(b'Z'*len(DATA))
            os.utime(a, ns=(old.st_atime_ns, old.st_mtime_ns))
        elif phase == 'progress':
            raise AudioImportError('Cancelled by caller')

    with pytest.raises(AudioImportError):
        cache.publish_group(group, sources=(snapshot_file(src),), progress=late)
    assert not b.exists()
    if phase == 'replacement':
        assert a.read_bytes() == DATA
    elif phase == 'full':
        assert a.read_bytes() == b'Z'*len(DATA)
    else:
        assert not a.exists()


def test_lease_blocks_concurrent_reuse_until_gui_commit_or_rollback(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from lumen.audio_cache import ImportBatch
    cache, entries = pair(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with ImportBatch() as lease:
            with lease.capture():
                paths = cache.publish_group(entries)
            with pytest.raises(AudioImportError):
                pool.submit(cache.publish_group, entries).result(timeout=5)
            for path in paths:
                assert path.read_bytes() == DATA
        assert not any(path.exists() for path in paths)
        with ImportBatch() as lease:
            with lease.capture():
                assert cache.publish_group(entries) == paths
            lease.check(paths)
            lease.accept()
        original = [p.stat() for p in paths]
        assert pool.submit(cache.publish_group, entries).result(timeout=5) == paths
        assert all(os.path.samestat(p.stat(), saved) for p, saved in zip(paths, original))


def test_free_space_and_staging_directory_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lumen import audio_cache
    cache, group = pair(tmp_path)
    monkeypatch.setattr(audio_cache.shutil, 'disk_usage', lambda _: SimpleNamespace(free=cache.reserve+len(DATA)))
    with pytest.raises(AudioImportError, match='space'):
        cache.publish_group(group)
    assert not list(cache.root.iterdir())
    with pytest.raises(AudioImportError):
        with cache.staging('.voice-') as d:
            d.rename(tmp_path / 'kept')
            d.mkdir()
            (d / 'not-ours').write_bytes(DATA)
    assert (d / 'not-ours').read_bytes() == DATA


def test_staged_or_reused_replacement_while_reading(tmp_path, monkeypatch):
    from lumen import audio_cache
    src, cache, dst = fixture(tmp_path)
    dst.write_bytes(DATA)
    real = audio_cache._reader
    def swap(stamp):
        handle = real(stamp)
        if stamp.path == dst:
            dst.rename(tmp_path / 'before')
            dst.write_bytes(DATA)
        return handle
    monkeypatch.setattr(audio_cache, '_reader', swap)
    with pytest.raises(AudioImportError):
        imp._publish(src, cache, 'clip.wav', None)
    assert dst.read_bytes() == DATA and src.read_bytes() == DATA


@pytest.mark.parametrize('entry', ['cache', 'folder', 'staged'])
def test_windows_reparse_attribute_on_plain_file_or_directory(tmp_path, monkeypatch, entry):
    from types import SimpleNamespace
    src, cache, dst = fixture(tmp_path)
    dst.write_bytes(DATA)
    before = Path.lstat
    which = {'cache': dst, 'folder': cache, 'staged': src}[entry]
    def spoof(p, *a, **kw):
        info = before(p, *a, **kw)
        if p != which:
            return info
        attrs = {k: getattr(info, k) for k in dir(info) if k.startswith('st_')}
        return SimpleNamespace(**{**attrs, 'st_file_attributes': 0x400})
    monkeypatch.setattr(Path, 'lstat', spoof)
    with pytest.raises(AudioImportError):
        imp._publish(src, cache, 'clip.wav', None)
    assert dst.read_bytes() == src.read_bytes() == DATA


@pytest.mark.parametrize('kind', ['link', 'extract'])
def test_reject_after_probe_change_and_final_progress_cancellation(tmp_path, monkeypatch, kind):
    from test_audio_media_import import _fake_url, _movie, _wav
    download = kind == 'link'
    if download:
        _fake_url(monkeypatch, _wav())
        source = 'https://cdn.example/fixture.wav'
    else:
        source = _movie(tmp_path)
        old = source.read_bytes()
    original = imp.probe
    cache = tmp_path / 'cache'
    def changed(path):
        result = original(path)
        with Path(path).open('ab') as stream:
            stream.write(b'changed')
        return result
    monkeypatch.setattr(imp, 'probe', changed)
    with pytest.raises(AudioImportError):
        imp.prepare_audio_media(source, cache)
    # A foreign writer appended bytes to the sealed temporary. Ownership
    # is now ambiguous, so preserve that file but publish nothing.
    folder, = cache.iterdir()
    assert folder.name.startswith('.import-')
    changed_file, = folder.iterdir()
    assert changed_file.read_bytes().endswith(b'changed')
    cache = tmp_path / 'clean-cache'
    monkeypatch.setattr(imp, 'probe', original)
    stop = threading.Event()
    with pytest.raises(AudioImportError):
        imp.prepare_audio_media(source, cache, stop, lambda n: stop.set() if n == 1. else None)
    assert not list(cache.iterdir())
    if not download:
        assert source.read_bytes() == old


@pytest.mark.parametrize('phase', ['queued', 'local', 'late-link'])
def test_acceptance_rechecks_file_content_and_identity(tmp_path, monkeypatch, phase):
    from lumen import audio_cache
    from lumen.audio_cache import ImportBatch
    from test_audio_media_import import _wav

    cache, group = pair(tmp_path)
    with ImportBatch() as lease:
        with lease.capture():
            if phase == 'local':
                path = tmp_path / 'solo.wav'
                path.write_bytes(_wav())
                imp.prepare_audio_media(path, cache.root)
            elif phase == 'late-link':
                from lumen.png_publish import _Folder
                write = _Folder.write
                def link_after_create(self, name, *args):
                    write(self, name, *args)
                    os.link(self.path / name, tmp_path/'second-name')
                monkeypatch.setattr(_Folder, 'write', link_after_create)
                with pytest.raises(AudioImportError):
                    cache.publish_group(group[:1])
                assert (tmp_path/'second-name').read_bytes() == DATA
                return
            else:
                paths = cache.publish_group(group)
                path = paths[1]
        info = path.stat()
        if phase == 'local':
            path.rename(tmp_path / 'away')
            path.write_bytes(_wav())
        else:
            def coarse(a, b):
                return os.path.samestat(a, b) and a.st_size == b.st_size and a.st_mtime_ns == b.st_mtime_ns
            monkeypatch.setattr(audio_cache, 'same_file_state', coarse)
            monkeypatch.setattr(audio_cache, 'path_matches_descriptor', coarse)
            path.write_bytes(b'Z'*len(DATA))
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        with pytest.raises(AudioImportError):
            lease.check()
    assert path.read_bytes() == (_wav() if phase == 'local' else b'Z'*len(DATA))


@pytest.mark.parametrize('event', ['download', 'extracted', 'extra', 'foreign', 'late_extra'])
def test_progress_cannot_redirect_staging_or_delete_foreign_children(tmp_path, monkeypatch, event):
    from lumen.audio_cache import ImportBatch
    from test_audio_media_import import _fake_url, _wav, _movie
    cache, pair_entries = pair(tmp_path)
    if event == 'download':
        _fake_url(monkeypatch, _wav())
        source = 'https://cdn.example/fixture.wav'
    else:
        source = _movie(tmp_path)
    seen = []
    def replace(value):
        if seen or value < (1 if event in ('foreign', 'late_extra') else .8):
            return
        folder, = cache.root.glob('.import-*')
        if event in ('extra', 'late_extra'):
            victim = folder/'private'
        else:
            victim, = folder.glob('*.wav')
            victim.rename(tmp_path/'moved')
        victim.write_bytes(_wav())
        seen.append(victim)
    with ImportBatch() as lease:
        with lease.capture():
            previous = cache.publish_group(pair_entries)
            with pytest.raises(AudioImportError):
                imp.prepare_audio_media(source, cache.root, progress=replace)
        lease.check(previous)
        lease.accept()
    assert seen and seen[0].read_bytes() == _wav()
    assert sorted(cache.root.glob('*.wav')) == sorted(previous)


@pytest.mark.parametrize('name', ['linked-fixture.wav', 'extracted.wav'])
def test_unowned_output_is_never_claimed_during_failure_cleanup(tmp_path, name):
    from lumen.audio_cache import expect_output
    cache, _ = pair(tmp_path)
    with pytest.raises(AudioImportError):
        with cache.staging('.import-') as folder:
            target = expect_output(folder / name)
            target.write_bytes(b'someone else')
            with target.open('xb'):
                pytest.fail('not exclusive')
    assert target.read_bytes() == b'someone else'


@pytest.mark.parametrize('reason', ['Audio import cancelled.', 'Selected decoder rejected the stream.'])
def test_unclaimed_partial_never_masks_the_original_error(tmp_path, reason):
    from lumen.audio_cache import expect_output
    cache, pair_entries = pair(tmp_path)
    with pytest.raises(AudioImportError) as error:
        with cache.staging('.import-') as folder:
            path = expect_output(folder / 'extracted.wav')
            published = cache.publish_group(pair_entries)
            path.write_bytes(b'partial output with uncertain ownership')
            raise AudioImportError(reason)
    assert str(error.value) == reason
    assert error.value.__notes__ and all(str(folder) not in s for s in error.value.__notes__)
    assert path.read_bytes() == b'partial output with uncertain ownership'
    assert not any(p.exists() for p in published)
