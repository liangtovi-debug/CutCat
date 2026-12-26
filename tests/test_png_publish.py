"""Output transaction tests. Encoded RGB content is covered in test_png_sequence_media."""
import errno
import os
from pathlib import Path
import sys
from threading import Event
import unicodedata

import pytest

from lumen import png_publish as png
from lumen.render import ExportCancellation, RenderCancelled, RenderError


def _destination(dest, n=2, *, cancel=None, progress=None, prefix='x_'):
    return png.png_destination(dest, prefix, n, 32, 24, 8, cancel, progress)


def _pngs(dest):
    # On exFAT the OS can create one AppleDouble per frame. Reject any
    # unexpected companion or unrelated file, including hidden files.
    files = {}
    for item in dest.iterdir():
        if item.name.startswith('._'):
            assert sys.platform == 'darwin' and (dest / item.name[2:]).is_file()
            assert item.read_bytes().startswith(bytes.fromhex('0005160700020000'))
        else:
            assert item.suffix == '.png'
            files[unicodedata.normalize('NFC', item.name)] = item.read_bytes()
    return files


def test_private_staging_exact_bytes_one_based_names_and_folder_identity(tmp_path):
    dest = tmp_path / '导出'
    dest.mkdir()
    before = dest.lstat()
    report = []
    with _destination(dest, prefix='../样é/ -_%",', progress=report.append) as (out, emit):
        assert out == dest
        emit(b'a')
        emit(b'b')
        assert not list(dest.glob('*.png'))
        assert all(0 <= x < 1 for x in report)
    assert report == sorted(report) and report[-1] == 1
    assert os.path.samestat(before, dest.lstat())
    assert _pngs(dest) == {
        '样é-_000001.png': b'a', '样é-_000002.png': b'b'}
    assert png.png_prefix('...') == png.png_prefix('') == 'frame_'
    assert png.png_prefix('2.a_3') == '2a_3'


@pytest.mark.parametrize('items', [[], [b''], [1], [bytearray(b'1')], [b'x'], [b'a', b'b', b'c']])
def test_bad_data_or_count_leaves_no_public_or_private_files(tmp_path, items):
    with pytest.raises(RenderError):
        with _destination(tmp_path / 'A' / 'B') as (_, emit):
            for item in items:
                emit(item)
    assert not list(tmp_path.iterdir())


def test_body_error_discards_even_a_complete_sequence(tmp_path):
    with pytest.raises(RuntimeError, match='sentinel'):
        with _destination(tmp_path / 'out') as (_, emit):
            emit(b'a')
            emit(b'b')
            raise RuntimeError('sentinel')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('depth', [8, 16])
def test_reserve_covers_an_extra_frame_and_per_file_cluster_rounding(tmp_path, depth):
    frame, headroom = png._space(tmp_path, 1920, 1080, depth)
    assert frame > 1920 * 1080 * 3 * depth // 8
    if sys.platform == 'darwin' and tmp_path.stat().st_dev == Path('/private/tmp').stat().st_dev:
        assert headroom == 8 * 1024**3
    else:
        assert headroom >= 256 * 1024**2
    if hasattr(os, 'statvfs'):
        cluster = os.statvfs(tmp_path).f_frsize
        assert frame % cluster == 0
        assert frame >= 1920 * 1080 * 3 * depth // 8 + 2 * cluster
    assert png.png_required_bytes(tmp_path, 300, 1920, 1080, depth) == 301 * frame + headroom


@pytest.mark.parametrize('phase', ['preflight', 'stage', 'publish'])
def test_low_space_never_leaves_a_partial_sequence(tmp_path, phase, monkeypatch):
    def no_space():
        from types import SimpleNamespace
        monkeypatch.setattr(png.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    if phase == 'preflight':
        no_space()
    with pytest.raises(RenderError, match='disk space'):
        with _destination(tmp_path / 'out') as (_, emit):
            assert phase != 'preflight'
            emit(b'a')
            if phase == 'stage':
                no_space()
            emit(b'b')
            if phase == 'publish':
                no_space()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('when', ['before', 'during', 'late', 'publish'])
@pytest.mark.parametrize('token', [Event, ExportCancellation])
def test_cancel_staging_and_final_publication(tmp_path, when, token):
    cancel = token()
    progress = []

    def observe(value):
        progress.append(value)
        if (when == 'during' and value > 0) or (when == 'publish' and value > .85):
            cancel.set()

    dest = tmp_path / 'existing'
    dest.mkdir()
    if when == 'before':
        cancel.set()
    with pytest.raises(RenderCancelled):
        with _destination(dest, cancel=cancel, progress=observe) as (_, emit):
            assert when != 'before'
            emit(b'a')
            emit(b'b')
            if when == 'late':
                cancel.set()
    assert dest.is_dir() and not list(dest.iterdir())
    assert 1 not in progress


def test_cancellation_after_commit_never_undoes_a_success(tmp_path):
    cancel = ExportCancellation()
    with _destination(tmp_path, cancel=cancel,
                      progress=lambda value: cancel.set() if value == 1 else None) as (_, emit):
        emit(b'a')
        emit(b'b')
    assert not cancel.is_set()
    assert sorted(_pngs(tmp_path).values()) == [b'a', b'b']


@pytest.mark.parametrize('time', ['before', 'during', 'at_move', 'after_one', 'last'])
def test_same_name_races_and_unrelated_additions_survive(tmp_path, time, monkeypatch):
    dest = tmp_path / 'selected'
    dest.mkdir()
    outsider = dest / ('new.txt' if time == 'last' else 'x_000002.png')
    original_move = png._move
    if time == 'before':
        outsider.write_bytes(b'keep')
    if time == 'at_move':
        def collision(*args, **kwargs):
            if Path(args[1]).name == outsider.name:
                outsider.write_bytes(b'keep')
            original_move(*args, **kwargs)
        monkeypatch.setattr(png, '_move', collision)

    def observe(fraction):
        if (time == 'after_one' and .85 < fraction < .99) or (time == 'last' and fraction == .99):
            outsider.write_bytes(b'keep')

    with pytest.raises(RenderError):
        with _destination(dest, progress=observe) as (_, emit):
            emit(b'a')
            if time == 'during':
                outsider.write_bytes(b'keep')
            emit(b'b')
    assert outsider.read_bytes() == b'keep'
    assert [f for f in dest.iterdir() if not f.name.startswith('._')] == [outsider]


@pytest.mark.parametrize('replace', [True, False])
def test_modified_frame_is_not_deleted_on_rollback(tmp_path, replace):
    first = tmp_path / 'x_000001.png'

    def change(fraction):
        if .85 < fraction < .99:
            original = first.lstat()
            if replace:
                first.unlink()
            first.write_bytes(b'X')
            os.utime(first, ns=(original.st_atime_ns, original.st_mtime_ns))

    with pytest.raises(RenderError):
        with _destination(tmp_path, progress=change) as (_, emit):
            emit(b'a')
            emit(b'b')
    assert [f for f in tmp_path.iterdir() if not f.name.startswith('._')] == [first]
    assert first.read_bytes() == b'X'


@pytest.mark.skipif(os.name == 'nt', reason='Symlink creation requires a Windows system setting')
@pytest.mark.parametrize('link', ['folder', 'ancestor', 'dangling', 'frame'])
def test_symlink_never_followed(tmp_path, link):
    owner = tmp_path / 'owner'
    owner.mkdir()
    (owner / 'owned').write_bytes(b'original')
    before = {file.name: file.read_bytes() for file in owner.iterdir()}
    dest = tmp_path / 'out'
    if link == 'frame':
        dest.mkdir()
    else:
        dest.symlink_to(tmp_path / 'gone' if link == 'dangling' else owner, target_is_directory=True)
    with pytest.raises(RenderError):
        with _destination(dest / 'child' if link == 'ancestor' else dest) as (_, emit):
            assert link == 'frame'
            emit(b'a')
            (dest / 'x_000002.png').symlink_to(owner / 'owned')
            emit(b'b')
    assert {file.name: file.read_bytes() for file in owner.iterdir()} == before
    assert (owner / 'owned').read_bytes() == b'original'
    assert (dest / 'x_000002.png' if link == 'frame' else dest).is_symlink()


@pytest.mark.skipif(os.name == 'nt', reason='macOS/POSIX directory handles')
@pytest.mark.parametrize('phase', ['staging', 'publish'])
@pytest.mark.parametrize('link', [True, False], ids=['symlink', 'regular'])
@pytest.mark.parametrize('ancestor', [True, False])
def test_directory_swap_never_publishes_into_replacement(tmp_path, phase, link, ancestor):
    dest = tmp_path / 'one' / 'two'
    dest.mkdir(parents=True)
    original = tmp_path / 'renamed'
    parent = dest.parent if ancestor else dest
    replacement = tmp_path / 'owner' if link else parent

    def swap(fraction):
        if (phase == 'staging' and 0 < fraction < .85) or (phase == 'publish' and .85 < fraction < .99):
            parent.rename(original)
            current = replacement / 'two' if ancestor else replacement
            current.mkdir(parents=True)
            (current / 'x_000001.png').write_bytes(b'owner')
            if link:
                parent.symlink_to(replacement, target_is_directory=True)

    with pytest.raises(RenderError):
        with _destination(dest, progress=swap) as (_, emit):
            emit(b'a')
            emit(b'b')
    assert (dest / 'x_000001.png').read_bytes() == b'owner'
    assert not (dest / 'x_000002.png').exists()
    assert not list((original / 'two' if ancestor else original).iterdir())


@pytest.mark.parametrize('exc', [errno.EIO, errno.EACCES, errno.ENOSPC])
def test_write_error_cleans_partial_file(tmp_path, monkeypatch, exc):
    with pytest.raises(RenderError):
        with _destination(tmp_path) as (_, emit):
            emit(b'first')
            def fail(fd):
                raise OSError(exc, 'failure')
            monkeypatch.setattr(os, 'fsync', fail)
            emit(b'second')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('args', [(0, 1, 1, 8), (False, 1, 1, 8), (1, 1, 1, 10),
                                  (1, 1, -1, 16), (1, 1, 1, 8.0)])
def test_invalid_frame_budget_is_rejected_before_staging(tmp_path, args):
    with pytest.raises(RenderError, match='frame data'):
        with png.png_destination(tmp_path / 'invalid', '', *args):
            pytest.fail('should not start rendering')
    assert not list(tmp_path.iterdir())


def test_prefix_length_guard_before_any_writes(tmp_path):
    with pytest.raises(RenderError, match='prefix is too long'):
        with _destination(tmp_path, prefix='x' * 250):
            pytest.fail('should not start rendering')
    assert not list(tmp_path.iterdir())


def test_competing_exporter_never_wins_by_overwriting(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    ready, release = Event(), Event()

    def pause_after_first_publish(fraction):
        if .85 < fraction < .99:
            ready.set()
            assert release.wait(timeout=10)

    def export():
        with _destination(tmp_path, progress=pause_after_first_publish) as (_, emit):
            emit(b'from A')
            emit(b'from A')
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(export)
        try:
            assert ready.wait(timeout=10)
            with pytest.raises(RenderError, match='empty folder'):
                with _destination(tmp_path) as (_, emit):
                    emit(b'from B')
            with (tmp_path / 'x_000002.png').open('xb') as stream:
                stream.write(b'from another application')
        finally:
            release.set()
        with pytest.raises(RenderError):
            future.result(timeout=10)
    assert _pngs(tmp_path) == {'x_000002.png': b'from another application'}


@pytest.mark.skipif(sys.platform != 'darwin', reason='Darwin exFAT exclusive-copy publication')
@pytest.mark.parametrize('when', ['first_copy', 'second_copy'])
@pytest.mark.parametrize('condition', ['cancel', 'fsync', 'late_name'])
def test_no_overwrite_or_partial_files_on_exclusive_copy(tmp_path, monkeypatch, when, condition):
    original_fsync = os.fsync
    cancel = ExportCancellation()
    target_name = 'x_000001.png' if when == 'first_copy' else 'x_000002.png'
    attempt = False

    def fail_rename(src, dst, **kw):
        nonlocal attempt
        if Path(dst).name == target_name:
            attempt = True
            if condition == 'late_name':
                (tmp_path / target_name).write_bytes(b'owner')
        raise OSError(errno.ENOTSUP, 'volume cannot atomically move')

    def after_write(fd):
        if attempt:
            if condition == 'fsync':
                raise OSError(errno.ENOSPC, 'insufficient space')
            if condition == 'cancel':
                cancel.set()
        return original_fsync(fd)
    monkeypatch.setattr(png, '_move', fail_rename)
    monkeypatch.setattr(os, 'fsync', after_write)
    with pytest.raises(RenderCancelled if condition == 'cancel' else RenderError):
        with _destination(tmp_path, cancel=cancel) as (_, emit):
            emit(b'first')
            emit(b'second')
    assert attempt
    assert _pngs(tmp_path) == ({target_name: b'owner'} if condition == 'late_name' else {})


def test_staged_tampering_is_not_published(tmp_path):
    with pytest.raises(RenderError):
        with _destination(tmp_path) as (_, emit):
            emit(b'first')
            emit(b'second')
            first, = tmp_path.glob('.cutcat-png-*/x_000001.png')
            first.write_bytes(b'other')
    assert not list(tmp_path.glob('x_*.png'))
    # Unexpected private entries are never removed under an attacker's identity.
    assert first.read_bytes() == b'other'


def test_escaped_emitter_fails_closed_after_context(tmp_path):
    with _destination(tmp_path, n=1) as (_, emit):
        emit(b'first')
    with pytest.raises(RenderError):
        emit(b'late')
    assert _pngs(tmp_path) == {'x_000001.png': b'first'}


def test_unrelated_addition_during_final_verification_rolls_back(tmp_path, monkeypatch):
    chunks = png._Folder.chunks
    injected = False

    def read(self, name, check):
        nonlocal injected
        yield from chunks(self, name, check)
        if self.path == tmp_path and name.endswith('000002.png') and not injected:
            injected = True
            (tmp_path / 'extra.png').write_bytes(b'keep')

    monkeypatch.setattr(png._Folder, 'chunks', read)
    with pytest.raises(RenderError, match='empty folder'):
        with _destination(tmp_path) as (_, emit):
            emit(b'first')
            emit(b'second')
    assert _pngs(tmp_path) == {'extra.png': b'keep'}
