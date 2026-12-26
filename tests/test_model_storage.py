"""Offline model-store tests. No vendor model, executable or network connection."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
from threading import Event
from urllib.error import URLError

import pytest

from lumen import asr_builtin as builtin, asr_model_download as transfer, model_hub as hub
from lumen.asr import ASRCancelled

WHISPER = next(spec for spec in hub.MODEL_REGISTRY if spec.id == 'whisper_asr')
MANUAL = hub.MODEL_REGISTRY[0]
PAYLOAD = b'A' * 2048
PIN = sha256(PAYLOAD).hexdigest()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(transfer, 'build_opener', lambda *_: pytest.fail('unexpected network'))


@pytest.fixture
def pack(monkeypatch):
    base = replace(transfer.PACKS['ggml-base-q5_1.bin'], size=len(PAYLOAD))
    monkeypatch.setitem(transfer.PACKS, base.name, base)
    monkeypatch.setitem(builtin._MODELS, base.name, PIN)
    return base


def write(path, data=PAYLOAD):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def download(pack, root, **kwargs):
    kwargs.setdefault('cancel', transfer.InstallCancellation())
    kwargs.setdefault('progress', lambda _: None)
    return hub.download_model(pack, root, **kwargs)


def offline(monkeypatch, body):
    requests = []

    class Vendor:
        def open(self, request, timeout):
            requests.append(request.full_url)
            assert request.get_method() == 'GET' and timeout == 15
            if isinstance(body, Exception):
                raise body
            return BytesIO(body)

    monkeypatch.setattr(transfer, 'build_opener', lambda *_: Vendor())
    return requests


def test_forged_whisper_payload_never_registered_or_copied(tmp_path):
    root = tmp_path / 'lib'
    for payload in (b'A' * 2048, b'B' * 2048):
        src = write(tmp_path / str(payload[0]) / 'fake.bin', payload)
        with pytest.raises(ValueError):
            hub.import_local_model(WHISPER, src, root)
        assert not root.exists() and src.read_bytes() == payload
    installed = write(root / WHISPER.subdir / 'ggml-small-q5_1.bin')
    assert hub.installed_model_file(WHISPER, root) is None
    assert installed.read_bytes() == PAYLOAD


def test_manual_copy_is_unverified_and_never_clobbered(tmp_path):
    root = tmp_path / 'lib'
    src = write(tmp_path / 'src.task')
    dest, digest = hub.import_local_model(MANUAL, src, root)
    assert (dest, digest) == (root / MANUAL.subdir / src.name, PIN)
    other = write(tmp_path / 'B' / src.name, b'B' * len(PAYLOAD))
    with pytest.raises(ValueError):
        hub.import_local_model(MANUAL, other, root)
    assert src.read_bytes() == dest.read_bytes() == PAYLOAD
    assert other.read_bytes() == b'B' * len(PAYLOAD)
    assert hub.installed_model_file(MANUAL, root) is None
    assert hub.library_files(MANUAL, root) == (dest,)


def test_import_renames_to_exact_pinned_name_rechecks_after_restart(tmp_path, pack):
    root = tmp_path / 'lib'
    src = write(tmp_path / 'other.bin')
    legacy = write(root / WHISPER.subdir / 'legacy.gguf', b'X' * 4096)
    dest, digest = hub.import_local_model(WHISPER, src, root)
    assert (dest, digest) == (root / WHISPER.subdir / pack.name, PIN)
    assert src.read_bytes() == dest.read_bytes() == PAYLOAD
    assert hub.installed_model_file(WHISPER, root) == dest
    assert hub.verify_model_file(dest, pack) == PIN
    stamp = dest.stat()
    dest.write_bytes(b'B' * len(PAYLOAD))
    os.utime(dest, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert hub.installed_model_file(WHISPER, root) is None
    with pytest.raises(ValueError):
        hub.verify_model_file(dest, pack)
    with pytest.raises(ValueError):
        hub.import_local_model(WHISPER, src, root, pack=pack)
    assert dest.read_bytes() == b'B' * len(PAYLOAD)
    assert legacy.read_bytes() == b'X' * 4096


def test_wrong_selection_or_unregistered_pack_cannot_download(tmp_path, pack):
    root = tmp_path / 'lib'
    src = write(tmp_path / 'fake.bin')
    for wrong in (replace(pack, revision='main'), replace(pack, name='../../x.bin')):
        with pytest.raises(ValueError):
            download(wrong, root)
        with pytest.raises(ValueError):
            hub.import_local_model(WHISPER, src, root, pack=wrong)
    with pytest.raises(ValueError):
        hub.import_local_model(WHISPER, src, root, pack=transfer.PACKS['ggml-small-q5_1.bin'])
    assert not root.exists()


@pytest.mark.parametrize('body', [PAYLOAD, PAYLOAD[:-1], PAYLOAD + b'!', b'B'*2048, URLError('offline')],
                         ids=['valid', 'truncated', 'oversize', 'modified', 'network-error'])
def test_download_is_exact_model_only_no_runtime(tmp_path, pack, monkeypatch, body):
    requests = offline(monkeypatch, body)
    root = tmp_path / 'lib'
    if body == PAYLOAD:
        events = []
        target, digest = download(pack, root, progress=events.append)
        assert (target, digest) == (root / WHISPER.subdir / pack.name, PIN)
        assert target.read_bytes() == PAYLOAD
        assert events == sorted(events) and events[-1] == 1
        with pytest.raises(ValueError):
            download(pack, root)
    else:
        with pytest.raises(ValueError):
            download(pack, root)
        assert not root.exists()
    assert requests == [pack.url] and 'resolve/' + pack.revision + '/' in requests[0]


@pytest.mark.parametrize('kind', ['import', 'download'])
def test_cancel_midstream_preserves_source_and_library(tmp_path, pack, monkeypatch, kind):
    root = tmp_path / 'lib'
    src = write(tmp_path / 'old.bin')
    existing = write(root / WHISPER.subdir / 'legacy.bin', b'previous')
    cancellation = transfer.InstallCancellation()
    offline(monkeypatch, PAYLOAD)
    kwargs = dict(cancel=cancellation, progress=lambda _: cancellation.set())
    with pytest.raises(ASRCancelled):
        if kind == 'import':
            hub.import_local_model(WHISPER, src, root, **kwargs)
        else:
            download(pack, root, **kwargs)
    assert existing.read_bytes() == b'previous'
    assert src.read_bytes() == PAYLOAD
    assert list(existing.parent.iterdir()) == [existing]


def test_safe_scan_and_publication_reject_links(tmp_path, pack):
    src = write(tmp_path / 'input' / 'good.bin')
    root = tmp_path / 'root'
    target = root / WHISPER.subdir / pack.name
    target.parent.mkdir(parents=True)
    try:
        target.symlink_to(src)
        (tmp_path / 'link').symlink_to(src.parent, target_is_directory=True)
        (tmp_path / 'alias').symlink_to(root, target_is_directory=True)
    except OSError as exc:
        if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
            pytest.skip('Windows host disallows creating links')
        raise
    write(target.parent / '._ghost.bin')
    write(target.parent / '.partial.bin')
    (target.parent / 'dir.bin').mkdir()
    if hasattr(os, 'mkfifo'):
        os.mkfifo(target.parent / 'pipe.bin')
        with pytest.raises(ValueError):
            hub.import_local_model(WHISPER, target.parent / 'pipe.bin', tmp_path / 'other')
    assert hub.library_files(WHISPER, root) == ()
    assert hub.installed_model_file(WHISPER, root) is None
    for path in (target, tmp_path / 'link' / src.name):
        with pytest.raises(ValueError):
            hub.verify_model_file(path, pack)
        with pytest.raises(ValueError):
            hub.import_local_model(WHISPER, path, tmp_path / 'other')
    for where in (root, tmp_path / 'alias', tmp_path / 'alias' / 'nested'):
        with pytest.raises(ValueError):
            hub.import_local_model(WHISPER, src, where)
        with pytest.raises(ValueError):
            download(pack, where)
    assert target.is_symlink() and src.read_bytes() == PAYLOAD
    assert not (root / 'nested').exists()
    assert not (tmp_path / 'other').exists()


def test_replaced_root_after_confirmation_rejected(tmp_path, pack):
    root = tmp_path / 'old'
    root.mkdir()
    snapshot = hub.storage_identity(root)
    root.rename(tmp_path / 'moved')
    root.mkdir()
    src = write(tmp_path / 'model.bin')
    with pytest.raises(ValueError):
        hub.import_local_model(WHISPER, src, root, location=snapshot)
    with pytest.raises(ValueError):
        download(pack, root, location=snapshot)
    assert not list(root.iterdir())


def test_conflict_created_after_preflight_never_overwritten(tmp_path, pack, monkeypatch):
    root = tmp_path / 'lib'
    target = root / WHISPER.subdir / pack.name
    offline(monkeypatch, PAYLOAD)

    def race(_):
        if not target.exists():
            write(target, b'other writer')

    with pytest.raises(ValueError):
        download(pack, root, progress=race)
    assert target.read_bytes() == b'other writer'
    assert list(target.parent.iterdir()) == [target]


def test_confirmed_then_replaced_source_fails_even_with_identical_bytes(tmp_path, pack):
    from lumen.model_storage import inspect_file
    source = write(tmp_path / 'source.bin')
    before = inspect_file(source)
    source.rename(tmp_path / 'old.bin')
    write(source)
    root = tmp_path / 'library'
    with pytest.raises(ValueError, match='changed'):
        hub.import_local_model(WHISPER, source, root, pack=pack, source_snapshot=before)
    assert not root.exists()
    assert source.read_bytes() == (tmp_path / 'old.bin').read_bytes() == PAYLOAD


@pytest.mark.parametrize('kind', ['import', 'download'])
def test_space_check_runs_before_transfer_and_no_partial_library(tmp_path, pack, monkeypatch, kind):
    from lumen import model_storage as storage
    root = tmp_path / 'lib'
    needed = hub.storage_required(pack.size, root)
    assert needed >= 2 * pack.size + 256 * 1024**2
    monkeypatch.setattr(storage, 'storage_free', lambda _: needed - 1)
    data = write(tmp_path / 'source.bin')
    with pytest.raises(ValueError, match='free space'):
        if kind == 'import':
            hub.import_local_model(WHISPER, data, root)
        else:
            download(pack, root)
    assert list(tmp_path.iterdir()) == [data]


@pytest.mark.skipif(sys.platform != 'darwin', reason='Darwin mount namespace')
def test_unmounted_volume_rejected_without_creating_any_directories(pack):
    volume = Path('/Volumes/CutCat-Absent-831c40b01fa80647')
    assert not os.path.lexists(volume)
    with pytest.raises(ValueError, match='disconnected'):
        hub.storage_free(volume / 'library')
    with pytest.raises(ValueError, match='disconnected'):
        download(pack, volume / 'library')
    assert not os.path.lexists(volume)


def test_modified_source_at_last_chunk_does_not_publish(tmp_path, pack):
    src = write(tmp_path / 'source.bin')
    root = tmp_path / 'library'

    def change(_):
        src.write_bytes(b'B' * len(PAYLOAD))

    with pytest.raises(ValueError, match='changed'):
        hub.import_local_model(WHISPER, src, root, progress=change)
    assert list(tmp_path.iterdir()) == [src]
    assert src.read_bytes() == b'B' * len(PAYLOAD)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX open directory renames')
def test_library_replaced_during_transfer_never_publishes_to_new_folder(tmp_path, pack, monkeypatch):
    root = tmp_path / 'library'
    root.mkdir()
    moved = tmp_path / 'old'
    offline(monkeypatch, PAYLOAD)

    def change(_):
        if not moved.exists():
            root.rename(moved)
            root.mkdir()
            write(root / 'do-not-touch.bin', b'prior')

    with pytest.raises(ValueError):
        download(pack, root, progress=change)
    assert (root / 'do-not-touch.bin').read_bytes() == b'prior'
    assert [p.name for p in root.iterdir()] == ['do-not-touch.bin']
    assert list(moved.iterdir()) == []


@pytest.mark.parametrize('failure', ['cancel', 'readback', 'no-space'])
def test_final_destination_rollback_after_publication(tmp_path, pack, monkeypatch, failure):
    import errno
    from lumen import model_storage as storage
    offline(monkeypatch, PAYLOAD)
    root = tmp_path / 'library'
    dest = root / WHISPER.subdir / pack.name
    token = transfer.InstallCancellation()
    read = storage.digest_file
    seen = []

    def fail(path, *args, **kwargs):
        digest = read(path, *args, **kwargs)
        if path == dest:
            assert path.read_bytes() == PAYLOAD
            seen.append(digest)
            if failure == 'cancel':
                token.set()
            elif failure == 'readback':
                return '0' * 64
            else:
                raise OSError(errno.ENOSPC, 'simulated')
        return digest

    monkeypatch.setattr(storage, 'digest_file', fail)
    with pytest.raises(ASRCancelled if failure == 'cancel' else ValueError):
        download(pack, root, cancel=token)
    assert seen == [PIN]
    assert not list(tmp_path.iterdir())


def test_untrusted_offline_transfer_return_cannot_bypass_readback(tmp_path, pack, monkeypatch):
    def bad_fetch(url, path, size, digest, *, cancel, progress, output_stream):
        output_stream.write(b'B' * size)
    monkeypatch.setattr(transfer, 'fetch', bad_fetch)
    with pytest.raises(ValueError):
        download(pack, tmp_path / 'library')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('kind', ['leaf', 'parent'])
def test_existing_alias_or_reparse_point_not_followed(tmp_path, pack, kind):
    root = tmp_path / 'library'
    folder = root / WHISPER.subdir
    target = (folder / pack.name) if kind == 'leaf' else folder
    target.parent.mkdir(parents=True)
    try:
        target.symlink_to(tmp_path / 'unavailable', target_is_directory=kind == 'parent')
    except OSError as exc:
        if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
            pytest.skip('Windows host disallows creating links')
        raise
    with pytest.raises(ValueError):
        download(pack, root)
    assert target.is_symlink() and not (tmp_path / 'unavailable').exists()


@pytest.mark.parametrize('method', ['download', 'import'])
@pytest.mark.parametrize('outcome', ['success', 'callback_failure', 'replacement', 'cancel'])
def test_verified_snapshot_matches_read_bytes_and_rollback_ownership(
        tmp_path, pack, monkeypatch, method, outcome):
    from lumen.file_identity import same_file_state
    offline(monkeypatch, PAYLOAD)
    root = tmp_path / 'library'
    target = root / WHISPER.subdir / pack.name
    guard = write(target.parent / 'unrelated.bin', b'untouched')
    token = transfer.InstallCancellation()
    source = write(tmp_path / 'new.bin')
    snapshots = []

    def report(identity):
        assert same_file_state(identity, target.lstat())
        assert target.read_bytes() == PAYLOAD
        snapshots.append(identity)
        if outcome == 'callback_failure':
            raise ValueError('injected')
        if outcome == 'cancel':
            token.set()
        if outcome == 'replacement':
            target.rename(tmp_path / 'moved.bin')
            target.write_bytes(b'other file')

    def install():
        if method == 'download':
            return download(pack, root, cancel=token, verified_stat=report)
        return hub.import_local_model(WHISPER, source, root, cancel=token, verified_stat=report)

    if outcome == 'success':
        assert install() == (target, PIN)
        assert same_file_state(snapshots[0], target.lstat())
        token.set()
        assert not token.is_set()
    else:
        with pytest.raises(ASRCancelled if outcome == 'cancel' else ValueError):
            install()
        if outcome == 'replacement':
            assert target.read_bytes() == b'other file'
            assert (tmp_path / 'moved.bin').read_bytes() == PAYLOAD
        else:
            assert not target.exists()
    assert len(snapshots) == 1
    assert source.read_bytes() == PAYLOAD and guard.read_bytes() == b'untouched'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX can rename an open file')
@pytest.mark.parametrize('method', ['download', 'import'])
def test_replaced_staging_file_is_not_deleted(tmp_path, pack, monkeypatch, method):
    offline(monkeypatch, PAYLOAD)
    root = tmp_path / 'library'
    source = write(tmp_path / 'input.bin')
    replacement = []

    def replace_stage(fraction):
        if not replacement and 0 < fraction < 1:
            path = next(tmp_path.glob('.cutcat-model-*/data'))
            path.rename(tmp_path / 'moved.bin')
            replacement.append(write(path, b'owned by someone else'))

    with pytest.raises(ValueError):
        if method == 'download':
            download(pack, root, progress=replace_stage)
        else:
            hub.import_local_model(WHISPER, source, root, progress=replace_stage)
    assert not root.exists()
    assert replacement[0].read_bytes() == b'owned by someone else'
    assert source.read_bytes() == PAYLOAD


def test_replaced_subfolder_after_confirmation_even_when_library_unchanged(tmp_path, pack):
    root = tmp_path / 'library'
    target = root / WHISPER.subdir
    target.mkdir(parents=True)
    before = hub.storage_identity(target)
    target.rename(tmp_path / 'old')
    target.mkdir()
    with pytest.raises(ValueError, match='disconnected'):
        download(pack, root, location=before)
    assert not list(target.iterdir())
    assert not list((tmp_path / 'old').iterdir())


@pytest.mark.parametrize('spec', [s for s in hub.MODEL_REGISTRY if s != WHISPER], ids=lambda spec: spec.id)
def test_other_models_are_storage_only(tmp_path, spec):
    root = tmp_path / '库'
    assert spec.license == 'Unknown'
    source = write(tmp_path / ('本地数据' + spec.expected_ext[0]))
    dest, digest = hub.import_local_model(spec, source, root, location=hub.storage_identity(root / spec.subdir))
    assert dest.read_bytes() == source.read_bytes() == PAYLOAD
    assert digest == PIN and dest in hub.library_files(spec, root)
    assert not hub.installed_model_file(spec, root)
