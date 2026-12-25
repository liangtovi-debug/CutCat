"""Only the recovery contents the user reviewed may be restored or discarded."""
import hashlib
import json
import os
from uuid import uuid4

import pytest

from lumen import project_recovery as recovery
from lumen.model import Project
from lumen.project_recovery import RecoveryBusyError, RecoveryError, RecoveryStore


@pytest.fixture
def pair(tmp_path):
    root = tmp_path / 'recovery'
    with RecoveryStore(root) as reader, RecoveryStore(root) as writer:
        yield reader, writer, str(uuid4())


def replace_bytes(path, before, after):
    """Keep the name, file ID, length, mtime and displayed envelope metadata."""
    old_stat = path.stat()
    data = path.read_bytes()
    assert data.count(before) == 1 and len(before) == len(after)
    path.write_bytes(data.replace(before, after))
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert path.stat().st_ino == old_stat.st_ino


@pytest.mark.parametrize('already_owned', [False, True])
def test_old_row_cannot_restore_across_another_completed_generation(pair, already_owned):
    reader, writer, identity = pair
    writer.write(Project(name='same name', width=1280), identity)
    writer.release(identity)
    [old], _ = reader.list_entries()
    latest = writer.write(Project(name='same name', width=1440), identity)
    writer.close()  # Keep both payloads but drop the live lease as after a crash.
    assert latest.path.exists() and old.path.exists()
    if already_owned:
        assert reader.claim(identity)
    with pytest.raises(RecoveryError, match='changed'):
        reader.load(old)
    assert writer.acquire(identity) is (not already_owned)
    writer.release(identity)
    reader.release(identity)
    [fresh], warnings = reader.list_entries()
    assert not warnings and fresh == latest
    assert reader.load(fresh).width == reader.load(fresh).width == 1440
    assert not writer.acquire(identity)


@pytest.mark.parametrize('source', ['write', 'list'])
def test_same_generation_and_same_metadata_do_not_authorize_different_bytes(pair, source):
    reader, writer, identity = pair
    entry = writer.write(Project(name='same name', width=1280), identity)
    if source == 'list':
        writer.release(identity)
        [entry], _ = reader.list_entries()
    else:
        reader, writer = writer, reader
    original = entry.path.read_bytes()
    replace_bytes(entry.path, b'"width":1280', b'"width":1440')
    assert json.loads(entry.path.read_bytes())['project']['width'] == 1440
    with pytest.raises(RecoveryError, match='changed'):
        reader.load(entry)
    assert entry.sha256 == hashlib.sha256(original).hexdigest()
    assert writer.claim(identity) is (source == 'list')


def test_byte_identity_includes_even_schema_preserving_json_edits(pair):
    reader, writer, identity = pair
    entry = writer.write(Project(), identity)
    writer.release(identity)
    replace_bytes(entry.path, b'}\n', b'} ')
    with pytest.raises(RecoveryError, match='changed'):
        reader.load(entry)
    assert writer.claim(identity)


@pytest.mark.parametrize('change', ['older', 'latest', 'new_generation', 'corrupt', 'temp',
                                    'new_temp', 'remove_temp', 'temporary_only', 'corrupt_only'])
def test_discard_must_confirm_the_whole_listed_group(pair, change):
    reader, writer, identity = pair
    before = writer.write(Project(width=1280), identity)
    newest = writer.write(Project(width=1280), identity)
    unrelated = writer.write(Project(), uuid4())
    writer.close()
    tmp = before.path.parent / f'.cutcat-{identity}.{uuid4().hex}.tmp'
    if change in ('temporary_only', 'temp', 'remove_temp'):
        tmp.write_bytes(b'tmpA')
    if change == 'temporary_only':
        before.path.unlink()
        newest.path.unlink()
    elif change in ('corrupt', 'corrupt_only'):
        newest.path.write_bytes(b'badA')
        if change == 'corrupt_only':
            before.path.unlink()
    entries, _ = reader.list_entries()
    if change in ('temporary_only', 'corrupt_only'):
        assert reader.unrecoverable_identities == (identity,)
    elif change == 'corrupt':
        assert before in entries
    old_token = reader.listed_tokens[identity]
    if change in ('older', 'latest'):
        replace_bytes(before.path if change == 'older' else newest.path, b'"width":1280', b'"width":1440')
    elif change == 'new_generation':
        writer.write(Project(), identity)
        writer.release(identity)
    elif change in ('corrupt', 'corrupt_only'):
        replace_bytes(newest.path, b'badA', b'badB')
    elif change == 'new_temp':
        tmp.write_bytes(b'tmpA')
    elif change == 'remove_temp':
        tmp.unlink()
    else:
        replace_bytes(tmp, b'tmpA', b'tmpB')
    def payloads():
        return {p.name: p.read_bytes() for p in reader.root.iterdir() if p.suffix in ('.tmp', '.json')}
    intact = payloads()
    with pytest.raises(RecoveryError, match='changed'):
        reader.discard(identity, expected=old_token)
    assert payloads() == intact and writer.claim(identity)
    writer.release(identity)
    reader.list_entries()
    refreshed = reader.listed_tokens[identity]
    assert refreshed != old_token
    reader.discard(identity, expected=refreshed)
    assert payloads() == {unrelated.path.name: intact[unrelated.path.name]}
    assert writer.claim(identity)


def test_display_discard_cannot_release_or_destroy_a_lease_during_confirmation(pair):
    reader, writer, identity = pair
    entry = writer.write(Project(), identity)
    writer.release(identity)
    reader.list_entries()
    token = reader.listed_tokens[identity]
    assert reader.load(entry) == reader.load(entry)
    for other in (reader, writer):
        with pytest.raises(RecoveryBusyError):
            other.discard(identity, expected=token)
        assert entry.path.exists() and not writer.acquire(identity)
    reader.release(identity)
    writer.discard(identity, expected=token)
    assert not entry.path.exists()


def test_missing_token_or_vanished_group_never_means_unconditional_discard(pair):
    reader, writer, identity = pair
    entry = writer.write(Project(), identity)
    writer.release(identity)
    reader.list_entries()
    token = reader.listed_tokens[identity]
    with pytest.raises(RecoveryError):
        reader.discard(identity, expected=None)
    assert entry.path.exists()
    writer.discard(identity)
    with pytest.raises(RecoveryError, match='changed'):
        reader.discard(identity, expected=token)
    assert writer.acquire(identity)


def test_status_scan_skips_history_and_temporary_payloads(pair, monkeypatch):
    reader, writer, identity = pair
    writer.write(Project(), identity)
    latest = writer.write(Project(width=1440), identity)
    writer.release(identity)
    tmp = latest.path.parent / f'.cutcat-{identity}.{uuid4().hex}.tmp'
    tmp.write_bytes(b'unfinished')
    read_names = []
    original = reader._open
    def observe(name, flags):
        if name.endswith(('.tmp', '.json')):
            read_names.append(name)
        return original(name, flags)
    monkeypatch.setattr(reader, '_open', observe)
    assert reader.list_entries(capture_tokens=False) == ([latest], [])
    assert read_names == [latest.path.name] and not reader.listed_tokens
    read_names.clear()
    assert reader.list_entries() == ([latest], [])
    assert len(read_names) == len(set(read_names)) == 3
    assert identity in reader.listed_tokens


def test_oversized_temporary_keeps_last_good_recovery_and_cannot_be_discarded_blindly(pair, monkeypatch):
    reader, writer, identity = pair
    entry = writer.write(Project(), identity)
    writer.release(identity)
    size = entry.path.stat().st_size
    monkeypatch.setattr(recovery, 'MAX_SNAPSHOT_BYTES', size)
    temp = entry.path.parent / f'.cutcat-{identity}.{uuid4().hex}.tmp'
    temp.write_bytes(b'x' * (size + 1))
    entries, warnings = reader.list_entries()
    assert entries == [entry] and warnings
    assert identity not in reader.listed_tokens
    with pytest.raises(RecoveryError):
        reader.discard(identity, expected=None)
    assert entry.path.is_file() and temp.is_file()
    assert reader.load(entry) == Project()


@pytest.mark.parametrize('raced', [False, True])
def test_concurrent_global_lock_creation_is_busy_only_with_an_existing_lock(pair, monkeypatch, raced):
    reader, writer, identity = pair
    real_open = os.open
    observed = []
    def concurrent_open(name, flags, *args, **kwargs):
        if not observed and os.path.basename(name) == '.cutcat-recovery.lock':
            observed.append(name)
            if raced:
                # A different editor wins creation just as Mac openat reports ENOENT.
                assert writer.claim(identity)
            raise FileNotFoundError('simulated first-open race')
        return real_open(name, flags, *args, **kwargs)
    monkeypatch.setattr(os, 'open', concurrent_open)
    with pytest.raises(RecoveryBusyError if raced else FileNotFoundError):
        reader.claim(identity)
    assert observed
    if raced:
        assert not reader.claim(identity)
        writer.release(identity)
    assert reader.claim(identity)
    assert not writer.claim(identity)


def test_newly_corrupt_head_requires_review_before_fallback(pair):
    reader, writer, identity = pair
    writer.write(Project(name='recoverable'), identity)
    writer.release(identity)
    [old], _ = reader.list_entries()
    broken = writer.write(Project(name='incomplete'), identity)
    writer.release(identity)
    broken.path.write_bytes(b'partial')
    with pytest.raises(RecoveryError, match='changed'):
        reader.load(old)
    [fallback], warnings = reader.list_entries()
    assert warnings and fallback == old
    assert reader.load(fallback).name == 'recoverable'
    assert not writer.acquire(identity)


def test_unexpected_session_count_cannot_force_unbounded_payload_scans(tmp_path, monkeypatch):
    root = tmp_path / 'recovery'
    with RecoveryStore(root) as writer:
        entries = [writer.write(Project(), uuid4()) for _ in range(3)]
    with RecoveryStore(root, max_sessions=2) as reader:
        reads = []
        original = reader._payload
        def record(name):
            reads.append(name)
            return original(name)
        monkeypatch.setattr(reader, '_payload', record)
        found, warnings = reader.list_entries()
        assert len(found) == len(reads) == len(reader.listed_tokens) == 2
        assert warnings and all(item.path.is_file() for item in entries)
        reader.list_entries(capture_tokens=False)  # Status checks must not advance the dialog.
        more, warnings = reader.list_entries()
        assert warnings and set(found + more) == set(entries)
        assert len(reads) == 6


def test_active_list_refresh_cannot_authorize_deletion_of_a_substituted_link(pair, tmp_path):
    reader, writer, identity = pair
    entry = writer.write(Project(), identity)
    writer.release(identity)
    reader.list_entries()
    token = reader.listed_tokens[identity]
    outsider = tmp_path / 'outside'
    contents = entry.path.read_bytes()
    outsider.write_bytes(contents)
    entry.path.unlink()
    try:
        entry.path.symlink_to(outsider)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f'Symlink creation unavailable: {exc}')
    with pytest.raises(RecoveryError):
        reader.discard(identity, expected=token)
    rows, warnings = reader.list_entries()
    assert not rows and warnings and identity not in reader.listed_tokens
    assert entry.path.is_symlink() and outsider.read_bytes() == contents
    assert writer.acquire(identity)
