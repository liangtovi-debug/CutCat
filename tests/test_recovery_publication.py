"""Exercise publication from the real editor with synthetic project and silent WAV data."""
from copy import deepcopy
import errno
import os
from pathlib import Path
from uuid import uuid4

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.model import Project
from lumen.project_recovery import RecoveryStore
from test_recovery_actions import app, sha, state, studio
from test_recovery_ui import edit_caption, tree_bytes
from test_studio_save_copy_volume import make_sound_project


def choose(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args, **kw: (str(path), ''))
    monkeypatch.setattr(QMessageBox, 'question', lambda *args, **kw: QMessageBox.StandardButton.Cancel)


def digests(paths):
    return {path: sha(path) for path in paths}


def prepare(w, root, *, with_origin=True):
    project, wav = make_sound_project(root)
    original = root / 'Original.lumen'
    project.save(original)
    source = Path(Project.load(original).media[0].path)
    assert source != wav and sha(source) == sha(wav)
    project.name = 'Pending recovery'
    with RecoveryStore(root / 'recovery') as writer:
        snapshot = writer.write(project, uuid4(), original if with_origin else None)
    assert w.restore_recovery(snapshot)
    assert w.project_path is None and w.dirty
    edit_caption(w, 'keep this')
    edit_caption(w, 'redo this')
    w.undo()
    assert w.editor.can_undo and w.editor.can_redo and w.project.captions[0].text == 'keep this'
    w.autosave_recovery()
    assert snapshot.identity == w.recovery_identity
    return original, digests((original, wav, source))


def check_untouched(w, root, before, files):
    assert (state(w), tree_bytes(root / 'recovery')) == before
    assert digests(files) == files
    assert not list(root.glob('.*.tmp'))
    with RecoveryStore(root / 'recovery') as observer:
        assert not observer.claim(w.recovery_identity)
    assert w.test_warnings


@pytest.mark.parametrize('kind', ['original', 'hardlink', 'symlink', 'dangling', 'existing', 'draft'])
def test_first_save_uses_a_fresh_name_or_preserves_recovered_session(studio, tmp_path, monkeypatch, kind):
    w, _, _ = studio
    original, files = prepare(w, tmp_path, with_origin=kind != 'draft')
    target = tmp_path / 'Other.lumen'
    absent = tmp_path / 'absent.lumen'
    if kind == 'original':
        target = original
    elif kind == 'hardlink':
        os.link(original, target)
    elif kind in ('symlink', 'dangling'):
        target.symlink_to(original if kind == 'symlink' else absent)
    else:
        Project(name='Unrelated work').save(target)
    if target.is_file():
        files[target] = sha(target)
    old_stat = target.lstat()
    before = state(w), tree_bytes(tmp_path / 'recovery')
    choose(monkeypatch, target)
    result = w.save_project(save_as=kind != 'draft')
    assert not absent.exists() and os.path.samestat(old_stat, target.lstat())
    check_untouched(w, tmp_path, before, files)
    assert result is False


@pytest.mark.parametrize('operation', ['contender', 'ENOSPC'])
def test_first_save_rejects_late_competitor_and_full_disk(studio, tmp_path, monkeypatch, operation):
    w, _, _ = studio
    _, files = prepare(w, tmp_path)
    target = tmp_path / 'Late.lumen'
    before = state(w), tree_bytes(tmp_path / 'recovery')
    choose(monkeypatch, target)
    real_sync = os.fsync
    injected = []
    def stage_sync(fd):
        if not injected and any(os.path.samestat(p.stat(), os.fstat(fd))
                                for p in tmp_path.glob('.Late.lumen.*.tmp')):
            injected.append(True)
            if operation == 'ENOSPC':
                raise OSError(errno.ENOSPC, 'synthetic disk full')
            with target.open('xb') as competing:
                competing.write(b'concurrent writer')
        return real_sync(fd)
    monkeypatch.setattr(os, 'fsync', stage_sync)
    result = w.save_project()
    assert injected == [True]
    if operation == 'ENOSPC':
        assert not target.exists() and not target.with_suffix('.assets').exists()
    else:
        assert target.read_bytes() == b'concurrent writer'
    check_untouched(w, tmp_path, before, files)
    assert result is False


@pytest.mark.parametrize('with_origin', [True, False])
def test_first_save_adopts_new_path_and_reopens_with_owned_silent_wav(studio, tmp_path, monkeypatch, with_origin):
    w, _, _ = studio
    _, files = prepare(w, tmp_path, with_origin=with_origin)
    old = w.recovery_identity
    target = tmp_path / 'Fresh.lumen'
    undo, redo = deepcopy((w.editor._undo, w.editor._redo))
    choose(monkeypatch, target.with_suffix(''))
    assert w.save_project(save_as=with_origin)
    assert w.project_path == target and not w.dirty and w.recovery_identity != old
    assert (w.editor._undo, w.editor._redo) == (undo, redo)
    assert not tree_bytes(tmp_path / 'recovery')
    with RecoveryStore(tmp_path / 'recovery') as observer:
        assert observer.claim(old)
    reopened = Project.load(target)
    copied = Path(reopened.media[0].path)
    assert copied.parent == target.with_suffix('.assets') / 'sounds'
    assert sha(copied) == files[tmp_path / 'source.wav']
    expected = deepcopy(w.project)
    expected.media[0].path = str(copied)
    assert reopened.to_dict() == expected.to_dict()
    w.redo()
    assert w.dirty and w.project.captions[0].text == 'redo this'
    w.undo()
    assert not w.dirty and w.project.captions[0].text == 'keep this'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: pytest.fail('lost current filename'))
    edit_caption(w, 'second save')
    assert w.save_project() and not w.dirty and w.project_path == target
    assert Project.load(target).captions[0].text == 'second save'
    assert sha(copied) == files[tmp_path / 'source.wav'] and digests(files) == files


@pytest.mark.parametrize('kind', ['implicit-extension', 'open-hardlink'])
def test_normal_save_as_checks_actual_destination_and_other_tabs(studio, tmp_path, monkeypatch, kind):
    w, add, host = studio
    original = tmp_path / 'Other.lumen'
    Project(name='Another open project').save(original)
    target = tmp_path / 'Chosen.lumen'
    peer = None
    if kind == 'open-hardlink':
        peer = add()
        assert peer.open_project_path(original)
        host.tabs.setCurrentWidget(w)
        os.link(original, target)
        peer_before = state(peer)
    else:
        Project(name='Existing after suffix').save(target)
    edit_caption(w)
    w.autosave_recovery()
    files = digests((original, target))
    before = state(w), tree_bytes(tmp_path / 'recovery')
    choose(monkeypatch, target if peer else target.with_suffix(''))
    result = w.save_project(save_as=True)
    assert digests(files) == files
    if peer:
        assert original.samefile(target) and state(peer) == peer_before
    check_untouched(w, tmp_path, before, files)
    assert result is False


def test_explicit_new_path_is_not_implicit_permission_to_overwrite_late_writer(studio, tmp_path, monkeypatch):
    w, _, _ = studio
    edit_caption(w, 'New project')
    w.autosave_recovery()
    before = state(w), tree_bytes(tmp_path/'recovery')
    target = tmp_path/'new.lumen'
    choose(monkeypatch, target)
    real_sync = os.fsync
    injected = []
    def race(fd):
        if not injected and any(os.path.samestat(p.stat(), os.fstat(fd))
                                for p in tmp_path.glob('.new.lumen.*.tmp')):
            with target.open('xb') as other:
                other.write(b'other document')
            injected.append(True)
        return real_sync(fd)
    monkeypatch.setattr(os, 'fsync', race)
    result = w.save_project(True)
    assert injected == [True] and target.read_bytes() == b'other document'
    assert not result and (state(w), tree_bytes(tmp_path/'recovery')) == before


def test_recovered_copy_can_still_find_its_verified_original_sidecar(studio, tmp_path, monkeypatch):
    w, _, _ = studio
    original, files = prepare(w, tmp_path)
    wav = tmp_path/'source.wav'
    wav.rename(tmp_path/'fixture-moved.wav')
    target = tmp_path/'copied.lumen'
    choose(monkeypatch, target)
    before = state(w), tree_bytes(tmp_path/'recovery')
    assert w.save_project_copy()
    reopened = Project.load(target)
    restored = Path(reopened.media[0].path)
    assert restored.parent == tmp_path/'copied.assets'/'sounds'
    assert sha(restored) == files[wav] and sha(original) == files[original]
    assert before == (state(w), tree_bytes(tmp_path/'recovery'))


def test_nested_save_cannot_write_over_pending_recovery_source(studio, tmp_path, monkeypatch):
    w, _, _ = studio
    original = tmp_path/'A.lumen'
    project = Project(name='A')
    project.save(original)
    with RecoveryStore(tmp_path/'recovery') as writer:
        entry = writer.write(Project(name='A recovery'), uuid4(), original)
    edit_caption(w, 'B')
    w.autosave_recovery()
    before = state(w), tree_bytes(tmp_path/'recovery'), sha(original)
    choose(monkeypatch, original)
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.Save)
    result = w.restore_recovery(entry)
    assert before == (state(w), tree_bytes(tmp_path/'recovery'), sha(original))
    assert not result and w.test_warnings
    with RecoveryStore(tmp_path/'recovery') as observer:
        assert observer.acquire(entry.identity)
