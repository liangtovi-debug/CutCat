"""Exercise real editor actions, nested Qt event loops and detached recovery leases."""
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import uuid

import pytest
from PySide6.QtCore import QEvent, QSettings, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from lumen.model import Caption, Editor, Project
from lumen.project_recovery import RecoveryStore
from lumen.ui import MainWindow
from lumen.ui_project_tabs import project_tab_host
from lumen.ui_recovery import project_fingerprint
from test_recovery_ui import app, edit_caption, orphan, tree_bytes
from test_studio_save_copy_volume import make_sound_project

BUTTON = QMessageBox.StandardButton


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def state(w):
    return (w.editor, w.editor.session_id, w.editor.revision, w.revision, w.dirty,
            w.project_path, w.recovery_identity, w.recovery_original_path,
            w.saved_project_fingerprint, w.recovery_last_fingerprint,
            deepcopy((w.project.to_dict(), w.editor._undo, w.editor._redo)))


def log(w, event, **info):
    if path := os.getenv('RECOVERY_QA_LOG'):
        data = dict(qt=QApplication.platformName(), event=event,
                    test=os.environ['PYTEST_CURRENT_TEST'].rsplit(' ', 1)[0],
                    project=project_fingerprint(w.project), dirty=w.dirty,
                    undo=len(w.editor._undo), redo=len(w.editor._redo), **info)
        with open(path, 'a', encoding='utf8') as f:
            f.write(json.dumps(data, sort_keys=True) + '\n')


@pytest.fixture
def studio(app, tmp_path, monkeypatch):
    pages = []
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(str(a[2])))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: warnings.append(str(a[2])))
    settings = QSettings(str(tmp_path / 'isolated.ini'), QSettings.Format.IniFormat)
    def add(**kwargs):
        w = MainWindow(workspace_settings=settings, shortcut_settings=settings, ui_language='en',
                       recovery_root=tmp_path / 'recovery', **kwargs)
        w.recovery_timer.stop()
        w.test_warnings = warnings
        if pages:
            pages[0]._project_tabs.add_draft(w)
        else:
            host = project_tab_host(w)
            host.resize(1280, 820)
            host.show()
        pages.append(w)
        app.processEvents()
        return w
    first = add()
    host = first._project_tabs
    yield first, add, host
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: BUTTON.Discard)
    for w in pages:
        w.jobs.discard('sentinel')
        w.dirty = False
        if w.recovery_dialog:
            w.recovery_dialog.close()
    host.close()
    host.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def dialog_action(app, command, on_open, answer=BUTTON.Discard):
    # Only operate this test application's modal question. Never send OS keys.
    seen, errors = [], []
    timer = QTimer()
    def click():
        box = app.activeModalWidget()
        if not isinstance(box, QMessageBox):
            return
        timer.stop()
        try:
            assert box.isVisible()
            seen.append(box.standardButtons())
            on_open()
            button = box.button(answer)
            assert button is not None and button.isEnabled()
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        except BaseException as exc:
            errors.append(exc)
            box.reject()
    timer.timeout.connect(click)
    timer.start(20)
    try:
        command()
    finally:
        timer.stop()
    if errors:
        raise errors[0]
    assert len(seen) == 1 and seen[0] & answer


def browser(w, entry):
    w.recovery_action.trigger()
    d = w.recovery_dialog
    assert d.isVisible()
    d.items.setCurrentRow(next(i for i, e in enumerate(d.entries) if e.identity == entry.identity))
    assert d.restore.isEnabled()
    return d


def second_tab(w, add, host):
    draft = add()
    host.tabs.setCurrentWidget(w)
    assert w._preview_tab_is_current()
    return draft


@pytest.mark.parametrize('during', ['late-edit', 'job', 'switch-back', 'raw-content', 'cancel'])
def test_nested_discard_must_still_belong_to_reviewed_edit(studio, app, tmp_path, during):
    w, add, host = studio
    peer = second_tab(w, add, host) if during == 'switch-back' else None
    original = tmp_path / 'original.lumen'
    Project(name='Original').save(original)
    untouched = sha(original)
    entry, _ = orphan(tmp_path/'recovery', original_path=original)
    edit_caption(w, 'Keep this cut')
    w.autosave_recovery()
    dialog = browser(w, entry)
    expected = []
    def inside():
        if during == 'late-edit':
            w.edit(lambda: w.editor.add_caption(12, 4, 'Late update'))
            w.autosave_recovery()
        if during == 'job':
            w.jobs.add('sentinel')
        if during == 'switch-back':
            host.tabs.setCurrentWidget(peer)
            host.tabs.setCurrentWidget(w)
        if during == 'raw-content':
            w.project.name = 'Updated by editor'
        expected.append((state(w), tree_bytes(tmp_path/'recovery')))
    dialog_action(app, lambda: QTest.mouseClick(dialog.restore, Qt.MouseButton.LeftButton), inside,
                  BUTTON.Cancel if during == 'cancel' else BUTTON.Discard)
    log(w, 'after-restore-dialog', unchanged=state(w) == expected[0][0], original=sha(original))
    assert state(w) == expected[0][0]
    assert tree_bytes(tmp_path/'recovery') == expected[0][1] and sha(original) == untouched
    assert dialog.isVisible() and not w.closing
    with RecoveryStore(tmp_path/'recovery') as other:
        assert other.acquire(entry.identity) and not other.acquire(w.recovery_identity)


@pytest.mark.parametrize('during', ['switch-back', 'stay-away', 'job', 'raw-content', 'occupied', 'cancel'])
def test_copy_review_belongs_to_one_page_and_new_name(studio, tmp_path, monkeypatch, during):
    w, add, host = studio
    peer = second_tab(w, add, host)
    edit_caption(w)
    w.autosave_recovery()
    expected = []
    target = tmp_path / 'Another.lumen'
    def choose(*args, **options):
        assert options['options'] & QFileDialog.Option.DontConfirmOverwrite
        if during in ('switch-back', 'stay-away'):
            host.tabs.setCurrentWidget(peer)
            if during == 'switch-back':
                host.tabs.setCurrentWidget(w)
        if during == 'raw-content':
            w.project.name = 'Changed'
        if during == 'job':
            w.jobs.add('sentinel')
        if during == 'occupied':
            target.write_bytes(b'other file')
        expected.append((state(w), state(peer), tree_bytes(tmp_path/'recovery')))
        return ('' if during == 'cancel' else str(target)), ''
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', choose)
    w.shortcuts.actions['file.save_copy'].trigger()
    log(w, 'copy-chooser', created=target.exists(), active=w._preview_tab_is_current())
    assert expected == [(state(w), state(peer), tree_bytes(tmp_path/'recovery'))]
    if during == 'occupied':
        assert target.read_bytes() == b'other file' and w.test_warnings
    else:
        assert not target.exists()


@pytest.mark.parametrize('operation', ['open', 'new'])
def test_edit_after_discard_before_picker_returns_survives(studio, tmp_path, monkeypatch, operation):
    w, _, _ = studio
    edit_caption(w)
    target = tmp_path / 'input.lumen'
    Project(name='Other').save(target)
    before = sha(target)
    expected = []
    def late(*args):
        edit_caption(w, 'Late edit')
        w.autosave_recovery()
        expected.append((state(w), tree_bytes(tmp_path/'recovery')))
        return (str(target), '') if operation == 'open' else (args[3][0], True)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: BUTTON.Discard)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', late)
    monkeypatch.setattr(QInputDialog, 'getItem', late)
    getattr(w, operation + '_project')()
    log(w, 'navigation-picker', original=sha(target))
    assert expected == [(state(w), tree_bytes(tmp_path/'recovery'))] and sha(target) == before


def test_close_all_rechecks_already_confirmed_tab(studio, app, tmp_path, monkeypatch):
    w, add, host = studio
    peer = second_tab(w, add, host)
    edit_caption(w, 'First cut')
    edit_caption(peer, 'Other cut')
    for page in (w, peer):
        page.autosave_recovery()
    seen = []
    expected = []
    def question(page, *_):
        seen.append(page)
        if page is peer:
            edit_caption(w, 'First changed after confirmation')
            w.autosave_recovery()
            expected.append((state(w), state(peer), tree_bytes(tmp_path/'recovery')))
        return BUTTON.Discard
    monkeypatch.setattr(QMessageBox, 'question', question)
    host.close()
    app.processEvents()
    log(w, 'close-all', open_tabs=host.tabs.count())
    assert seen == [w, peer]
    assert host.pages() == (w, peer) and host.tabs.currentWidget() is w
    assert not host._closing_group and not host._confirming_close
    assert expected == [(state(w), state(peer), tree_bytes(tmp_path/'recovery'))]



@pytest.mark.parametrize('change', ['discard', 'restore', 'rewrite', 'claim'])
def test_modal_recovery_review_may_not_destroy_unseen_content(studio, app, tmp_path, change):
    w, add, host = studio
    root = tmp_path / 'recovery'
    entry, project = orphan(root, 'A')
    edit_caption(w)
    w.autosave_recovery()
    d = browser(w, entry)
    before = state(w)
    pending = []
    with RecoveryStore(root) as other:
        def update_session():
            if change in ('discard', 'restore'):
                project.name = 'Changed in another editor'
                other.write(project, entry.identity)
                other.release(entry.identity)
                w.refresh_recovery_status()
            elif change == 'rewrite':
                entry.path.write_bytes(entry.path.read_bytes() + b'\n')
            else:
                assert other.acquire(entry.identity)
            pending.append(tree_bytes(root))
        if change == 'restore':
            update_session()
            d.restore.click()
        else:
            dialog_action(app, d.restore.click if change == 'rewrite' else d.discard.click, update_session)
        assert pending == [tree_bytes(root)] and state(w) == before
        assert d.isVisible() and not other.acquire(w.recovery_identity)
        if change == 'claim':
            with RecoveryStore(root) as third:
                assert not third.acquire(entry.identity)
        else:
            assert other.acquire(entry.identity)
    log(w, 'stale-session', kind=change, snapshot=sha(entry.path))


@pytest.mark.parametrize('decision', ['save', 'discard'])
def test_honored_replacement_respects_history_and_exclusive_ownership(studio, app, tmp_path, monkeypatch, decision):
    w, add, host = studio
    peer = second_tab(w, add, host)
    edit_caption(w, 'Current edit')
    w.autosave_recovery()
    previous = project_fingerprint(w.project)
    save_to = tmp_path / 'approved.lumen'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(save_to), ''))
    entry, snapshot = orphan(tmp_path / 'recovery', 'Recovered copy')
    d = browser(w, entry)
    nested = []
    dialog_action(app, d.restore.click, lambda: nested.append(w.restore_recovery(entry)),
                  BUTTON.Save if decision == 'save' else BUTTON.Discard)
    assert nested == [False] and not d.isVisible()
    assert w.recovery_identity == entry.identity and w.dirty and w.project_path is None
    assert not w.editor.can_undo and not w.editor.can_redo
    assert w.project.to_dict() == snapshot.to_dict() and entry.path.exists()
    assert save_to.exists() == (decision == 'save')
    if save_to.exists():
        assert project_fingerprint(Project.load(save_to)) == previous
    host.tabs.setCurrentWidget(peer)
    assert not peer.restore_recovery(entry)
    assert peer.recovery_identity != w.recovery_identity
    host.tabs.setCurrentWidget(w)
    w.edit(lambda: w.editor.add_caption(32, 4, 'New subtitle'))
    changed = project_fingerprint(w.project)
    w.undo()
    assert w.project.to_dict() == snapshot.to_dict()
    w.redo()
    assert project_fingerprint(w.project) == changed
    w.autosave_recovery()
    assert w.recovery_last_fingerprint == changed
    log(w, 'reviewed-restore', decision=decision, saved_original=save_to.exists())


@pytest.mark.parametrize('which', ['parent', 'child'])
def test_restoring_over_open_compound_editor_is_refused(studio, tmp_path, which):
    w, add, host = studio
    child = add()
    child._compound_parent = w
    page = w if which == 'parent' else child
    host.tabs.setCurrentWidget(page)
    entry, _ = orphan(tmp_path/'recovery')
    before = state(w), state(child), sha(entry.path)
    assert not page.restore_recovery(entry)
    assert before == (state(w), state(child), sha(entry.path))
    with RecoveryStore(tmp_path/'recovery') as other:
        assert other.acquire(entry.identity)
    log(page, 'compound-isolation', side=which)
