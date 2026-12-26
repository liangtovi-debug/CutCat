"""Mac cache picker and task snapshots. Synthetic UI wiring, no media/network I/O."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from lumen import ui
from lumen.color_output import ExportSettings
from lumen.i18n import get_locale, set_locale, tr
from lumen.ui_work_cache import (
    SETTING, TITLE, WorkCacheDialog, cache_matches, preview_target,
    selected_workspace, workspace_error,
)
from lumen.work_cache import WorkCacheError, WorkspaceRoot
from test_ui import app, populate, pump_until

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='macOS cache location setting')


@pytest.fixture
def windows(tmp_path, app):
    original = get_locale()
    owned = []

    def create(locale='en', mode='professional'):
        def isolated(name):
            return QSettings(str(tmp_path / name), QSettings.Format.IniFormat)
        settings = isolated('settings.ini')
        settings.setValue('mode', mode)
        win = ui.MainWindow(workspace_settings=settings, ui_language=locale,
                            shortcut_settings=isolated('shortcuts.ini'),
                            recovery_root=tmp_path / 'recovery', sound_library_root=tmp_path / 'sounds')
        owned.append(win)
        win.show()
        QTest.qWait(20)
        return win

    try:
        yield create
    finally:
        for win in owned:
            win.cancel_jobs()
            for job in list(win.jobs):
                assert job.wait(5000)
            app.processEvents()
            win.dirty = False
            win.closing = True
            win.close()
            app.processEvents()
        set_locale(original)


def _folder(tmp_path, name='外盘 cache'):
    path = tmp_path.resolve() / name
    path.mkdir()
    return path


def _pin(window, folder):
    raw = WorkspaceRoot.capture(folder).dump()
    window.workspace_settings.setValue(SETTING, raw)
    window.workspace_settings.sync()
    return raw


def _trigger(win, exercise):
    """Drive the real modal action. Re-raise callback assertions outside Qt."""
    errors, visits = [], []

    def act():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, WorkCacheDialog) and dialog.isVisible()
            visits.append(dialog.windowTitle())
            exercise(dialog)
        except BaseException as exc:
            errors.append(exc)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(40, act)
    win.work_cache_action.trigger()
    if errors:
        raise errors[0]
    assert visits == [tr(TITLE)]


@pytest.mark.parametrize('locale,mode', [('zh-CN', 'simple'), ('en', 'professional')])
def test_menu_uses_workspace_preference_across_reopen(tmp_path, windows, monkeypatch, locale, mode):
    win = windows(locale, mode)
    before = win.project.to_dict()
    folder = _folder(tmp_path)
    assert win.work_cache_action.text() == ('预览与渲染缓存位置…' if locale == 'zh-CN' else TITLE)
    assert win.work_cache_action.isEnabled() and win.work_cache_action.isVisible()
    assert any(menu_action.menu() and menu_action.text() == tr('View & Settings')
               and win.work_cache_action in menu_action.menu().actions()
               for menu_action in win.menuBar().actions())
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(folder))

    def choose(d):
        assert d.path.isReadOnly() and d.choose.isVisible() and d.automatic.isVisible()
        assert 'PNG' in d.description.text() and 'GIF' in d.description.text()
        QTest.mouseClick(d.choose, Qt.MouseButton.LeftButton)
        assert d.path.text() == str(folder) and 'GiB' in d.status.text()
        assert not win.workspace_settings.contains(SETTING)
        QTest.mouseClick(d.apply, Qt.MouseButton.LeftButton)

    _trigger(win, choose)
    assert selected_workspace(win).path == folder
    assert win.project.to_dict() == before and not win.dirty
    assert not win.editor.can_undo and not win.editor.can_redo
    win.close()
    reopened = windows(locale, mode)
    assert selected_workspace(reopened).path == folder
    set_locale('en' if locale == 'zh-CN' else 'zh-CN')
    assert reopened.work_cache_action.text() == tr(TITLE)

    def restore(d):
        assert d.path.text() == str(folder)
        d.automatic.click()
        assert folder == selected_workspace(reopened).path
        d.apply.click()

    _trigger(reopened, restore)
    assert selected_workspace(reopened) is None and not reopened.workspace_settings.contains(SETTING)
    assert not list(folder.iterdir())


@pytest.mark.parametrize('action', ['cancel-picker', 'cancel-apply', 'replaced', 'symlink',
                                    'other-tab', 'nested-cache', 'automatic-cache'])
def test_cancel_invalid_folder_and_stale_choice_preserve_preference(
        windows, tmp_path, monkeypatch, action):
    win = windows()
    original = _folder(tmp_path)
    expected = _pin(win, original)
    other = _folder(tmp_path, 'other')
    if action == 'symlink':
        link = tmp_path.resolve() / 'link'
        link.symlink_to(other, target_is_directory=True)
        other = link
    if action == 'nested-cache':
        target, _ = preview_target(win, selected_workspace(win), 'a' * 32 + '.mp4')
        other = target.parent
    if action == 'automatic-cache':
        other = win.cache.resolve()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *_: '' if action == 'cancel-picker' else str(other))

    def exercise(d):
        nonlocal expected
        d.choose.click()
        if action == 'cancel-picker':
            assert d.path.text() == str(original)
        elif action == 'cancel-apply':
            assert d.path.text() == str(other)
        elif action in ('symlink', 'nested-cache', 'automatic-cache'):
            assert not d.apply.isEnabled() and d.status.text()
        else:
            if action == 'replaced':
                other.rename(tmp_path / 'formerly-other')
                other.mkdir()
            else:
                expected = _pin(win, _folder(tmp_path, 'third'))
            d.apply.click()
            assert d.isVisible() and not d.apply.isEnabled()
        d.cancel.click()

    _trigger(win, exercise)
    assert win.workspace_settings.value(SETTING) == expected
    assert selected_workspace(win).dump() == expected


@pytest.mark.parametrize('kind', ['missing', 'replaced', 'malformed', 'empty'])
def test_invalid_saved_root_blocks_preview_cache_hits_and_export_until_repaired(
        windows, tmp_path, monkeypatch, kind):
    win = windows()
    populate(win, tmp_path)
    old = _folder(tmp_path)
    raw = _pin(win, old)
    if kind in ('missing', 'replaced'):
        old.rename(tmp_path / 'moved')
        if kind == 'replaced':
            old.mkdir()
    else:
        raw = '' if kind == 'empty' else '{malformed'
        win.workspace_settings.setValue(SETTING, raw)
        win.workspace_settings.sync()
    with pytest.raises(WorkCacheError) as error:
        selected_workspace(win)
    starts, activations = [], []
    monkeypatch.setattr(win, 'start_job', lambda *args, **kw: starts.append(args))
    monkeypatch.setattr(win, 'activate_preview', lambda *args: activations.append(args))
    monkeypatch.setattr(ui, 'choose_export_settings', lambda *a, **kw: ExportSettings('h264_8bit'))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(tmp_path / 'output.mp4'), ''))
    old_preview = win.cache / 'cached.mp4'
    old_preview.write_bytes(b'not opened')
    win.preview_paths[win.revision, 'bypass'] = old_preview
    win.change_preview_mode(1)
    assert win.preview_revision == -1 and not activations
    win.build_preview()
    assert win.preview_label.text() == workspace_error(error.value)
    win.export_dialog()
    assert not starts and not activations and not (tmp_path / 'output.mp4').exists()
    assert win.workspace_settings.value(SETTING) == raw
    replacement = _folder(tmp_path, 'replacement')
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(replacement))

    def repair(d):
        assert not d.apply.isEnabled() and d.status.text()
        if kind in ('missing', 'replaced'):
            assert d.path.text() == str(old)
        d.choose.click()
        assert d.apply.isEnabled() and d.path.text() == str(replacement)
        d.apply.click()

    _trigger(win, repair)
    assert selected_workspace(win).path == replacement
    assert old_preview.read_bytes() == b'not opened'


def test_missing_settings_seam_is_automatic():
    assert selected_workspace(object()) is None
    assert selected_workspace(SimpleNamespace(workspace_settings={})) is None


@pytest.mark.parametrize('action', ['pin', 'auto'])
def test_export_snapshot_uses_only_selected_root_and_keeps_chosen_output(
        windows, tmp_path, monkeypatch, action):
    win = windows()
    populate(win, tmp_path)
    before = win.project.to_dict()
    folder = _folder(tmp_path)
    if action == 'pin':
        _pin(win, folder)
    output = tmp_path / 'deliver.mp4'
    jobs, seen = [], []
    monkeypatch.setattr(ui, 'choose_export_settings', lambda *a, **kw: ExportSettings('h264_8bit'))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(output), ''))
    monkeypatch.setattr(win, 'start_job', lambda *args: jobs.append(args))

    class Engine:
        def __init__(self, **kwargs):
            seen.append(kwargs)

        def render(self, project, path, **kwargs):
            assert project is not win.project and project.to_dict() == before
            assert Path(path) == output and 'preview_session' not in kwargs
            return output

        def close(self):
            seen.append('closed')

    monkeypatch.setattr(ui, 'RenderEngine', Engine)
    win.export_dialog()
    job, = jobs
    _pin(win, _folder(tmp_path, 'later'))
    assert job[1](None, lambda p: None) == output
    assert seen == [({'workspace': WorkspaceRoot.capture(folder)} if action == 'pin' else {}), 'closed']
    assert win.project.to_dict() == before


def test_switch_during_preview_cannot_retarget_or_activate_an_old_job(
        windows, tmp_path, monkeypatch, app):
    from threading import Event
    from lumen.render_work import identity

    win = windows()
    populate(win, tmp_path)
    old, new = _folder(tmp_path), _folder(tmp_path, 'second')
    _pin(win, old)
    automatic = win.cache
    started, resume = Event(), Event()
    started_paths, activated, failures = [], [], []
    monkeypatch.setattr(win, 'activate_preview', lambda *args: activated.append(args))
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: failures.append(args[-1]))
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(new))

    class Engine:
        def __init__(self, *, workspace):
            self.workspace = workspace
            self._preview_files = {}

        def render(self, project, path, *, preview, preview_session, progress, cancel):
            assert preview and preview_session.root == self.workspace
            assert path.parent == Path(preview_session.name)
            assert path.parent.parent == self.workspace.path
            path.write_bytes(b'synthetic preview')
            started_paths.append(path)
            started.set()
            assert resume.wait(5)
            preview_session.check(contents=True)
            self._preview_files[path] = identity(path.lstat())
            return path

        def close(self):
            pass

    def switch(d):
        d.choose.click()
        d.apply.click()

    monkeypatch.setattr(ui, 'RenderEngine', Engine)
    try:
        win.build_preview()
        assert started.wait(3) and win.jobs
        _trigger(win, switch)
        assert selected_workspace(win).path == new
        assert win.cache == automatic and started_paths[0].is_file()
    finally:
        resume.set()
    pump_until(app, lambda: not win.jobs)
    assert not win.preview_paths and not activated and not failures
    assert started_paths[0].parent.parent == old
    assert not started_paths[0].parent.exists() and not win._workspace_previews
    win.build_preview()
    pump_until(app, lambda: not win.jobs)
    assert not failures and len(activated) == 1
    assert activated[0][0] == started_paths[1]
    assert started_paths[1].parent.parent == new
    assert not cache_matches(win, started_paths[0]) and cache_matches(win, started_paths[1])
    assert started_paths[1].exists()
    _pin(win, old)
    assert not cache_matches(win, started_paths[1])
    assert started_paths[1].is_file()  # Still owned by a loaded preview.
    win.dirty = False
    win.close()
    assert old.is_dir() and new.is_dir()
    assert all(not p.parent.exists() for p in started_paths) and not automatic.exists()


@pytest.mark.parametrize('case', ['failed-write', 'replaced', 'before-record', 'extra', 'renamed-dir'])
def test_cleanup_never_deletes_a_suspect_preview(windows, tmp_path, case):
    from lumen.render_work import identity

    win = windows()
    folder = _folder(tmp_path)
    _pin(win, folder)
    target, lease = preview_target(win, selected_workspace(win), 'a' * 32 + '.mp4')
    target.write_bytes(b'synthetic preview')
    published = identity(target.lstat())
    if case not in ('failed-write', 'before-record'):
        lease.record(target, published)
    if case == 'renamed-dir':
        target.parent.rename(folder / 'moved')
        target.parent.mkdir()
        target.write_bytes(b'other owner')
    elif case == 'extra':
        (target.parent / 'unknown.bin').write_bytes(b'unrelated')
    elif case in ('replaced', 'before-record'):
        target.rename(tmp_path / 'earlier')
        target.write_bytes(b'other owner')
        if case == 'before-record':
            with pytest.raises(WorkCacheError):
                lease.record(target, published)
    with pytest.raises(WorkCacheError):
        cache_matches(win, target)
    before = target.read_bytes()
    win.close()
    assert target.read_bytes() == before
    if case == 'extra':
        assert (target.parent / 'unknown.bin').read_bytes() == b'unrelated'
    if case == 'renamed-dir':
        assert (folder / 'moved' / target.name).read_bytes() == b'synthetic preview'
    with pytest.raises(WorkCacheError):
        lease.session.check()


def test_write_failure_restores_existing_selection_without_success(
        windows, tmp_path, monkeypatch):
    from lumen import ui_work_cache as cache

    win = windows()
    folder = _folder(tmp_path)
    before = _pin(win, folder)
    write = cache._write

    def fail_after_write(settings, raw):
        write(settings, raw)
        raise OSError('simulated settings failure')

    monkeypatch.setattr(cache, '_write', fail_after_write)

    def exercise(d):
        d.automatic.click()
        d.apply.click()
        assert d.isVisible() and 'Could not save' in d.status.text()
        d.cancel.click()

    _trigger(win, exercise)
    assert selected_workspace(win).path == folder
    assert win.workspace_settings.value(SETTING) == before
    assert not win.dirty


@pytest.mark.parametrize('finish', ['cancel-before', 'cancel-after', 'failed', 'conflict'])
def test_undelivered_preview_releases_session_when_worker_stops(
        windows, app, monkeypatch, tmp_path, finish):
    from threading import Event
    from lumen.render_work import identity

    win = windows()
    populate(win, tmp_path)
    folder = _folder(tmp_path)
    _pin(win, folder)
    entered = Event()
    paths, warnings, sessions = [], [], []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))

    class Engine:
        def __init__(self, *, workspace):
            self._preview_files = {}

        def render(self, project, path, *, preview, preview_session, progress, cancel):
            paths.append(path)
            sessions.append(preview_session)
            if finish == 'conflict':
                path.write_bytes(b'unexpected owner')
                raise FileExistsError('simulated collision')
            if finish == 'failed':
                raise RuntimeError('simulated render failure')
            if finish == 'cancel-after':
                path.write_bytes(b'completed but cancelled')
                self._preview_files[path] = identity(path.lstat())
            entered.set()
            assert cancel.wait(5)
            if finish == 'cancel-before':
                raise RuntimeError('cancelled')
            return path

        def close(self):
            pass

    monkeypatch.setattr(ui, 'RenderEngine', Engine)
    win.build_preview()
    if finish.startswith('cancel'):
        assert entered.wait(3) and paths[0].parent.is_dir()
        win.cancel_progress_job()
    pump_until(app, lambda: not win.jobs)
    path, = paths
    session, = sessions
    with pytest.raises(WorkCacheError):
        session.check()
    assert not win.preview_paths and not win._workspace_previews
    assert win.preview_job is None and folder.is_dir()
    assert len(warnings) == int(finish in ('failed', 'conflict'))
    if finish == 'conflict':
        assert path.read_bytes() == b'unexpected owner'
    else:
        assert not path.parent.exists()
