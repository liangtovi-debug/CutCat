"""Exercise the Mac settings, real editor jobs and real file I/O, never a live download."""
import hashlib
import os
from pathlib import Path
import sys
from threading import Event, get_ident

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox
import pytest

from lumen import asr_builtin as builtin, asr_model_download as dl, model_hub as hub
from lumen import ui_component_setup, ui_local_ai_models, ui_model_hub as ui
from lumen.i18n import set_locale
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor

_REAL_CONFIRM = ui._confirm
BASE = 'ggml-base-q5_1.bin'
SMALL = 'ggml-small-q5_1.bin'
DATA = b'Offline model manager transfer fixture\n' * 120


def test_mac_speech_menu_opens_without_installing(app, make_editor, monkeypatch, tmp_path):
    monkeypatch.setattr(ui_component_setup, 'preferences_path', lambda: tmp_path / 'prefs.json')
    monkeypatch.setattr(ui_local_ai_models, 'supported', lambda: False)
    monkeypatch.setattr(dl, 'build_opener', lambda *_: pytest.fail('network'))
    monkeypatch.setattr(hub, 'DEFAULT_MODEL_HUB_DIR', tmp_path / 'empty')
    window = make_editor()
    window.local_ai_models_action.trigger()
    app.processEvents()
    dialog = getattr(window, '_model_hub_dialog', None)
    if sys.platform != 'darwin':
        assert dialog is None and not window._local_ai_models_dialog.download_button.isEnabled()
        assert not window.jobs and not (tmp_path / 'prefs.json').exists()
        window._local_ai_models_dialog.close()
        return
    assert dialog and dialog.isVisible()
    assert dialog.download_button.isEnabled()
    assert not (tmp_path / 'empty').exists()
    assert not (tmp_path / 'prefs.json').exists()
    assert not window.jobs
    dialog.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS sysctl')
def test_darwin_memory_matches_kernel():
    import subprocess
    assert builtin.physical_memory_bytes() == int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.memsize']))
    assert builtin.physical_memory_bytes() > 0


@pytest.fixture
def library(tmp_path, monkeypatch):
    from dataclasses import replace
    root = tmp_path / 'model library 文'
    prefs = tmp_path / 'prefs.json'
    monkeypatch.setattr(hub, 'DEFAULT_MODEL_HUB_DIR', root)
    monkeypatch.setattr(ui_component_setup, 'preferences_path', lambda: prefs)
    pack = replace(dl.PACKS[BASE], size=len(DATA))
    monkeypatch.setitem(dl.PACKS, BASE, pack)
    monkeypatch.setitem(builtin._MODELS, BASE, hashlib.sha256(DATA).hexdigest())
    monkeypatch.setattr(dl, 'build_opener', lambda *_: pytest.fail('unexpected download'))
    monkeypatch.setattr(ui, '_confirm', lambda *_: True)
    return root, prefs, pack


def settle(app, page, dialog):
    pump(app, lambda: not page.jobs and dialog._job is None, 'model job did not finish', timeout=12)


def select(page, name=BASE):
    page.model_hub_action.trigger()
    dialog = page._model_hub_dialog
    dialog.models.setCurrentRow(next(i for i, (_, pack) in enumerate(dialog._choices)
                                     if pack and pack.name == name))
    return dialog


def fake_opener(monkeypatch, data=DATA, hold=None):
    from io import BytesIO
    calls = []

    class Offline:
        def open(self, request, timeout):
            calls.append((request.full_url, timeout, get_ident()))
            if hold is not None:
                assert hold.wait(timeout=10)
            return BytesIO(data)

    monkeypatch.setattr(dl, 'build_opener', lambda *_: Offline())
    return calls


def test_space_and_hardware_jointly_limit_recommendation(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, 'physical_memory_bytes', lambda: 16 * 1024**3)
    monkeypatch.setattr(os, 'cpu_count', lambda: 10)
    small = hub.storage_required(dl.PACKS[SMALL].size, tmp_path)
    base = hub.storage_required(dl.PACKS[BASE].size, tmp_path)
    assert ui._recommended(tmp_path, small).name == SMALL
    assert ui._recommended(tmp_path, small-1).name == BASE
    assert ui._recommended(tmp_path, base-1) is None
    monkeypatch.setattr(builtin, 'physical_memory_bytes', lambda: 0)
    assert ui._recommended(tmp_path, small).name == BASE


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_model_library_and_editor_menu_render_and_reload(app, make_editor, library, monkeypatch, locale):
    root, prefs, pack = library
    page = make_editor()
    project = page.project.to_dict()
    dialog = select(page)
    set_locale(locale)
    app.processEvents()
    assert page._model_hub_dialog is ui.open_model_hub(page)
    assert dialog.download_button.text() == ('下载模型…' if locale == 'zh-CN' else 'Download model…')
    assert 'MIT' in dialog.description.text() and 'whisper.cpp' in dialog.description.text()
    assert pack.revision[:12] in dialog.description.text()
    assert builtin._MODELS[BASE] in dialog.digest.text()
    assert 'whisper-cli' in dialog.runtime.text() or 'Windows' in dialog.runtime.text()
    for button in (dialog.download_button, dialog.import_btn, dialog.apply_btn,
                   dialog.check_btn, dialog.close_btn, dialog.cancel_button):
        assert button.isVisible()
        assert button.fontMetrics().horizontalAdvance(button.text()) <= button.width() - 6
        assert button.visibleRegion().boundingRect().size() == button.size()
    if directory := os.environ.get('CUTCAT_HUB_SCREENSHOTS'):
        assert dialog.grab().save(str(Path(directory) / f'model-library-{locale}.png'))
    page.asr_runtime.setText('/does/not/run/whisper-cli')
    if sys.platform == 'darwin':
        assert ('未经认证' if locale == 'zh-CN' else 'not authenticated') in dialog.runtime.text()
    dialog.models.setCurrentRow(len(dialog._choices)-1)
    assert dialog.download_button.isVisible()
    assert 'official' in dialog.download_button.text().lower() or '官方' in dialog.download_button.text()
    assert not dialog.apply_btn.isVisible()
    assert ('许可及兼容性未知' if locale == 'zh-CN' else 'License and compatibility unknown') in dialog.state.text()
    assert not root.exists() and not prefs.exists() and page.project.to_dict() == project
    dialog.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS model-only path')
def test_explicit_download_verify_select_restart_and_detect_tamper(app, make_editor, library, monkeypatch):
    root, prefs, pack = library
    page = make_editor()
    before = page.project.to_dict()
    calls = fake_opener(monkeypatch)
    dialog = select(page)
    confirmed = []
    monkeypatch.setattr(ui, '_confirm', lambda _, text: confirmed.append(str(text)))
    folder = root.parent / 'external'
    folder.mkdir()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(folder))
    dialog.choose_btn.click()
    select(page)
    dialog.download_button.click()
    assert pack.url in confirmed[-1] and str(folder) in confirmed[-1]
    assert not calls and not page.jobs and not list(folder.iterdir())
    assert not page.workspace_settings.contains(ui._FOLDER_KEY)
    monkeypatch.setattr(ui, '_confirm', lambda *_: True)
    dialog.download_button.click()
    settle(app, page, dialog)
    assert len(calls) == 1 and calls[0][:2] == (pack.url, 15)
    assert calls[0][2] != get_ident()
    model = folder / 'asr' / 'whisper' / BASE
    assert model.read_bytes() == DATA
    assert not prefs.exists() and not page.asr_model.text()
    assert dialog.apply_btn.isEnabled() and not dialog.download_button.isEnabled()
    assert page.workspace_settings.value(ui._FOLDER_KEY) == str(folder)
    monkeypatch.setattr(ui, '_confirm', lambda *_: False)
    dialog.apply_btn.click()
    assert not prefs.exists() and not page.jobs
    monkeypatch.setattr(ui, '_confirm', lambda *_: True)
    dialog.apply_btn.click()
    settle(app, page, dialog)
    assert page.asr_model.text() == str(model), dialog.status.text()
    assert not page.asr_runtime.text()
    assert page.project.to_dict() == before
    dialog.close()
    restored = make_editor()
    assert restored.asr_model.text() == str(model)
    assert ui.selected_pack(restored) == pack
    # This fixture gives each editor a separate workspace. Reuse the persisted one.
    restored.workspace_settings = QSettings(page.workspace_settings.fileName(), QSettings.Format.IniFormat)
    again = select(restored)
    assert again.root == folder and not again.apply_btn.isEnabled()
    again.check_btn.click()
    settle(app, restored, again)
    assert again.apply_btn.isEnabled()
    initial = prefs.read_bytes()
    model.write_bytes(b'Z' * len(DATA))
    again.check_btn.click()
    settle(app, restored, again)
    assert not again.apply_btn.isEnabled() and 'did not match' in again.status.text()
    assert prefs.read_bytes() == initial and len(calls) == 1
    again.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS model-only path')
@pytest.mark.parametrize('outcome', ['cancel', 'corrupt', 'close', 'no-space'])
def test_background_transfer_failure_is_clean(app, make_editor, library, monkeypatch, outcome):
    root, prefs, pack = library
    page = make_editor()
    hold = Event()
    calls = fake_opener(monkeypatch, b'X' * len(DATA) if outcome == 'corrupt' else DATA, hold)
    dialog = select(page)
    try:
        if outcome == 'no-space':
            monkeypatch.setattr(hub, 'storage_free', lambda *_: 1)
            dialog.refresh()
            assert not dialog.download_button.isEnabled()
            assert not dialog.import_btn.isEnabled()
            assert not calls and not page.jobs
        else:
            dialog.download_button.click()
            pump(app, lambda: bool(calls), 'transfer not scheduled', timeout=8)
            assert not dialog.download_button.isEnabled() and not dialog.models.isEnabled()
            assert dialog.cancel_button.isEnabled()
            if outcome == 'close':
                dialog.close()
                assert dialog.isVisible()
            if outcome == 'cancel':
                dialog.cancel_button.click()
    finally:
        hold.set()
    settle(app, page, dialog)
    assert not root.exists() and not prefs.exists() and not page.workspace_settings.contains(ui._FOLDER_KEY)
    if outcome in {'close', 'cancel'}:
        assert 'cancel' in dialog.status.text().lower()
    assert not list(root.parent.glob('.cutcat-model-*'))
    dialog.close()


@pytest.mark.parametrize('case', ['reject', 'changed', 'local', 'unknown'])
def test_explicit_local_import_never_runs_or_changes_settings(app, make_editor, library, monkeypatch, case):
    root, prefs, pack = library
    page = make_editor()
    dialog = select(page)
    manual = case == 'unknown'
    if manual:
        dialog.models.setCurrentRow(len(dialog._choices)-1)
    spec, selected = dialog.choice
    source = root.parent / ('third-party.onnx' if manual else 'import.bin')
    source.write_bytes(DATA)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_, **__: (str(source), ''))

    def confirm(_, text):
        assert str(source) in text
        if case == 'changed':
            source.unlink()
            source.write_bytes(DATA)
        return case != 'reject'

    monkeypatch.setattr(ui, '_confirm', confirm)
    dialog.import_btn.click()
    settle(app, page, dialog)
    dest = root / spec.subdir / (source.name if manual else pack.name)
    if case in ('reject', 'changed'):
        assert not root.exists()
    else:
        assert dest.read_bytes() == source.read_bytes() == DATA, dialog.status.text()
        if manual:
            assert not hub.installed_model_file(spec, root) and 'unverified' in dialog.status.text()
            source.write_bytes(b'Z'*len(DATA))
            dialog.import_btn.click()
            assert dest.read_bytes() == DATA and 'already exists' in dialog.status.text()
        else:
            assert hub.installed_model_file(spec, root) == dest
    assert not prefs.exists() and not page.asr_model.text()
    dialog.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS selectable mounted volumes')
def test_nonlocal_mount_cannot_receive_a_download(tmp_path, monkeypatch):
    from PySide6 import QtCore

    class Remote:
        def __init__(self, path):
            assert Path(path) == tmp_path

        def isValid(self):
            return True

        def isReady(self):
            return True

        def device(self):
            return b'//host/model-share'

    monkeypatch.setattr(QtCore, 'QStorageInfo', Remote)
    with pytest.raises(ValueError):
        hub.storage_free(tmp_path / 'lib')


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS model-only path')
def test_model_check_before_accepting_confirmation(app, make_editor, library, monkeypatch):
    from PySide6.QtCore import QTimer
    root, _, pack = library
    calls = fake_opener(monkeypatch)
    page = make_editor()
    dialog = select(page)
    seen = []

    def respond():
        box = app.activeModalWidget()
        if isinstance(box, QMessageBox):
            seen.append((box.defaultButton().text(), box.text(), box.defaultButton() == box.button(QMessageBox.StandardButton.Cancel)))
            box.reject()

    QTimer.singleShot(25, respond)
    assert not _REAL_CONFIRM(dialog, '<b>plain text only</b>\n' + pack.url)
    assert seen and seen[0][2] and pack.url in seen[0][1]
    assert not root.exists() and not calls
    parent = root / 'asr' / 'whisper'
    parent.mkdir(parents=True)

    def swap(*_):
        parent.rename(parent.with_name('old'))
        parent.mkdir()
        return True

    monkeypatch.setattr(ui, '_confirm', swap)
    dialog.download_button.click()
    settle(app, page, dialog)
    assert not calls and not list(parent.iterdir())
    assert 'changed' in dialog.status.text()
    dialog.close()


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS model-only path')
def test_packaged_dialog_smoke_contract(app, make_editor, tmp_path, monkeypatch):
    from lumen.model_hub_smoke import run_model_checks
    monkeypatch.setattr(ui_component_setup, 'preferences_path', lambda: tmp_path / 'prefs.json')
    monkeypatch.setattr(dl, 'build_opener', lambda *_: pytest.fail('network'))
    window = make_editor()
    report = run_model_checks(window, tmp_path)
    assert report['passed'] and report['qt_platform'] == app.platformName()
    assert report['https_roots'] > 0 and len(report['screenshots']) == 2
    assert report['whisper_inference'] is report['downloaded'] is False
    assert not window.workspace_settings.contains(ui._FOLDER_KEY)
