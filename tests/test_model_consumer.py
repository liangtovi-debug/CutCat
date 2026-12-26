"""Pinned local speech selection. Real UI jobs and files, no model/runtime execution."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event, get_ident

from PySide6.QtWidgets import QMessageBox
import pytest

from lumen import asr, asr_builtin, asr_model_download, component_setup, ui_component_setup
from test_studio_export_resolution import project
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor

BYTES = b'local test model' * 256
DIGEST = sha256(BYTES).hexdigest()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    pref = tmp_path / 'components.json'
    monkeypatch.setattr(ui_component_setup, 'preferences_path', lambda: pref)
    monkeypatch.setattr(asr_model_download, 'build_opener', lambda *_: pytest.fail('network'))
    return pref


@pytest.fixture
def files(tmp_path, monkeypatch):
    pack = replace(asr_model_download.PACKS['ggml-base-q5_1.bin'], size=len(BYTES))
    monkeypatch.setitem(asr_model_download.PACKS, pack.name, pack)
    monkeypatch.setitem(asr_builtin._MODELS, pack.name, DIGEST)
    model = tmp_path / pack.name
    model.write_bytes(BYTES)
    cli = tmp_path / 'manual CLI'
    cli.write_text('test placeholder, never execute')
    cli.chmod(0o700)
    return model, cli


def remember(pref, model, cli):
    pref.write_text(json.dumps({
        'version': 1, 'subtitle_pack_sha256': DIGEST, 'future': {'keep': 1},
        'settings': {'asr_model': str(model), 'asr_runtime': str(cli),
                     'search_tokenizer': '/manual/tokenizer', 'next_feature': 'untouched'},
    }))


def test_persisted_selection_cannot_run_tampered_model(app, project, isolated, files, monkeypatch):
    model, cli = files
    remember(isolated, model, cli)
    ui_component_setup.restore_component_preferences(project)
    project.select_clip('v')
    stamp = model.stat()
    model.write_bytes(b'X' * len(BYTES))
    os.utime(model, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    warnings, calls = [], []
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: None)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(str(a[2])))
    monkeypatch.setattr(QMessageBox, 'exec', lambda *a: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(asr, 'transcribe', lambda *a, **k: calls.append(a) or [])
    project.asr_button.click()
    pump(app, lambda: not project.jobs, 'Caption job did not settle', timeout=10)
    assert not calls
    assert len(warnings) == 1 and 'verif' in warnings[0]
    assert not project.project.captions


def test_component_edit_preserves_pinned_contract_and_unrelated_keys(isolated, files):
    model, cli = files
    remember(isolated, model, cli)
    loaded = component_setup.load_preferences(isolated)
    component_setup.save_preferences(isolated, {**loaded, 'tts_model_dir': '/voice'})
    data = json.loads(isolated.read_bytes())
    assert data['subtitle_pack_sha256'] == DIGEST
    assert data['future'] == {'keep': 1} and data['settings']['next_feature'] == 'untouched'
    assert data['settings']['tts_model_dir'] == '/voice'
    component_setup.save_preferences(isolated, {**loaded, 'asr_model': '/chosen/manually'})
    data = json.loads(isolated.read_bytes())
    assert 'subtitle_pack_sha256' not in data
    assert data['settings']['asr_model'] == '/chosen/manually'


def test_choose_changes_one_preference_and_survives_restart(app, make_editor, isolated, files):
    from lumen.model_consumer import apply_selection, prepare_selection, selected_pack
    model, cli = files
    isolated.write_text(json.dumps({'version': 1, 'future': [1, 'keep'], 'settings': {
        'asr_runtime': str(cli), 'asr_model': '/earlier.bin', 'search_model': '/keep',
        'unknown': 'retain'}}))
    before = json.loads(isolated.read_text())
    page = make_editor()
    page.ai_fields['semantic-search']['model'].setText('/not-yet-committed')
    unchanged = page.project.to_dict()
    pending = prepare_selection(page, model)
    cancel = asr_model_download.InstallCancellation()
    checked = pending.verify(cancel)
    assert json.loads(isolated.read_text()) == before and page.asr_model.text() == '/earlier.bin'
    apply_selection(page, checked)
    cancel.set()
    assert not cancel.is_set()
    expected = {**before, 'subtitle_pack_sha256': DIGEST}
    expected['settings']['asr_model'] = str(model)
    assert json.loads(isolated.read_text()) == expected
    assert page.asr_runtime.text() == str(cli) and page.asr_model.text() == str(model)
    assert page.ai_fields['semantic-search']['model'].text() == '/not-yet-committed'
    assert not page.jobs and page.project.to_dict() == unchanged
    restarted = make_editor()
    assert restarted.asr_model.text() == str(model) and selected_pack(restarted).name == model.name
    assert restarted.asr_runtime.text() == str(cli) and not restarted.jobs
    assert restarted.ai_fields['semantic-search']['model'].text() == '/keep'
    dialog = ui_component_setup.ComponentSetupDialog(restarted)
    dialog.fields['search_model'].setText('/changed')
    dialog.apply_paths()
    assert json.loads(isolated.read_text())['subtitle_pack_sha256'] == DIGEST
    dialog.reject()


@pytest.mark.parametrize('change', ['removed', 'cancelled', 'bad-model', 'replaced', 'ui', 'disk', 'write'])
def test_pending_apply_is_transactional(make_editor, isolated, files, monkeypatch, change):
    from lumen.model_consumer import apply_selection, prepare_selection
    model, cli = files
    component_setup.save_preferences(isolated, {'search_model': '/keep', 'asr_runtime': str(cli)})
    page = make_editor()
    cancel = Event()
    pending = prepare_selection(page, model)
    before = isolated.read_bytes()
    if change == 'bad-model':
        model.write_bytes(b'X' * len(BYTES))
        with pytest.raises(asr.ASRError):
            pending.verify(cancel)
    else:
        checked = pending.verify(cancel)
        if change == 'removed':
            model.unlink()
        elif change == 'cancelled':
            cancel.set()
        elif change == 'replaced':
            model.rename(model.with_name('original'))
            model.write_bytes(BYTES)
        elif change == 'ui':
            page.asr_runtime.setText('/manual')
        elif change == 'disk':
            component_setup.save_preferences(isolated, {'search_model': '/changed'})
            before = isolated.read_bytes()
        else:
            def fail(*_):
                raise OSError('disk full')
            monkeypatch.setattr(component_setup.os, 'replace', fail)
        with pytest.raises(asr.ASRError):
            apply_selection(page, checked)
    assert isolated.read_bytes() == before
    assert not page.asr_model.text() and not page.jobs
    assert page.asr_runtime.text() == ('/manual' if change == 'ui' else str(cli))
    assert not list(isolated.parent.glob('.component-setup-*'))


@pytest.mark.parametrize('edit', ['model-alias', 'runtime-link', 'model-link', 'preset-link',
                                  'preset-parent', 'invalid-pin', 'duplicate-key'])
def test_refuse_symlinks_and_invalid_ownership(make_editor, isolated, files, monkeypatch, edit):
    from lumen.model_consumer import (manual_runtime_snapshot, prepare_selection,
                                      selected_pack, verify_selected)
    model, cli = files
    remember(isolated, model, cli)
    page = make_editor()
    old = isolated.read_bytes()
    if edit == 'model-alias':
        alias = model.with_name('model-alias')
        try:
            alias.symlink_to(model)
        except OSError:
            pytest.skip('symlink creation unavailable')
        for path in (str(alias), str(model.parent) + '/./' + model.name):
            page.asr_model.setText(path)
            with pytest.raises(ValueError):
                selected_pack(page, check_disk=True)
            with pytest.raises(ValueError):
                component_setup.save_preferences(isolated, {'asr_model': path})
    elif edit == 'invalid-pin':
        isolated.write_bytes(old.replace(DIGEST.encode(), b'0' * len(DIGEST)))
        old = isolated.read_bytes()
        with pytest.raises(ValueError):
            prepare_selection(page, model)
    elif edit == 'duplicate-key':
        isolated.write_text('{"version":1,"settings":{"asr_model":"a","asr_model":"b"}}')
        old = isolated.read_bytes()
        with pytest.raises(ValueError):
            prepare_selection(page, model)
    else:
        target = {'model-link': model, 'runtime-link': cli, 'preset-link': isolated,
                  'preset-parent': isolated.parent}[edit]
        link = model.with_name('alias')
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError:
            pytest.skip('symlink creation unavailable')
        if edit == 'model-link':
            model.rename(model.with_name('saved'))
            model.symlink_to(model.with_name('saved'))
            with pytest.raises(ValueError):
                verify_selected(model, Event())
        elif edit == 'runtime-link':
            with pytest.raises(ValueError):
                manual_runtime_snapshot(link)
        else:
            prefs = link if edit == 'preset-link' else link / isolated.name
            monkeypatch.setattr(ui_component_setup, 'preferences_path', lambda: prefs)
            with pytest.raises(ValueError):
                prepare_selection(page, model)
    assert isolated.read_bytes() == old


@pytest.mark.parametrize('action', ['decline', 'accept', 'change-runtime', 'change-model', 'missing-cli'])
def test_real_subtitle_extraction_and_each_cli_consent(
        app, project, isolated, files, monkeypatch, action):
    from lumen import model_hub
    from lumen.i18n import set_locale
    model, cli = files
    remember(isolated, model, cli)
    ui_component_setup.restore_component_preferences(project)
    project.select_clip('v')
    before = project.project.to_dict()
    if action == 'missing-cli':
        project.asr_runtime.clear()
    prompts, warnings, extracted, verified, calls = [], [], [], [], []
    real_run, real_verify = asr._run, model_hub.verify_model_file
    main_thread = get_ident()

    def ask(box):
        assert box.defaultButton() == box.button(QMessageBox.StandardButton.No)
        prompts.append((box.text(), box.informativeText()))
        return QMessageBox.StandardButton.No if action == 'decline' else QMessageBox.StandardButton.Yes

    def verify(*args, **kwargs):
        verified.append((args[0], get_ident()))
        return real_verify(*args, **kwargs)

    def run(command, cancel, label, *args, **kwargs):
        if label == 'Local speech recognition':
            calls.append(command)
            out = Path(command[command.index('-of') + 1]).with_suffix('.json')
            out.write_text(json.dumps({'transcription': [{
                'offsets': {'from': 0, 'to': 80}, 'text': 'Offline substitute'}]}))
            return
        assert command[0] != str(cli)
        real_run(command, cancel, label, *args, **kwargs)
        if label == 'Audio extraction':
            extracted.append(Path(command[-1]).read_bytes()[:4])
            if action in ('change-runtime', 'change-model'):
                changed = model if action == 'change-model' else cli
                changed.rename(changed.with_name('before'))
                changed.write_bytes(BYTES)

    monkeypatch.setattr(QMessageBox, 'exec', ask)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(str(a[2])))
    monkeypatch.setattr(model_hub, 'verify_model_file', verify)
    monkeypatch.setattr(asr, '_run', run)
    for locale in ('en', 'zh-CN') if action in ('accept', 'decline') else ('en',):
        set_locale(locale)
        project.asr_button.click()
        pump(app, lambda: not project.jobs, 'Caption job did not settle', timeout=15)
        if action == 'missing-cli':
            assert len(warnings) == 1 and 'whisper.cpp' in warnings[0] and not prompts
            assert not verified and not calls and not extracted
        else:
            assert prompts[-1][1] == str(cli)
            assert ('未验证' if locale == 'zh-CN' else 'not verified') in prompts[-1][0]
            if action == 'accept':
                assert not warnings and calls[-1][:3] == [str(cli), '-m', str(model)]
                assert extracted[-1] == b'RIFF' and len(verified) == 2 * len(calls)
                assert all(path == model and thread != main_thread for path, thread in verified)
                assert [c.text for c in project.project.captions] == ['Offline substitute']
                project.undo()
            elif action == 'decline':
                assert not warnings and not verified and not calls and not extracted
            else:
                assert len(warnings) == 1 and extracted == [b'RIFF'] and not calls
        assert project.project.to_dict() == before
    if action in ('accept', 'decline'):
        assert len(prompts) == 2
