"""Studio offline captions using the installed, verified local model."""
import os
from threading import Event, get_ident
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMessageBox

from lumen import asr, asr_builtin
from lumen.media import probe
from lumen.model import Clip
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor
from test_studio_export_resolution import project


@pytest.mark.skipif(not os.environ.get('CUTCAT_TEST_SPEECH'),
                    reason='Requires a generated local speech fixture and verified model')
def test_generate_with_installed_model_and_empty_executable_fields(app, make_editor, monkeypatch):
    page = make_editor()
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(str(a[2])))
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    path = Path(os.environ['CUTCAT_TEST_SPEECH'])
    media = probe(path)
    page.project.media.append(media)
    frames = page.project.media_frames(media)
    assert frames >= 50
    page.project.clips.append(Clip('spoken', media.id, page.project.audio_tracks[0], 15, 0, frames))
    page.project.validate()
    page.refresh()
    page.select_clip('spoken')
    page.update_playback_controls()
    assert page.asr_button.isEnabled()
    assert not page.asr_runtime.text() and not page.asr_model.text()
    before = page.project.to_dict()
    page.asr_button.click()
    pump(app, lambda: not page.jobs, 'Recognition did not finish', timeout=60)
    assert not warnings, warnings
    cues = page.project.captions
    assert cues and all(cue.start >= 15 and cue.end <= 15 + frames for cue in cues)
    assert 'automatic subtitles' in ' '.join(cue.text.lower() for cue in cues)
    page.undo()
    assert page.project.to_dict() == before


@pytest.mark.parametrize('case', ['managed', 'manual', 'partial', 'no_audio', 'missing', 'invalid'])
def test_caption_routing_has_no_silent_fallback(app, project, monkeypatch, tmp_path, case):
    page = project
    page.select_clip('v')
    messages, lookups, inference = [], [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: messages.append(str(a[2])))
    started_on = get_ident()

    def managed(cancel):
        lookups.append(get_ident())
        if case in ('missing', 'invalid'):
            raise asr.ASRError(asr_builtin.MISSING if case == 'missing' else asr_builtin.INVALID)
        return asr.ASRConfig('verified-runtime', 'verified-model', threads=2)

    def transcribe(source, config, **kwargs):
        inference.append((source, config, kwargs))
        return [asr.TranscriptSegment(0, .08, 'Editable words', 'zh')]

    monkeypatch.setattr(asr_builtin, 'packaged_asr_config', managed)
    monkeypatch.setattr(asr, 'transcribe', transcribe)
    page.asr_language.setText('zh')
    if case in ('manual', 'partial'):
        runtime, model = tmp_path / 'runtime.exe', tmp_path / 'model.bin'
        runtime.touch(); model.touch()
        page.asr_runtime.setText(str(runtime))
        if case == 'manual':
            page.asr_model.setText(str(model))
    if case == 'no_audio':
        page.project.media[0].has_audio = False
    before = page.project.to_dict()
    page.asr_button.click()
    pump(app, lambda: not page.jobs, 'Caption job did not settle', timeout=10)
    if case in ('manual', 'managed'):
        assert not messages and len(inference) == 1
        source, config, options = inference[0]
        assert source == page.project.media[0].path and config.language == 'zh'
        assert options['source_start'] == 0 and float(options['source_end']) == .16
        assert [c.text for c in page.project.captions] == ['Editable words']
        if case == 'manual':
            assert Path(config.runtime_path) == runtime and Path(config.model_path) == model
            assert not lookups
        else:
            assert len(lookups) == 1 and lookups[0] != started_on
            assert config.model_path == 'verified-model' and config.threads == 2
        page.undo()
    else:
        assert not inference and len(messages) == 1
        if case == 'missing':
            assert len(lookups) == 1 and 'Settings > Local AI component setup' in messages[0]
        elif case == 'invalid':
            assert len(lookups) == 1 and 'could not be verified' in messages[0]
        elif case == 'partial':
            assert not lookups and 'Choose both' in messages[0]
        else:
            assert not lookups and 'no audio stream' in messages[0]
    assert page.project.to_dict() == before


@pytest.mark.parametrize('case', ['cancel', 'selection', 'tab', 'bin'])
def test_pending_recognition_does_not_write_after_intent_changes(
        app, project, monkeypatch, tmp_path, case):
    page = project
    page.select_clip('v')
    messages = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: messages.append(str(a[2])))
    entered, release = Event(), Event()
    monkeypatch.setattr(asr_builtin, 'packaged_asr_config',
                        lambda *_: asr.ASRConfig('verified-runtime', 'verified-model'))

    def recognize(*_, **kwargs):
        entered.set()
        assert release.wait(8)
        return [asr.TranscriptSegment(0, .08, 'Must not be added')]

    monkeypatch.setattr(asr, 'transcribe', recognize)
    if case == 'bin':
        page.asr_source.setCurrentIndex(1)
        page.bin.setCurrentRow(0)
        assert page.bin.currentItem() is not None
    host = page._project_tabs
    draft = None
    if case == 'tab':
        draft = type(page)(ui_language='en', workspace_settings=page.workspace_settings,
                           shortcut_settings=page.workspace_settings, recovery_root=tmp_path / 'draft')
        host.add_draft(draft)
        host.tabs.setCurrentWidget(page)
        app.processEvents()
    before = page.project.to_dict()
    page.asr_button.click()
    try:
        pump(app, entered.is_set, 'ASR did not start', timeout=5)
        if case == 'cancel':
            page.cancel_button.click()
        elif case == 'selection':
            page.clear_clip_selection()
            page.select_clip('v')
        elif case == 'tab':
            host.tabs.setCurrentWidget(draft)
            host.tabs.setCurrentWidget(page)
        else:
            page.bin.setCurrentRow(-1)
            page.bin.setCurrentRow(0)
    finally:
        release.set()
    pump(app, lambda: not page.jobs, 'ASR did not settle', timeout=10)
    assert page.project.to_dict() == before
    if case == 'cancel':
        assert not messages
    else:
        assert len(messages) == 1 and 'No captions were added' in messages[0]
