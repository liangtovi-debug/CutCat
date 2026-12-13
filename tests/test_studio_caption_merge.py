"""Recognition adds captions without replacing prior edits."""
from threading import Event

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen import asr, asr_builtin, model
from lumen.model import Caption
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor
from test_studio_export_resolution import project


@pytest.mark.parametrize('case', ['mixed', 'all', 'capacity', 'clean'])
def test_generate_preserves_existing_captions(app, project, monkeypatch, case):
    page = project
    page.project.clips[0].start = 100
    existing = [
        Caption('before', 95, 6, 'Corrected boundary', 'zh'),
        Caption('gap', 102, 1, 'Corrected gap', 'zh'),
        Caption('after', 140, 5, 'Corrected distant', 'zh'),
    ] if case != 'clean' else []
    page.project.captions[:] = existing
    page.project.validate()
    page.refresh()
    page.select_clip('v')
    messages, offers, inferences = [], [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: messages.append(str(a[2])))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: messages.append(str(a[2])))
    def old_replace(*args):
        offers.append(args[1])
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, 'question', old_replace)
    monkeypatch.setattr(asr_builtin, 'packaged_asr_config',
                        lambda *_: asr.ASRConfig('verified-runtime', 'verified-model'))

    def recognize(source, config, **kwargs):
        inferences.append(kwargs)
        if case == 'capacity':
            return [asr.TranscriptSegment(.04, .08, 'Safe but over the limit')]
        spans = [asr.TranscriptSegment(0, .04, 'New boundary')]
        if case != 'all':
            spans += [asr.TranscriptSegment(.04, .08, 'New adjacent'),
                      asr.TranscriptSegment(.12, .16, 'New beyond gap')]
        return spans

    monkeypatch.setattr(asr, 'transcribe', recognize)
    if case == 'capacity':
        monkeypatch.setattr(model, 'MAX_CAPTIONS', len(existing))
    before = page.project.to_dict()
    rev = page.editor.revision
    assert page.asr_button.isEnabled()
    page.asr_button.click()
    pump(app, lambda: not page.jobs, 'Recognition did not finish', timeout=12)
    assert len(inferences) == 1
    assert not offers
    result = page.project.captions
    assert result[:len(existing)] == existing
    added = [(cue.start, cue.end, cue.text) for cue in result[len(existing):]]
    if case in ('all', 'capacity'):
        assert not added and page.editor.revision == rev and page.project.to_dict() == before
        if case == 'all':
            assert not messages and 'Skipped 1' in page.statusBar().currentMessage()
        else:
            assert len(messages) == 1
        return
    assert not messages
    expected = [(101, 102, 'New adjacent'), (103, 104, 'New beyond gap')]
    if case == 'clean':
        expected.insert(0, (100, 101, 'New boundary'))
    else:
        assert 'Added 2' in page.statusBar().currentMessage()
        assert 'skipped 1' in page.statusBar().currentMessage()
    assert added == expected
    page.undo()
    assert page.project.to_dict() == before
    page.redo()
    assert [(c.start, c.end, c.text) for c in page.project.captions[len(existing):]] == expected


@pytest.mark.parametrize('replace', [False, True])
def test_srt_import_keeps_explicit_replace_track(app, project, monkeypatch, tmp_path, replace):
    page = project
    page.project.captions[:] = [Caption('one', 0, 1, 'Correction'),
                                Caption('elsewhere', 50, 5, 'Keep far away')]
    page.project.validate()
    page.refresh()
    before = page.project.to_dict()
    path = tmp_path / 'one.srt'
    path.write_text('1\n00:00:00,000 --> 00:00:00,040\nSRT text\n', encoding='utf-8')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
    def confirm(*args):
        assert args[-1] == QMessageBox.StandardButton.No
        assert 'Replace ALL' in args[2]
        return QMessageBox.StandardButton.Yes if replace else QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, 'question', confirm)
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    page.import_srt()
    assert not warnings
    if replace:
        assert [cue.text for cue in page.project.captions] == ['SRT text']
        page.undo()
    assert page.project.to_dict() == before



def test_late_asr_cannot_be_erased_by_stale_srt_replace(
        app, project, monkeypatch, tmp_path):
    page = project
    page.editor.add_caption(0, 1, 'Already corrected')
    page.refresh()
    page.select_clip('v')
    before = page.project.to_dict()
    rev = page.editor.revision
    path = tmp_path / 'overlap.srt'
    path.write_text('1\n00:00:00,000 --> 00:00:00,040\nImported cue\n', encoding='utf-8')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
    monkeypatch.setattr(asr_builtin, 'packaged_asr_config',
                        lambda *_: asr.ASRConfig('verified-runtime', 'verified-model'))

    release, started = Event(), Event()
    observations = []
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args[2]))

    def recognize(*args, **kwargs):
        started.set()
        if not release.wait(8):
            raise TimeoutError('No open replacement question')
        return [asr.TranscriptSegment(.08, .12, 'Late transcription')]

    monkeypatch.setattr(asr, 'transcribe', recognize)

    def confirm_while_asr_finishes():
        dialog = app.activeModalWidget()
        if not isinstance(dialog, QMessageBox):
            observations.append('no confirmation')
            if dialog is not None:
                dialog.reject()
            return
        try:
            assert 'Replace ALL' in dialog.text()
            assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)
            release.set()
            pump(app, lambda: not page.jobs, 'ASR did not finish inside the dialog')
            assert page.editor.revision == rev + 1
            observations.extend(cue.text for cue in page.project.captions)
            dialog.button(QMessageBox.StandardButton.Yes).click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    assert page.asr_button.isEnabled()
    page.asr_button.click()
    pump(app, started.is_set, 'ASR worker did not start')
    QTimer.singleShot(0, confirm_while_asr_finishes)
    page.import_srt()

    assert not warnings, warnings
    assert observations == ['Already corrected', 'Late transcription']
    assert [cue.text for cue in page.project.captions] == observations, (
        'The old Yes erased newly generated captions')
    assert page.editor.revision == rev + 1
    assert 'project changed' in page.statusBar().currentMessage().lower()
    page.undo()
    assert page.project.to_dict() == before


def test_import_srt_with_extra_blank_lines_in_one_edit(make_editor, monkeypatch, tmp_path):
    page = make_editor()
    page.project.fps_num, page.project.fps_den = 25, 1
    page.editor.add_caption(5, 5, 'Existing title')
    page.refresh()
    before = page.project.to_dict()
    rev = page.editor.revision
    path = tmp_path / 'external.srt'
    path.write_bytes('\ufeff1\r\n00:00:00,400 --> 00:00:00,800\r\nFirst\r\n\r\n \r\n\t\r\n2\r\n'
                     '00:00:00,800 --> 00:00:01,200\r\n\u4e2d\u6587\r\n\r\n'.encode('utf-8'))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
    monkeypatch.setattr(QMessageBox, 'question', lambda *_: pytest.fail('No conflict expected'))
    page.import_srt()
    expected = [(5, 10, 'Existing title'), (10, 20, 'First'), (20, 30, '\u4e2d\u6587')]
    assert [(c.start, c.end, c.text) for c in page.project.captions] == expected
    assert page.editor.revision == rev + 1
    page.undo()
    assert page.project.to_dict() == before
    page.redo()
    assert [(c.start, c.end, c.text) for c in page.project.captions] == expected
