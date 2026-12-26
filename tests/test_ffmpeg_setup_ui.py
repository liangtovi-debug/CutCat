"""The setup UI must never execute a candidate implicitly or accept a bad pair."""
from dataclasses import replace
import os
from types import SimpleNamespace
import threading
import time

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from lumen import ffmpeg_setup as setup, ui_ffmpeg_setup as dialog
from lumen.i18n import tr, set_locale


def pump(app, condition, timeout=4):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail('Timed out waiting for setup dialog')
        app.processEvents()
        time.sleep(.005)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = QMainWindow()
    window.closing = False
    window.jobs = set()
    window._job_generation = 0
    window._preview_tab_is_current = lambda: True
    monkeypatch.setattr(dialog, '_MACOS', True)
    monkeypatch.setattr(setup, 'FFMPEG_CONFIG_PATH', tmp_path / 'paths.json')
    monkeypatch.setattr(setup, '_PRIVATE_BIN', tmp_path / 'bin')
    monkeypatch.setattr(setup, '_BREW_PREFIXES', ())
    for name in ('LUMEN_FFMPEG', 'LUMEN_FFPROBE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PATH', str(tmp_path/'empty'))
    called = []
    def unready(*args, **kwargs):
        called.append('inspect')
        return setup.FFmpegStatus(False, '', '', '', 0, False, False, False, False, False)
    monkeypatch.setattr(setup, 'inspect_ffmpeg_environment', unready)
    monkeypatch.setattr(setup, 'passive_pair', lambda: ('', ''))
    monkeypatch.setattr(setup, 'verify_pair', lambda *_a, **_kw: called.append('executed'))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: called.append('warning'))
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.No)
    try:
        yield app, window, called
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_no_program_exec_on_open_or_browse(harness, tmp_path, monkeypatch):
    app, window, called = harness
    w = dialog.FFmpegSetupDialog(window)
    w.show()
    pump(app, w.save_btn.isEnabled)
    monkeypatch.setattr(dialog.QFileDialog, 'getOpenFileName', lambda *_a, **_kw: (str(tmp_path/'ffmpeg'), ''))
    w._browse(w.ffmpeg_edit, 'ffmpeg')
    app.processEvents()
    assert not called and w.ffmpeg_edit.text() == str(tmp_path / 'ffmpeg')
    w.ffmpeg_edit.setText('<img src="https://example.invalid/never">')
    assert '<img' not in w.ffmpeg_edit.toolTip()
    w.close()


def test_same_inert_file_never_saved_even_when_inspection_unavailable(harness, tmp_path):
    app, window, called = harness
    original = b'known-good'
    setup.FFMPEG_CONFIG_PATH.write_bytes(original)
    candidate = tmp_path / 'inert fixture'
    candidate.write_bytes(b'inert fixture')
    candidate.chmod(0o755)
    w = dialog.FFmpegSetupDialog(window)
    w.show()
    pump(app, w.save_btn.isEnabled)
    w.ffmpeg_edit.setText(str(candidate))
    w.ffprobe_edit.setText(str(candidate))
    w.save_btn.click()
    pump(app, lambda: w.save_btn.isEnabled())
    assert (setup.FFMPEG_CONFIG_PATH.read_bytes(), os.getenv('LUMEN_FFMPEG'),
            os.getenv('LUMEN_FFPROBE'), window.statusBar().currentMessage()) == (original, None, None, '')
    assert not called and tr('Settings unchanged.') in w.details.text()
    assert tr('Saved custom FFmpeg paths.') not in window.statusBar().currentMessage()
    w.close()


@pytest.fixture
def controls(harness, monkeypatch):
    app, window, calls = harness
    ui_thread = threading.get_ident()
    pair = ('/Library/Video test/ffmpeg', '/Library/Video test/ffprobe')
    resolved = ('/Library/bin/ffmpeg', '/Library/bin/ffprobe')
    digests = ('ab' * 32, 'cd' * 32)
    cfg = setup.FFMPEG_CONFIG_PATH
    cfg.write_bytes(b'untouched')
    entry, release = threading.Event(), threading.Event()
    release.set()
    ready = setup.FFmpegStatus(True, *resolved, 'ffmpeg version 7.1.5', 7, True, False, True, True, False)
    state = SimpleNamespace(status=ready, inactive=False, fail=None, cancel=None, release=release, entry=entry,
                            cfg=cfg, pair=pair, resolved=resolved, digests=digests)

    def prepare(*paths, mode, cancel):
        calls.append('prepare-' + mode)
        assert threading.get_ident() != ui_thread
        assert paths == (pair if mode == 'custom' else ())
        return SimpleNamespace(mode=mode, paths=resolved, original=pair, digests=digests, active=not state.inactive)

    def verify(request, *, authorized, cancel):
        assert authorized is True and threading.get_ident() != ui_thread
        assert request.digests == digests
        state.cancel = cancel
        calls.append('verify')
        entry.set()
        assert release.wait(5)
        if state.fail == 'worker':
            raise RuntimeError('untrusted private stderr')
        return SimpleNamespace(status=state.status)

    def commit(verified, *, cancel):
        assert threading.get_ident() == ui_thread and not cancel.is_set()
        assert verified.status.available
        calls.append('commit')
        if state.fail == 'commit':
            raise ValueError('The tools or settings changed. Check them again.')
        cfg.write_bytes(b'committed')

    monkeypatch.setattr(setup, 'passive_pair', lambda: pair)
    monkeypatch.setattr(setup, 'prepare_pair', prepare)
    monkeypatch.setattr(setup, 'verify_pair', verify)
    monkeypatch.setattr(setup, 'commit_verified_pair', commit)
    w = dialog.FFmpegSetupDialog(window)
    w.show()
    pump(app, w.save_btn.isEnabled)
    assert w.isModal() and (w.ffmpeg_edit.text(), w.ffprobe_edit.text()) == pair
    state.widget = w
    try:
        yield state
    finally:
        release.set()
        w.close()


@pytest.mark.parametrize('locale', ('en', 'zh-CN'))
@pytest.mark.parametrize('mode', ('custom', 'auto', 'check'))
def test_no_implicit_approval_and_exact_paths(harness, controls, mode, locale):
    app, window, calls = harness
    set_locale(locale)
    w = controls.widget
    button = {'custom': w.save_btn, 'auto': w.auto_btn, 'check': w.recheck_btn}[mode]
    button.click()
    pump(app, w.approve_btn.isVisible)
    assert not w.approve_btn.isEnabled()
    w.approve_btn.click()
    assert calls == ['prepare-' + mode] and w.cancel_btn.isDefault()
    assert not w.approve_btn.isDefault()
    assert w.identity.isVisible() and w.identity.isReadOnly()
    for value in controls.pair + controls.resolved + controls.digests:
        assert value in w.identity.toPlainText()
    assert ('可信' if locale == 'zh-CN' else 'trust their source') in w.details.text()
    QTest.keyClick(w, Qt.Key_Return)
    pump(app, w.save_btn.isEnabled)
    assert calls == ['prepare-' + mode]
    assert controls.cfg.read_bytes() == b'untouched' and not window.statusBar().currentMessage()
    button.click()
    pump(app, w.approve_btn.isEnabled)
    w.approve_btn.click()
    pump(app, w.save_btn.isEnabled)
    assert calls == ['prepare-' + mode] * 2 + ['verify'] + (['commit'] if mode != 'check' else [])
    assert controls.cfg.read_bytes() == (b'untouched' if mode == 'check' else b'committed')
    assert bool(window.statusBar().currentMessage()) == (mode != 'check')
    assert '7.1.5' in w.details.text() and 'HEVC: —' in w.details.text() and 'ProRes 10-bit: ✓' in w.details.text()
    if mode != 'check':
        window.jobs.add(object())
        button.click()
        assert not window.statusBar().currentMessage()
        window.statusBar().showMessage('unrelated activity')
        button.click()
        assert window.statusBar().currentMessage() == 'unrelated activity'


def test_successful_recheck_of_unapproved_tool_still_requires_save(harness, controls):
    app, window, calls = harness
    controls.inactive = True
    w = controls.widget
    w.refresh()
    pump(app, w.approve_btn.isEnabled)
    w.approve_btn.click()
    pump(app, w.save_btn.isEnabled)
    assert calls == ['prepare-check', 'verify']
    assert w.save_btn.text() in w.banner.text() and not window.statusBar().currentMessage()
    assert controls.cfg.read_bytes() == b'untouched'


@pytest.mark.parametrize('failure', ('worker', 'commit', 'missing', 'wrong_pair', 'no_x264'))
@pytest.mark.parametrize('locale', ('en', 'zh-CN'))
def test_failure_never_reports_saved(harness, controls, failure, locale):
    app, window, calls = harness
    set_locale(locale)
    w = controls.widget
    controls.fail = failure
    if failure == 'wrong_pair':
        controls.status = replace(controls.status, ffprobe_path='/changed')
    if failure == 'no_x264':
        controls.status = replace(controls.status, has_x264=False)
    if failure == 'missing':
        controls.status = setup.FFmpegStatus(False, *controls.pair, 'ffmpeg version 7.1.5', 7,
                                           True, False, True, True, False,
                                           missing=('zscale', 'drawtext'),
                                           reason='Required FFmpeg components are missing.')
    w.save_btn.click()
    pump(app, w.approve_btn.isEnabled)
    w.approve_btn.click()
    pump(app, w.save_btn.isEnabled)
    assert calls == ['prepare-custom', 'verify'] + (['commit'] if failure == 'commit' else [])
    assert not window.statusBar().currentMessage() and controls.cfg.read_bytes() == b'untouched'
    assert tr('Settings unchanged.') in w.details.text()
    assert 'private' not in w.details.text() + w.banner.text()
    if locale == 'zh-CN':
        assert any('\u4e00' <= c <= '\u9fff' for c in w.banner.text())
    if failure == 'missing':
        assert 'zscale' in w.details.text() and 'drawtext' in w.details.text()


@pytest.mark.parametrize('change', ('other_tab', 'active_job', 'closing', 'playing', 'change_tab', 'completed_job',
                                    'edit', 'revision', 'timer', 'pending_crisp', 'pending_preview',
                                    'queued_play', 'range', 'auto_still', 'grade_handoff',
                                    'inspector', 'player', 'cancel', 'close'))
def test_late_verification_cannot_change_settings(harness, controls, change):
    app, window, calls = harness
    other = QMainWindow()
    other.closing = False
    other.jobs = set()
    other._job_generation = 0
    window._project_tabs = SimpleNamespace(pages=lambda: (window, other), _closing_group=False,
                                          _confirming_close=False)
    window.editor = SimpleNamespace(revision=3, session_id='test')
    w = controls.widget
    controls.release.clear()
    w.save_btn.click()
    pump(app, w.approve_btn.isEnabled)
    w.approve_btn.click()
    pump(app, controls.entry.is_set)
    heartbeats = []
    timer = QTimer(w)
    timer.timeout.connect(lambda: heartbeats.append(threading.get_ident()))
    timer.start(15)
    try:
        pump(app, lambda: len(heartbeats) >= 3, timeout=1.0)
        assert set(heartbeats) == {threading.get_ident()}
        if change == 'active_job':
            window.jobs.add(object())
        elif change == 'other_tab':
            other.jobs.add(object())
        elif change == 'closing':
            window.closing = True
        elif change == 'playing':
            window.quick_monitor = SimpleNamespace(active=True)
        elif change == 'change_tab':
            window._preview_tab_epoch = 1
        elif change == 'completed_job':
            other._job_generation += 1
        elif change == 'edit':
            w.ffprobe_edit.setText('/changed')
        elif change == 'revision':
            window.editor.revision += 1
        elif change == 'timer':
            other._shuttle_timer = timer
        elif change == 'pending_crisp':
            other.quick_monitor = SimpleNamespace(pending_crisp=object())
        elif change == 'pending_preview':
            other.preview_pending = True
        elif change == 'queued_play':
            other._preview_autoplay_scheduled = object()
        elif change == 'range':
            other.range_preview_dialog = SimpleNamespace(_pending=object())
        elif change == 'auto_still':
            other.final_frame_preview_dialog = SimpleNamespace(_auto_due=True)
        elif change == 'grade_handoff':
            other.frame_grade_preview_dialog = SimpleNamespace(_handoff_context=object())
        elif change == 'inspector':
            other.window_animation_dialog = SimpleNamespace(_waiting_job=object())
        elif change == 'player':
            other.player = SimpleNamespace(playbackState=lambda: dialog.QMediaPlayer.PlaybackState.PlayingState)
        elif change == 'cancel':
            w.cancel_btn.click()
        else:
            w.close()
        if change in ('cancel', 'close'):
            assert controls.cancel.is_set()
        controls.release.set()
        if change == 'close':
            pump(app, w._future.done)
            app.processEvents()
        else:
            pump(app, w.save_btn.isEnabled)
        assert calls == ['prepare-custom', 'verify'] and controls.cfg.read_bytes() == b'untouched'
        assert not window.statusBar().currentMessage()
    finally:
        timer.stop()
        other.close()
        other.deleteLater()
        del window._project_tabs


def test_busy_before_check_and_after_prompt(harness, controls):
    app, window, calls = harness
    w = controls.widget
    window.jobs.add(object())
    w.save_btn.click()
    assert not calls and w.save_btn.isEnabled()
    window.jobs.clear()
    w.save_btn.click()
    pump(app, w.approve_btn.isEnabled)
    window._job_generation += 1
    w.approve_btn.click()
    assert calls == ['prepare-custom'] and w.save_btn.isEnabled()
    assert controls.cfg.read_bytes() == b'untouched'


@pytest.mark.parametrize('unsafe', ('a\nb', 'dir/\u202eexe', 'file\u2029ffprobe'))
def test_control_characters_cannot_forge_identity_rows(harness, controls, unsafe, monkeypatch):
    app, window, calls = harness
    w = controls.widget
    def invalid(*args, **kwargs):
        return SimpleNamespace(mode='custom', original=controls.pair, paths=(unsafe, controls.resolved[1]),
                               digests=controls.digests)
    monkeypatch.setattr(setup, 'prepare_pair', invalid)
    w.save_btn.click()
    pump(app, w.save_btn.isEnabled)
    assert not w.approve_btn.isVisible() and not calls
    assert controls.cfg.read_bytes() == b'untouched' and not window.statusBar().currentMessage()
