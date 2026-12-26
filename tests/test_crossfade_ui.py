"""User initiated edits, cancellation and stale results in the actual Qt event loop."""
from copy import deepcopy
from threading import Event

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QApplication, QComboBox, QDialogButtonBox, QLabel,
                               QMessageBox, QSpinBox)

from lumen.audio_crossfade import AudioCrossfade
from lumen.i18n import set_locale
from lumen.model import Clip
from test_audio_mix import pcm_source
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


@pytest.fixture
def studio(app, make_editor, pcm_source, monkeypatch):
    w = make_editor(shortcut_platform='macos')
    w.project.media.append(pcm_source)
    w.project.clips.extend(Clip(f'piece{i}', pcm_source.id, 2, 30*i, 10+i*35, 30) for i in (0,1))
    w.project.fps_num, w.project.fps_den = 30, 1
    w.project.validate()
    w.refresh()
    w.timeline.playhead = 30
    w.select_clip('piece0')
    alerts, messages = [], []
    for method in ('warning','information','critical'):
        monkeypatch.setattr(QMessageBox, method, lambda _, title, body, *a: alerts.append(str(body)))
    w.statusBar().messageChanged.connect(lambda msg: messages.append(str(msg)))
    return w, alerts, messages


def click(w, button='Ok', curve='qsin', frames=5):
    events = []
    def respond():
        dlg = QApplication.activeModalWidget()
        if dlg is None:
            return
        try:
            events.extend(str(x.text()) for x in dlg.findChildren(QLabel))
            spin, combo = dlg.findChild(QSpinBox), dlg.findChild(QComboBox)
            spin.setValue(frames)
            combo.setCurrentIndex(combo.findData(curve))
            buttons = dlg.findChild(QDialogButtonBox)
            if button == 'Remove':
                choice = next(b for b in buttons.buttons()
                              if buttons.buttonRole(b)==QDialogButtonBox.ButtonRole.DestructiveRole)
            else:
                choice = buttons.button(getattr(QDialogButtonBox.StandardButton, button))
            choice.click()
        except BaseException as exc:
            events.append(str(exc))
            dlg.reject()
    QTimer.singleShot(0, respond)
    w.add_audio_crossfade_ui()
    assert events, 'Expected the editable audio crossfade dialog'
    return ' '.join(events)


def finish(app, w):
    pump(app, lambda: not w.jobs, 'Crossfade preflight did not finish', timeout=10)
    assert not w.progress_bar.isVisible() and not w.cancel_button.isVisible()


@pytest.mark.parametrize('locale,curve', [('en','qsin'),('zh-CN','tri'),('zh-CN','log')])
def test_overlap_apply_remove_and_legacy_conversion(app, studio, locale, curve):
    w, alerts, messages = studio
    set_locale(locale)
    w.project.audio_crossfades = [AudioCrossfade('old', 2, 'piece0','piece1', 7, 'tri')]
    before = deepcopy(w.project)
    label = click(w,'Cancel')
    assert ('旧版' if locale=='zh-CN' else 'Legacy') in label
    assert not w.jobs and before == w.project and not w.editor.can_undo
    click(w,curve=curve)
    finish(app,w)
    assert not alerts, alerts
    assert any(('已应用' if locale=='zh-CN' else 'Overlapping') in msg for msg in messages)
    xf, = w.project.audio_crossfades
    assert (xf.mode,xf.curve,xf.duration_frames)==('overlap',curve,5)
    assert w.project.clips==before.clips
    after = deepcopy(w.project)
    w.undo()
    assert w.project==before and not w.editor.can_undo
    w.redo()
    assert w.project==after
    w.timeline.playhead = 30
    click(w,'Remove')
    assert not w.project.audio_crossfades
    w.undo()
    assert w.project==after


@pytest.mark.parametrize('event',['cancel','stale','changed-file','short','refresh-failure','locked'])
def test_no_partial_edit_on_failure_or_cancel(app,studio,monkeypatch,event):
    from lumen import ui_audio_crossfade as ui
    w, alerts, messages = studio
    if event=='locked':
        w.editor.set_track_edit_lock(2, True)
    before = deepcopy(w.project)
    rev = w.editor.revision
    if event=='locked':
        w.add_audio_crossfade_ui()
        assert alerts and not w.jobs
    else:
        original=ui._verify_pair
        started,release=Event(), Event()
        def pause(candidate,pair,cancel):
            stamps=original(candidate,pair,cancel)
            started.set()
            assert release.wait(6)
            return stamps
        if event=='short':
            from test_audio_analysis import wav, tone
            wav(before.media[0].path, tone(.35))
        elif event=='refresh-failure':
            def fail():
                raise RuntimeError('cannot refresh the audio edit')
            monkeypatch.setattr(w,'changed',fail)
        else:
            monkeypatch.setattr(ui,'_verify_pair',pause)
        click(w)
        if event not in ('short','refresh-failure'):
            try:
                pump(app,started.is_set,'No handle verification',timeout=5)
                if event=='cancel':
                    w.cancel_progress_job()
                elif event=='stale':
                    w.timeline.playhead=31
                else:
                    from pathlib import Path
                    Path(before.media[0].path).touch()
            finally:
                release.set()
        finish(app,w)
        if event in ('short','refresh-failure'):
            assert alerts
    assert w.editor.revision==rev and w.project==before
    assert not any('Overlapping audio applied' in msg for msg in messages)
