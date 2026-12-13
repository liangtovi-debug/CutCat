"""Qt command, real FFmpeg analysis and decoded stereo mix regressions."""
import math
import struct
import time
import wave

from PySide6.QtGui import QAction
import pytest

from lumen.audio_export import export_project_audio
from lumen.audio_silence import measure_clip_integrated_lufs
from lumen.media import probe
from lumen.model import Editor, Project
from test_studio_playback_integration import app, make_editor


def tone(path, amplitude):
    with wave.open(str(path), 'wb') as out:
        out.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
        second = bytearray()
        for i in range(48000):
            x = round(amplitude * math.sin(2 * math.pi * 1000 * i / 48000))
            second.extend(struct.pack('<hh', x, x))
        out.writeframes(second * 3)


def setup_clip(w, path, amplitude, gain):
    tone(path, amplitude)
    m = w.editor.add_media(probe(path))
    c = w.editor.add_clip(m.id, 2, 0)
    w.editor.update_clip(c.id, gain_db=gain)
    w.refresh()
    w.select_clip(c.id)
    return c.id


def wait_jobs(w, app):
    deadline = time.monotonic() + 12.0
    while w.jobs and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    assert not w.jobs, 'audio measurement did not finish'


def normalize(w):
    action = next(a for a in w.findChildren(QAction)
                  if a.text() == 'Normalize audio (−14 LUFS)…')
    action.trigger()


@pytest.mark.parametrize('initial_gain', [0., 6., -6.])
def test_normalize_targets_absolute_clip_gain_and_is_idempotent(
        app, make_editor, tmp_path, initial_gain):
    w = make_editor()
    cid = setup_clip(w, tmp_path / 'tone.wav', 3500, initial_gain)
    raw = measure_clip_integrated_lufs(w.project, w.selected_clip())
    expected = round(-14.0 - raw, 2)
    assert -24.0 < expected < 18.0
    normalize(w)
    wait_jobs(w, app)
    assert w.selected_clip().gain_db == pytest.approx(expected)
    revision = w.editor.revision
    normalize(w)
    wait_jobs(w, app)
    assert w.selected_clip().gain_db == pytest.approx(expected)
    assert w.editor.revision == revision
    path = export_project_audio(w.project, tmp_path / 'mixed.wav')
    exported = Editor(Project())
    media = exported.add_media(probe(path))
    clip = exported.add_clip(media.id, 2, 0)
    assert measure_clip_integrated_lufs(exported.project, clip) == pytest.approx(-14.0, abs=.2)
    w.undo()
    assert next(c for c in w.project.clips if c.id == cid).gain_db == initial_gain


def test_normalize_reports_target_not_reached_when_gain_caps(app, make_editor, tmp_path):
    w = make_editor()
    setup_clip(w, tmp_path / 'quiet.wav', 100, 3.)
    raw = measure_clip_integrated_lufs(w.project, w.selected_clip())
    assert -14.0 - raw > 18.
    normalize(w)
    wait_jobs(w, app)
    assert w.selected_clip().gain_db == 18.
    status = w.statusBar().currentMessage()
    assert 'target not reached' in status.lower()
    assert f'{raw + 18:.1f}' in status


@pytest.mark.parametrize('frames,amplitude,error', [
    (6, 3500, 'Clip is too short for integrated loudness. Use at least 400 ms of audio or adjust gain manually.'),
    (12, 3500, None),
    (12, 0, 'No measurable integrated loudness. Audio may be silent or below the measurement threshold.'),
])
def test_normalize_classifies_short_source_windows(
        app, make_editor, monkeypatch, tmp_path, frames, amplitude, error):
    from PySide6.QtWidgets import QMessageBox

    w = make_editor()
    w.editor = Editor(Project(fps_num=24, fps_den=1))
    cid = setup_clip(w, tmp_path / 'short.wav', amplitude, 3.0)
    w.editor.trim_clip(cid, 12, frames)
    w.refresh()
    w.select_clip(cid)
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args[2]))
    before = w.editor.revision, w.editor.can_undo, w.project.to_dict()
    normalize(w)
    wait_jobs(w, app)
    if error is not None:
        assert warnings == [error]
        assert (w.editor.revision, w.editor.can_undo, w.project.to_dict()) == before
    else:
        assert not warnings
        assert w.selected_clip().gain_db == pytest.approx(5.4, abs=.2)


def test_normalize_reports_decode_failure_instead_of_silence(
        app, make_editor, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox

    w = make_editor()
    path = tmp_path / 'removed.wav'
    setup_clip(w, path, 3500, 3.0)
    path.unlink()
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args[2]))
    before = w.editor.revision, w.project.to_dict()
    normalize(w)
    wait_jobs(w, app)
    assert warnings == ['Could not measure integrated LUFS for this clip.']
    assert (w.editor.revision, w.project.to_dict()) == before
