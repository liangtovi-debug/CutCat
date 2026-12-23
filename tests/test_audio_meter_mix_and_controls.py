"""Regression tests for decoded levels, real preset edits and passive scrolling."""
from dataclasses import replace
import wave

import numpy as np
import pytest
from PySide6.QtCore import QByteArray, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QWheelEvent
from PySide6.QtMultimedia import QAudioFormat, QAudioBuffer, QMediaPlayer, QAudioOutput
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QWidget

from lumen.audio_analysis import audio_settings_fingerprint
from lumen.audio_mix import compile_audio_mix
from lumen.color_widgets import ColorWheel, CurveEditor
from lumen.i18n_widgets import QComboBox, QSlider
from lumen.model import Clip, Editor, Media, Project
from lumen.source_playback import quick_bounds, music_proxy_bounds
from lumen.ui_audio_meter import AudioLevelMeter, peak_scale, sample_peaks
from lumen.ui_mixer import AudioMixerDialog
from lumen.ui_style import apply_ui_layout_tokens
from test_ui import app, window, populate, pump_until


def project_with_video():
    m = Media('m', 'mock.mp4', 'source', 4., 64, 48, True, True,
              color_range='tv', color_transfer='bt709', color_primaries='bt709', color_space='bt709')
    return Project(media=[m], clips=[Clip('v', 'm', 0, 0, 0, 30)])


@pytest.mark.parametrize('fmt, dtype, offset, scale', [
    ('Int16', np.int16, 0, 32768), ('Int32', np.int32, 0, 2147483648),
    ('Float', np.float32, 0, 1), ('UInt8', np.uint8, 128, 128),
])
def test_stereo_sample_peaks_and_silence(app, fmt, dtype, offset, scale):
    config = QAudioFormat()
    config.setSampleRate(48000)
    config.setChannelCount(2)
    config.setSampleFormat(getattr(QAudioFormat.SampleFormat, fmt))
    def packet(frames):
        data = np.asarray(frames) * scale + offset
        return QAudioBuffer(QByteArray(data.astype(dtype).tobytes()), config)
    assert sample_peaks(packet([[0., 0.]])) == (0., 0.)
    assert sample_peaks(packet([[.25, -.75], [-.5, .125]])) == (.5, .75)
    assert sample_peaks(QAudioBuffer()) == (0., 0.)
    assert peak_scale(0.) == peak_scale(.001) == 0.
    assert peak_scale(.1) == pytest.approx(2/3)
    assert peak_scale(1.) == peak_scale(1.5) == 1.


def test_qt_player_meter_reads_real_stereo_and_clears_at_pause(tmp_path, app):
    path = tmp_path / 'stereo.wav'
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
        stream.writeframes(np.tile(np.array([16384, -4096], '<i2'), 96000).tobytes())
    meter = AudioLevelMeter()
    p = project_with_video()
    p.clips.append(Clip('audio', 'm', 2, 0, 0, 30))
    meter.set_project(p, frame=1, playing=True)
    assert meter._target == [0., 0.]
    player = QMediaPlayer()
    output = QAudioOutput()
    output.setMuted(True)
    player.setAudioOutput(output)
    meter.attach_player(player)
    original = player.audioBufferOutput()
    meter.attach_player(player)
    assert original is not None and original is player.audioBufferOutput()
    try:
        player.setSource(QUrl.fromLocalFile(str(path)))
        player.play()
        pump_until(app, lambda: meter._target[0] > 0., timeout=8)
        assert meter._target == pytest.approx([peak_scale(.5), peak_scale(.125)], abs=.002)
        player.pause()
        pump_until(app, lambda: meter._levels == [0., 0.])
    finally:
        player.stop()
        player.setSource(QUrl())


def test_preset_only_edit_invalidates_mix_history_analysis_and_proxy():
    editor = Editor(project_with_video())
    before = audio_settings_fingerprint(editor.project)
    assert quick_bounds(editor.project, 0) != (0, 0)
    updated = editor.update_clip('v', audio_preset='mute')
    assert editor.revision == 1 and editor.can_undo
    assert audio_settings_fingerprint(editor.project) != before
    assert quick_bounds(editor.project, 0) == (0, 0)
    assert replace(updated, duration=5).audio_preset == 'mute'
    assert 'volume=0,' in compile_audio_mix(editor.project, {'m': editor.project.media[0]}).graph
    assert Project.from_dict(editor.project.to_dict()) == editor.project
    editor.update_clip('v', audio_preset='mute')
    assert editor.revision == 1
    editor.undo()
    assert audio_settings_fingerprint(editor.project) == before
    editor.redo()
    editor.update_clip('v', audio_preset='')
    assert 'audio_preset' not in editor.project.to_dict()['clips'][0]
    editor.set_track_edit_lock(0, True)
    with pytest.raises(ValueError, match='locked'):
        editor.update_clip('v', audio_preset='mute')
    assert editor._clip('v').audio_preset == ''


def test_audio_presets_survive_separate_then_reattach():
    from lumen.source_audio_separation import _candidate
    editor = Editor(project_with_video())
    editor.update_clip('v', audio_preset='echo')
    _, detached = _candidate(editor, 'v', 2, 'a')
    assert detached.audio_preset == 'echo'
    editor._commit_source_audio_separation('v', detached)
    editor.update_clip('a', audio_preset='mute')
    editor._commit_source_audio_reattach('v', 'a')
    assert editor._clip('v').audio_preset == 'mute'


def test_music_proxy_cannot_skip_presets_on_either_track():
    p = project_with_video()
    p.clips.append(Clip('music', 'm', 2, 0, 0, 30))
    assert music_proxy_bounds(p, 0) != (0, 0)
    for clip in p.clips:
        clip.audio_preset = 'echo'
        assert music_proxy_bounds(p, 0) == (0, 0)
        clip.audio_preset = ''


def test_preset_selection_undo_and_clear_refresh_actual_inspector(window, tmp_path):
    populate(window, tmp_path)
    previous = window.revision
    window.preview_revision = previous
    selector = window.audio_voice_preset
    selector.setCurrentIndex(selector.findData('robot'))
    assert window.selected_clip().audio_preset == selector.currentData() == 'robot'
    assert window.revision == previous + 1 and window.preview_revision != window.revision
    window.undo()
    assert selector.currentData() == ''
    window.redo()
    assert selector.currentData() == 'robot'
    selector.setCurrentIndex(0)
    assert window.selected_clip().audio_preset == ''
    assert not window.test_warnings


def test_mixer_keeps_draft_and_commits_all_changes_in_one_undo(window, app):
    project = project_with_video()
    project.clips += [Clip('a', 'm', 2, 0, 0, 30, gain_db=-3),
                      Clip('b', 'm', 2, 30, 30, 30, gain_db=-7)]
    window.editor = Editor(project)
    window.refresh()
    mixer = AudioMixerDialog(window)
    mixer.master.setValue(-12.)
    mixer._track_sliders[2][0].setValue(-20)
    mixer._refresh()
    assert mixer.master.value() == -12.
    mixer.apply_settings()
    assert window.project.master_gain_db == -12.
    assert [c.gain_db for c in window.project.clips] == [0., 0., -4.]
    assert window.editor.revision == 1
    window.undo()
    assert [c.gain_db for c in window.project.clips] == [0., -3., -7.]
    assert window.project.master_gain_db == 0.
    stale = AudioMixerDialog(window)
    stale.master.setValue(-9.)
    window.editor.set_master_gain(-5.)
    stale._refresh()
    assert not stale.apply_button.isEnabled()
    stale.apply_settings()
    assert window.project.master_gain_db == -5.
    stale.reject()


def test_wheel_never_adjusts_unintended_controls(app):
    root = QWidget()
    native, slider, combo, wheel = QDoubleSpinBox(root), QSlider(root), QComboBox(root), ColorWheel(parent=root)
    native.setValue(10.)
    slider.setValue(25)
    combo.addItems(['one', 'two'])
    combo.setCurrentIndex(1)
    wheel_commits = []
    wheel.committed.connect(wheel_commits.append)
    apply_ui_layout_tokens(root)
    for control in (native, slider, combo, wheel):
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.NoModifier, Qt.ScrollPhase.ScrollUpdate, False)
        QApplication.sendEvent(control, event)
        assert not event.isAccepted()
    assert (native.value(), slider.value(), combo.currentIndex()) == (10., 25, 1)
    assert wheel.values == [0., 0., 0.] and not wheel_commits


def test_curve_does_not_move_again_under_stationary_mouse(app):
    curve = CurveEditor()
    curve.set_points([[0., 0.], [.5, .5], [1., 1.]])
    curve.resize(400, 300)
    curve.show()
    commits = []
    curve.committed.connect(commits.append)
    bounds = curve.display_y_bounds()
    origin = curve.to_screen([.5, .5]).toPoint()
    target = curve.to_screen([.5, 1.24]).toPoint()
    QTest.mousePress(curve, Qt.LeftButton, pos=origin)
    QTest.mouseMove(curve, target)
    assert curve.display_y_bounds() == bounds
    first = tuple(curve.points[1])
    QTest.mouseMove(curve, target)
    QTest.mouseRelease(curve, Qt.LeftButton, pos=target)
    assert len(commits) == 1 and tuple(commits[0][1]) == first
    assert curve.display_y_bounds()[1] > bounds[1]
    curve.close()
