"""Exercise the real decoder receiver, preview, detached scopes and proxy signals.

Only the external transport is synthetic. No second display or stored layout.
"""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest

from lumen.ui_layouts import SecondaryMonitorWindow
from test_color_reference_review import activate, app, decoded, image, window

STATE = QMediaPlayer.PlaybackState
# RGB, Y', Cb column, Cr row. Independent values for 257 bins.
BARS = [('#808080', 128, 128, 128), ('#ff0000', 54, 99, 0),
        ('#00ff00', 182, 29, 244), ('#0000ff', 18, 256, 140),
        ('#ff00ff', 73, 227, 12)]


def measured(data):
    assert data is not None
    y, = np.flatnonzero(data.waveform.sum(axis=1))
    row, col = np.argwhere(data.vectorscope)[0]
    assert data.vectorscope[row, col] == data.sample_count == data.waveform[y].sum()
    return tuple(map(int, (255-y, col, row)))


@pytest.fixture
def dual(window, app):
    w = window
    w.set_workspace_mode('professional', persist=False)
    w.scopes_toggle_button.setChecked(True)
    w._toggle_scopes_panel()
    w.show()
    monitor = w.secondary_monitor = SecondaryMonitorWindow(w)
    monitor.show()
    app.processEvents()
    assert monitor.quad_scopes.isVisible() and w.scopes.isVisible()
    yield w, monitor
    w.close_secondary_monitor()


def play(w, app, tmp_path, monkeypatch):
    activate(w, app, tmp_path)
    state = [STATE.PlayingState]
    monkeypatch.setattr(w.player, 'playbackState', lambda: state[0])
    monkeypatch.setattr(w.player, 'pause', lambda: state.__setitem__(0, STATE.PausedState))


def present(w, i):
    w.video_frame(decoded(i, w.project.fps, BARS[i][0]), w._preview_generation)
    assert w.video.frame_provenance.timeline_frame == i
    assert w.video.image.pixelColor(0, 0).name() == BARS[i][0]


def check_both(w, monitor, i):
    expected = BARS[i][1:]
    observed = measured(w.scopes.data), measured(monitor.quad_scopes._data)
    print('frame', i, 'actual main/quad', observed, 'expected', expected)
    assert observed == (expected, expected)
    assert monitor.canvas._image == w.video.image
    assert not w.scopes.stale


@pytest.mark.parametrize('action', ['pause', 'seek_same', 'tail', 'reshow'])
def test_stop_without_another_decoder_event(dual, app, tmp_path, monkeypatch, action):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    check_both(w, monitor, 0)
    if action == 'reshow':
        monitor.quad_scopes_btn.click()
        w.scopes_toggle_button.click()
    present(w, 1)
    present(w, 2)
    if action == 'pause':
        w.toggle_play()
    elif action == 'seek_same':
        w.seek_frame(2)
    elif action == 'tail':
        QTest.qWait(180)
    else:
        monitor.quad_scopes_btn.click()
        w.scopes_toggle_button.click()
    check_both(w, monitor, 2)


@pytest.mark.parametrize('action', ['invalid', 'end', 'generation', 'revision', 'new_project'])
def test_invalidated_pending_never_restores_old_frame(dual, app, tmp_path, monkeypatch, action):
    from PySide6.QtMultimedia import QVideoFrame
    from copy import deepcopy
    from lumen.model import Editor
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    present(w, 1)
    if action == 'invalid':
        w.video_frame(QVideoFrame())
    elif action == 'end':
        w._preview_receiver.status(QMediaPlayer.MediaStatus.EndOfMedia)
    elif action == 'generation':
        w._preview_generation += 1
    elif action == 'revision':
        w.revision += 1
    else:
        w.editor = Editor(deepcopy(w.project))
    QTest.qWait(180)
    assert monitor.quad_scopes._data is None
    assert monitor.canvas._image.isNull()
    assert w.scopes.data is None or w.scopes.stale


def test_live_proxy_is_unverified_and_clear_is_immediate(dual, app):
    w, monitor = dual
    w.quick_monitor.context = w.quick_monitor._context()
    w.video.set_proxy(image('#ff0000'), 0)
    assert measured(monitor.quad_scopes._data) == BARS[1][1:]
    assert 'Rec.709' not in monitor.spec_badge.text()
    assert 'proxy' in w.scopes.source_label.text().lower()
    assert 'Rec.709' not in w.scopes.source_label.text()
    w.video.clear_proxy()
    assert w.scopes.data is None and monitor.quad_scopes._data is None
    assert monitor.canvas._image.isNull()


def test_hide_and_show_tracks_actual_source(dual, app, tmp_path, monkeypatch):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    monitor.hide()
    present(w, 1)
    monitor.show()
    app.processEvents()
    check_both(w, monitor, 1)


def test_step_and_queued_old_generation(dual, app, tmp_path, monkeypatch):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    w.toggle_play()
    for i in range(1, len(BARS)):
        w.seek_frame(i)
        present(w, i)
        w.video_frame(decoded(0, w.project.fps, 'blue'), w._preview_generation-1)
        check_both(w, monitor, i)
    QTest.qWait(180)
    check_both(w, monitor, 4)



@pytest.mark.parametrize('event', ['invalid', 'late', 'ended'])
def test_retired_preview_cannot_remove_current_proxy_measurement(dual, event):
    from PySide6.QtMultimedia import QVideoFrame
    w, monitor = dual
    w.quick_monitor.context = w.quick_monitor._context()
    w.video.set_proxy(image('red'), 0)
    assert w.preview_revision != w.revision
    if event == 'ended':
        w._preview_receiver.status(QMediaPlayer.MediaStatus.EndOfMedia)
    else:
        w.video_frame(decoded(0) if event == 'late' else QVideoFrame(), w._preview_generation)
    assert not w.scopes.stale
    assert w.scopes.data is monitor.quad_scopes._data
    assert measured(w.scopes.data) == BARS[1][1:]


def test_coalescing_honestly_marks_both_until_pause_or_last_frame(dual, app, tmp_path, monkeypatch):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    monkeypatch.setattr('lumen.ui_scope_feed.monotonic', lambda: 100.)
    present(w, 0)
    present(w, 2)
    assert w.scopes.waiting and monitor._pending
    assert 'Updating' in w.scopes.source_label.text() and 'Updating' in monitor.spec_badge.text()
    assert w.scopes.data is monitor.quad_scopes._data and measured(w.scopes.data) == BARS[0][1:]
    w._preview_receiver.state(STATE.PausedState)
    check_both(w, monitor, 2)
    assert not w.scopes.waiting and not monitor._pending
    present(w, 3)
    assert w.scopes.waiting
    last = w.project.duration_frames - 1
    w.video_frame(decoded(last, w.project.fps, BARS[4][0]), w._preview_generation)
    check_both(w, monitor, 4)
    assert not w.scopes.waiting and not monitor._pending


def test_proxy_context_cannot_be_adopted_later_or_obscure_full_seek(dual, app, tmp_path, monkeypatch):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    w.video.set_proxy(image('red'), 0)
    assert w.scopes.data is None and monitor.quad_scopes._data is None
    assert monitor._kind == 'mirror'
    w.seek_frame(2)
    present(w, 2)
    assert w.video.proxy_frame is None
    check_both(w, monitor, 2)


def test_suspend_clears_the_pending_pair_and_returns_only_current_image(dual, app, tmp_path, monkeypatch):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    present(w, 1)
    w._layout_mode = 'dual_screen'
    w._suspend_project_tab()
    assert not monitor.isVisible() and not w.scope_feed._timer.isActive()
    assert w.scopes.data is monitor.quad_scopes._data is None
    w._resume_project_tab()
    assert monitor.isVisible()
    check_both(w, monitor, 1)


def test_existing_native_player_resumes_even_if_scopes_open_while_paused(dual, monkeypatch):
    from PySide6.QtWidgets import QWidget
    w, monitor = dual
    q = w.quick_monitor
    q._video_widget = QWidget(w.video)
    q._video_widget.hide()
    q.current, q.paused = object(), True
    q.context = q._context()
    resumed = []
    monkeypatch.setattr(q, '_queue', lambda kind, snapshot: resumed.append(kind))
    try:
        assert not q._use_gpu_video_widget()
        q.toggle()
        assert resumed == ['resume']
        assert q._video_widget.isVisible()
    finally:
        q.current, q.active = None, False
        q._video_widget.deleteLater()
        q._video_widget = None



def test_releasing_temporary_beauty_comparison_restores_decoded_measurements(dual, app, tmp_path, monkeypatch):
    w, monitor = dual
    play(w, app, tmp_path, monkeypatch)
    present(w, 0)
    w.toggle_play()
    w._beauty_comparing_before = True
    w.video.set_proxy(image('#ff0000'), 0)
    assert w.scopes.data is None and monitor._kind == 'mirror'
    w._on_beauty_compare_released()
    assert not w._beauty_comparing_before and w.video.proxy_frame is None
    check_both(w, monitor, 0)


def test_proxy_seek_and_project_identity_invalidate_an_inflight_sample(dual, monkeypatch):
    from copy import deepcopy
    from lumen.model import Editor
    w, monitor = dual
    q = w.quick_monitor
    q.context = q._context()
    monkeypatch.setattr('lumen.ui_scope_feed.monotonic', lambda: 100.)
    q.active = True
    try:
        w.video.set_proxy(image('red'), 0)
        w.video.set_proxy(image('#00ff00'), 1)
        assert monitor._pending and w.scopes.waiting
        assert 'proxy' in w.scopes.source_label.text().lower()
        q.active = False
        w.scope_feed.flush()
        assert w.scopes.data is monitor.quad_scopes._data is None
        assert monitor.canvas._image.isNull()
        w.display_playhead(1)
        w.scope_feed.flush()
        assert measured(monitor.quad_scopes._data) == BARS[2][1:]
        w.editor = Editor(deepcopy(w.project))
        w.update_playback_controls()
        assert w.scopes.data is monitor.quad_scopes._data is None
        assert monitor.canvas._image.isNull()
    finally:
        q.active = False


def test_gpu_readback_never_reappears_one_frame_behind(dual, app, tmp_path, monkeypatch):
    from PySide6.QtCore import QEvent
    import lumen.ui_quick_monitor as qm
    from test_studio_playback_integration import StubPlayer, begin, frame
    w, monitor = dual
    q = w.quick_monitor
    monkeypatch.setattr(qm, 'QMediaPlayer', StubPlayer)
    monkeypatch.setattr(q, '_use_gpu_video_widget', lambda: True)
    begin(q, tmp_path / 'in.mp4')
    sink = q._video_widget.videoSink()

    def issue(index):
        sink.setVideoFrame(frame(index, y=60+index*30))
        app.sendPostedEvents(None, QEvent.Type.MetaCall)

    try:
        issue(1)
        assert w.video.proxy_frame == 1 and monitor.quad_scopes._data is not None
        monitor.hide()
        w.scopes.hide()
        issue(2)
        assert q.last_frame == 2 and w.video.proxy_frame is None
        monitor.show()
        assert monitor.quad_scopes._data is None
        issue(3)
        assert w.video.proxy_frame == 3 and w.scopes.data is monitor.quad_scopes._data
        q.toggle()
        assert not monitor._pending and measured(monitor.quad_scopes._data) == (156, 128, 128)
    finally:
        q.stop()
