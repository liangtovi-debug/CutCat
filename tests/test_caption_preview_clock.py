"""The Qt position signal can lag or lead QVideoSink. Step from the image."""
import pytest
from PySide6.QtMultimedia import QMediaPlayer
from lumen.model import Caption
from test_color_reference_review import app, window, decoded
from test_scope_frame_sync import play, STATE


@pytest.mark.parametrize('milliseconds', [200, 294])
def test_step_after_pause_uses_accepted_caption_frame(window, app, tmp_path, monkeypatch, milliseconds):
    w = window
    w.project.captions = [Caption('a', 7, 1, 'Test'), Caption('b', 8, 2, 'ABC')]
    w.project.caption_style.animation = 'karaoke'
    play(w, app, tmp_path, monkeypatch)
    receiver = w._preview_receiver
    receiver.frame(decoded(0, w.project.fps))
    receiver.position(milliseconds)
    receiver.frame(decoded(7, w.project.fps))
    assert w.video.frame_provenance.active_caption_ids == ('a',)
    w.toggle_play()
    assert w.player.playbackState() == STATE.PausedState
    receiver.position(milliseconds)
    assert w.timeline.playhead == w.scrub.value() == 7
    w.shortcuts.actions['playback.next_frame'].trigger()
    assert w._pending_seek_frame == 8
    receiver.position(0)
    receiver.frame(decoded(7, w.project.fps))
    assert w.timeline.playhead == 8 and w.video.frame_provenance is None
    receiver.frame(decoded(8, w.project.fps))
    receiver.position(milliseconds)
    assert w.timeline.playhead == w.video.frame_provenance.timeline_frame == 8
    assert w.video.frame_provenance.active_caption_ids == ('b',)
    assert w._pending_seek_frame is None
    w.shortcuts.actions['playback.previous_frame'].trigger()
    receiver.frame(decoded(7, w.project.fps))
    assert w.timeline.playhead == w.video.frame_provenance.timeline_frame == 7


def test_position_event_cannot_revive_a_retired_clock(window, app, tmp_path, monkeypatch):
    w = window
    play(w, app, tmp_path, monkeypatch)
    receiver = w._preview_receiver
    receiver.frame(decoded(0, w.project.fps))
    receiver.frame(decoded(7, w.project.fps))
    w.toggle_play()
    receiver.status(QMediaPlayer.MediaStatus.EndOfMedia)
    assert w.video.frame_provenance is None
    w.seek_frame(4)
    receiver.position(1105)
    receiver.frame(decoded(7, w.project.fps))
    assert w.timeline.playhead == 4 and w._pending_seek_frame == 4
    receiver.frame(decoded(4, w.project.fps))
    assert w.timeline.playhead == 4 and w._pending_seek_frame is None
