import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QMetaObject, QUrl, Slot
from PySide6.QtMultimedia import QMediaPlayer

from lumen import ui_color_reference as reference
from lumen.model import Clip, Media
from test_studio_playback_integration import app, frame, make_editor


class FixturePlayer(QMediaPlayer):
    """Keep native Qt queued dispatch, but supply deterministic decoder frames."""

    def __init__(self, parent):
        super().__init__(parent)
        self._source = QUrl()
        self._sink = None
        self.positions = []
        self.plays = 0
        self.test_status = self.MediaStatus.NoMedia
        self.test_state = self.PlaybackState.StoppedState
        self.decoder_order = []

    def setSource(self, url):
        self._source = url

    def source(self):
        return self._source

    def setAudioOutput(self, _audio):
        pass

    def setVideoSink(self, sink):
        self._sink = sink

    def play(self):
        self.plays += 1

    def mediaStatus(self):
        return self.test_status

    def playbackState(self):
        return self.test_state

    @Slot()
    def fixturePause(self):
        self.test_state = self.PlaybackState.PausedState
        self.decoder_order.append("paused")

    @Slot("qint64")
    def fixtureSeek(self, milliseconds):
        self.decoder_order.append(milliseconds)
        self.positions.append(milliseconds)
        at = round(milliseconds * 30 / 1000)
        picture = frame(at, y=40 if at == 0 else 192)
        picture.setEndTime(round((at + 1) * 1000000 / 30))
        self._sink.setVideoFrame(picture)


class FixtureMetaObject:
    @staticmethod
    def invokeMethod(player, slot, connection, argument=None):
        if slot == "pause":
            return QMetaObject.invokeMethod(player, "fixturePause", connection)
        assert slot == "setPosition"
        return QMetaObject.invokeMethod(player, "fixtureSeek", connection, argument)


@pytest.mark.parametrize("pending", [True, False])
def test_loaded_preview_restores_pending_seek_but_keeps_valid_still(
    app, make_editor, tmp_path, monkeypatch, pending
):
    monkeypatch.setattr(reference, "QMediaPlayer", FixturePlayer)
    monkeypatch.setattr(reference, "QMetaObject", FixtureMetaObject)
    page = make_editor()
    host = page._project_tabs
    cache = tmp_path / "preview.mp4"
    cache.touch()
    page.project.fps_num = 30
    page.project.width, page.project.height = 64, 48
    page.project.media.append(Media("media", str(cache), "Synthetic", 2, 64, 48))
    page.project.clips.append(Clip("clip", "media", 0, 0, 0, 60))
    draft = type(page)(ui_language="en", workspace_settings=page.workspace_settings,
                      shortcut_settings=page.workspace_settings, shortcut_platform="windows",
                      recovery_root=tmp_path / "draft-recovery")
    host.add_draft(draft)
    host.tabs.setCurrentWidget(page)
    assert page.activate_preview(cache, page.revision, page.preview_mode)
    player = page.player

    def deliver():
        QCoreApplication.sendPostedEvents(player, QEvent.Type.MetaCall)
        QCoreApplication.sendPostedEvents(page._preview_receiver, QEvent.Type.MetaCall)

    deliver()
    before = page.video.frame_provenance
    assert before is not None and before.timeline_frame == 0
    assert player.positions == [0]
    if pending:
        page.seek_frame(12)
        page.seek_frame(45)
        assert page._pending_seek_frame == 45 and page.video.image.isNull()
    host.tabs.setCurrentWidget(draft)
    deliver()  # Both queued seeks must have been canceled when leaving.
    assert player.positions == [0] and draft.timeline.playhead == 0
    host.tabs.setCurrentWidget(page)
    deliver()
    if pending:
        assert player.positions == [0, 1501]
        assert page.video.frame_provenance.timeline_frame == page.timeline.playhead == 45
        assert page._pending_seek_frame is None
        assert page.video.image.pixelColor(32, 24).red() > 150
    else:
        assert player.positions == [0]
        assert page.video.frame_provenance is before
    assert page.player is player and player.plays == 0



def test_loading_full_preview_primes_a_stopped_decoder_without_play(
    app, make_editor, tmp_path, monkeypatch
):
    monkeypatch.setattr(reference, "QMediaPlayer", FixturePlayer)
    monkeypatch.setattr(reference, "QMetaObject", FixtureMetaObject)
    page = make_editor()
    path = tmp_path / "preview.mp4"
    path.touch()
    page.project.fps_num = 30
    page.project.width, page.project.height = 64, 48
    page.project.media.append(Media("media", str(path), "Fixture", 2, 64, 48))
    page.project.clips.append(Clip("clip", "media", 0, 0, 0, 60))
    page.display_playhead(45)
    assert page.activate_preview(path, page.revision, page.preview_mode)
    player = page.player
    # Emulate the stale transport call having completed before the decoder
    # loaded. It moved the clock but did not produce a displayable frame.
    QCoreApplication.sendPostedEvents(player, QEvent.Type.MetaCall)
    QCoreApplication.removePostedEvents(page._preview_receiver, QEvent.Type.MetaCall)
    assert player.decoder_order == [1501]
    assert page._pending_seek_frame == 45

    player.test_status = player.MediaStatus.LoadedMedia
    page._preview_receiver.status(player.test_status)
    QCoreApplication.sendPostedEvents(player, QEvent.Type.MetaCall)
    QCoreApplication.sendPostedEvents(page._preview_receiver, QEvent.Type.MetaCall)
    assert player.decoder_order == [1501, "paused", 1501]
    assert player.plays == 0
    assert page.video.frame_provenance.timeline_frame == 45


def test_real_invalid_preview_retires_only_bad_cache_and_can_rebuild(
        app, make_editor, tmp_path):
    import subprocess
    from lumen.media import ffmpeg_binary, probe
    from test_studio_paused_trim import pump

    page = make_editor()
    source = tmp_path / "source.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-nostdin", "-f", "lavfi",
                    "-i", "color=red:s=96x64:r=30:d=1", "-c:v", "libx264",
                    "-threads:v", "1", "-pix_fmt", "yuv420p", str(source)],
                   check=True, timeout=15)
    project = page.project
    project.width, project.height, project.fps_num, project.fps_den = 96, 64, 30, 1
    media = probe(source)
    project.media.append(media)
    project.clips.append(Clip("clip", media.id, 0, 0, 0, 12))
    project.validate()
    page.refresh()
    page.seek_frame(3)
    bad = tmp_path / "damaged.mp4"
    bad.write_bytes(b"not an MP4")
    alternate = tmp_path / "bypass.mp4"
    alternate.touch()
    key = page.revision, page.preview_mode
    other_key = page.revision, "bypass"
    page.preview_paths.update({key: bad, other_key: alternate})
    before = project.to_dict()
    assert page.activate_preview(bad, *key)
    pump(app, lambda: page._preview_failed, "Native decoder did not reject the file")
    assert key not in page.preview_paths and page.preview_paths[other_key] == alternate
    assert page.preview_revision != page.revision and page._pending_seek_frame is None
    assert page.timeline.playhead == 3 and page.play_button.text() == "Play"
    assert "rebuild" in page.preview_label.text().lower()
    assert page.video.frame_provenance is None and page.preview_button.isEnabled()

    page.build_preview()
    pump(app, lambda: page.video.frame_provenance is not None
         and page.video.frame_provenance.timeline_frame == 3, "Rebuilt preview did not decode", timeout=20)
    assert page.preview_paths[key] != bad and page.preview_paths[other_key] == alternate
    assert project.to_dict() == before
    assert page.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState
