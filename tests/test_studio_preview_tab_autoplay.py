import pytest
from PySide6.QtMultimedia import QMediaPlayer

from lumen.model import Clip, Media
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize("scenario", ["stay", "away", "away-and-back", "leave-while-queued"])
def test_build_and_play_does_not_cross_project_tab_activation(app, make_editor, monkeypatch,
                                                            tmp_path, scenario):
    w = make_editor()
    host = w._project_tabs
    draft = type(w)(ui_language="en", workspace_settings=w.workspace_settings,
                    shortcut_settings=w.workspace_settings, shortcut_platform="windows",
                    recovery_root=tmp_path / "draft-recovery")
    host.add_draft(draft)
    host.tabs.setCurrentWidget(w)
    app.processEvents()
    media = Media("source", str(tmp_path / "src.mp4"), "Synthetic", 10, 640, 360, True, True)
    w.project.media.append(media)
    w.project.clips.append(Clip("first", media.id, 0, 0, 0, 30))
    plays = []
    monkeypatch.setattr(QMediaPlayer, "setSource", lambda *_: None)
    monkeypatch.setattr(QMediaPlayer, "play", lambda player: plays.append(player))
    monkeypatch.setattr(w, "request_preview_seek", lambda _pos: True)
    ready = [False]
    monkeypatch.setattr(w, "_preview_decoder_ready", lambda: ready[0])
    completions = []
    monkeypatch.setattr(w, "start_job", lambda label, work, done, kind: completions.append(done))

    w.build_and_play_preview()
    done, = completions
    cache = tmp_path / "rendered.mp4"
    cache.touch()
    if scenario in ("away", "away-and-back"):
        host.tabs.setCurrentWidget(draft)
        if scenario == "away-and-back":
            host.tabs.setCurrentWidget(w)
    done(str(cache))
    assert w.preview_paths[(w.revision, w.preview_mode)] == str(cache)
    assert w.preview_revision == w.revision and w._preview_path == str(cache)
    ready[0] = True
    w._maybe_autoplay_preview()
    if scenario == "leave-while-queued":
        host.tabs.setCurrentWidget(draft)
    app.processEvents()

    assert draft.timeline.playhead == 0
    if scenario == "stay":
        assert plays == [w.player]
    else:
        assert plays == []
        host.tabs.setCurrentWidget(w)
        app.processEvents()
        assert plays == []
        w.toggle_play()
        assert plays == [w.player]
