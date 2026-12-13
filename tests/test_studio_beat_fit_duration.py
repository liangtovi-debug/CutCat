"""Expose a shorter beat-fitted timeline without changing the finished edit."""
import json
import subprocess
from types import SimpleNamespace

import pytest
from PySide6 import QtCore
from PySide6.QtWidgets import QMessageBox

from lumen import movie_plan_api, movie_tools, movie_visual_plan
from lumen.i18n import get_locale, set_locale
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Project
from lumen.movie_model_plan import Candidate, PlanInput, _fingerprint
from lumen.movie_music import MusicPulse
from lumen.movie_visual_plan import VisualMovie
from lumen.ui_quick_movie import QuickMovieMixin


@pytest.fixture(scope="module")
def recorded_media(tmp_path_factory):
    if not ffmpeg_available():
        pytest.skip("FFmpeg required")
    root = tmp_path_factory.mktemp("beat-duration")
    ffmpeg = ffmpeg_binary()
    for idx, color in enumerate(("black", "white")):
        subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
             f"color={color}:s=64x48:r=60:d=10", "-c:v", "libx264",
             "-threads:v", "1", "-pix_fmt", "yuv420p", str(root / f"{idx}.mp4")],
            check=True, timeout=25,
        )
    path = root / "music.wav"
    subprocess.run(
        [ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
         "sine=f=440:r=48000:d=24", str(path)], check=True, timeout=25,
    )
    return tuple(probe(root / f"{idx}.mp4") for idx in range(2)), probe(path)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("locale", ["en", "zh-CN"])
def test_fit_reports_actual_and_planned_duration(recorded_media, monkeypatch, full, locale):
    videos, sound = recorded_media
    source = Project(width=64, height=48, fps_num=60, media=[*videos, sound])
    original = source.to_dict()
    candidates = (Candidate(1, 0, 0, 600, ""), Candidate(2, 1, 0, 600, ""))
    plan = PlanInput(source, candidates, _fingerprint(source.media), "{}")
    beats = (*range(12, 373, 30), *((600,) if full else ()), *range(822, 1183, 30))
    pulse = MusicPulse(120., 1., tuple((n, 1.) for n in beats), 1440,
                       sound, _fingerprint([sound])[0])
    prepared = VisualMovie(plan, (), (pulse,))
    original_request = "请按原素材音乐卡点，剪成二十秒"
    seen, opened, notes = [], [], []
    monkeypatch.setattr(movie_visual_plan, "prepare_visual_movie", lambda *a, **kw: prepared)
    def generate(config, request, **kwargs):
        seen.append(request)
        return json.dumps({"segments": [1, 2], "seconds": 20, "orientation": "keep", "captions": False})
    monkeypatch.setattr(movie_plan_api, "generate_movie_plan", generate)
    monkeypatch.setattr(movie_tools, "movie_tool_spec", lambda *a: {})
    monkeypatch.setattr(QtCore, "QTimer", SimpleNamespace(singleShot=lambda delay, owner, callback: callback()))
    def unexpected_dialog(*args):
        pytest.fail("A long enough soundtrack does not require short-track consent")
    monkeypatch.setattr(QMessageBox, "question", unexpected_dialog)
    config = object()

    class Host(QuickMovieMixin):
        project = source
        closing = False
        api_settings_session = config

        def _preview_tab_is_current(self):
            return True

        def _model_movie_context(self):
            return None, None, tuple(m.id for m in videos)

        def selected_media_ids(self):
            return [sound.id]

        def _approve_visual_movie(self, *args):
            return True

        def start_job(self, title, run, show, key, *, is_current, before_start):
            assert is_current()
            show(run(None, lambda value: None))

        def _open_movie_draft(self, draft, **kwargs):
            opened.append(draft)
            return SimpleNamespace(statusBar=lambda: SimpleNamespace(
                showMessage=lambda note, timeout: notes.append(str(note)),
            ))

    previous = get_locale()
    try:
        set_locale(locale)
        QuickMovieMixin._begin_visual_movie(Host(), config, original_request, music_ids=(sound.id,))
    finally:
        set_locale(previous)
    assert seen == [original_request]
    draft, = opened
    note, = notes
    expected = 1200 if full else 972
    assert draft.duration_frames == expected
    video = [clip for clip in draft.clips if clip.track in draft.video_tracks]
    assert video[1].start == (600 if full else 372)
    soundtrack, = [clip for clip in draft.clips if clip.track in draft.audio_tracks]
    assert (soundtrack.media_id, soundtrack.start, soundtrack.source_in, soundtrack.duration) == (sound.id, 0, 0, expected)
    assert source.to_dict() == original
    assert str(120) + " BPM" in note
    if full:
        assert "planned" not in note and "计划" not in note
    elif locale == "zh-CN":
        assert "实际 16.2 秒，计划 20 秒" in note
    else:
        assert "Actual: 16.2s; planned: 20s" in note
