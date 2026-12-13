from fractions import Fraction
from types import SimpleNamespace

import subprocess

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.render import RenderEngine
from test_movie_music import pulse_samples

from lumen.movie_music import MusicPulse, fit_music, prepare_music
from lumen.movie_visual_plan import VisualMovie, build_visual_movie
from lumen.movie_model_plan import Candidate, PlanInput, _fingerprint
from lumen.model import Project
from test_studio_imported_soundtrack import input_media


def pulse(end, *, strength=1.):
    return MusicPulse(120., 1., tuple((f,strength) for f in (240, 300, 480, 600) if f<end),
                      end, SimpleNamespace(id=str(end)), ())


def test_short_soundtrack_needs_explicit_opt_in():
    from lumen.movie_music import SoundtrackTooShort
    sound = pulse(720)
    with pytest.raises(SoundtrackTooShort):
        fit_music((sound,), (360, 360, 360), 900, Fraction(30))
    chosen, lengths = fit_music((sound,), (360, 360, 360), 900, Fraction(30),
                                allow_short_soundtrack=True)
    assert chosen is sound
    assert lengths == (240, 240, 240)


def test_full_duration_music_precedes_shorter_alternative():
    short, full = pulse(720), pulse(900, strength=.2)
    for profiles in [(short, full), (full, short)]:
        chosen, lengths = fit_music(profiles, (360, 360, 360), 900, Fraction(30),
                                    allow_short_soundtrack=True)
        assert chosen is full
        assert lengths == (300, 300, 300)


def test_short_tracks_compare_results_to_the_same_global_target():
    short, longer = pulse(720), pulse(750, strength=.1)
    chosen, lengths = fit_music((short,longer), (360, 360, 360), 900, Fraction(30),
                                allow_short_soundtrack=True)
    assert chosen is longer
    assert sum(lengths) == 750


def test_explicit_shorter_draft_keeps_original_contiguous_track(input_media, tmp_path):
    videos, soundtrack, _ = input_media
    source = Project(width=64, height=48, media=videos)
    fingerprints = _fingerprint(videos)
    plan = PlanInput(source,(Candidate(1,0,0,120,''),Candidate(2,1,0,120,'')),fingerprints,'')
    trimmed = tmp_path / 'four-seconds.wav'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-i', soundtrack.path, '-t', '4',
                    str(trimmed)], check=True, timeout=20)
    soundtrack = probe(trimmed)
    music = prepare_music(source, (), (soundtrack,), cancel=None, progress=lambda n: None)
    assert music[0].available == 120
    prepared = VisualMovie(plan, (), music)
    reply = '{"segments":[1,2],"seconds":6,"orientation":"keep","captions":false}'
    draft = build_visual_movie(prepared, reply, allow_short_soundtrack=True)
    assert draft.duration_frames == 120
    sound, = [c for c in draft.clips if c.track in draft.audio_tracks]
    assert (sound.media_id, sound.start, sound.source_in, sound.duration) == (soundtrack.id,0,0,120)
    pics = [c for c in draft.clips if c.track in draft.video_tracks]
    assert pics[1].start in {m.start_frame for m in draft.timeline_markers}
    assert not source.clips
    path = tmp_path / 'draft.lumen.json'
    draft.save(path)
    output = tmp_path / 'short-soundtrack.mp4'
    engine = RenderEngine()
    try:
        engine.render(Project.load(path), output)
    finally:
        engine.close()
    def decode(*args):
        return subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i', str(output),
                                        *args, 'pipe:1'], timeout=25)
    pixels = np.frombuffer(decode('-map','0:v:0','-pix_fmt','yuv420p',
                                  '-fps_mode','passthrough','-f','rawvideo'), np.uint8)
    luma = pixels.reshape(120,-1)[:,:64*48].mean(axis=1)
    cut = pics[1].start
    assert max(luma[:cut]) < 60 and min(luma[cut:]) > 180
    audio = np.frombuffer(decode('-map','0:a:0','-ac','1','-ar','16000','-f','f32le'), '<f4')
    assert 64000 <= len(audio) < 65024
    assert np.corrcoef(audio[:64000], pulse_samples()[:64000])[0,1] > .90


@pytest.mark.parametrize('accept', [True, False])
def test_shorter_draft_confirmation_reuses_api_plan(input_media, monkeypatch, accept):
    from PySide6 import QtCore
    from PySide6.QtWidgets import QMessageBox
    from lumen import movie_plan_api, movie_visual_plan
    from lumen.ui_quick_movie import QuickMovieMixin
    videos, soundtrack, _ = input_media
    source = Project(width=64, height=48, media=videos)
    plan = PlanInput(source,(Candidate(1,0,0,120,''),Candidate(2,1,0,120,'')),_fingerprint(videos),'{}')
    music = MusicPulse(120., 1., tuple((i,1.) for i in range(7,120,15)),120,soundtrack,_fingerprint([soundtrack])[0])
    prepared = VisualMovie(plan, (), (music,))
    calls, prompts, opened = [], [], []
    monkeypatch.setattr(movie_visual_plan, 'prepare_visual_movie', lambda *a, **k: prepared)
    def generate(*args, **kwargs):
        calls.append(1)
        return '{"segments":[1,2],"seconds":6,"orientation":"keep","captions":false}'
    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', generate)
    import lumen.movie_tools as tools
    monkeypatch.setattr(tools, 'movie_tool_spec', lambda *a: {})
    monkeypatch.setattr(QtCore, 'QTimer', SimpleNamespace(singleShot=lambda delay, owner, cb: cb()))
    def question(owner, title, body, buttons, default):
        prompts.append(body)
        assert default == QMessageBox.StandardButton.No
        return QMessageBox.StandardButton.Yes if accept else QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, 'question', question)
    config = object()
    class Host(QuickMovieMixin):
        def _preview_tab_is_current(self):
            return True
        project = source
        closing = False
        api_settings_session = config
        def _model_movie_context(self):
            return (None,None,tuple(m.id for m in videos))
        def selected_media_ids(self):
            return [soundtrack.id]
        def _approve_visual_movie(self, *args):
            return True
        def start_job(self, title, run, show, key, *, is_current, before_start):
            assert is_current()
            show(run(None, lambda v: None))
        def _open_movie_draft(self, draft, **kw):
            opened.append(draft)
            return SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *args: None))
    QuickMovieMixin._begin_visual_movie(Host(),config,'retain original music',music_ids=(soundtrack.id,))
    assert len(calls) == len(prompts) == 1
    assert '4' in prompts[0] and '6' in prompts[0]
    assert len(opened) == int(accept)
    if accept:
        assert opened[0].duration_frames == 120
