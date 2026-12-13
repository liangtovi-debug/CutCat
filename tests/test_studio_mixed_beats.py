import subprocess
import wave

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.model import Project
from lumen.movie_music import assess_music
from lumen.movie_visual_plan import build_visual_movie, prepare_visual_movie
from lumen.render import RenderEngine
from test_studio_imported_soundtrack import REQUEST, input_media

sr=16000; dur=12; n=sr*dur
grid=np.arange(.25,dur,.5)
def sources(*, omit=()):
    rnd=np.random.default_rng(445); t=np.arange(n)/sr
    music=.02*(np.sin(2*np.pi*220*t)+np.sin(2*np.pi*330*t))
    for i,beat in enumerate(grid):
        a=int(beat*sr); u=np.arange(1440)/sr
        if i not in omit:
            music[a:a+len(u)]+=.20*(1 if i%4==0 else .65)*np.sin(2*np.pi*68*u)*np.exp(-25*u)
        b=a+int(.21*sr); music[b:b+320]+=.015*rnd.normal(size=320)*np.hanning(320)
    voice=.002*rnd.normal(size=n)
    at=.09
    while at<dur-.25:
        k=int(at*sr); u=np.arange(int(sr*rnd.uniform(.06,.20)))/sr
        f=rnd.uniform(155,255)
        v=np.sin(2*np.pi*f*u)+.7*np.sin(2*np.pi*3*f*u)+.5*np.sin(2*np.pi*6*f*u)+.5*rnd.normal(size=len(u))
        voice[k:k+len(u)]+=.22*rnd.uniform(.5,1)*np.hanning(len(u))*v
        at+=rnd.uniform(.12,.44)
    return music.astype('f'),voice.astype('f')


@pytest.mark.parametrize("dialogue", [0, .5, 1.0, 2.0])
def test_low_drum_controls_cuts_under_offbeats_and_dialogue(dialogue):
    music, voice = sources()
    bpm, _, marks = assess_music(music + dialogue * voice, 60)
    assert bpm == pytest.approx(120, abs=3)
    actual = [frame/60 for frame, _ in marks]
    assert len(actual) == len(grid)
    assert actual == pytest.approx(grid.tolist(), abs=1/60)


def test_speech_like_noise_is_not_promoted_to_music():
    _, voice = sources()
    assert not assess_music(voice, 60)[2]


def test_a_missing_kick_does_not_become_a_cut():
    music, _ = sources(omit=(7, 15))
    _, _, marks = assess_music(music, 60)
    assert [frame/60 for frame, _ in marks] == pytest.approx(
        np.delete(grid, [7, 15]).tolist(), abs=1/60)


def test_mixed_embedded_audio_is_used_at_real_attack(input_media, tmp_path):
    videos, standalone, _ = input_media
    music, voice = sources()
    wav = tmp_path / 'dialogue-and-drums.wav'
    with wave.open(str(wav), 'wb') as file:
        file.setparams((1, 2, sr, 0, 'NONE', 'not compressed'))
        pcm = np.rint(np.clip(music + voice, -.999, .999) * 32767)
        file.writeframes(pcm.astype('<i2').tobytes())
    embedded = tmp_path / 'embedded.mkv'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin',
                    '-i', videos[0].path, '-i', str(wav),
                    '-map', '0:v:0', '-map', '1:a:0', '-c', 'copy',
                    '-t', '4', str(embedded)], check=True, timeout=20)
    chosen = probe(embedded)
    candidates = [chosen, videos[1]]
    project = Project(width=64, height=48, media=[*candidates, standalone])
    prepared = prepare_visual_movie(project, [m.id for m in candidates], REQUEST,
                                    cancel=None, progress=lambda n: None, music_ids=(chosen.id,))
    assert [p.media.id for p in prepared.music] == [chosen.id]
    draft = build_visual_movie(
        prepared, '{"segments":[1,2],"seconds":4,"orientation":"keep","captions":false}')
    sounds = [c for c in draft.clips if c.track in draft.audio_tracks]
    pictures = [c for c in draft.clips if c.track in draft.video_tracks]
    assert len(sounds) == 1 and sounds[0].media_id == chosen.id
    assert len(pictures) == 2
    assert min(abs(pictures[1].start / 30 - t) for t in grid) <= 1/30

    cut = pictures[1].start
    assert cut in {m.start_frame for m in draft.timeline_markers}
    assert (sounds[0].start, sounds[0].end) == (0, 120)
    path = tmp_path / 'draft.lumen.json'
    draft.save(path)
    draft = Project.load(path)
    output = tmp_path / 'mixed.mp4'
    engine = RenderEngine()
    try:
        engine.render(draft, output)
    finally:
        engine.close()
    def decode(*args):
        return subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i', str(output),
                                        *args, 'pipe:1'], timeout=25)
    pixels = np.frombuffer(decode('-map', '0:v:0', '-pix_fmt', 'yuv420p',
                                  '-fps_mode', 'passthrough', '-f', 'rawvideo'), np.uint8)
    luma = pixels.reshape(120, -1)[:, :64*48].mean(axis=1)
    assert max(luma[:cut]) < 60 and min(luma[cut:]) > 180
    decoded = np.frombuffer(decode('-map', '0:a:0', '-ac', '1', '-ar', str(sr),
                                   '-f', 'f32le'), '<f4')
    assert 4*sr <= len(decoded) < 4*sr+1024
    assert np.corrcoef(decoded[:4*sr], (music+voice)[:4*sr])[0, 1] > .90
