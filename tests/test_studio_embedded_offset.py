import json
import subprocess
import wave

import numpy as np
import pytest

from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Project
from lumen.movie_visual_plan import build_visual_movie, prepare_visual_movie
from lumen.render import RenderEngine
from test_studio_imported_soundtrack import REQUEST


@pytest.mark.parametrize('expected_offset,audio_seconds,edit_seconds', [
    (0.,8,6), (.125,8,6), (-.125,8,6), (.125,4,3)])
def test_shifted_embedded_soundtrack_stays_in_sync(tmp_path, expected_offset, audio_seconds, edit_seconds):
    if not ffmpeg_available():
        pytest.skip('FFmpeg required')
    ff = ffmpeg_binary()
    def run(*args):
        return subprocess.run([ff, '-v','error','-nostdin',*args],check=True,
                              capture_output=True,timeout=25).stdout
    rate = 48000
    wave_path = tmp_path/'pulses.wav'
    attacks = np.arange(.25, audio_seconds, .5)
    ref = np.zeros(audio_seconds*rate)
    t = np.arange(2600)/rate
    for i,onset in enumerate(attacks):
        j = round(onset*rate)
        ref[j:j+len(t)] = (.5 - .07*(i%3))*np.sin(2*np.pi*81*t)*np.exp(-33*t)
    with wave.open(str(wave_path),'wb') as w:
        w.setparams((1,2,rate,0,'NONE','not compressed'))
        w.writeframes((ref*32767).astype('<i2').tobytes())

    videos = []
    for color in ('black','white'):
        path = tmp_path/f'{color}.mov'
        run('-f','lavfi','-i',f'color={color}:s=64x48:r=30000/1001:d=8',
            '-c:v','libx264','-threads:v','1','-pix_fmt','yuv420p',str(path))
        videos.append(path)
    path = tmp_path/'embedded.mov'
    run('-itsoffset',str(max(0.,-expected_offset)),'-i',str(videos[0]),
        '-itsoffset',str(max(0.,expected_offset)),'-i',str(wave_path),
        '-map','0:v:0','-map','1:a:0','-c','copy',str(path))
    a,b = probe(path),probe(videos[1])
    assert a.audio_offset == pytest.approx(expected_offset,abs=.002)
    source = Project(width=64,height=48,fps_num=30000,fps_den=1001,media=[a,b])
    fps = source.fps
    base = Project(width=64,height=48,fps_num=30000,fps_den=1001,media=[a])
    base.clips.append(Clip('baseline',a.id,base.video_tracks[0],0,0,int(edit_seconds*fps)))
    def exported(project, name):
        out = tmp_path/name
        engine = RenderEngine()
        try:
            engine.render(project,out)
        finally:
            engine.close()
        return out
    def audio(out):
        return np.frombuffer(run('-i',str(out),'-map','0:a:0','-ac','1','-ar',str(rate),
                                 '-f','f32le','pipe:1'),'<f4')
    normal = audio(exported(base,'ordinary.mp4'))
    real_attacks = a.audio_offset + attacks
    for at in real_attacks[real_attacks<edit_seconds-.05]:
        j = round(at*rate)
        assert np.max(np.abs(normal[j:j+1300])) > .15
        assert np.max(np.abs(normal[max(0,j-4000):j-500])) < .015
    before = source.to_dict()
    visual = prepare_visual_movie(source,[a.id,b.id],REQUEST,cancel=None,
                                  progress=lambda n:None,music_ids=(a.id,b.id))
    assert [p.media.id for p in visual.music] == [a.id]
    if audio_seconds < 8:
        assert abs(visual.music[0].available - int((audio_seconds+a.audio_offset)*fps)) <= 1
    candidates = [next(c.number for c in visual.plan.candidates if c.source==idx) for idx in (0,1)]
    draft = build_visual_movie(visual,json.dumps({'segments':candidates,'seconds':edit_seconds,
                                                 'orientation':'keep','captions':False}))
    assert source.to_dict()==before
    assert draft.duration_frames==int(edit_seconds*fps)
    snd, = [c for c in draft.clips if c.track in draft.audio_tracks]
    assert (snd.media_id,snd.start,snd.source_in,snd.end)==(a.id,0,0,draft.duration_frames)
    path = tmp_path/'draft.json'
    draft.save(path)
    draft = Project.load(path)
    marks = {m.start_frame for m in draft.timeline_markers}
    video = sorted([c for c in draft.clips if c.track in draft.video_tracks],key=lambda c:c.start)
    cut = video[1].start
    assert cut in marks
    assert max(min(abs(m/fps-t) for t in real_attacks) for m in marks) <= 1/fps
    out = exported(draft,'shifted-soundtrack.mp4')
    rgb = np.frombuffer(run('-i',str(out),'-map','0:v:0','-pix_fmt','yuv420p',
                             '-fps_mode','passthrough','-f','rawvideo','pipe:1'),np.uint8)
    levels = rgb.reshape(draft.duration_frames,-1)[:,:64*48].mean(axis=1)
    assert max(levels[:cut])<60 and min(levels[cut:])>180
    heard = audio(out)
    assert len(heard)==len(normal)
    # Same continuous source and mix at the same origin, not a re-timed copy.
    assert np.corrcoef(normal,heard)[0,1]>.995
