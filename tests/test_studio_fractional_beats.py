import json
import subprocess
import wave
from fractions import Fraction

import numpy as np
import pytest

from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Project
from lumen.movie_visual_plan import build_visual_movie, prepare_visual_movie
from lumen.render import RenderEngine
from test_studio_imported_soundtrack import REQUEST


@pytest.mark.parametrize('num,den', [(30000,1001),(24000,1001),(60000,1001)])
def test_fractional_music_draft_exports_correct_frames_and_audio(tmp_path, num, den):
    if not ffmpeg_available():
        pytest.skip('FFmpeg required')
    rate = Fraction(num, den)
    ff = ffmpeg_binary()
    videos = []
    bit_filter = ','.join(
        f"drawbox=x={8*bit}:y=0:w=8:h=8:color=white:t=fill:enable='mod(floor(n/{2**bit}),2)'"
        for bit in range(5))
    for color in ('0x202020', '0xc0c0c0'):
        path = tmp_path / f'{color}.mp4'
        subprocess.run([ff, '-v','error','-nostdin','-f','lavfi','-i',
                        f'color={color}:s=64x48:r={num}/{den}:d=14',
                        '-vf', bit_filter,
                        '-c:v','libx264','-pix_fmt','yuv420p','-threads:v','1',str(path)],
                        check=True,timeout=20)
        videos.append(probe(path))
    sr = 48000
    time = np.arange(sr*21)/sr
    bed = .012 * np.sin(2*np.pi*260*time)
    attacks = np.arange(.25, 21, .5)
    tick = np.arange(2800)/sr
    for i, t in enumerate(attacks):
        start = round(t*sr)
        bed[start:start+len(tick)] += (.55 - .04*(i%4))*np.sin(2*np.pi*77*tick)*np.exp(-33*tick)
    music_path = tmp_path / 'continuous.wav'
    with wave.open(str(music_path),'wb') as handle:
        handle.setparams((1,2,sr,0,'NONE','not compressed'))
        handle.writeframes((bed*32767).astype('<i2').tobytes())
    audio = probe(music_path)
    source = Project(width=64,height=48,fps_num=num,fps_den=den,media=[*videos,audio])
    original = source.to_dict()
    visual = prepare_visual_movie(source,[m.id for m in videos],REQUEST,
                                  cancel=None,progress=lambda _:None,music_ids=(audio.id,))
    ids = [row.number for row in visual.plan.candidates]
    reply = json.dumps({'segments':ids, 'seconds':18,'orientation':'keep','captions':False})
    draft = build_visual_movie(visual,reply)
    assert draft.duration_frames == int(18*rate)
    assert source.to_dict() == original
    assert draft.fps == rate
    path = tmp_path / 'draft.lumen.json'
    draft.save(path)
    draft = Project.load(path)
    clips = sorted((c for c in draft.clips if c.track in draft.video_tracks), key=lambda c:c.start)
    marks = {m.start_frame for m in draft.timeline_markers}
    assert all(c.start in marks for c in clips[1:])
    assert all(min(abs(c.start/rate-a) for a in attacks) <= 1/rate for c in clips[1:])
    snd, = [c for c in draft.clips if c.track in draft.audio_tracks]
    assert (snd.media_id,snd.source_in,snd.start,snd.end)==(audio.id,0,0,draft.duration_frames)
    out = tmp_path / 'fractional-beat.mp4'
    engine = RenderEngine()
    try:
        engine.render(draft,out)
    finally:
        engine.close()

    def decode(*args):
        return subprocess.check_output([ff,'-v','error','-i',str(out),*args,'pipe:1'],timeout=25)
    pixels = np.frombuffer(decode('-map','0:v:0','-pix_fmt','yuv420p',
                                  '-fps_mode','passthrough','-f','rawvideo'),np.uint8)
    y = pixels.reshape(draft.duration_frames,-1)[:,:64*48].reshape(-1,48,64)
    background = y[:,16:,:].mean(axis=(1,2))
    codes = sum((np.mean(y[:,2:6,b*8+2:b*8+6],axis=(1,2))>210)*(1<<b) for b in range(5))
    for c in clips:
        assert np.max(background[c.start:c.end])<90 if c.media_id==videos[0].id else np.min(background[c.start:c.end])>150
        assert c.source_out - c.source_in == c.duration
        assert c.source_in.denominator == c.source_out.denominator == 1
        assert codes[c.start:c.end].tolist() == [i%32 for i in range(int(c.source_in),int(c.source_out))]
    frames = json.loads(subprocess.check_output([ffprobe_binary(),'-v','error','-select_streams','v:0',
                     '-show_frames','-show_streams','-show_entries','frame=best_effort_timestamp:stream=time_base,avg_frame_rate',
                     '-of','json',str(out)],timeout=25))
    stream, = frames['streams']
    tb = Fraction(stream['time_base'])
    assert Fraction(stream['avg_frame_rate'])==rate
    assert [int(f['best_effort_timestamp'])*tb for f in frames['frames']] == [
        i/rate for i in range(draft.duration_frames)]
    pcm = np.frombuffer(decode('-map','0:a:0','-ac','1','-ar',str(sr),'-f','f32le'),'<f4')
    expected = round(sr*draft.duration_frames/rate)
    assert expected-1 <= len(pcm) < expected+1024
    for t in attacks[attacks+0.1 < float(draft.duration_frames/rate)]:
        i = round(t*sr)
        span = slice(i-400,i+2800)
        assert np.corrcoef(pcm[span],bed[span])[0,1] > .90
