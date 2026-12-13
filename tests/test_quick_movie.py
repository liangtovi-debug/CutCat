"""Tests for quick assembly, isolation and real offline playback/export."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from lumen.model import Caption, Clip, Editor, Media, Project
from lumen.quick_movie import build_movie_draft
from lumen.timing import sample_boundary


def asset(tmp_path, name, duration, **kw):
    p = tmp_path / (name + '.mkv')
    p.write_bytes(name.encode())
    item = {'width': 96, 'height': 64, 'has_audio': True}
    item.update(kw)
    return Media(name, str(p), name, duration, **item)


def test_balanced_order_limited_to_complete_video_and_no_dependency_leak(tmp_path):
    first = asset(tmp_path, 'first', 90)
    tiny = asset(tmp_path, 'tiny', 20, decoded_video_end_num=1,
                 decoded_video_end_den=2, audio_offset=.2)
    last = asset(tmp_path, 'last', 90, input_encoding='apple_log_bt2020')
    other = asset(tmp_path, 'other', 300, has_video=False)
    source = Project(name='Main draft', width=1920, height=1080,
                     media=[first, tiny, last, other],
                     clips=[Clip('old', first.id,0,0,0,40)],
                     captions=[Caption('old-text', 0, 15, 'Do not copy')])
    before = deepcopy(source)
    draft = build_movie_draft(source, (m for m in ('last', 'tiny', 'first')),
                              seconds=4, orientation='portrait')
    assert source == before and source is not draft
    assert [m.id for m in draft.media] == ['last','tiny','first']
    assert (draft.width, draft.height, draft.fps, draft.duration_frames) == (1080,1920,30,120)
    assert [(c.media_id, c.start, c.source_in, c.duration) for c in draft.clips] == [
        ('last',0,0,53), ('tiny',53,0,15), ('first',68,0,52)]
    assert draft.media[1].audio_offset == .2
    assert draft.clips[0].grade.input_encoding == 'apple_log_bt2020'
    assert draft.clips[1].source_audio_enabled and not draft.clips[1].muted
    assert not draft.captions and not draft.overlays and draft.audio_tracks == [2,3]
    draft.media[0].name = 'Independent bin'
    draft.clips[0].muted = True
    assert source == before


def test_fractional_rate_bound_and_global_pcm_budgets(tmp_path):
    from lumen.audio_timing import compile_audio_timing
    first = asset(tmp_path, 'one', 100)
    second = asset(tmp_path, 'two', 100, audio_offset=.182)
    source = Project(width=1280, height=720,fps_num=30000,fps_den=1001,media=[first,second])
    draft = build_movie_draft(source, ['two', 'one'], seconds=1)
    assert draft.fps == source.fps and (draft.width, draft.height) == (1280, 720)
    assert draft.duration_frames == 29 and [c.duration for c in draft.clips] == [15,14]
    plans = [compile_audio_timing(c, draft.fps, m.audio_offset)
             for c,m in zip(draft.clips,draft.media)]
    assert plans[0].start_sample + plans[0].sample_count == plans[1].start_sample
    assert sum(p.sample_count for p in plans) == sample_boundary(draft.duration_frames,draft.fps)
    assert plans[0].leading_samples == 8736


def test_less_source_than_target_is_not_padded_and_editable_project(tmp_path):
    one = asset(tmp_path, 'one', .2)
    two = asset(tmp_path, 'two', .3)
    source = Project(width=1080,height=1920,media=[one,two])
    draft = build_movie_draft(source,['one','two'],seconds=10,orientation='landscape')
    assert (draft.width,draft.height) == (1920,1080)
    assert draft.duration_frames == 15
    result = tmp_path/'mine.lumen.json'
    draft.save(result)
    restored = Project.load(result)
    assert restored == draft
    editor = Editor(restored)
    editor.set_track_muted(0,True)
    assert editor.project.clips[0].muted and not draft.clips[0].muted
    assert Path(one.path).read_bytes() == b'one' and Path(two.path).read_bytes() == b'two'


@pytest.mark.parametrize('bad', [True,0,-1,3601,1.5,'30'])
def test_bad_target(tmp_path, bad):
    m = asset(tmp_path,'one',3)
    with pytest.raises(ValueError,match='whole seconds'):
        build_movie_draft(Project(media=[m]),['one'],seconds=bad)


@pytest.mark.parametrize('ids,match', [
    ('one','explicit order'), ({'one'},'explicit order'), ([], 'between 1 and 100'),
    (['one']*101, 'between 1 and 100'), (['one','one'],'distinct'),
    (['missing'],'no longer in the media library')])
def test_bad_selection(tmp_path, ids, match):
    m = asset(tmp_path,'one',3)
    with pytest.raises(ValueError,match=match):
        build_movie_draft(Project(media=[m]),ids)


@pytest.mark.parametrize('kind,match', [
    ('offline','local file'), ('network','local file'), ('relative','local file'),
    ('audio','video stream'), ('partial','too short'), ('height','video stream')])
def test_unsafe_media_and_partial_picture(tmp_path, kind, match):
    m = asset(tmp_path,'one',3)
    if kind == 'offline': Path(m.path).unlink()
    if kind == 'network': m.path = 'https://example.invalid/video.mp4'
    if kind == 'relative': m.path = 'one.mkv'
    if kind == 'audio': m.has_video = False
    if kind == 'partial':
        m.decoded_video_end_num = 1
        m.decoded_video_end_den = 99
    if kind == 'height': m.height = 0
    source = Project(media=[m])
    before = deepcopy(source)
    with pytest.raises(ValueError,match=match):
        build_movie_draft(source,['one'])
    assert source == before


def test_caption_scope_and_too_many_clips_for_short_time(tmp_path):
    m = asset(tmp_path,'one',3)
    n = asset(tmp_path,'two',3)
    source = Project(fps_num=1, media=[m,n])
    with pytest.raises(ValueError,match='duration to fit'):
        build_movie_draft(source,['one','two'],seconds=1)
    with pytest.raises(ValueError,match='Generate subtitles separately'):
        build_movie_draft(source,['one'],captions=True)
    with pytest.raises(ValueError,match='Choose keep'):
        build_movie_draft(source,['one'],orientation='vertical+horizontal')


def test_render_and_decode_frame_order_and_distinct_source_audio(tmp_path):
    import numpy as np
    from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
    from lumen.render import RenderEngine

    if not ffmpeg_available():
        pytest.skip('FFmpeg required')

    def assemble(colour, tone):
        target = tmp_path / f'{colour}.mkv'
        subprocess.run([ffmpeg_binary(), '-v','error','-f','lavfi','-i',
                        f'color={colour}:size=64x48:rate=30:d=1',
                        '-f','lavfi','-i',f'sine=frequency={tone}:sample_rate=48000:d=1',
                        '-c:v','ffv1','-threads:v','1','-c:a','pcm_s16le',
                        '-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
                        '-colorspace','bt709',str(target)], check=True, timeout=18)
        return probe(target)

    black = assemble('black',440)
    white = assemble('white',880)
    def clean_digest(media):
        return hashlib.sha256(Path(media.path).read_bytes()).hexdigest()
    original_digests = [clean_digest(black),clean_digest(white)]
    source = Project(width=64,height=48,media=[black,white])
    draft = build_movie_draft(source,[white.id,black.id],seconds=1)
    output = tmp_path/'draft.mp4'
    engine = RenderEngine()
    try:
        engine.render(draft,output)
    finally:
        engine.close()

    def read(binary,*args):
        return subprocess.check_output([binary,*map(str,args)],timeout=25)

    payload = read(ffmpeg_binary(),'-v','error','-i',output,'-map','0:v:0',
                   '-pix_fmt','yuv420p','-fps_mode','passthrough','-f','rawvideo','pipe:1')
    picture = np.frombuffer(payload,dtype=np.uint8).reshape(-1,4608)[:,:3072].mean(axis=1)
    assert len(picture) == 30 and min(picture[:15])>180 and max(picture[15:])<60
    info = json.loads(read(ffprobe_binary(),'-v','error','-show_streams','-of','json',output))
    audio, = (s for s in info['streams'] if s['codec_type']=='audio')
    assert audio['codec_name']=='aac' and int(audio['sample_rate']) == 48000
    assert audio['start_pts']==0 and int(audio['duration_ts'])==48000
    pcm = read(ffmpeg_binary(),'-v','error','-i',output,'-map','0:a:0',
               '-ac','1','-c:a','pcm_s16le','-f','s16le','pipe:1')
    samples = np.frombuffer(pcm,dtype='<i2').astype(float)
    def tone_of(values):
        spectrum=np.abs(np.fft.rfft(values * np.hanning(len(values))))
        return np.argmax(spectrum)*48000/len(values)
    assert tone_of(samples[6000:18000]) == 880
    assert tone_of(samples[30000:42000]) == 440
    assert [clean_digest(black),clean_digest(white)] == original_digests
    assert not source.clips
