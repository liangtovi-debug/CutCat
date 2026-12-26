"""Synthetic color decisions over a loopback protocol double and a real 6 s pulse track."""
import base64
from contextlib import closing
import hashlib
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
import subprocess
from threading import Event
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from lumen import media_process
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Caption, Clip, Editor, Project
from lumen.movie_assembly import check_music_policy, check_visual_request, check_visual_result
from lumen.movie_model_plan import check_movie_inputs
from lumen.movie_tools import movie_tool_spec
from lumen.movie_visual_plan import build_visual_movie_with_timing, prepare_visual_movie
from lumen.render import RenderEngine
from test_agent_movie_media import _decode
from test_movie_local_vision_transport import vision_server
from test_movie_music import pulse_file

WIDTH, HEIGHT, FPS, SECONDS, RATE = 64, 48, 30, 6, 48000
FRAMES = FPS * SECONDS
PROMPT = '  按蓝、青、红、黄的画面顺序做6秒情绪漫剪，用选中配乐卡点。\n关闭视频原声。  '
# Independent Rec.709 TV-range 8-bit codes for 32 / 224 RGB test cards.
YUV = {'red': (79, 109, 212), 'blue': (55, 212, 120), 'cyan': (173, 147, 44),
       'yellow': (196, 44, 136), 'green': (161, 63, 51), 'magenta': (90, 193, 205)}
ORDER = ('blue', 'cyan', 'red', 'yellow')


def _movie(path, colors):
    def frame(color):
        y, u, v = YUV[color]
        return b''.join(bytes([value]) * (WIDTH * HEIGHT // divisor)
                        for value, divisor in ((y, 1), (u, 4), (v, 4)))

    # An unbroken calibration signal in both sources would fill every intended gap.
    source = b''.join(frame(c) * (4 * FPS) for c in colors)
    subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo',
        '-pix_fmt', 'yuv420p', '-s', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS),
        '-color_range', 'tv', '-colorspace', 'bt709', '-color_trc', 'bt709', '-color_primaries', 'bt709',
        '-i', 'pipe:0', '-f', 'lavfi', '-i', 'sine=frequency=431:sample_rate=48000:duration=8',
        '-c:v', 'ffv1', '-threads:v', '1', '-color_range', 'tv', '-colorspace', 'bt709',
        '-color_trc', 'bt709', '-color_primaries', 'bt709', '-c:a', 'pcm_s16le', str(path),
    ], input=source, check=True, timeout=25)
    assert _decode(path, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
                   '-fps_mode', 'passthrough', '-f', 'rawvideo') == source
    media = probe(path)
    assert media.has_audio and media.has_video and media.duration == 8
    return media


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _select(payload):
    # Select by decoding the images received by the server. The same prompt,
    # filenames and candidate IDs must give different plans when pixels swap.
    system, user = payload['messages']
    assert system['role'] == 'system' and user['role'] == 'user'
    context = json.loads(system['content'])
    assert 'request' not in context and context['images_per_candidate'] == 2
    assert context['sample_frames'] == [30, 90, 150, 210] * 2
    assert context['candidates'] == [[1, 1, 0, 120], [2, 1, 120, 240],
                                     [3, 2, 0, 120], [4, 2, 120, 240]]
    assert 'music_shot_limits' in context
    original, *pics = user['content']
    assert original == {'type': 'text', 'text': PROMPT} and len(pics) == 8
    assert payload['tool_choice'] == 'required'
    assert {t['function']['name'] for t in payload['tools']} == {
        'create_edit_draft', 'create_paced_edit_draft', 'unsupported_edit'}
    decoded = []
    colors = {(0, 0, 1): 'blue', (0, 1, 1): 'cyan', (1, 0, 0): 'red', (1, 1, 0): 'yellow'}
    for part in pics:
        assert part['type'] == 'image_url'
        prefix, data = part['image_url']['url'].split(',', 1)
        assert prefix == 'data:image/jpeg;base64'
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as image:
            channels = np.asarray(image.convert('RGB')).mean(axis=(0, 1))
            decoded.append(colors[tuple(channels > 128)])
    assert decoded[::2] == decoded[1::2]
    assert set(decoded) == set(ORDER)
    lookup = {color: row[0] for color, row in zip(decoded[::2], context['candidates'], strict=True)}
    return 'create_edit_draft', dict(segments=[lookup[color] for color in ORDER],
                                     seconds=6, orientation='keep', captions=False)


def _prepare(root, cards):
    a, b, c, d = [_movie(root / f'{name}-private.mkv', pair) for name, pair in zip(
        'ABCD', [cards[:2], cards[2:], ('magenta', 'green'), ('green', 'magenta')], strict=True)]
    path = root / 'private-calibration.wav'
    pulse_file(path)
    pulse = probe(path)
    editor = Editor(Project(width=WIDTH, height=HEIGHT, fps_num=FPS, fps_den=1,
                            media=[d, b, pulse, c, a], clips=[Clip('old', d.id, 0, 0, 0, 45)],
                            captions=[Caption('old-caption', 0, 12, 'Keep on undo')]))
    original = editor.project.to_dict()
    hashes = {m.path: _digest(m.path) for m in editor.project.media}
    cancel = Event()
    assert check_visual_request(PROMPT)[0] == SECONDS
    check_music_policy(PROMPT, pulse.id)
    # Observe the actual FFmpeg reads, not just the final candidate list.
    with patch.object(media_process, 'run', wraps=media_process.run) as capture, \
            patch.object(media_process, 'Popen', wraps=media_process.Popen) as scan:
        visual = prepare_visual_movie(editor.project, [a.id, b.id], PROMPT, cancel=cancel,
                                      progress=lambda _: None, music_ids=(a.id, b.id, pulse.id))
    reads = []
    pictures = []
    for call in scan.call_args_list + capture.call_args_list:
        argv = call.args[0]
        for i, value in enumerate(argv):
            if value == '-i':
                assert argv.index('-protocol_whitelist') < i
                assert argv[argv.index('-protocol_whitelist') + 1] == 'file,pipe'
                reads.append(argv[i + 1])
                if 'image2pipe' in argv:
                    pictures.append(argv[i + 1])
    assert set(reads) == {pulse.path, a.path, b.path}
    assert pictures == [a.path] * 4 + [b.path] * 4
    check_movie_inputs(visual.plan)
    assert [m.id for m in visual.plan.project.media] == [a.id, b.id]
    track, = visual.music
    assert track.media.id == pulse.id and track.available == FRAMES
    beats = [n for n, _ in track.beats]
    np.testing.assert_allclose(beats, np.arange(.25, 6, .5) * FPS, rtol=0, atol=1)
    assert editor.project.to_dict() == original and not editor.can_undo
    print('Prepared selected A/B with', len(visual.images), 'JPEG samples, measured beats', beats)
    return editor, visual, cancel, hashes, original


@pytest.mark.parametrize('cards', [('red', 'yellow', 'blue', 'cyan'),
                                   ('cyan', 'blue', 'yellow', 'red')])
def test_selected_local_images_control_picture_and_complete_pulse_track(
        tmp_path, cards, record_property):
    editor, visual, cancel, hashes, original = _prepare(tmp_path, cards)
    from lumen.movie_local_vision import validated_local_vision, generate_local_visual_plan
    tool = movie_tool_spec(visual.plan.prompt, 'visual')
    with vision_server(_select) as server:
        config = validated_local_vision(server.url, server.model)
        reply = generate_local_visual_plan(config, PROMPT, cancel=cancel, images=visual.images,
                                           tool=tool)
    assert len(server.requests) == 2 and server.peers[0] == server.peers[1]
    probe_payload, edit_payload = server.requests
    challenge = json.dumps(probe_payload, ensure_ascii=False)
    assert PROMPT.splitlines()[0].strip() not in challenge
    assert all(base64.b64encode(jpeg).decode('ascii') not in challenge for jpeg in visual.images)
    assert edit_payload['messages'][0]['content'] == tool.context
    parts = edit_payload['messages'][1]['content'][1:]
    assert [base64.b64decode(p['image_url']['url'].split(',')[1], validate=True)
            for p in parts] == list(visual.images)
    payload = json.dumps(server.requests, ensure_ascii=False)
    for m in editor.project.media:
        assert Path(m.path).name not in payload and m.id not in payload
    numbers = json.loads(reply)['segments']
    assert numbers == [cards.index(color) + 1 for color in ORDER]
    draft, target = build_visual_movie_with_timing(visual, reply)
    check_visual_result(PROMPT, draft, source=editor.project)
    assert target == draft.duration_frames == FRAMES and not draft.captions
    assert editor.project.to_dict() == original and not editor.can_undo
    track, = visual.music
    beats = [n for n, _ in track.beats]
    assert len(draft.media) == 3
    assert {m.id for m in draft.media} == {track.media.id, *(m.id for m in visual.plan.project.media)}
    draft_path = tmp_path / 'detached.lumen'
    draft.save(draft_path)
    reopened = Project.load(draft_path)
    assert reopened.to_dict() == draft.to_dict()
    assert editor.project.to_dict() == original and not editor.can_undo
    locked = Editor(Project.load(draft_path))
    locked.set_track_edit_lock(locked.project.video_tracks[0], True)
    before_lock = locked.project.to_dict(), len(locked._undo)
    with pytest.raises(ValueError, match='Unlock'):
        locked.apply_movie_draft(reopened)
    assert (locked.project.to_dict(), len(locked._undo)) == before_lock
    editor.apply_movie_draft(reopened)
    applied = editor.project.to_dict()
    assert len(editor._undo) == 1 and not editor.can_redo
    assert editor.undo() and editor.project.to_dict() == original and not editor.can_undo
    assert editor.redo() and editor.project.to_dict() == applied and not editor.can_redo
    movie = tmp_path / 'applied.lumen'
    editor.project.save(movie)
    final = Project.load(movie)
    assert final.to_dict() == applied
    pictures = sorted((c for c in final.clips if final.is_video_track(c.track)), key=lambda c: c.start)
    bed, = [c for c in final.clips if final.is_audio_track(c.track)]
    assert (bed.media_id, bed.start, bed.end, bed.source_in, bed.source_out) == (
        track.media.id, 0, FRAMES, 0, FRAMES)
    assert bed.source_audio_enabled and not bed.muted
    assert [m.start_frame for m in final.timeline_markers] == beats
    assert all(m.soundtrack_clip_id == bed.id for m in final.timeline_markers)
    cuts = [p.start for p in pictures[1:]]
    assert len(cuts) == 3 and all(n in beats for n in cuts)
    assert [c.start for c in pictures] == [0] + [c.end for c in pictures[:-1]]
    assert pictures[-1].end == FRAMES
    for clip, number in zip(pictures, numbers, strict=True):
        row = visual.plan.candidates[number - 1]
        assert clip.media_id == visual.plan.project.media[row.source].id
        assert row.start <= clip.source_in < clip.source_out <= row.end
        assert not clip.source_audio_enabled
    with closing(RenderEngine(timeout=60)) as engine:
        out = engine.render(final, tmp_path / 'cut.mp4')
    outcome = _verify_media(out, pictures, track.media.path)
    assert final.to_dict() == applied and editor.project.to_dict() == applied
    assert {path: _digest(path) for path in hashes} == hashes
    evidence = dict(loopback_fixture=True, input=cards, segments=numbers, out=ORDER, cuts=cuts,
                    selected_jpegs=len(visual.images), source_files_unchanged=True,
                    prompt_exact=True, undo_redo=True, locked_rejected=True, draft_reopened=True,
                    beats=beats, frames=FRAMES, footage=_digest(out), **outcome)
    print(json.dumps(evidence))
    record_property('local_vision_media', json.dumps(evidence))


def _verify_media(out, clips, pulse):
    info = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file', '-show_streams',
        '-show_frames', '-of', 'json', str(out),
    ], timeout=30))
    v, a = info['streams']
    assert (v['codec_name'], v['width'], v['height'], v['pix_fmt']) == ('h264', WIDTH, HEIGHT, 'yuv420p')
    assert (a['codec_name'], int(a['sample_rate']), a['channels']) == ('aac', RATE, 2)
    assert [f['pts'] * Fraction(v['time_base']) for f in info['frames'] if f['media_type'] == 'video'] == [
        Fraction(i, FPS) for i in range(FRAMES)]
    for stream in (v, a):
        assert stream['start_pts'] == 0 and stream['duration_ts'] * Fraction(stream['time_base']) == SECONDS

    pixels = _decode(out, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
                     '-fps_mode', 'passthrough', '-f', 'rawvideo')
    size = WIDTH * HEIGHT
    yuv = np.frombuffer(pixels, np.uint8).reshape(FRAMES, size * 3 // 2)
    planes = np.split(yuv, [size, size + size // 4], axis=1)
    maximum = 0
    for clip, color in zip(clips, ORDER, strict=True):
        for plane, value in zip(planes, YUV[color], strict=True):
            delta = np.abs(plane[clip.start:clip.end].astype('i2') - value)
            maximum = max(maximum, int(delta.max()))
            assert delta.max() <= 4, (clip.start, color, value, delta.max())
    # Compare the full track including the final pulse and quiet tail.
    pcm = np.frombuffer(_decode(out, '-map', '0:a:0', '-f', 'f32le'), '<f4').reshape(-1, 2)
    ref = np.frombuffer(_decode(pulse, '-map', '0:a:0', '-ar', str(RATE),
                               '-ac', '1', '-f', 'f32le'), '<f4')
    assert len(ref) == RATE * SECONDS <= len(pcm) < len(ref) + 1024
    assert np.isfinite(pcm).all()
    levels = []
    quiet = np.ones(len(ref), dtype=bool)
    starts = [int(t * RATE) for t in np.arange(.25, SECONDS, .5)]
    for n in starts:
        quiet[n-1000:n+4000] = False
    for channel in pcm[:len(ref)].T:
        correlation = float(np.corrcoef(channel, ref)[0, 1])
        assert correlation > .98 and np.max(np.abs(channel[quiet])) < .01
        offsets = []
        for n in starts:
            section = slice(n, n + 1440)
            assert np.max(np.abs(channel[section])) > .12
            # Lag from pulse alignment, independent of the timeline beat marker.
            window = channel[n-128:n+1440+128]
            lag = int(np.argmax(np.correlate(window, ref[section], 'valid'))) - 128
            assert abs(lag) <= 2
            offsets.append(lag)
        levels.append(dict(correlation=correlation, pulse_lag_samples=offsets))
    return dict(max_yuv_error=maximum, presented=len(ref), decoded=len(pcm), channels=levels)


@pytest.mark.parametrize('missing', ['video', 'soundtrack'])
def test_visual_plan_rejects_a_missing_selected_source(tmp_path, missing):
    editor, visual, cancel, _, original = _prepare(tmp_path, ('red', 'yellow', 'blue', 'cyan'))
    from lumen.movie_local_vision import validated_local_vision, generate_local_visual_plan
    with vision_server(_select) as server:
        config = validated_local_vision(server.url, server.model)
        reply = generate_local_visual_plan(config, PROMPT, cancel=cancel, images=visual.images,
                                           tool=movie_tool_spec(visual.plan.prompt, 'visual'))
    path = Path((visual.plan.project.media[0] if missing == 'video' else visual.music[0].media).path)
    path.rename(tmp_path / ('moved-' + path.name))
    with pytest.raises(ValueError, match='changed or is unavailable'):
        build_visual_movie_with_timing(visual, reply)
    assert editor.project.to_dict() == original and not editor.can_undo and not editor.can_redo

