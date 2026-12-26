"""Offline MCP draft, using real picture samples and a calibration pulse train."""
from fractions import Fraction
import json
import socket
import subprocess

import numpy as np

from lumen.mcp_server import CutCatMCPHandler
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Editor, Project
from lumen.render import RenderEngine
from test_movie_music import pulse_file


W, H, FPS, SECONDS = 64, 48, 30, 4
FRAMES = FPS * SECONDS
RATE = 48000
ONSETS = np.arange(.25, SECONDS, .5)
PROMPT = '  按选中的 A、B 顺序做四秒情绪混剪，用指定的音轨卡点，关闭视频原声。  '


def _video(root, name, level, frequency):
    # Each source has a distinct luma and a continuous, audible test tone.
    # A missing mute would fill even the gaps between calibration pulses.
    path = root / f'{name}.mkv'
    picture = bytes([level]) * (W * H) + bytes([128]) * (W * H // 2)
    subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo',
        '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-framerate', str(FPS), '-i', 'pipe:0',
        '-f', 'lavfi', '-i', f'sine=frequency={frequency}:sample_rate={RATE}:duration={SECONDS}',
        '-c:v', 'ffv1', '-threads:v', '1', '-color_range', 'tv', '-colorspace', 'bt709',
        '-color_trc', 'bt709', '-color_primaries', 'bt709', '-c:a', 'pcm_s16le', str(path),
    ], input=picture * FRAMES, check=True, timeout=25)
    item = probe(path)
    assert item.has_video and item.has_audio
    return item


def _decode(path, *args):
    return subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-i', str(path), *args, 'pipe:1',
    ], timeout=30)


def _check_export(path, cut, pulse):
    streams = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-show_streams', '-of', 'json', str(path),
    ], timeout=20))['streams']
    video, audio = streams
    assert (video['codec_name'], video['width'], video['height']) == ('h264', W, H)
    assert Fraction(video['avg_frame_rate']) == FPS
    assert (audio['codec_name'], int(audio['sample_rate']), audio['channels']) == ('aac', RATE, 2)
    for stream in streams:
        assert int(stream['start_pts']) == 0
        assert int(stream['duration_ts']) * Fraction(stream['time_base']) == SECONDS

    raw = _decode(path, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
                  '-fps_mode', 'passthrough', '-f', 'rawvideo')
    y = np.frombuffer(raw, np.uint8).reshape(FRAMES, W * H * 3 // 2)[:, :W * H]
    np.testing.assert_allclose(y[:cut], 44, atol=4, rtol=0)
    np.testing.assert_allclose(y[cut:], 206, atol=4, rtol=0)

    pcm = np.frombuffer(_decode(path, '-map', '0:a:0', '-f', 'f32le'), '<f4').reshape(-1, 2)
    reference = np.frombuffer(_decode(pulse.path, '-map', '0:a:0', '-ar', str(RATE),
                                      '-ac', '1', '-f', 'f32le'), '<f4')[:SECONDS * RATE]
    # An AAC decoder can expose unused samples in its last 1024-sample packet.
    assert len(reference) == SECONDS * RATE
    assert len(reference) <= len(pcm) < len(reference) + 1024
    print('Decoded H264 frames, cut, AAC samples/channel, correlations', len(y), cut, len(pcm),
          [float(np.corrcoef(ch, reference)[0, 1]) for ch in pcm[:len(reference)].T])
    for channel in pcm[:len(reference)].T:
        assert np.corrcoef(channel, reference)[0, 1] > .98
        for onset in ONSETS:
            n = round(onset * RATE)
            assert np.max(np.abs(channel[n:n+1440])) > .12
            assert np.max(np.abs(channel[n-7200:n-3600])) < .01


def test_offline_agent_selected_order_and_measured_soundtrack_survive_export(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('This draft must never contact a provider or download media')

    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket.socket, 'connect_ex', forbidden)
    monkeypatch.setattr('lumen.movie_plan_api.generate_movie_plan', forbidden)

    a = _video(tmp_path, 'A', 44, 431)
    b = _video(tmp_path, 'B', 206, 997)
    c = _video(tmp_path, 'C', 99, 501)
    d = _video(tmp_path, 'D', 145, 709)
    pulse_path = tmp_path / 'calibration.wav'
    pulse_file(pulse_path)
    pulse = probe(pulse_path)
    # A library scan, selection sorted by bin order, or an equal split must
    # each fail, even if they produce the requested total duration.
    ed = Editor(Project(width=W, height=H, fps_num=FPS, fps_den=1,
                        media=[c, b, pulse, d, a]))
    requests = []
    detected = []

    def planner(visual, request, cancel):
        requests.append(request)
        assert request == PROMPT
        assert [m.id for m in visual.plan.project.media] == [a.id, b.id]
        assert [(r.number, r.source) for r in visual.plan.candidates] == [(1, 0), (2, 1)]
        assert len(visual.images) == 2 * visual.images_per_candidate > 0
        assert all(data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9') for data in visual.images)
        measured, = visual.music
        assert measured.media.id == pulse.id
        detected.extend(f for f, _ in measured.beats if 0 <= f < FRAMES)
        np.testing.assert_allclose(detected, ONSETS * FPS, atol=1, rtol=0)
        return json.dumps(dict(segments=[1, 2], seconds=SECONDS, orientation='keep', captions=False))

    import pytest
    from threading import Event
    from lumen.asr import ASRCancelled
    before = ed.project.to_dict()
    stopped = Event()

    def abort(visual, request, cancel):
        assert request == PROMPT and visual.images
        cancel.set()
        return json.dumps(dict(segments=[1, 2], seconds=SECONDS, orientation='keep', captions=False))

    with pytest.raises(ASRCancelled):
        CutCatMCPHandler(lambda: ed, movie_planner=abort).call_tool('assemble_movie_draft', {
            'media_ids': [a.id, b.id], 'music_ids': [pulse.id], 'prompt': PROMPT, 'open_new_tab': False,
        }, cancel=stopped)
    assert stopped.is_set() and not ed.can_undo and ed.project.to_dict() == before

    handler = CutCatMCPHandler(lambda: ed, movie_planner=planner)
    result = handler.call_tool('assemble_movie_draft', {
        'media_ids': [a.id, b.id], 'music_ids': [pulse.id], 'prompt': PROMPT,
        'open_new_tab': False, 'seconds': SECONDS,
    })
    assert requests == [PROMPT]
    assert result['ok'] is True and result['opened_new_tab'] is False
    assert result['duration_frames'] == FRAMES
    assert result['soundtrack_id'] == pulse.id

    draft = ed.project
    snapshot = draft.to_dict()
    destination = tmp_path / 'agent-draft.lumen.json'
    draft.save(destination)
    reopened = Project.load(destination)
    assert reopened.to_dict() == snapshot
    assert reopened.duration_frames == FRAMES and reopened.fps == FPS
    video = sorted((clip for clip in reopened.clips if reopened.is_video_track(clip.track)),
                   key=lambda clip: clip.start)
    assert [clip.media_id for clip in video] == [a.id, b.id]
    assert all(not clip.source_audio_enabled for clip in video)
    bed, = [clip for clip in reopened.clips if reopened.is_audio_track(clip.track)]
    assert (bed.media_id, bed.start, bed.source_in, bed.end) == (pulse.id, 0, 0, FRAMES)
    assert bed.source_audio_enabled and not bed.muted
    assert [m.start_frame for m in reopened.timeline_markers] == detected
    assert all(m.soundtrack_clip_id == bed.id for m in reopened.timeline_markers)
    cut = video[1].start
    assert video[0].start == 0 and video[0].end == cut and video[1].end == FRAMES
    print('Detected calibration pulse frames', detected)
    assert cut in detected and cut != FRAMES // 2

    renderer = RenderEngine(timeout=45)
    try:
        output = renderer.render(reopened, tmp_path / 'agent-draft.mp4')
    finally:
        renderer.close()
    _check_export(output, cut, pulse)
    assert handler.call_tool('undo')['ok'] and ed.project.to_dict() == before
    assert handler.call_tool('redo')['ok'] and ed.project.to_dict() == snapshot
