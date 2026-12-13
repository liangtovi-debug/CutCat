"""A reviewed short motion event must survive fitting a visual draft."""
import json
import subprocess

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.model import Media, Project
from lumen.movie_model_plan import Candidate, PlanInput, _fingerprint
from lumen.movie_music import prepare_music
from test_movie_music import pulse_file
from lumen.movie_tools import movie_tool_spec, normalize_tool_result
from lumen.movie_visual_plan import VisualMovie, build_visual_movie
from lumen.render import RenderEngine


def source_event(path):
    # Two different bright events occur only around the reviewed frames.
    frame = np.full((360, 640), 32, dtype=np.uint8)
    frames = np.broadcast_to(frame, (336, 360, 640)).copy()
    frames[141:148] = 220
    frames[309:316] = 160
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo',
                    '-pixel_format', 'gray', '-video_size', '640x360', '-r', '24',
                    '-i', 'pipe:0', '-an', '-vf', 'format=yuv420p', '-c:v', 'ffv1',
                    '-threads:v', '1', '-color_range', 'tv', '-color_primaries', 'bt709',
                    '-color_trc', 'bt709', '-colorspace', 'bt709', str(path)],
                   input=frames.tobytes(), check=True, timeout=25)
    return probe(path)


def decode_luma(path):
    raw = subprocess.check_output([ffmpeg_binary(), '-v','error','-nostdin','-i',str(path),
                                   '-map','0:v:0','-pix_fmt','yuv420p','-f','rawvideo','pipe:1'],
                                  timeout=20)
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 640*360*3//2)[:, :640*360].mean(axis=1)


@pytest.mark.parametrize("case", ["baseline", "sentinel", "anchored", "music"])
def test_reviewed_event_can_be_retained_after_visual_fit(tmp_path, case):
    m = source_event(tmp_path / 'event.mkv')
    p = Project(fps_num=24, fps_den=1, width=640, height=360, media=[m])
    candidates = (Candidate(1,0,120,216,''), Candidate(2,0,240,336,''))
    positions = (144,192,264,312)
    context = {'fps':[24,1], 'candidates':[[1,1,120,216],[2,1,240,336]],
               'images_per_candidate':2, 'sample_frames':positions}
    plan = PlanInput(p,candidates,_fingerprint([m]),'\n'+json.dumps(context))
    music = ()
    if case == 'music':
        path = tmp_path / 'pulse.wav'
        pulse_file(path)
        music = prepare_music(p, (), (probe(path),), cancel=None, progress=lambda _: None)
        context['pacing'] = 'build, steady or relax'
        plan = PlanInput(p, candidates, plan.fingerprints, '\n' + json.dumps(context))
    visual = VisualMovie(plan, (b'jpg',) * len(positions), music,
                         images_per_candidate=2, sample_frames=positions)
    tool = movie_tool_spec(plan.prompt,'visual')
    args = {'segments':[1,2], 'seconds':1, 'orientation':'keep', 'captions':False}
    anchored = case in ('anchored', 'music')
    if case == 'sentinel':
        args['anchor_frames'] = [-1, -1]
    tool_name = 'create_edit_draft'
    if case == 'music':
        tool_name = 'create_paced_edit_draft'
        args.update(seconds=2, pace='build')
    if anchored:
        args['anchor_frames'] = [144,312]
        with pytest.raises(ValueError):
            normalize_tool_result(tool, [(tool_name, {**args, 'anchor_frames': [264,312]})])
        with pytest.raises(ValueError):
            build_visual_movie(visual,json.dumps({**args,'anchor_frames':[True,312]}))
    reply = normalize_tool_result(tool, [(tool_name, args)])
    output = tmp_path / 'centered.mp4'
    draft = build_visual_movie(visual,reply)
    expected = [(138,0,12),(306,12,12)] if anchored else [(162,0,12),(282,12,12)]
    video = draft.clips
    cut = 12
    duration = 24
    if case == 'music':
        centered = build_visual_movie(visual, json.dumps({k: v for k, v in args.items()
                                                          if k != 'anchor_frames'}))
        video, soundtrack = draft.clips[:2], draft.clips[2]
        cut, duration = video[1].start, 48
        assert cut in dict(music[0].beats) and cut in (18, 30)
        assert [(c.start, c.duration) for c in draft.clips] == [
            (c.start, c.duration) for c in centered.clips]
        assert (soundtrack.media_id, soundtrack.source_in, soundtrack.start, soundtrack.duration) == (
            music[0].media.id, 0, 0, duration)
        assert all(not c.source_audio_enabled for c in video)
        assert len(draft.timeline_markers) == 4
        expected = [(144 - cut//2, 0, cut),
                    (312 - (duration-cut)//2, cut, duration-cut)]
    assert [(c.source_in,c.start,c.duration) for c in video] == expected
    engine = RenderEngine()
    try:
        engine.render(draft,output)
    finally:
        engine.close()
    luma = decode_luma(output)
    assert len(luma) == duration
    if anchored:
        assert max(luma[:cut]) > 180 and 120 < max(luma[cut:]) < 180, luma
    else:
        assert max(luma) < 80, luma

@pytest.mark.parametrize("bad", [
    {"images_per_candidate": True}, {"images_per_candidate": 2},
    {"sample_frames": [120, 336]}, {"sample_frames": [119, 312]},
    {"sample_frames": [120, True]}, {"sample_frames": list(range(41))},
    {"candidates": [[2,1,120,216], [1,1,240,336]]},
])
def test_anchor_not_offered_for_invalid_review_metadata(bad):
    context = {'candidates': [[1,1,120,216], [2,1,240,336]],
               'images_per_candidate': 1, 'sample_frames': [144,312]}
    spec = movie_tool_spec('\n' + json.dumps({**context, **bad}), 'visual')
    schema = spec.definitions[0][2]
    assert 'anchor_frames' not in schema['properties']
    args = {'segments': [1], 'seconds': 1, 'orientation': 'keep', 'captions': False,
            'anchor_frames': [-1]}
    with pytest.raises(ValueError):
        normalize_tool_result(spec, [('create_edit_draft', args)])


def test_anchors_clamp_to_both_edges_and_follow_requested_order(tmp_path):
    path = tmp_path / 'source.mp4'
    path.write_bytes(b'fingerprinted source fixture')
    source = Media('source', str(path), 'Source', 14, 640, 360, True, False)
    project = Project(fps_num=24, fps_den=1, width=640, height=360, media=[source])
    candidates = (Candidate(1, 0, 120, 216, ''), Candidate(2, 0, 240, 336, ''))
    positions = (120, 335)
    context = {'candidates': [[1, 1, 120, 216], [2, 1, 240, 336]],
               'images_per_candidate': 1, 'sample_frames': positions}
    plan = PlanInput(project, candidates, _fingerprint([source]), '\n' + json.dumps(context))
    visual = VisualMovie(plan, (b'jpg', b'jpg'), images_per_candidate=1, sample_frames=positions)
    tool = movie_tool_spec(plan.prompt, 'visual')
    args = {'segments': [2, 1], 'seconds': 1, 'orientation': 'keep', 'captions': False,
            'anchor_frames': [335, 120]}
    reply = normalize_tool_result(tool, [('create_edit_draft', args)])
    draft = build_visual_movie(visual, reply)
    assert [(c.source_in, c.start, c.duration) for c in draft.clips] == [
        (324, 0, 12), (120, 12, 12)]
    with pytest.raises(ValueError):
        build_visual_movie(VisualMovie(plan, (b'jpg',), images_per_candidate=1,
                                      sample_frames=positions), reply)
    with pytest.raises(ValueError):
        normalize_tool_result(tool, [('create_edit_draft',
                                      {**args, 'segments': [3, 1], 'anchor_frames': [-1, 120]})])
    speech = movie_tool_spec(plan.prompt, 'speech')
    with pytest.raises(ValueError):
        normalize_tool_result(speech, [('create_edit_draft', args)])
