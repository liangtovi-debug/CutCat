"""Real FFmpeg bridge equations and verified source handles for live GL playback."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import gpu_playback, live_stream, live_transition as lt
from lumen.gpu_layers import _layer_parameters
from lumen.model import Clip, ClipEffect, EffectTrackClip, Media, Project
from lumen.range_preview import RangePreviewCancelled
from lumen.timing import ClipTimeMap
from lumen.video_transition import VideoTransition, plan_video_transitions
from lumen.video_transition_render import transition_filter_graph
from test_gpu_playback import _ffmpeg, footage


def project(kind='cross_dissolve', duration=7, media=None):
    if media is None:
        media = [Media(name, name+'.mp4', name, 3., 96, 64, fps_num=24,
                       color_transfer='bt709', color_primaries='bt709',
                       color_space='bt709', color_range='tv') for name in ('a', 'b')]
    left, right = media
    return Project(width=left.width, height=left.height, fps_num=left.fps_num, fps_den=left.fps_den,
                   media=list(media), clips=[Clip('A', left.id, 0, 0, 2, 10),
                                             Clip('B', right.id, 0, 10, 5, 10)],
                   video_transitions=[VideoTransition('T', 'A', 'B', duration, kind)])


def surfaces(p):
    """Every frame, pixel and RGB channel on both sides differ."""
    n = p.video_transitions[0].duration_frames
    t, y, x = np.indices((n, p.height, p.width))
    def pixels(base):
        return np.stack([(x*11 + t*19 + base) % 256, (y*9 + t*5 + 2*base) % 256,
                         (x*3 + y*2 + 7*t + 3*base) % 256, np.full_like(x, 255)], -1).astype(np.uint8)
    return pixels(5), pixels(114)


def batch_for(p, frame, left, right):
    return [(pixels, *_layer_parameters(c, frame, 1., 1.))
            for pixels, c in zip((left, right), p.clips)]


def composite(batch):
    """Exact integer translations plus straight source-over on opaque black."""
    h, w = batch[0][0].shape[:2]
    output = np.zeros((h, w, 3), dtype=float)
    for pixels, transform, opacity, mask, clear in batch:
        x, y = transform.x, transform.y
        assert not mask.is_active() and transform.scale == 1 and not transform.rotation
        assert type(x) is int or not x
        assert type(y) is int or not y
        if x or y:
            assert clear
        x, y = int(x), int(y)
        dst = output[max(0, y):min(h, h+y), max(0, x):min(w, w+x)]
        src = pixels[max(0, -y):min(h, h-y), max(0, -x):min(w, w-x)]
        alpha = src[..., 3:] * (opacity/255.)
        dst[:] = dst * (1.-alpha) + src[..., :3] * alpha
    return np.rint(output).astype(np.uint8)


def oracle(folder, p, pair):
    """Invoke the exporter's actual planar 16-bit transition filter graph."""
    args = ['-cpuflags', '0', '-filter_complex_threads', '1']
    for i, images in enumerate(pair):
        path = folder / f'side{i}.gbr'
        planes = np.moveaxis(images[..., [1, 2, 0]], -1, 1).astype('<u2') * 257
        path.write_bytes(planes.tobytes())
        args += ['-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', f'{p.width}x{p.height}',
                 '-framerate', str(p.fps), '-i', path]
    item = p.video_transitions[0]
    graph = transition_filter_graph(item.duration_frames, p.width, p.height, item.kind,
                                    left_label='0:v', right_label='1:v')
    result = _ffmpeg(*args, '-filter_complex', ';'.join(graph), '-map', '[out]',
                     '-fps_mode', 'passthrough', '-pix_fmt', 'gbrp16le', '-threads:v', '1',
                     '-f', 'rawvideo', '-')
    planes = np.frombuffer(result, '<u2').reshape(item.duration_frames, 3, p.height, p.width)
    return np.rint(np.moveaxis(planes[:, [2, 0, 1]], 1, -1)/257.).astype(np.uint8)


@pytest.mark.parametrize('kind', sorted(lt.KINDS))
@pytest.mark.parametrize('duration', [7, 8])
def test_export_graph_matches_every_pixel_including_odd_and_even_boundaries(tmp_path, kind, duration):
    p = project(kind, duration)
    original = deepcopy(p)
    assert lt.supports(p)
    stage = lt.TransitionStage(p, p.width, p.height)
    plan, = plan_video_transitions(p)
    pair = surfaces(p)
    for side in pair:
        side.setflags(write=False)
    expected = oracle(tmp_path, p, pair)
    for i, (a, b) in enumerate(zip(*pair)):
        frame = plan.start + i
        batch = stage.compose(frame, p.clips, batch_for(p, frame, a, b))
        np.testing.assert_allclose(composite(batch), expected[i], atol=1, rtol=0)
    assert p == original


@pytest.mark.parametrize('kind', ['zoom_in', 'zoom_out', 'flash_zoom'])
def test_zoom_preserves_saturated_edges_and_absolute_frame_phase(tmp_path, kind):
    p = project(kind, 9)
    rng = np.random.default_rng(26)
    pair = [rng.integers(0, 2, (9, p.height, p.width, 4), np.uint8) * 255 for _ in range(2)]
    for images in pair:
        images[..., 3] = 255
        images.setflags(write=False)
    reference = oracle(tmp_path, p, pair)
    stage = lt.TransitionStage(p, p.width, p.height)
    plan, = plan_video_transitions(p)
    for index in (5, 2, 4, 8, 0, 7, 6, 1, 3):
        frame = plan.start + index
        batch = batch_for(p, frame, pair[0][index], pair[1][index])
        actual = composite(stage.compose(frame, p.clips, batch))
        np.testing.assert_allclose(actual, reference[index], atol=1, rtol=0)
    with pytest.raises(ValueError, match='dimensions'):
        lt.TransitionStage(p, 3, 2)


@pytest.fixture(scope='module')
def motion_pair(tmp_path_factory):
    from lumen.media import probe
    root = tmp_path_factory.mktemp('moving-zoom')
    media = []
    for i, effect in enumerate(('null', 'hflip,negate')):
        path = root / f'moving{i}.mp4'
        _ffmpeg('-filter_threads', '1', '-f', 'lavfi', '-i', 'testsrc2=s=160x90:r=30000/1001:d=1',
                '-vf', effect + ',setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                '-pix_fmt', 'yuv420p', '-threads:v', '1', '-c:v', 'libx264', '-preset', 'ultrafast',
                '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                '-color_trc', 'bt709', path)
        media.append(probe(path))
    return media


@pytest.mark.parametrize('kind', ['zoom_in', 'zoom_out', 'flash_zoom'])
def test_zoom_live_seek_matches_full_motion_window_at_the_same_source_times(tmp_path, motion_pair, kind):
    from test_live_compositor import Composite
    p = project(kind, 8, deepcopy(motion_pair))
    p.validate()
    plan, = plan_video_transitions(p)
    guard = gpu_playback._guard(Event(), 25)
    gpu = Composite()
    geometry = live_stream._geometry(p)
    deps = gpu_playback._identities(p, 0, p.duration_frames)
    media, filters = live_stream._checked_sources(p, gpu, deps, guard, geometry[2])
    cmd, w, h = gpu_playback.video_command(p, p.clips, media, plan.start, plan.end,
                                            geometry=geometry, color_filters=filters)
    pairs = np.frombuffer(_ffmpeg(*cmd[4:]), np.uint8).reshape(8, 2, h, w, 4)
    assert all(np.any(pairs[0, i] != pairs[-1, i]) for i in range(2))
    reference = oracle(tmp_path, p, (pairs[:, 0], pairs[:, 1]))
    start = plan.cut - 1
    stream = live_stream.Stream(p, start, gpu)
    stream.run()
    assert not stream.error and stream.produced == p.duration_frames - start
    for frame in range(start, plan.end):
        packet = stream.queue.get_nowait()
        assert packet.frame == frame
        np.testing.assert_allclose(packet.pixels[..., :3], reference[frame - plan.start], atol=1, rtol=0)


def test_starting_at_cut_includes_left_tail_and_no_audio_clock_adjustment():
    p = project()
    assert [(a, b, [c.id for c in layers]) for a, b, layers in lt.spans(p, 0)] == [
        (0, 7, ['A']), (7, 14, ['A', 'B']), (14, 20, ['B'])]
    assert [(a, b, len(layers)) for a, b, layers in lt.spans(p, 10)] == [(10, 14, 2), (14, 20, 1)]
    assert [(a, b, len(layers)) for a, b, layers in lt.spans(p, 14)] == [(14, 20, 1)]
    stage = lt.TransitionStage(p, p.width, p.height)
    for f in [0, 6, 14, 19]:
        batch = [object()]
        assert stage.compose(f, [], batch) is batch
    assert p.duration_frames == 20


def test_fractional_fps_reads_numbered_handles_from_real_sources(footage):
    p = project(media=footage)
    p.validate()
    before = deepcopy(p)
    guard = gpu_playback._guard(Event(), 25)
    assert p.fps == Fraction(30000, 1001)
    lt.verify_sources(p, guard)
    geometry = live_stream._geometry(p)
    deps = gpu_playback._identities(p, 0, p.duration_frames)
    media, filters = live_stream._checked_sources(p, SimpleNamespace(media_proofs={}), deps, guard, geometry[2])
    stage = lt.TransitionStage(p, p.width, p.height)
    plan, = plan_video_transitions(p)
    for start in (plan.start, plan.cut, plan.end-1):
        begin, end, layers = next(lt.spans(p, start))
        cmd, w, h = gpu_playback.video_command(p, layers, media, begin, end,
                                                geometry=geometry, color_filters=filters)
        assert cmd[1:4] == ['-v', 'error', '-nostdin']
        pairs = np.frombuffer(_ffmpeg(*cmd[4:]), np.uint8).reshape(end-begin, 2, h, w, 4)
        for f, (left, right) in enumerate(pairs, start):
            src_a, src_b = 2 + f, 5 + f - 10
            assert left[40, 60, 0] == pytest.approx((32 + 5*src_a-16)*255/219, abs=2)
            assert right[40, 60, 0] == pytest.approx((54 + 5*src_b-16)*255/219, abs=2)
            batch = stage.compose(f, layers, batch_for(p, f, left, right))
            alpha = (f - plan.start) / (plan.duration - 1)
            assert composite(batch)[40, 60, 0] == pytest.approx(
                (1-alpha)*left[40, 60, 0] + alpha*right[40, 60, 0], abs=1)
    assert p == before


def test_true_frame_count_rejects_missing_tail_despite_inflated_media_duration(footage):
    p = project(media=[replace(m, duration=8., decoded_video_end_num=None,
                               decoded_video_end_den=None) for m in footage])
    p.clips[0].source_in = 18
    assert lt.supports(p)
    with pytest.raises(ValueError, match='missing decoded'):
        lt.verify_sources(p, gpu_playback._guard(Event(), 25))


def test_false_project_color_tags_cannot_admit_an_untagged_file(footage, tmp_path):
    path = tmp_path / 'untagged.mp4'
    _ffmpeg('-f', 'lavfi', '-i', 'color=c=blue:s=160x90:r=30000/1001:d=1',
            '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'ultrafast', path)
    p = project(media=[replace(footage[0], path=str(path)), footage[1]])
    assert lt.supports(p)  # A detached project can only prove its declared structure.
    with pytest.raises(ValueError, match='clock or format'):
        lt.verify_sources(p, gpu_playback._guard(Event(), 20))
    token = Event()
    token.set()
    with pytest.raises(RangePreviewCancelled):
        lt.verify_sources(p, gpu_playback._guard(token, 20))


def test_live_stream_uses_handle_frames_without_extending_the_pcm_mix(footage):
    from test_live_compositor import Composite
    p = project(media=deepcopy(footage))
    gpu = Composite()
    stream = live_stream.Stream(p, 8, gpu)
    stream.run()
    assert not stream.error and stream.produced == 12
    packets = [stream.queue.get_nowait() for _ in range(stream.produced)]
    assert [packet.frame for packet in packets] == list(range(8, 20))
    # The center of this seven-frame dissolve is the original hard cut.
    assert packets[2].frame == 10 and len(gpu.inputs[2]) == 2
    left, right = gpu.inputs[2]
    assert left[40, 60, 0] == pytest.approx((32+5*12-16)*255/219, abs=2)
    assert right[40, 60, 0] == pytest.approx((54+5*5-16)*255/219, abs=2)
    np.testing.assert_allclose(packets[2].pixels[..., :3], .5*left[..., :3]+.5*right[..., :3], atol=1)
    mix = live_stream.compile_audio_mix(p, {m.id: m for m in p.media})
    pcm = _ffmpeg(*mix.inputs, '-filter_complex', mix.graph, '-map', '[aout]', '-f', 's16le', '-')
    assert b''.join(packet.pcm for packet in packets) == pcm[stream.offset*4:]


@pytest.mark.parametrize('case', ['zoom_in', 'zoom_out', 'flash_zoom', 'speed', 'grade', 'mask',
                                   'pose', 'other', 'transfer', 'clock', 'cutout', 'fx', 'beauty'])
def test_unverified_or_unsupported_variants_are_declined(case):
    p = project()
    c = p.clips[0]
    if case in ('zoom_in', 'zoom_out', 'flash_zoom'):
        p.video_transitions[0] = replace(p.video_transitions[0], kind=case)
        # Zoom is admitted only for plain, verified pictures. Reject a
        # second transform on either side instead of approximating the stack.
        p.clips[1].transform.scale = 1.2
    if case == 'speed': c.time_map = ClipTimeMap(2, 22, 2)
    if case == 'grade': c.grade.exposure = .4
    if case == 'mask': c.mask.shape = 'ellipse'
    if case == 'pose': c.transform.x = 10
    if case == 'other': p.clips.append(replace(c, id='extra', track=1))
    if case == 'transfer': p.media[0].color_transfer = 'unknown'
    if case == 'clock': p.media[0].fps_num = 60
    if case == 'cutout': c.effects = [ClipEffect('cut', 'portrait_cutout', .7)]
    if case == 'fx': p.effect_clips = [EffectTrackClip('e', 'blur', 0, 8, 3, [ClipEffect('f', 'blur', 2)])]
    if case == 'beauty': c.beauty.enabled = True; c.beauty.smooth = .5
    assert not lt.supports(p)
    with pytest.raises(ValueError):
        lt.TransitionStage(p, p.width, p.height)


def test_misordered_nonopaque_or_missing_input_never_draws_a_plain_clip():
    p = project()
    stage = lt.TransitionStage(p, p.width, p.height)
    a, b = surfaces(p)
    batch = batch_for(p, 9, a[0], b[0])
    with pytest.raises(ValueError):
        stage.compose(9, p.clips[::-1], batch)
    with pytest.raises(ValueError):
        stage.compose(9, p.clips, batch[:1])
    b[0, 0, 0, 3] = 240
    with pytest.raises(ValueError):
        stage.compose(9, p.clips, batch)
