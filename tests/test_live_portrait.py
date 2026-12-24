"""Validate the playback-only portrait stage against the offline math."""
from copy import deepcopy
from dataclasses import replace
from threading import Event, get_ident

import numpy as np
import pytest

from lumen import beauty, foreground_matting as modnet, live_portrait, matte_refine
from lumen.live_portrait import PortraitStage
from lumen.model import Clip, ClipEffect, EffectTrackClip, Media, Project, RefinedCutout


@pytest.fixture(autouse=True)
def reference_backend(monkeypatch):
    # Always exercise the CPU contract, including on a DirectML test host.
    monkeypatch.setenv('CUTCAT_DISABLE_DML', '1')


def scene(w=96, h=64):
    effect = ClipEffect('cut', 'portrait_cutout', .8)
    clip = Clip('v', 'source', 0, 3, 2, 20, effects=[effect])
    project = Project(width=w, height=h, fps_num=30,
                      media=[Media('source', 'synthetic.mov', 'source', 5, w, h)], clips=[clip])
    return project, clip


def rgba(w=96, h=64):
    y, x = np.mgrid[:h, :w]
    return np.stack([x * 2, 100 + y, x + y, x + 80], axis=-1).astype(np.uint8)


def matte(rgb, *, cancel):
    alpha = np.linspace(0, 1, rgb.shape[1], dtype=np.float32)
    return np.broadcast_to(alpha, rgb.shape[:2])


def test_supports_only_owned_effects_and_respects_input_ownership():
    p, c = scene()
    stage = PortraitStage(p, 96, 64)
    assert stage.supports(c) and live_portrait.supports(c)
    c.effects.append(ClipEffect('other', 'negative', .25))
    assert not stage.supports(c)
    with pytest.raises(ValueError):
        stage.apply(c, 3, rgba(), Event())
    for fx in c.effects:
        fx.enabled = False
    img = rgba()[:, ::-1]
    assert stage.supports(c)
    observed = stage.apply(c, 3, img, Event())
    assert observed.flags.c_contiguous
    np.testing.assert_array_equal(observed, img)
    for bad in (img[..., :3], img.astype(np.float32), img[1:]):
        with pytest.raises(ValueError):
            stage.apply(c, 3, bad, Event())
    for frame in (True, 2, c.end, 3.5):
        with pytest.raises(ValueError):
            stage.apply(c, frame, img, Event())
    stage.close()
    stage.close()
    with pytest.raises(RuntimeError, match='closed'):
        stage.apply(c, 3, img, Event())


def test_refinement_and_despill_match_export_including_half_open_source_brush(monkeypatch):
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', matte)
    p, c = scene()
    brush = matte_refine.make_stroke(c, 2, 4, False, .12, [[.5, .5]])
    data = dict(matte_refine.defaults(), edge=2, softness=1.3, despill=.6, strokes=[brush])
    c.effects = [RefinedCutout('cut', 'portrait_cutout', .8, matte=data)]
    stage = PortraitStage(p, 96, 64)
    before = deepcopy(p)
    src = rgba()
    src.setflags(write=False)
    cancel = Event()
    transform = modnet.portrait_alpha_transform(modnet.cutout_spans(p, c), cancel)
    means = []
    for frame in range(4, 8):
        result = stage.apply(c, frame, src, cancel)
        expected = src[..., :3].astype(np.uint16) * 257
        alpha = transform(expected, frame - c.start)
        np.testing.assert_allclose(result[..., 3], np.rint(alpha / 65535 * src[..., 3]), atol=1)
        expected_rgb = np.rint(expected / 257).astype(np.uint8)
        np.testing.assert_array_equal(result[..., :3], expected_rgb)
        assert np.any(result[..., :3] != src[..., :3])
        means.append(result[32, 48, 3])
    assert means[0] == means[3] > means[1] == means[2]
    assert stage.reused == 3 and stage.inferences == 1
    assert p == before
    np.testing.assert_array_equal(src, rgba())
    stage.close()


def test_fx_only_targets_the_top_visible_clip_and_combines_by_maximum(monkeypatch):
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', matte)
    p, lower = scene()
    upper = replace(lower, id='top', track=1, start=6, duration=3, effects=[])
    p.effect_clips = [EffectTrackClip('fx', 'cutout', 0, 4, 6,
                                      effects=[ClipEffect('adjustment', 'portrait_cutout', .6)])]
    lower.effects[0].amount = .25
    p.clips.append(upper)
    stage = PortraitStage(p, 96, 64)
    image = rgba()
    image[..., 3] = 255
    first = [stage.apply(lower, frame, image, Event())[0, 0, 3] for frame in range(3, 11)]
    assert first == [191, 102, 102, 191, 191, 191, 102, 191]
    assert stage.apply(upper, 6, image, Event())[0, 0, 3] == 102
    p.effect_clips[0].enabled = False
    np.testing.assert_array_equal(stage.apply(upper, 7, image, Event()), image)
    stage.close()


def test_beauty_then_cutout_is_straight_and_tracker_resets_on_seek(monkeypatch):
    p, c = scene()
    c.beauty = beauty.BeautySettings(enabled=True, whiten=.2)
    calls = []
    def style(rgb, settings, *, tracker):
        calls.append(tracker)
        return np.minimum(rgb + np.float32(.1), 1.)
    def segment(rgb, **kw):
        assert rgb[1, 1, 1] > 115
        return np.zeros(rgb.shape[:2], np.float32)
    monkeypatch.setattr(beauty, 'apply_beauty_rgb', style)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', segment)
    stage = PortraitStage(p, 96, 64)
    image = rgba()
    c.effects[0].amount = 1.
    for frame in (3, 4, 10, 9):
        result = stage.apply(c, frame, image, Event())
        assert not result[..., 3].any()
        assert result[1, 1, 1] > 115
    assert calls[0] is calls[1] and calls[1] is not calls[2] and calls[2] is not calls[3]
    stage.close()


def test_real_beauty_preserves_alpha_and_proxy_detail(monkeypatch):
    # Keep the original RGBA ramp and alpha assertions. Its warm area needs
    # an explicit face now that skin colour alone cannot trigger a portrait.
    face = beauty.DetectedFace(0, 51, 4, 116, 124, (85, 45), (133, 45),
                               (109, 68), (93, 96), (125, 96), .99)
    monkeypatch.setattr(beauty, 'detect_faces_rgb_u8', lambda *a, **kw: (face,))
    p, clip = scene(320, 180)
    clip.effects.clear()
    clip.beauty = beauty.BeautySettings(enabled=True, glow=.8, whiten=.5)
    stage = PortraitStage(p, 320, 180)
    image = rgba(320, 180)
    before = image.copy()
    out = stage.apply(clip, 4, image, Event())
    assert out.dtype == np.uint8 and out.shape == image.shape
    np.testing.assert_array_equal(out[..., 3], image[..., 3])
    assert np.mean(np.abs(out[..., :3].astype(int) - image[..., :3])) > 1
    np.testing.assert_array_equal(image, before)
    stage.close()


@pytest.mark.parametrize('failure', ['missing', 'nan', 'shape', 'cancel'])
def test_inference_never_falls_back_to_opaque_or_carries_partial_state(monkeypatch, failure):
    p, c = scene()
    cancel = Event()
    def fail(rgb, **kw):
        if failure == 'missing':
            raise RuntimeError('no model')
        if failure == 'cancel':
            cancel.set()
        if failure == 'shape':
            return np.zeros((1, 1), np.float32)
        return np.full(rgb.shape[:2], np.nan if failure == 'nan' else 1., np.float32)
    stage = PortraitStage(p, 96, 64)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', fail)
    with pytest.raises((ValueError, RuntimeError)):
        stage.apply(c, 3, rgba(), cancel)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', matte)
    assert stage.apply(c, 4, rgba(), Event())[0, 0, 3] == 16
    cancel.set()
    with pytest.raises(RuntimeError, match='cancelled'):
        stage.apply(c, 5, rgba(), cancel)
    stage.close()


def test_flow_reuses_only_consistent_frames_and_resegments_on_a_cut(monkeypatch):
    p, c = scene(160, 120)
    c.effects[0].amount = 1.
    stage = PortraitStage(p, 160, 120)
    calls = []
    def segmentation(rgb, **kwargs):
        calls.append(bool(rgb.mean() >= 128))
        return np.full(rgb.shape[:2], float(calls[-1]), np.float32)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', segmentation)
    dark = np.full((120, 160, 4), 30, np.uint8)
    dark[..., 3] = 255
    slight = dark.copy()
    slight[:, :, :3] += 1
    white = np.full_like(dark, 255)
    assert not stage.apply(c, 4, dark, Event())[:, :, 3].any()
    assert not stage.apply(c, 5, slight, Event())[:, :, 3].any()
    assert stage.propagated == 1
    np.testing.assert_array_equal(stage.apply(c, 6, white, Event()), white)
    np.testing.assert_array_equal(stage.apply(c, 12, white, Event()), white)
    assert calls == [False, True, True]
    stage.close()


def test_one_background_refresh_and_reaping(monkeypatch):
    p, c = scene(160, 120)
    stage = PortraitStage(p, 160, 120)
    c.effects[0].amount = 1.
    workers = []
    owner = get_ident()
    done = Event()
    def segmented(rgb, **kwargs):
        workers.append(get_ident())
        if workers[-1] != owner:
            done.set()
        return matte(rgb, **kwargs)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', segmented)
    try:
        for frame in range(c.start, c.start + 6):
            stage.apply(c, frame, np.full((120, 160, 4), frame + 60, np.uint8), Event())
        assert done.wait(4)
    finally:
        stage.close()
    assert len(workers) == 2 and workers[0] == owner and workers[1] != owner
    assert stage.prefetched == 1 and not stage._history and stage._executor is None


def test_directml_off_switch_prevents_loading_the_optional_runtime(monkeypatch):
    p, c = scene()
    monkeypatch.setattr(live_portrait, '_open_directml', lambda: pytest.fail('DML was disabled'))
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', matte)
    stage = PortraitStage(p, 96, 64)
    assert stage.apply(c, 3, rgba(), Event())[0, 0, 3] == 16
    assert stage.provider == 'OpenCV'
    stage.close()


@pytest.mark.parametrize('case', ['load', 'run', 'layout', 'nan'])
def test_directml_failure_retries_the_same_frame_once_on_cpu(monkeypatch, case):
    p, c = scene()
    attempts = []
    class Session:
        def run(self, outputs, feed):
            if case == 'run':
                raise RuntimeError('Device lost')
            if case == 'layout':
                return [np.zeros((1, 1, 256, 256), np.float32)]
            return [np.full((1, 1, 512, 512), np.nan, np.float32)]
    def create():
        attempts.append('load')
        if case == 'load':
            raise ImportError('No DirectML runtime')
        return Session()
    def cpu(rgb, **kwargs):
        attempts.append('cpu')
        return matte(rgb, **kwargs)
    monkeypatch.setattr(live_portrait, '_open_directml', create)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8', cpu)
    stage = PortraitStage(p, 96, 64)
    stage._use_dml = True
    for frame in (3, 6):
        output = stage.apply(c, frame, rgba(), Event())
        assert stage.provider == 'OpenCV' and output[0, 0, 3] == 16
    assert attempts == ['load', 'cpu', 'cpu']
    stage.close()


def test_directml_tensor_channel_order_alpha_and_mid_run_cancellation(monkeypatch):
    p, c = scene()
    c.effects[0].amount = 1.
    image = np.full((64, 96, 4), [0, 128, 255, 140], np.uint8)
    interrupt = Event()
    class Session:
        def run(self, outputs, feed):
            assert set(feed) == {'input'}
            tensor = feed['input']
            assert tensor.shape == (1, 3, 512, 512) and tensor.flags.c_contiguous
            np.testing.assert_allclose(tensor[0, :, 1, 1], [-1., 1/255, 1.], atol=1e-6)
            interrupt.set()
            return [np.full((1, 1, 512, 512), .25, np.float32)]
    monkeypatch.setattr(live_portrait, '_open_directml', Session)
    monkeypatch.setattr(modnet, 'portrait_matte_rgb_u8',
                        lambda *a, **k: pytest.fail('Unexpected CPU fallback'))
    stage = PortraitStage(p, 96, 64)
    stage._use_dml = True
    output = stage.apply(c, 3, image, Event())
    assert np.all(output[..., 3] == 35) and stage.provider == 'DmlExecutionProvider'
    np.testing.assert_array_equal(output[..., :3], image[..., :3])
    interrupt.clear()
    with pytest.raises(RuntimeError, match='cancelled'):
        stage.apply(c, 6, image, interrupt)
    stage.close()
    assert stage._dml is None


@pytest.mark.parametrize('version, providers', [
    ('0.0.1', ['DmlExecutionProvider']), ('1.24.4', ['CPUExecutionProvider'])])
def test_optional_runtime_is_silent_and_version_and_provider_gated(monkeypatch, version, providers):
    import sys
    from types import SimpleNamespace
    actions = []
    fake = SimpleNamespace(__version__=version,
        disable_telemetry_events=lambda: actions.append('telemetry_off'),
        get_available_providers=lambda: actions.append('check') or providers)
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake)
    with pytest.raises(RuntimeError, match='unavailable'):
        live_portrait._open_directml()
    assert actions[0] == 'telemetry_off'


def _moving_stage(monkeypatch, dx, dy):
    """Use deterministic half-pixel vectors to isolate composition from DIS."""
    import cv2
    class Flow:
        def calc(self, cur, prev, start):
            if start is None:
                start = np.zeros((*cur.shape, 2), dtype=np.float32)
            start += (dx, dy)
            return start
    monkeypatch.setattr(cv2, 'DISOpticalFlow_create', lambda preset: Flow())
    project, _ = scene(160, 120)
    stage = PortraitStage(project, 160, 120)
    stage.continuous = True
    alpha = np.zeros((120, 160), dtype=np.float32)
    alpha[20:90, 50] = 1.
    alpha.setflags(write=False)
    rgb = np.full((120, 160, 3), 75, dtype=np.uint8)
    return stage, live_portrait._Anchor(3, rgb, alpha)


def test_temporal_flow_resamples_original_edge_only_once(monkeypatch):
    stage, anchor = _moving_stage(monkeypatch, -.5, -.5)
    before = anchor.matte.copy()
    try:
        for step in range(1, 7):
            result = stage._motion(anchor, anchor.rgb + step)
            assert result is not None
            if step % 2 == 0:
                expected = np.roll(before, (step//2, step//2), axis=(0,1))
                np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(anchor.matte, before)
        assert anchor.flow_hint is not None
    finally:
        stage.close()


def test_temporal_flow_rejects_gradual_drift_and_local_disocclusion(monkeypatch):
    stage, anchor = _moving_stage(monkeypatch, 0., 0.)
    try:
        assert stage._motion(anchor, anchor.rgb + 3) is not None
        assert stage._motion(anchor, anchor.rgb + 6) is not None
        previous = anchor.flow_hint
        # Each step passes the pairwise test. The reference does not.
        assert stage._motion(anchor, anchor.rgb + 9) is None
        blocked = anchor.rgb + 6
        blocked[44:64, 110:130] = 245
        assert stage._motion(anchor, blocked) is None
        assert anchor.flow_hint is previous
    finally:
        stage.close()


def test_exact_repeat_resets_the_accumulated_displacement(monkeypatch):
    stage, anchor = _moving_stage(monkeypatch, -.5, 0.)
    try:
        assert stage._motion(anchor, anchor.rgb + 1) is not None
        history = live_portrait._History(('clip',), None, 5, anchor)
        assert stage._matte(history, 5, anchor.rgb, Event()) is anchor.matte
        assert anchor.flow_hint is None and anchor.frame == 5
        np.testing.assert_array_equal(stage._motion(anchor, anchor.rgb + 1)[60, 50:52], [.5,.5])
    finally:
        stage.close()


def test_concurrent_tones_track_raw_geometry_but_segment_styled_rgb(monkeypatch):
    project, clip = scene(160, 120)
    clip.beauty = beauty.BeautySettings(enabled=True, whiten=.3)
    clip.effects[0].amount = 1.
    stage = PortraitStage(project,160,120)
    stage.continuous = True
    motion_started, tones_started = Event(), Event()
    observations = []
    owner = get_ident()
    def tones(rgb, settings, tracker):
        if rgb[0,0,0] == 44:
            assert get_ident() != owner
            tones_started.set()
            assert motion_started.wait(2.)
        return rgb + 20
    def motion(anchor, guide):
        assert get_ident() == owner
        assert anchor.guide[0,0,0] == 42 and guide[0,0,0] == 44
        motion_started.set()
        assert tones_started.wait(2.)
        return None  # force a fresh inference on the styled image
    def infer(rgb,cancel):
        observations.append(int(rgb[0,0,0]))
        return np.full(rgb.shape[:2], .5, np.float32)
    monkeypatch.setattr(live_portrait, '_beautify', tones)
    monkeypatch.setattr(stage,'_motion',motion)
    monkeypatch.setattr(stage,'_infer',infer)
    try:
        for frame,tone in ((3,42),(4,44)):
            image = np.full((120,160,4), tone, np.uint8)
            image[...,3] = 180
            output = stage.apply(clip,frame,image,Event())
            assert np.all(output[..., :3] == tone+20)
            assert np.all(output[..., 3] == 90)
            assert np.all(image[..., :3] == tone)
        assert observations == [62,64]
        assert stage._tones is not None
    finally:
        stage.close()
    assert stage._tones is None


@pytest.mark.parametrize('edit',['slim_face','waist_slim','big_eyes'])
def test_shape_edits_still_use_warped_motion_and_segmentation(monkeypatch, edit):
    project,clip = scene(160,120)
    clip.beauty = beauty.BeautySettings(enabled=True, **{edit:.4})
    stage = PortraitStage(project,160,120)
    stage.continuous=True
    monkeypatch.setattr(live_portrait,'_beautify',lambda rgb,*_:rgb+5)
    monkeypatch.setattr(stage,'_infer',lambda rgb,cancel:np.full(rgb.shape[:2],.5,np.float32))
    guides=[]
    def flow(anchor, rgb):
        assert anchor.guide is None
        guides.append((int(anchor.rgb[0,0,0]), int(rgb[0,0,0])))
        return anchor.matte
    monkeypatch.setattr(stage,'_motion',flow)
    try:
        for frame in (3,4):
            stage.apply(clip,frame,np.full((120,160,4),frame,np.uint8),Event())
        assert guides==[(8,9)] and stage._tones is None
    finally:
        stage.close()


def test_matte_edge_has_distinct_compilation_and_no_retained_second_model(monkeypatch):
    p,c=scene()
    shared={}
    calls=[]
    class Session:
        def __init__(self,edge=512):
            self.edge=edge
            calls.append(edge)
        def run(self,outputs,feed):
            assert feed['input'].shape==(1,3,self.edge,self.edge)
            return [np.full((1,1,self.edge,self.edge),.25,np.float32)]
    monkeypatch.setattr(live_portrait,'_open_directml',Session)
    monkeypatch.setattr(modnet,'portrait_matte_rgb_u8',lambda *args,**kw:pytest.fail('CPU fallback'))
    c.effects[0].amount=1.
    for edge in (512,256,256,384,512):
        stage=PortraitStage(p,96,64,session_pool=shared)
        stage._use_dml=True
        stage.matte_edge=edge
        try:
            output=stage.apply(c,3,np.full((64,96,4),120,np.uint8),Event())
            assert np.all(output[...,3]==30)
            assert shared['modnet'].edge==edge
            assert sum(isinstance(s,Session) for s in shared.values())==1
        finally:
            stage.close()
    assert calls==[512,256,384,512]
    assert set(shared)=={'modnet'}


def test_local_skin_and_tone_share_one_detection_and_keep_detail_on_guide(monkeypatch):
    from lumen import beauty
    from test_beauty_independent_geometry import face
    from dataclasses import replace
    rng = np.random.default_rng(116)
    rgb = np.clip(rng.normal([168,129,107],8,(512,288,3)),0,255).astype(np.uint8)
    rgb[143:149,110:116]=[248,220,182]
    calls=[]
    def detect(image,**kwargs):
        calls.append(image.shape)
        return (face(142),)
    monkeypatch.setattr(beauty,'detect_faces_rgb_u8',detect)
    setting=beauty.BeautySettings(enabled=True,oil_control=.7,pore_refine=.45,whiten=.2,even_tone=.18)
    original=setting.to_dict()
    tracker=beauty.FaceTrackSmoother()
    result=live_portrait._beautify(rgb,setting,tracker)
    assert calls==[rgb.shape] and tracker.current_faces==(face(142),)
    assert setting.to_dict()==original and result.dtype==np.uint8
    assert np.any(result!=rgb)
    reference=beauty.apply_beauty_rgb(rgb.astype(np.float32)/255.,setting,faces=(face(142),))
    assert np.mean(np.abs(result.astype(float)-reference*255))<5
    local=live_portrait._beautify(rgb,replace(setting,whiten=0.,even_tone=0.),beauty.FaceTrackSmoother())
    assert np.any(local!=result) and np.any(local!=rgb)


def test_local_skin_with_smooth_shares_one_detection_and_matches_reference(monkeypatch):
    from lumen import beauty
    from test_beauty_independent_geometry import face
    rng = np.random.default_rng(117)
    rgb = np.clip(rng.normal([168,129,107],8,(512,288,3)),0,255).astype(np.uint8)
    rgb[143:149,110:116]=[248,220,182]
    calls=[]
    def detect(image,**kwargs):
        calls.append((image.shape, kwargs.get('max_side')))
        return (face(142),)
    monkeypatch.setattr(beauty,'detect_faces_rgb_u8',detect)
    setting=beauty.BeautySettings(enabled=True,smooth=.45,oil_control=.7,pore_refine=.45,whiten=.2,even_tone=.18)
    tracker=beauty.FaceTrackSmoother()
    result=live_portrait._beautify(rgb,setting,tracker)
    assert calls==[(rgb.shape, 256)] and tracker.current_faces==(face(142),)
    reference=beauty.apply_beauty_rgb(rgb.astype(np.float32)/255.,setting,faces=(face(142),))
    assert np.mean(np.abs(result.astype(float)-reference*255))<5


def test_windows_opencv_thread_cap_is_applied_before_workers_and_never_raises_existing_limit(monkeypatch):
    import sys
    from types import SimpleNamespace
    from lumen import main
    recorded=[]
    monkeypatch.setattr(main.sys,'platform','win32')
    monkeypatch.setattr(main.os,'cpu_count',lambda:16)
    backend=SimpleNamespace(getNumThreads=lambda:16,setNumThreads=recorded.append)
    monkeypatch.setitem(sys.modules,'cv2',backend)
    main.configure_vision_workers()
    assert recorded==[4]
    backend.getNumThreads=lambda:2
    main.configure_vision_workers()
    backend.getNumThreads=lambda:8
    monkeypatch.setattr(main.os,'cpu_count',lambda:8)
    main.configure_vision_workers()
    assert recorded==[4]
