"""Measured portrait precision on procedural pixels with known landmarks."""
from dataclasses import replace
import math

import numpy as np
import pytest

from lumen import beauty as b
from lumen.face_detect import DetectedFace, FaceTrackSmoother


FACE = DetectedFace(0, 430, 48, 160, 112, (472, 85), (544, 85), (510, 107),
                    (492, 132), (528, 132), .99)
NATURAL = b.BeautySettings(**b.WINK_BEAUTY_PRESETS['natural_clear'])
SKIN = np.array([.68, .48, .36], dtype=np.float32)
CHEEK = np.s_[101:120, 467:487, 0]


def ramp():
    src = np.broadcast_to(np.linspace(0, 1, 1024, dtype=np.float32)[None, :, None],
                          (192, 1024, 3)).copy()
    src[48:160, 430:590] = SKIN
    return src


def noisy():
    src = ramp()
    src[48:160, 430:590] += np.random.default_rng(562).normal(0, .023, (112, 160, 1))
    return src


@pytest.mark.parametrize('amount', [0., .0001, .4, 1.])
def test_log_ramp_is_bit_exact_and_tiny_even_tone_has_no_step(amount):
    src = ramp()
    src.flags.writeable = False
    out = b.apply_beauty_rgb(src, b.BeautySettings(enabled=True, even_tone=amount), faces=(FACE,))
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert np.unique(out[0, :, 0]).size == 1024
    background = np.ones(src.shape[:2], bool)
    background[48:160, 430:590] = False
    np.testing.assert_array_equal(out[background], src[background])
    change = abs(out - src)
    if amount:
        assert .002 * amount < change[CHEEK].mean() < .12 * amount
        assert change.max() < .20 * amount
    else:
        np.testing.assert_array_equal(out, src)


@pytest.mark.parametrize('name', ['smooth', 'even_tone', 'natural_clear', 'repair'])
def test_occluders_and_warm_clothing_are_never_global_retouch_targets(name):
    src = noisy()
    # A warm collar, hair along the forehead, glasses and a cool occluding prop.
    src[160:] = SKIN
    src[48:69, 430:590] = [.055, .042, .032]
    src[99:125, 519:527] = [.07, .68, .72]
    src[101:115, 488:495] = [.93, .93, .93]
    src[109:112, 474:477] -= .075
    keep = np.ones(src.shape[:2], bool)
    keep[69:160, 430:590] = False
    keep[99:125, 519:527] = keep[101:115, 488:495] = True
    if name == 'natural_clear':
        settings = NATURAL
    elif name == 'repair':
        settings = b.BeautySettings(enabled=True, blemish_repair=.82, pore_refine=.5)
    else:
        settings = b.BeautySettings(enabled=True, **{name: .48})
        for x, y in (FACE.right_eye, FACE.left_eye, (510, 132)):
            keep[y-2:y+3, x-2:x+3] = True
    original = src.copy()
    out = b.apply_beauty_rgb(src, settings, faces=(FACE,))
    np.testing.assert_array_equal(src, original)
    np.testing.assert_array_equal(out[keep], src[keep])
    assert np.max(abs(out[CHEEK] - src[CHEEK])) > .001
    np.testing.assert_array_equal(b.apply_beauty_rgb(
        src, replace(settings, master_strength=0.), faces=(FACE,)), src)


@pytest.mark.parametrize('opencv', [True, False])
def test_smooth_flat_skin_retains_sub_byte_steps_and_moderates_pores(monkeypatch, opencv):
    if not opencv:
        monkeypatch.setattr(b, '_get_cv2', lambda: None)
    cfg = b.BeautySettings(enabled=True, smooth=.60)
    # Every channel fits within a single 8-bit bin over four consecutive steps.
    patch = np.array([174, 122, 92], np.float32) / 255
    samples = []
    for tick in range(4):
        src = ramp()
        src[48:160, 430:590] = patch + np.float32((tick + .25) / 1024)
        result = b.apply_beauty_rgb(src, cfg, faces=(FACE,))
        samples.append(result[110, 477])
        np.testing.assert_allclose(result[110, 477], src[110, 477], atol=2e-6, rtol=0)
    np.testing.assert_allclose(np.diff(samples, axis=0), 1 / 1024, atol=2e-6, rtol=0)
    src = noisy()
    out = b.apply_beauty_rgb(src, cfg, faces=(FACE,))
    ratio = out[CHEEK].std() / src[CHEEK].std()
    assert .25 < ratio < .88
    assert np.corrcoef(src[CHEEK].ravel(), out[CHEEK].ravel())[0, 1] > .85
    np.testing.assert_array_equal(out[:48], src[:48])


def test_bilateral_uses_normalized_floats_at_both_scales(monkeypatch):
    cv2 = pytest.importorskip('cv2')
    original = cv2.bilateralFilter
    calls = []

    def audit(image, diameter, color, space):
        calls.append((image.dtype, diameter, color))
        return original(image, diameter, color, space)

    monkeypatch.setattr(cv2, 'bilateralFilter', audit)
    b.apply_beauty_rgb(noisy(), b.BeautySettings(enabled=True, smooth=.5), faces=(FACE,))
    assert [d for _, d, _ in calls] == [5, 9]
    assert all(dtype == np.float32 and 0 < sigma < 1 for dtype, _, sigma in calls)


def pose(x, roll, yaw, index=0):
    def point(u, v):
        return (x + math.cos(roll)*u - math.sin(roll)*v, 100 + math.sin(roll)*u + math.cos(roll)*v)
    return DetectedFace(index, x-60, 32, 120, 136, point(-25, -18), point(25, -18),
                        point(yaw, 3), point(-15 + yaw/2, 34), point(15 + yaw/2, 34), .97)


@pytest.mark.parametrize('single', [True, False])
def test_motion_turn_occlusion_and_detection_loss_do_not_paint_a_stale_face(single):
    cfg = replace(NATURAL, target_face_index=0 if single else -1)
    tracker = FaceTrackSmoother()
    src = np.full((200, 440, 3), SKIN, np.float32)
    src[:, 165:174] = [.01, .08, .92]
    other = pose(317, 0, 0, 1)
    y, x = np.mgrid[:200, :440]
    for cx, roll, yaw in [(92, 0, 0), (115, .16, 10), (139, -.21, -13), (170, -.3, -14)]:
        target = pose(cx, roll, yaw)
        result = b.apply_beauty_rgb(src, cfg, faces=(target, other), tracker=tracker)
        keep = (x < cx-60) | (x >= cx+60) | (y < 32) | (y >= 168)
        if not single:
            keep[:, 257:377] = False
            assert abs(result[106, 317] - src[106, 317]).max() > .005
        keep[:, 165:174] = True
        np.testing.assert_array_equal(result[keep], src[keep])
        assert abs(result[97:114, cx-20:cx+20] - src[97:114, cx-20:cx+20]).max() > .005
    for _ in range(5):
        np.testing.assert_array_equal(b.apply_beauty_rgb(src, cfg, faces=(), tracker=tracker), src)
    if single:
        np.testing.assert_array_equal(b.apply_beauty_rgb(src, cfg, faces=(other,)), src)


def test_live_guide_edges_protection_and_loss(monkeypatch):
    from lumen.live_portrait import _beautify
    src = np.rint(noisy() * 255).astype(np.uint8)
    src[110:119, 516:531] = [0, 225, 170]
    src[160:] = [174, 122, 92]
    track = FaceTrackSmoother()
    monkeypatch.setattr(b, 'detect_faces_rgb_u8',
                        lambda image, **kw: (FACE.scaled(image.shape[1]/1024, image.shape[0]/192),))
    out = _beautify(src, NATURAL, track)
    assert np.max(abs(out[CHEEK].astype(int) - src[CHEEK])) > 2
    np.testing.assert_array_equal(out[110:119, 516:531], src[110:119, 516:531])
    np.testing.assert_array_equal(out[160:], src[160:])
    monkeypatch.setattr(b, 'detect_faces_rgb_u8', lambda *a, **kw: ())
    np.testing.assert_array_equal(_beautify(src, NATURAL, track), src)


def test_explicit_empty_and_implicit_neutral_landscape():
    src = ramp()
    np.testing.assert_array_equal(b.apply_beauty_rgb(src, NATURAL, faces=()), src)
    src[:] = src[:1]
    np.testing.assert_array_equal(b.apply_beauty_rgb(src, NATURAL), src)


@pytest.mark.parametrize('patch', [np.s_[80:260, 128:328], np.s_[218:, 48:464], np.s_[:, :]])
def test_actual_detector_no_faces_warm_wall_or_collar_is_not_a_portrait(patch):
    from lumen.live_portrait import _beautify
    src = np.full((288, 512, 3), (.2, .25, .3), np.float32)
    src[patch] = SKIN
    rgb = (src * 255).astype(np.uint8)
    assert b.detect_faces_rgb_u8(rgb, score_threshold=.42, max_side=640) == ()
    for settings in (NATURAL, replace(NATURAL, slim_face=.6)):
        np.testing.assert_array_equal(b.apply_beauty_rgb(src, settings), src)
        np.testing.assert_array_equal(_beautify(rgb, settings, FaceTrackSmoother()), rgb)


@pytest.mark.parametrize('loss', ['partial', 'long'])
def test_newcomer_does_not_inherit_a_vacated_slot(loss):
    frame = np.full((200, 512, 3), SKIN, np.float32)
    a, b1, c = pose(76, 0, 0), pose(254, 0, 0, 1), pose(432, 0, 0, 1)
    track = FaceTrackSmoother(hold_frames=3)
    cfg = replace(NATURAL, target_face_index=0)

    def edit(*faces):
        return b.apply_beauty_rgb(frame, cfg, faces=faces, tracker=track)

    initial = edit(a, b1)
    assert np.abs(initial[:, :120] - frame[:, :120]).max() > .01
    other = replace(b1, index=0)
    if loss == 'partial':
        np.testing.assert_array_equal(edit(other), frame)
        np.testing.assert_array_equal(edit(other, c), frame)
        np.testing.assert_array_equal(edit(a, b1), initial)
    else:
        for _ in range(5):
            np.testing.assert_array_equal(edit(), frame)
        np.testing.assert_array_equal(edit(other), frame)


def test_eye_detail_is_independent_of_skin_color():
    src = ramp()
    for x, y in (FACE.right_eye, FACE.left_eye):
        src[y-4:y+5, x-7:x+8] = [.75, .75, .75]
        src[y-3:y+4, x-3:x+4] = [.1, .08, .08]
    out = b.apply_beauty_rgb(src, b.BeautySettings(enabled=True, bright_eyes=.8), faces=(FACE,))
    for x, y in (FACE.right_eye, FACE.left_eye):
        assert out[y, x, 0] < src[y, x, 0]
        assert out[y, x+5, 0] > src[y, x+5, 0]
    np.testing.assert_array_equal(out[:48], src[:48])


@pytest.mark.parametrize('control', ['lip_tint', 'whiten_teeth', 'eyebrow', 'eyeliner',
                                     'eyeshadow', 'eyelash', 'eye_pupil', 'bright_eyes'])
def test_fast_motion_never_paints_lagging_features_outside_observed_box(control):
    cfg = b.BeautySettings(enabled=True, **{control: .6})
    track = FaceTrackSmoother()
    src = np.full((200, 380, 3), (.38, .47, .61), np.float32)
    b.apply_beauty_rgb(src, cfg, faces=(pose(76, 0, 0),), tracker=track)
    src[32:168, 146:266] = SKIN
    out = b.apply_beauty_rgb(src, cfg, faces=(pose(206, 0, 0),), tracker=track)
    np.testing.assert_array_equal(out[:, :146], src[:, :146])


@pytest.mark.parametrize('event', ['gap', 'long_gap', 'strength', 'repeat', 'bypass'])
def test_live_single_target_does_not_switch_to_remaining_person(monkeypatch, event):
    from threading import Event
    from lumen.live_portrait import PortraitStage
    from lumen.model import Clip, Media, Project

    cfg = replace(NATURAL, target_face_index=0)
    clip = Clip('v', 'source', 0, 0, 0, 16, beauty=cfg)
    project = Project(width=512, height=200, fps_num=30, clips=[clip],
                      media=[Media('source', 'synthetic.mov', 'source', 2, 512, 200)])
    frame = np.full((200, 512, 4), [173, 122, 92, 241], np.uint8)
    first, other = pose(76, 0, 0), pose(328, 0, 0, 1)
    detections = (first, other)
    monkeypatch.setattr(b, 'detect_faces_rgb_u8', lambda *a, **kw: detections)
    stage = PortraitStage(project, 512, 200)
    try:
        out = stage.apply(clip, 0, frame, Event())
        assert np.any(out[:, :120] != frame[:, :120])
        np.testing.assert_array_equal(out[:, 210:], frame[:, 210:])
        detections = (replace(other, index=0),)
        if event == 'bypass':
            clip.beauty = replace(cfg, master_strength=0.)
            np.testing.assert_array_equal(stage.apply(clip, 1, frame, Event()), frame)
            clip.beauty = cfg
        if event == 'strength':
            clip.beauty = replace(cfg, smooth=.23)
        second = dict(gap=2, long_gap=11, strength=1, repeat=0, bypass=2)[event]
        np.testing.assert_array_equal(stage.apply(clip, second, frame, Event()), frame)
        if event != 'long_gap':
            detections = (first, other)
            resumed = stage.apply(clip, second+1, frame, Event())
            assert np.any(resumed[:, :120] != frame[:, :120])
            np.testing.assert_array_equal(resumed[:, 210:], frame[:, 210:])
    finally:
        stage.close()


@pytest.mark.parametrize('parameter', ['glow', 'blemish_repair'])
def test_smoothing_resolution_does_not_jump_at_near_zero(parameter):
    image = np.full((720, 1280, 3), SKIN, np.float32)
    image += np.random.default_rng(732).normal(0, .02, image.shape[:2]+(1,)).astype('f')
    face = pose(256, 0, 0).scaled(2.5, 2.5)
    cfg = b.BeautySettings(enabled=True, smooth=.6)
    baseline = b.apply_beauty_rgb(image, cfg, faces=(face,))
    updated = b.apply_beauty_rgb(image, replace(cfg, **{parameter: 1.e-8}), faces=(face,))
    assert np.max(abs(baseline - image)) > .01
    np.testing.assert_allclose(updated, baseline, rtol=0, atol=1.2e-7)


@pytest.mark.parametrize('effects', [dict(slim_face=.8, small_face=.5, big_eyes=.4),
                                     dict(smooth=.5, even_tone=.4, bright_eyes=.5),
                                     dict(nose_bridge=.7, nose_mountain=.5, glow=.3)])
def test_nearby_unselected_person_keeps_own_overlap(effects):
    frame = np.full((200, 440, 3), SKIN, np.float32)
    frame += np.random.default_rng(11).normal(0, .04, frame.shape[:2]+(1,)).astype('f')
    selected, other = pose(142, 0, 0), pose(215, .15, -5, 1)
    cfg = b.BeautySettings(enabled=True, target_face_index=0, **effects)
    out = b.apply_beauty_rgb(frame, cfg, faces=(selected, other))
    assert np.max(abs(out[58:151, 92:151] - frame[58:151, 92:151])) > .005
    np.testing.assert_array_equal(out[32:168, 155:275], frame[32:168, 155:275])
