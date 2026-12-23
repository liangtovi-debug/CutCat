"""Directional, spatial and temporal checks for the fine portrait controls."""
from dataclasses import replace
import math

import numpy as np
import pytest

from lumen.beauty import BeautySettings, apply_beauty_rgb
from lumen.face_detect import DetectedFace, FaceTrackSmoother


def face(x=150, index=0, angle=0.):
    def point(u, v):
        return (x + math.cos(angle)*u - math.sin(angle)*v,
                160 + math.sin(angle)*u + math.cos(angle)*v)
    return DetectedFace(index, x-67, 80, 134, 160, point(-28, -20), point(28, -20),
                        point(0, 12), point(-21, 39), point(21, 39), .97)


@pytest.fixture(scope='module')
def source():
    # Red and green encode source coordinates, blue stays constant. Measuring
    # the change in these channels recovers the actual inverse displacement.
    y, x = np.mgrid[:320, :560].astype(np.float32)
    return np.stack((x/560, y/320, np.full_like(x, .35)), axis=-1)


def render(src, people=None, tracker=None, **params):
    return apply_beauty_rgb(src, BeautySettings(enabled=True, **params),
                            faces=(face(),) if people is None else people, tracker=tracker)


def displacement(src, **params):
    delta = render(src, **params) - src
    assert np.isfinite(delta).all()
    assert np.max(np.abs(delta[..., 2])) < 2e-6
    return delta[..., :2] * [560, 320]


def test_aperture_length_and_spacing_follow_different_axes(source):
    height = displacement(source, eye_height=1.)
    length = displacement(source, eye_length=1.)
    spacing = displacement(source, eye_distance=1.)
    assert np.max(np.abs(height[..., 0])) < .001
    assert np.max(np.abs(length[..., 1])) < .001
    assert height[134, 122, 1] > .7 and height[146, 122, 1] < -.7
    assert length[140, 112, 0] > .9 and length[140, 132, 0] < -.9
    assert spacing[140, 122, 0] > 2 and spacing[140, 178, 0] < -2
    assert np.max(np.abs(spacing[175:])) < .001
    assert np.max(np.abs(displacement(source, big_eyes=.9, eye_distance=1.)
                         - displacement(source, big_eyes=.9))) > 2.


def test_roll_rotates_eye_spacing_with_the_subject(source):
    subject = face(angle=.46)
    delta = (render(source, (subject,), eye_distance=1.) - source)[..., :2] * [560, 320]
    x, y = np.rint(subject.right_eye).astype(int)
    direction = np.array([math.cos(.46), math.sin(.46)])
    assert delta[y, x] @ direction > 2.
    assert abs(delta[y, x] @ [-direction[1], direction[0]]) < .16


def test_mouth_geometry_is_not_a_color_tint(source):
    width = displacement(source, mouth_width=1.)
    plump = displacement(source, lip_plump=1.)
    assert width[199, 129, 0] > 1. and width[199, 171, 0] < -1.
    assert plump[193, 150, 1] > .7 and plump[205, 150, 1] < -.7
    assert np.max(np.abs(width[..., 1])) < .001
    assert np.max(np.abs(plump[..., 0])) < .001
    assert np.max(np.abs(width[:170])) == 0.


def test_crown_and_brows_are_local_upward_lifts(source):
    hair = displacement(source, hair_volume=1.)
    brow = displacement(source, brow_high=1.)
    assert hair[72, 150, 1] > 7.
    assert np.max(np.abs(hair[130:])) == 0.
    assert brow[126, 122, 1] > 2.5
    assert np.max(np.abs(brow[:102])) == 0.
    assert np.max(np.abs(brow[150:])) == 0.


def test_nose_root_bridge_and_tip_are_spatially_distinct(source):
    bridge = render(source, nose_bridge=1.) - source
    root = render(source, nose_mountain=1.) - source
    assert root[142, 150].mean() > .045 and bridge[142, 150].max() == 0.
    assert bridge[162, 150].mean() > .045 and root[162, 150].max() == 0.
    assert bridge[162, 158].mean() < 0.
    assert np.max(np.abs(bridge[:, :130])) == np.max(np.abs(root[:, :130])) == 0.
    tip = displacement(source, nose_shrink=1.)
    assert tip[172, 142, 0] < -.5 and tip[172, 158, 0] > .5
    assert tip[166, 150, 1] < -.35 and tip[178, 150, 1] > .35


@pytest.mark.parametrize('a,b', [
    ('eye_distance','big_eyes'), ('eye_length','big_eyes'), ('eye_height','big_eyes'),
    ('brow_high','bright_eyes'), ('nose_shrink','slim_nose'), ('nose_mountain','contour'),
    ('nose_bridge','contour'), ('mouth_width','lip_tint'), ('lip_plump','lip_tint'),
    ('hair_volume','relight'), ('rouge','rosy'), ('eyelash','bright_eyes'), ('eye_pupil','bright_eyes'),
])
def test_independent_details_do_not_disappear_at_full_strength(a, b):
    rgb = np.random.default_rng(72).uniform(.25,.8,(320,320,3)).astype(np.float32)
    stacked = render(rgb, **{a:1., b:1.})
    baseline = render(rgb, **{b:1.})
    assert np.max(np.abs(stacked - baseline)) > .005
    assert np.array_equal(render(rgb, **{a:1.}, master_strength=0.), rgb)


def test_tracking_keeps_geometry_on_the_same_subject_during_partial_misses(source):
    tracker = FaceTrackSmoother(alpha=.6, hold_frames=2)
    a, b = face(), face(425, 1)
    params = dict(eye_distance=1., mouth_width=.8, brow_high=.8, hair_volume=.7,
                  nose_bridge=.6, target_face_index=0)
    first = render(source, (a,b), tracker, **params)
    assert np.array_equal(first[:, 290:], source[:, 290:])
    assert not np.array_equal(first[:, :290], source[:, :290])
    for people in ((replace(b, index=0), replace(a, index=1)), (), (a,b)):
        assert np.array_equal(render(source, people, tracker, **params), first)
    assert np.array_equal(render(source, (replace(b, index=0),), tracker, **params), source)
    assert np.array_equal(render(source, (), None, **params), source)


def test_temporal_smoothing_and_coasting_are_bounded(source):
    tracker = FaceTrackSmoother(alpha=.5, hold_frames=2)
    params = dict(eye_length=1., hair_volume=.6, lip_plump=1., target_face_index=0)
    render(source, (face(150),), tracker, **params)
    moved = render(source, (face(162),), tracker, **params)
    assert np.array_equal(moved, render(source, (face(156),), **params))
    for _ in range(2):
        assert np.array_equal(render(source, (), tracker, **params), moved)
    assert np.array_equal(render(source, (), tracker, **params), source)


def test_explicit_empty_detection_does_not_warp_the_background(source):
    assert np.array_equal(source, render(source, (), eye_height=1., hair_volume=1.))
