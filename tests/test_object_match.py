"""Independent, uncompressed RGB oracles for the selected-object tracker."""
import json
from threading import Event

import cv2
import numpy as np
import pytest

from lumen.object_tracking import track_arbitrary_region


W, H = 320, 180
SIZES = (40, 44, 48, 54, 60, 66, 72, 80)


def _texture(w=40, h=40, seed=1846):
    return np.random.default_rng(seed).integers(26, 227, (h, w), np.uint8)


def _frame(tile, x, y, w, h, *, duplicate=None, seed=124):
    plane = np.random.default_rng(seed).integers(8, 49, (H, W), np.uint8)
    if tile is not None:
        for cx in ([x] if duplicate is None else [x, duplicate]):
            left, top = cx - w // 2, y - h // 2
            assert 0 <= left <= W - w and 0 <= top <= H - h
            plane[top:top+h, left:left+w] = cv2.resize(tile, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.repeat(plane[:, :, None], 3, axis=2)


def _box(x, y, w, h):
    return (x/W, y/H, w/W, h/H)


def _coordinates(p):
    return (p.cx*W, p.cy*H, p.w*W, p.h*H)


def _trace(points, lost):
    print(json.dumps(dict(lost=lost, xywh_score=[
        [p.frame, *map(lambda x: round(x, 5), _coordinates(p)), round(p.confidence, 6)]
        for p in points])))


def _matches(points, expected, tolerance=.01):
    assert [p.frame for p in points] == list(range(len(expected)))
    assert all(.45 <= p.confidence <= 1 for p in points)
    assert all(p.reliable for p in points)
    np.testing.assert_allclose([_coordinates(p) for p in points], expected, rtol=0, atol=tolerance)


def test_doubling_moving_texture_follows_center_and_scale():
    tile = _texture()
    truth = [(110+3*i, 92, size, size) for i, size in enumerate(SIZES)]
    frames = [_frame(tile, *p) for p in truth]
    points, lost = track_arbitrary_region(iter(frames), _box(*truth[0]))
    _trace(points, lost)
    assert lost == 0
    _matches(points, truth)


def test_interrupted_matches_hold_and_count_all_losses_including_reacquisition():
    hidden = {2, 3, 7}
    tile = _texture()
    truth = [(82+7*i, 62+3*i, 40, 40) for i in range(12)]
    frames = [_frame(None if i in hidden else tile, *p, seed=i) for i, p in enumerate(truth)]
    points, lost = track_arbitrary_region(frames, _box(*truth[0]))
    _trace(points, lost)
    assert lost == len(hidden)
    assert [p.frame for p in points] == list(range(len(truth)))
    assert {p.frame for p in points if not p.reliable} == hidden
    for i, point in enumerate(points):
        if i in hidden:
            assert 0 <= point.confidence < .45
            assert _coordinates(point) == _coordinates(points[i-1])
        else:
            assert .45 <= point.confidence <= 1
            np.testing.assert_allclose(_coordinates(point), truth[i], atol=.01)


def test_two_indistinguishable_candidates_do_not_switch_target():
    tile = _texture(24, 24)
    frames = [_frame(tile, 112, 64, 24, 24),
              _frame(tile, 96, 64, 24, 24, duplicate=128),
              _frame(tile, 114, 66, 24, 24)]
    points, lost = track_arbitrary_region(frames, _box(112, 64, 24, 24))
    _trace(points, lost)
    assert lost == 1 and not points[1].reliable
    assert _coordinates(points[1]) == _coordinates(points[0])
    assert points[1].confidence < .45 and points[2].reliable
    np.testing.assert_allclose(_coordinates(points[2]), (114, 66, 24, 24), atol=.01)


@pytest.mark.parametrize('flip', [False, True])
def test_rectangular_scale_reversal_at_edges(flip):
    tile = _texture(48, 32)
    widths = [48, 54, 60, 66, 72, 66, 60, 54, 48, 42, 36, 30, 24]
    truth = []
    for i, w in enumerate(widths):
        x, y = w//2+7*i, w//3+2*i
        truth.append((W-x if flip else x, H-y if flip else y, w, w*2//3))
    frames = [_frame(tile, *p, seed=i) for i, p in enumerate(truth)]
    points, lost = track_arbitrary_region(frames, _box(*truth[0]))
    _trace(points, lost)
    assert lost == 0
    _matches(points, truth)


def test_pre_cancel_before_first_decode():
    cancel = Event()
    cancel.set()

    def deferred():
        pytest.fail('cancelled work must not consume the source')
        yield

    with pytest.raises(InterruptedError):
        track_arbitrary_region(deferred(), _box(96, 64, 24, 24), cancel=cancel)


@pytest.mark.parametrize('box', [(-.1, .5, .1, .1), (.5, .5, .0, .2),
                                 (.95, .5, .2, .2), (.5, float('nan'), .2, .2)])
def test_invalid_or_clipped_initial_box_rejected(box):
    frame = np.repeat(_texture(W, H)[:, :, None], 3, axis=2)
    with pytest.raises(ValueError):
        track_arbitrary_region([frame], box)


def test_flat_target_refused():
    with pytest.raises(ValueError, match='texture'):
        track_arbitrary_region([np.full((H, W, 3), 98, dtype=np.uint8)], _box(35, 35, 40, 40))


def test_partial_occlusion_does_not_pollute_anchor_or_velocity():
    tile = _texture()
    partial = _frame(tile, 113, 92, 44, 44)
    partial[70:92, 91:113] = 100  # correlation over the whole remains high
    frames = [_frame(tile, 110, 92, 40, 40), partial, _frame(tile, 117, 92, 48, 48)]
    points, lost = track_arbitrary_region(frames, _box(110, 92, 40, 40))
    _trace(points, lost)
    assert lost == 1
    assert not points[1].reliable and _coordinates(points[1]) == _coordinates(points[0])
    assert points[2].reliable
    np.testing.assert_allclose(_coordinates(points[2]), (117, 92, 48, 48), atol=.01)


@pytest.mark.parametrize('size', [96, 108, 120])
def test_large_object_competing_sizes_must_be_checked_at_native_resolution(size):
    tile = _texture(120, 120)
    first = _frame(tile, 160, 90, 120, 120)
    duplicate = _frame(tile, 99, 90, 120, 120)
    duplicate[90-size//2:90+size//2, 161:161+size] = cv2.resize(tile, (size, size))[:, :, None]
    final = _frame(tile, 164, 90, 124, 124)
    points, lost = track_arbitrary_region([first, duplicate, final], _box(160, 90, 120, 120))
    _trace(points, lost)
    assert lost == 1
    assert not points[1].reliable and _coordinates(points[1]) == _coordinates(points[0])
    assert points[2].reliable
    np.testing.assert_allclose(_coordinates(points[2]), (164, 90, 124, 124), atol=.01)


def test_large_odd_box_with_contrast_change_and_noise():
    tile = _texture(189, 105)
    truth, frames = [], []
    for i, width in enumerate((189, 207, 225, 243, 261, 243)):
        height = width * 5 // 9
        x, y = 122 + 5*i, 92
        truth.append((x+.5, y+.5, width, height))
        frame = _frame(tile, x, y, width, height, seed=i)
        if i:
            noise = np.random.default_rng(i).normal(0, 3, frame.shape)
            frame = np.clip(frame*.8 + 17 + noise, 0, 255).astype(np.uint8)
        frame.setflags(write=False)
        frames.append(frame)
    points, lost = track_arbitrary_region(frames, _box(*truth[0]))
    _trace(points, lost)
    assert lost == 0
    _matches(points, truth)


def test_cancellation_during_decode_stops_consumption():
    cancel = Event()

    def frames():
        yield _frame(_texture(), 113, 92, 40, 40)
        cancel.set()
        yield _frame(_texture(), 116, 92, 40, 40)
        pytest.fail('cancelled work must not advance again')

    with pytest.raises(InterruptedError):
        track_arbitrary_region(frames(), _box(113, 92, 40, 40), cancel=cancel)


@pytest.mark.parametrize('threshold', [-.1, 0, True, float('nan'), 1.01])
def test_confidence_out_of_range_rejected(threshold):
    with pytest.raises(ValueError, match='confidence'):
        track_arbitrary_region([], _box(113, 92, 40, 40), min_confidence=threshold)


def test_inconsistent_decoded_frame_refused():
    first = _frame(_texture(), 113, 92, 40, 40)
    for second in (first[:, :, 0], first[:-1], first.astype(np.float32)):
        with pytest.raises(ValueError, match='RGB'):
            track_arbitrary_region([first, second], _box(113, 92, 40, 40))


def test_subsampled_shrinking_and_expanding_patch_still_verified_at_native_size():
    tile = _texture(800, 430, 52)
    truth = []
    frames = []
    for index, width in enumerate([800, 831, 859, 881, 893, 863]):
        height = round(width*430/800)
        x, y = 480 + 5*index - width//2, 260 + 3*index - height//2
        frame = np.full((540, 960, 3), 12, np.uint8)
        frame[y:y+height, x:x+width] = cv2.resize(tile, (width, height))[:, :, None]
        truth.append((x+width/2, y+height/2, width, height))
        frames.append(frame)
    factors = [960, 540, 960, 540]
    points, lost = track_arbitrary_region(frames, tuple(np.array(truth[0])/factors))
    assert lost == 0 and all(p.reliable for p in points)
    actual = np.array([(p.cx, p.cy, p.w, p.h) for p in points]) * factors
    np.testing.assert_allclose(actual, truth, rtol=0, atol=.01)


def test_when_target_shrinks_below_supported_size_do_not_follow_background_noise():
    rng = np.random.default_rng(34873)
    tile = rng.integers(8, 234, (8, 12), np.uint8)
    frames = []
    for index, (w, h) in enumerate(((12, 8), (13, 9), (14, 9), (11, 7), (14, 9))):
        x, y = 186 - w//2 + 3*index, 142 - h//2 + 5*index
        frame = rng.integers(8, 41, (288, 480), np.uint8)
        frame[y:y+h, x:x+w] = cv2.resize(tile, (w, h))
        frames.append(np.repeat(frame[:, :, None], 3, axis=2))
    points, lost = track_arbitrary_region(frames, (186/480, 142/288, 12/480, 8/288))
    assert lost == 1 and not points[3].reliable
    assert (points[3].cx, points[3].cy) == (points[2].cx, points[2].cy)
    assert points[4].reliable and points[4].cx == 198/480


def test_entirely_periodic_texture_does_not_yield_reliable_tracks():
    y, x = np.indices((H, W))
    frame = np.where((x//5 + y//5) % 2, 45, 199).astype(np.uint8)
    rgb = np.repeat(frame[:, :, None], 3, axis=2)
    points, lost = track_arbitrary_region([rgb, rgb, rgb], _box(160, 80, 40, 40))
    assert lost == 2
    assert all(not p.reliable and p.confidence < .45 for p in points[1:])


def test_wide_thin_target_with_extreme_aspect_ratio():
    tile = _texture(800, 12)
    frames = []
    for i in range(5):
        frame = np.full((540, 960, 3), 45, np.uint8)
        frame[200+3*i:212+3*i, 80+5*i:880+5*i] = tile[:, :, None]
        frames.append(frame)
    points, lost = track_arbitrary_region(frames, (.5, 206/540, 800/960, 12/540))
    assert lost == 0 and all(p.reliable for p in points)
    for i, point in enumerate(points):
        assert (point.cx, point.cy) == ((480+5*i)/960, (206+3*i)/540)
