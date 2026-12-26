"""Tracking must produce model-valid, local keys without destroying existing edits."""
from copy import deepcopy
from dataclasses import replace

from PIL import Image
import pytest

from lumen.clip_mask import ClipMask, MaskCenterKey
from lumen.clip_motion import ClipMotionKeyframe
from lumen.model import Caption, Clip, Overlay, OverlayKeyframe
from lumen.object_tracking import (
    ObjectTrackResult, TrackPoint, bind_track_to_caption,
    bind_track_to_mask, bind_track_to_overlay,
)
from lumen.overlay_render import evaluate_overlay
from lumen.sticker_assets import load_sticker


def _clip_and_result(n=4, offset=0):
    clip = Clip('v', 'm', 0, 10, 0, n+offset)
    points = tuple(TrackPoint(i+offset, .3+i/(4*n), .6, .1*(1+i/n), .2*(1+i/n), .9)
                   for i in range(n))
    return clip, ObjectTrackResult(clip.id, clip.start+offset, points)


def _sticker(tmp_path, start=10, duration=4):
    path = tmp_path / 'art.png'
    Image.new('RGBA', (20, 12), (240, 16, 5, 244)).save(path)
    return Overlay('art', str(path), load_sticker(path).digest, start, duration,
                   keyframes=[OverlayKeyframe(x=9, y=4, scale=1.5, opacity=.65)])


def test_mask_uses_full_extent_and_real_clip_time():
    clip, result = _clip_and_result()
    mask = bind_track_to_mask(clip, result)
    assert clip.mask.is_default()
    assert mask.width == max(p.w for p in result.points)
    assert mask.height == max(p.h for p in result.points)
    assert mask.shape == 'rectangle' and not mask.invert and mask.feather == 0
    for p in result.points:
        assert mask.center_at(p.frame) == pytest.approx((p.cx, p.cy))


def test_sticker_local_clock_preserves_anchor_and_opacity(tmp_path):
    clip, result = _clip_and_result(offset=2)
    sticker = _sticker(tmp_path, 13, 3)
    before = deepcopy(sticker)
    bound = bind_track_to_overlay(sticker, clip, result, canvas_size=(720, 1280))
    assert sticker == before
    assert evaluate_overlay(bound, 12) is evaluate_overlay(bound, 16) is None
    for i, p in enumerate(result.points[1:]):
        pose = evaluate_overlay(bound, i+13)
        assert pose.opacity == .65
        assert pose.scale == pytest.approx(1.5*p.w/result.points[1].w)
        assert pose.x+10*pose.scale == pytest.approx(720*p.cx)
        assert pose.y+6*pose.scale == pytest.approx(1280*p.cy)


def test_caption_local_clock_and_start_position():
    clip, result = _clip_and_result(offset=2)
    caption = Caption('sub', 13, 3, 'Car', pos_x=.68, pos_y=.78)
    before = deepcopy(caption)
    bound = bind_track_to_caption(caption, clip, result)
    assert caption == before
    for i, key in ((0, bound.tracking_keyframes[0]), (2, bound.tracking_keyframes[-1])):
        p = result.points[i+1]
        assert key == dict(frame=i, x=p.cx, y=p.cy, interpolation='linear')
    assert (bound.pos_x, bound.pos_y) == (result.points[1].cx, result.points[1].cy)


@pytest.mark.parametrize('fault', ['foreign', 'lost', 'confidence', 'gap', 'outside', 'nan', 'empty', 'start'])
def test_never_publish_invalid_or_lost_track(fault):
    clip, result = _clip_and_result()
    if fault == 'foreign':
        result = replace(result, clip_id='other')
    elif fault == 'lost':
        result = replace(result, lost_frames=1)
    elif fault == 'empty':
        result = replace(result, points=())
    elif fault == 'start':
        result = replace(result, start_frame=11)
    else:
        fields = dict(confidence={'confidence': .02}, gap={'frame': 7},
                      outside={'cx': .99}, nan={'w': float('nan')})[fault]
        result = replace(result, points=(result.points[0], replace(result.points[1], **fields),
                                        *result.points[2:]))
    with pytest.raises(ValueError):
        bind_track_to_mask(clip, result)
    # Even unreliable frames before the caption invalidate the tracking run.
    with pytest.raises(ValueError):
        bind_track_to_caption(Caption('sub', 12, 2, 'A'), clip, result)


@pytest.mark.parametrize('mode', ['static', 'keys', 'transform', 'motion', 'split', 'partial'])
def test_never_replace_unrelated_masks_or_bind_before_transform(mode):
    clip, result = _clip_and_result(offset=int(mode == 'partial'))
    if mode == 'static':
        clip.mask = ClipMask(shape='ellipse')
    if mode == 'keys':
        clip.mask.center_keys = [MaskCenterKey(0, .32, .4)]
    if mode == 'transform':
        clip.transform = replace(clip.transform, scale=1.5)
    if mode == 'motion':
        clip.motion_keyframes = [ClipMotionKeyframe(0, 1, 2)]
    if mode == 'split':
        clip.composite = replace(clip.composite, split_side='left')
    before = deepcopy(clip)
    with pytest.raises(ValueError):
        bind_track_to_mask(clip, result)
    assert clip == before


def test_preserve_existing_keys_and_sticker_identity(tmp_path):
    clip, result = _clip_and_result()
    caption = Caption('sub', 10, 4, 'Keep', tracking_keyframes=[
        dict(frame=0, x=.7, y=.23, interpolation='hold')])
    sticker = _sticker(tmp_path)
    sticker.keyframes.append(OverlayKeyframe(3, 66, 77, 2, .3))
    before = deepcopy((caption, sticker))
    with pytest.raises(ValueError):
        bind_track_to_caption(caption, clip, result)
    with pytest.raises(ValueError):
        bind_track_to_overlay(sticker, clip, result, canvas_size=(320, 180))
    assert (caption, sticker) == before
    sticker.keyframes.pop()
    Image.new('RGBA', (30, 20), 'blue').save(sticker.asset_path)
    with pytest.raises(ValueError):
        bind_track_to_overlay(sticker, clip, result, canvas_size=(320, 180))


def test_preserve_last_frame_or_reject_when_capacity_exceeded():
    clip, result = _clip_and_result(400)
    caption = Caption('sub', 10, clip.duration, 'A')
    mask = bind_track_to_mask(clip, result)
    bound = bind_track_to_caption(caption, clip, result)
    assert mask.center_keys[-1].frame == bound.tracking_keyframes[-1]['frame'] == 399
    zigzag = replace(result, points=tuple(replace(p, cy=.35 if p.frame%2 else .6)
                                            for p in result.points))
    with pytest.raises(ValueError):
        bind_track_to_mask(clip, zigzag)
    with pytest.raises(ValueError):
        bind_track_to_caption(caption, clip, zigzag)


@pytest.mark.parametrize('fault', ['held', 'weak', 'nonfinite', 'late'])
def test_sticker_and_mask_and_caption_share_entire_path_reliability(fault, tmp_path):
    clip, result = _clip_and_result()
    sticker = _sticker(tmp_path, 11, 3)
    caption = Caption('sub', 11, 3, 'Car')
    # A high confidence score cannot authorize a hold after an ambiguous match.
    if fault == 'late':
        result = replace(result, points=result.points[:-1], source_token=object())
    else:
        changes = dict(held={'reliable': False}, weak={'confidence': .4499},
                       nonfinite={'confidence': float('nan')})[fault]
        result = replace(result, points=(replace(result.points[0], **changes), *result.points[1:]))
    before = deepcopy((clip, caption, sticker))
    with pytest.raises(ValueError):
        bind_track_to_mask(clip, result)
    with pytest.raises(ValueError):
        bind_track_to_caption(caption, clip, result)
    with pytest.raises(ValueError):
        bind_track_to_overlay(sticker, clip, result, canvas_size=(640, 360))
    assert before == (clip, caption, sticker)


def test_partial_manual_results_and_canvasless_stickers_rejected(tmp_path):
    clip, full = _clip_and_result()
    result = replace(full, points=full.points[:-1])
    sticker = _sticker(tmp_path)
    caption = Caption('sub', 10, 4, 'Car')
    with pytest.raises(ValueError, match='entire target'):
        bind_track_to_mask(clip, result)
    with pytest.raises(ValueError, match='entire target'):
        bind_track_to_caption(caption, clip, result)
    with pytest.raises(ValueError, match='entire target'):
        bind_track_to_overlay(sticker, clip, result, canvas_size=(640, 360))
    with pytest.raises(ValueError, match='canvas size'):
        bind_track_to_overlay(sticker, clip, full)


@pytest.mark.parametrize('size', [None, (0, 180), (True, 180), (16384, 16384), (720, float('nan'))])
def test_real_result_never_becomes_a_normalized_sticker(size, tmp_path):
    clip, result = _clip_and_result()
    with pytest.raises(ValueError):
        bind_track_to_overlay(_sticker(tmp_path), clip, replace(result, source_token=object()),
                              canvas_size=size)


@pytest.mark.parametrize('mode', ['scale', 'offset', 'invisible', 'disabled', 'cancel'])
def test_sticker_limits_cancel_and_unavailable_visibility(mode, tmp_path):
    from threading import Event
    from lumen.sticker_assets import StickerCancelled
    clip, result = _clip_and_result()
    sticker = _sticker(tmp_path)
    cancelled = Event()
    if mode == 'scale':
        sticker.keyframes[0].scale = 16
    elif mode == 'offset':
        sticker.keyframes[0].frame = 1
    elif mode == 'invisible':
        sticker.keyframes[0].opacity = 0
    elif mode == 'disabled':
        sticker.enabled = False
    elif mode == 'cancel':
        cancelled.set()
    before = deepcopy(sticker)
    with pytest.raises(StickerCancelled if cancelled.is_set() else ValueError):
        bind_track_to_overlay(sticker, clip, result, canvas_size=(320, 180), cancel=cancelled)
    assert sticker == before


def test_single_frame_and_right_edge(tmp_path):
    clip, result = _clip_and_result(1)
    result = replace(result, points=(replace(result.points[0], cx=.95, cy=.9),))
    mask = bind_track_to_mask(clip, result)
    caption = bind_track_to_caption(Caption('sub', 10, 1, 'A'), clip, result)
    sticker = _sticker(tmp_path, duration=1)
    bound = bind_track_to_overlay(sticker, clip, result, canvas_size=(320, 180))
    assert mask.center_at(0) == (.95, .9)
    assert caption.tracking_keyframes == [dict(frame=0, x=.95, y=.9, interpolation='linear')]
    pose = evaluate_overlay(bound, 10)
    assert (pose.x+10*pose.scale, pose.y+6*pose.scale) == (304, 162)
    assert evaluate_overlay(bound, 11) is None


def test_center_only_simplification_cannot_erase_zoom(tmp_path):
    clip, result = _clip_and_result(5)
    points = tuple(replace(p, cx=.5, cy=.5, w=side, h=side*2)
                   for p, side in zip(result.points, (.1, .2, .3, .2, .1)))
    sticker = _sticker(tmp_path, duration=5)
    bound = bind_track_to_overlay(sticker, clip, replace(result, points=points), canvas_size=(320, 180))
    assert [k.frame for k in bound.keyframes] == [0, 2, 4]
    for i, scale in enumerate([1.5, 3, 4.5, 3, 1.5]):
        pose = evaluate_overlay(bound, 10+i)
        assert pose.scale == pytest.approx(scale)
        assert (pose.x+10*scale, pose.y+6*scale) == pytest.approx((160, 90))
