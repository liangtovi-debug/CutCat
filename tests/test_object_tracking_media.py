"""Frame index and canvas-coordinate oracles for a selected, isolated timeline picture."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import threading

import numpy as np
import pytest

from lumen.clip_transform import ClipTransform
from lumen.media import ffmpeg_available
from lumen.object_tracking import track_clip_object
from test_png_sequence_media import _source, _timeline

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')


def _moving(tmp_path, fps=24, project_fps=24, duration=4):
    pictures = np.full((18, 180, 320, 3), 24, np.uint8)
    patch = np.random.default_rng(33).integers(45, 251, (32, 32, 1), dtype=np.uint8)
    for i, image in enumerate(pictures):
        x = 72 + 3*i
        image[70:102, x-16:x+16] = patch
    media = _source(tmp_path, 'motion', pictures, Fraction(fps))
    project = _timeline(media, duration, Fraction(project_fps))
    clip = project.clips[0]
    clip.start, clip.source_in = 5, 1
    project.validate()
    return project, clip, pictures


@pytest.mark.parametrize('fps,rate,indices', [(24, 30, [1, 2, 3, 3]), (30, 24, [2, 3, 5, 6]),
                                              (60, 24, [4, 6, 9, 11]), (24, 24, [1, 2, 3, 4])])
@pytest.mark.parametrize('mirror,offset', [(False, 0), (True, 1)])
def test_track_obeys_trimmed_movie_clock_and_canvas(tmp_path, fps, rate, indices, mirror, offset):
    project, clip, _ = _moving(tmp_path, fps, rate)
    if mirror:
        clip.transform = ClipTransform(mirror_x=True, x=8)
    before = deepcopy(project.to_dict())
    expected = np.array([72 + 3*i for i in indices[offset:]])
    if mirror:
        expected = 320 - expected + 8
    progress = []
    result = track_clip_object(project, clip.id, clip.start+offset,
                               (expected[0]/320, 86/180, 32/320, 32/180),
                               threading.Event(), progress.append)
    centers = [p.cx*320 for p in result.points]
    print('track', fps, rate, mirror, offset, 'expected', expected.tolist(), 'actual', centers)
    assert [p.frame for p in result.points] == list(range(offset, 4))
    np.testing.assert_allclose(centers, expected, atol=.75, rtol=0)
    np.testing.assert_allclose([p.cy*180 for p in result.points], 86, atol=.75, rtol=0)
    assert result.lost_frames == 0
    assert progress == sorted(progress) and progress[-1] == 1
    assert before == project.to_dict()


@pytest.mark.parametrize('speed', [Fraction(1, 2), Fraction(3, 2), Fraction(2)])
def test_retime_true_fractional_motion_clock_hidden_by_upper_video(tmp_path, monkeypatch, speed):
    from lumen.clip_motion import ClipMotionKeyframe
    from lumen.model import Clip
    from lumen.timing import ClipTimeMap
    from lumen import object_tracking as ot

    fps = Fraction(30000, 1001)
    project, clip, original = _moving(tmp_path, fps, fps, duration=8)
    clip.time_map = ClipTimeMap(1, 1+speed*8, speed)
    clip.motion_keyframes = [ClipMotionKeyframe(0, x=4), ClipMotionKeyframe(7, x=18)]
    blocker = _source(tmp_path, 'occluding-clip', np.full_like(original, 240), fps)
    project.media.append(blocker)
    project.clips.append(Clip('upper', blocker.id, 1, clip.start, 0, 8, muted=True))
    project.validate()
    first = clip.start+2
    reference, token = ot.tracking_reference(project, clip.id, first)
    np.testing.assert_array_equal(reference[:, 8:], original[int(1+2*speed), :, :-8])
    expected = [72 + 3*int(1+i*speed) + 4 + 2*i for i in range(2, 8)]
    box = (expected[0]/320, 86/180, .1, 32/180)
    progress = []
    # Even crossing multiple decoder batches must not reset local keyframe time.
    monkeypatch.setattr(ot, '_batch_size', lambda *_: 2)
    result = ot.track_clip_object(project, clip.id, first, box, expected_source=token, progress=progress.append)
    positions = [p.cx*320 for p in result.points]
    print('fractional rate, speed, expected, actual', fps, speed, expected, positions)
    np.testing.assert_allclose(positions, expected, rtol=0, atol=.75)
    assert result.lost_frames == 0 and all(p.reliable for p in result.points)
    assert result.source_token == token and progress == sorted(progress) and progress[-1] == 1


def test_portrait_fit_bars_and_rotated_scaled_source(tmp_path):
    from lumen.object_tracking import tracking_reference
    project, clip, _ = _moving(tmp_path)
    project.width, project.height = 320, 360
    clip.transform = ClipTransform(x=6, y=7, rotation=90, scale=1.25)
    image, token = tracking_reference(project, clip.id, clip.start)
    expected = np.array([(171, 187+(72+3*i-160)*1.25) for i in range(1, 5)])
    y, x = np.where(image[..., 0] > 50)
    np.testing.assert_allclose([x.mean()+.5, y.mean()+.5], expected[0], rtol=0, atol=1.8)
    result = track_clip_object(project, clip.id, clip.start,
                               (171/320, expected[0,1]/360, 40/320, 40/360), expected_source=token)
    assert not result.lost_frames
    np.testing.assert_allclose([(p.cx*320, p.cy*360) for p in result.points], expected, rtol=0, atol=1.8)


def test_preflight_frame_identity_and_source_replacement(tmp_path):
    import os
    from dataclasses import replace
    from lumen.object_tracking import tracking_reference, verify_tracking_source
    project, clip, _ = _moving(tmp_path)
    image, token = tracking_reference(project, clip.id, clip.start)
    box = (75/320, 86/180, .1, 32/180)
    verify_tracking_source(project, clip.id, token)
    for first, wrong in ((clip.start+1, token), (clip.start, replace(token, pixels=b'wrong'))):
        with pytest.raises(ValueError, match='source changed'):
            track_clip_object(project, clip.id, first, box, expected_source=wrong)
    clip.transform.x = 1
    with pytest.raises(ValueError, match='source changed'):
        verify_tracking_source(project, clip.id, token)
    clip.transform.x = 0.
    verify_tracking_source(project, clip.id, token)
    media = Path(project.media[0].path)
    info = media.stat()
    replacement = tmp_path / 'changed.mkv'
    replacement.write_bytes(media.read_bytes())
    os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
    def swap(progress):
        if .6 < progress < 1 and replacement.exists():
            os.replace(replacement, media)
    with pytest.raises(ValueError, match='source changed'):
        track_clip_object(project, clip.id, clip.start, box, progress=swap, expected_source=token)
    with pytest.raises(ValueError, match='source changed'):
        verify_tracking_source(project, clip.id, token)


def test_cancellation_early_mid_read_and_after_last_sample_is_clean(tmp_path, monkeypatch):
    from lumen import png_sequence as rgb
    project, clip, _ = _moving(tmp_path)
    before = deepcopy(project.to_dict())
    roots = []
    base = rgb._PictureEngine
    class Collect(base):
        def __init__(self):
            super().__init__()
            roots.append(Path(self._cache_dir.name))
    monkeypatch.setattr(rgb, '_PictureEngine', Collect)
    for limit in (-1, .6, 1):
        cancel = threading.Event()
        if limit < 0:
            cancel.set()
        def progress(n):
            if n >= limit:
                cancel.set()
        with pytest.raises(InterruptedError):
            track_clip_object(project, clip.id, clip.start, (75/320, 86/180, .1, 32/180),
                              cancel=cancel, progress=progress)
        assert all(not p.exists() for p in roots)
        assert before == project.to_dict()
    assert len(roots) == 2


def test_preflight_fails_closed_before_render(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lumen import object_tracking as ot
    project, clip, _ = _moving(tmp_path)
    for first in (clip.start-1, clip.end, float(clip.start), True):
        with pytest.raises(ValueError, match='playhead'):
            ot.tracking_reference(project, clip.id, first)
    clip.composite.split_side = 'left'
    with pytest.raises(ValueError, match='split screen'):
        ot.tracking_reference(project, clip.id, clip.start)
    clip.composite.split_side = None
    monkeypatch.setattr(ot.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match='space'):
        ot.tracking_reference(project, clip.id, clip.start)
    project.media[0].path = 'https://invalid.example/not-local.mkv'
    with pytest.raises(ValueError, match='local'):
        ot.tracking_reference(project, clip.id, clip.start)



@pytest.mark.parametrize('mode', ['existing', 'mixed-rate', 'transformed'])
def test_existing_mask_button_retains_keys_and_follows_same_clock(tmp_path, mode):
    from lumen.clip_mask import ClipMask, MaskCenterKey
    from lumen.mask_tracking import track_mask
    project, clip, _ = _moving(tmp_path, fps=60 if mode == 'mixed-rate' else 24)
    start_x = 84 if mode == 'mixed-rate' else 75
    clip.mask = ClipMask(shape='rectangle', width=.1, height=32/180,
                         center_x=start_x/320, center_y=86/180, feather=0)
    if mode == 'existing':
        clip.mask.center_keys = [MaskCenterKey(0, 75/320, 86/180), MaskCenterKey(2, .82, .79)]
    if mode == 'transformed':
        clip.transform.x = 20
    before = deepcopy(project.to_dict())
    if mode == 'mixed-rate':
        new = track_mask(project, clip.id, clip.start, threading.Event(), lambda _: None)
        np.testing.assert_allclose([320*new.center_at(i)[0] for i in range(4)],
                                   [84, 90, 99, 105], atol=.75, rtol=0)
    else:
        with pytest.raises(ValueError, match='keys|transforms'):
            track_mask(project, clip.id, clip.start, threading.Event(), lambda _: None)
    assert project.to_dict() == before


@pytest.mark.parametrize('mode', ['overlap', 'inactive', 'outside', 'zero'])
def test_screen_distortion_before_stickers_is_never_ignored(tmp_path, mode):
    from lumen.model import ClipEffect, Editor
    from lumen.object_tracking import tracking_reference
    project, clip, original = _moving(tmp_path)
    editor = Editor(project)
    effect = ClipEffect('split', 'mirror_split', 0 if mode == 'zero' else 1)
    editor.add_effect_clip([effect], start=clip.end if mode == 'outside' else clip.start+2, duration=2)
    if mode == 'inactive':
        editor.project.effect_clips[0].enabled = False
    if mode == 'overlap':
        with pytest.raises(ValueError, match='effects'):
            tracking_reference(editor.project, clip.id, clip.start)
    else:
        image, _ = tracking_reference(editor.project, clip.id, clip.start)
        np.testing.assert_array_equal(image, original[1])


def test_range_and_tracking_after_five_second_source_seek(tmp_path):
    from lumen.object_tracking import tracking_reference
    from lumen.range_preview import capture_range_preview
    from lumen.render import RenderEngine
    from test_png_sequence_media import _ff

    images = np.full((334, 96, 192, 3), 18, np.uint8)
    tile = np.random.default_rng(771).integers(140, 251, (24, 24, 1), np.uint8)
    for i in range(300, 334):
        x = 44 + (i-300)*4
        images[i, 36:60, x-12:x+12] = tile
    project = _timeline(_source(tmp_path, 'late', images, Fraction(60)), 8)
    clip = project.clips[0]
    clip.source_in = 121
    image, token = tracking_reference(project, clip.id, 1)
    center = np.nonzero(image[..., 0] > 90)[1].mean()+.5
    result = track_clip_object(project, clip.id, 1, (center/192, .5, 24/192, 24/96), expected_source=token)
    assert result.lost_frames == 0
    tracked = np.array([192*p.cx for p in result.points])
    def measure(path):
        raw = _ff('-i', path, '-an', '-pix_fmt', 'gray', '-fps_mode', 'passthrough',
                  '-f', 'rawvideo', 'pipe:1')
        return np.array([np.nonzero(im > 90)[1].mean()+.5
                         for im in np.frombuffer(raw, np.uint8).reshape(-1, 96, 192)])
    engine = RenderEngine()
    try:
        full = measure(engine.render(project, tmp_path/'full.mp4'))
        cut = measure(engine.render(project, tmp_path/'part.mp4', frame_window=(1, 7)))
    finally:
        engine.close()
    preview = capture_range_preview(project, 1, 7)
    try:
        region = measure(preview.path)
    finally:
        preview.close()
    print('60→24 after 5s tracking/full/cut/preview', tracked, full, cut, region)
    np.testing.assert_allclose(tracked, full[1:], atol=.51, rtol=0)
    np.testing.assert_allclose(cut, tracked[:6], atol=.51, rtol=0)
    np.testing.assert_allclose(region, tracked[:6], atol=.51, rtol=0)


def test_active_transition_refused_but_nonintersecting_window_allowed(tmp_path):
    from lumen.model import Clip
    from lumen.object_tracking import tracking_reference
    from lumen.video_transition import VideoTransition
    project, clip, original = _moving(tmp_path)
    second = Clip('second', clip.media_id, clip.track, clip.end, 7, 4, muted=True)
    project.clips.append(second)
    project.video_transitions = [VideoTransition('join', clip.id, second.id, 2)]
    project.validate()
    for c in (clip, second):
        with pytest.raises(ValueError, match='transitions'):
            tracking_reference(project, c.id, c.start)
    image, _ = tracking_reference(project, second.id, second.start + 2)
    np.testing.assert_array_equal(image, original[9])


def test_actual_hd_rgb_downsample_keeps_normalized_position(tmp_path):
    import cv2
    from lumen.object_tracking import tracking_reference
    images = np.full((4, 1080, 1920, 3), 46, np.uint8)
    patch = np.random.default_rng(211).integers(50, 232, (40, 40, 1), dtype=np.uint8)
    for i, image in enumerate(images):
        x = 500+14*i
        image[500:580, x-40:x+40] = np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1)
    project = _timeline(_source(tmp_path, 'hd', images), 4)
    clip = project.clips[0]
    image, token = tracking_reference(project, clip.id, 0)
    assert image.shape == (540, 960, 3)
    np.testing.assert_array_equal(image, cv2.resize(images[0], (960, 540), interpolation=cv2.INTER_AREA))
    result = track_clip_object(project, clip.id, 0, (500/1920, .5, 80/1920, 80/1080), expected_source=token)
    assert result.lost_frames == 0
    np.testing.assert_allclose([(p.cx*1920, p.cy*1080, p.w*1920, p.h*1080)
                                for p in result.points], [(500+14*i, 540, 80, 80) for i in range(4)],
                               atol=.51, rtol=0)


def test_selected_lut_replacement_and_indirect_video_refused(tmp_path):
    from lumen.object_tracking import tracking_reference, verify_tracking_source
    project, clip, _ = _moving(tmp_path)
    cube = tmp_path/'chart.cube'
    cube.write_text('# Input: Rec.709. Output: Rec.709.\nLUT_3D_SIZE 2\n' + ''.join(
        f'{g} {b} {r}\n' for b in (0, 1) for g in (0, 1) for r in (0, 1)), encoding='ascii')
    clip.grade.enabled, clip.grade.lut_path, clip.grade.lut_strength = True, str(cube), 1
    _, token = tracking_reference(project, clip.id, clip.start)
    replacement = tmp_path/'replacement'
    replacement.write_bytes(cube.read_bytes())
    replacement.replace(cube)
    with pytest.raises(ValueError, match='source changed'):
        verify_tracking_source(project, clip.id, token)
    manifest = tmp_path/'indirect.ffconcat'
    manifest.write_text("ffconcat version 1.0\nfile 'motion.mkv'\n", encoding='ascii')
    project.media[0].path = str(manifest)
    with pytest.raises(ValueError, match='self-contained'):
        tracking_reference(project, clip.id, clip.start)
