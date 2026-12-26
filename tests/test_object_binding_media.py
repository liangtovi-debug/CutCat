"""Track actual FFV1 pictures, edit, reopen and measure the rendered RGB pixels."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

from lumen.media import ffmpeg_available
from lumen.model import Caption, CaptionStyle, Editor, Overlay, OverlayKeyframe, Project
from lumen.object_tracking import (
    bind_track_to_caption, bind_track_to_mask, bind_track_to_overlay, track_clip_object,
)
from lumen.render import RenderEngine
from lumen.sticker_assets import load_sticker
from test_png_sequence_media import _ff, _source, _timeline


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')

SIDES = (40, 44, 48, 54, 60, 66, 72, 80)


def _project(tmp_path, fps, target):
    images = np.full((len(SIDES), 180, 320, 3), 106, np.uint8)
    texture = np.random.default_rng(917).integers(65, 238, size=(40, 40), dtype=np.uint8)
    for i, (img, side) in enumerate(zip(images, SIDES)):
        x, y = 110+3*i-side//2, 92-side//2
        img[y:y+side, x:x+side] = cv2.resize(texture, (side, side))[..., None]
    project = _timeline(_source(tmp_path, 'motion', images, fps), len(images), fps)
    if target == 'caption':
        project.caption_style = CaptionStyle(
            font_family='Arial' if sys.platform in ('darwin', 'win32') else 'DejaVu Sans',
            font_size=24, color='#FF0000', outline_width=0, margin_bottom=10)
        project.captions = [Caption('sub', 1, 6, 'HH')]
    elif target == 'sticker':
        path = tmp_path/'art.png'
        Image.new('RGBA', (20, 12), 'red').save(path)
        project.overlays = [Overlay('art', str(path), load_sticker(path).digest, 0, len(images),
                                    keyframes=[OverlayKeyframe(scale=1.5, opacity=.85)])]
    project.validate()
    return project


def _edit(editor, target):
    project = editor.project
    clip = project.clips[0]
    before = deepcopy(project)
    result = track_clip_object(project, clip.id, 0, (110/320, 92/180, 40/320, 40/180))
    assert project == before
    print('observed', target, project.fps, result.points, result.lost_frames)
    assert len(result.points) == len(SIDES)
    assert result.lost_frames == 0
    for i, p in enumerate(result.points):
        np.testing.assert_allclose([320*p.cx, 180*p.cy, 320*p.w, 180*p.h],
                                   [110+3*i, 92, SIDES[i], SIDES[i]], atol=1, rtol=0)
    if target == 'mask':
        mask = bind_track_to_mask(clip, result)
        editor.update_clip(clip.id, mask=mask)
    elif target == 'caption':
        cap = bind_track_to_caption(project.captions[0], clip, result)
        editor.update_caption(cap.id, tracking_keyframes=cap.tracking_keyframes,
                              pos_x=cap.pos_x, pos_y=cap.pos_y)
    else:
        ov = bind_track_to_overlay(project.overlays[0], clip, result, canvas_size=(320, 180))
        editor.update_overlay(ov.id, keyframes=ov.keyframes)


def _sticker_raster(project):
    from lumen.overlay_render import compose_frame
    sticker = project.overlays[0]
    assets = {sticker.id: load_sticker(sticker.asset_path)}
    # Compare against the identical static Qt paint. Qt quantizes opacity
    # during scaled 8-bit drawing, even for a completely untracked sticker.
    static = deepcopy(project)
    static.overlays[0].keyframes = [OverlayKeyframe(scale=1.5, opacity=.85)]
    control = compose_frame(static, 0, assets)
    alpha_ref = np.frombuffer(control.constBits(), np.uint8).reshape(180, 320, 4)[..., 3].max()
    assert alpha_ref > 0
    for i, side in enumerate(SIDES):
        image = compose_frame(project, i, assets)
        alpha = np.frombuffer(image.constBits(), np.uint8).reshape(180, 320, 4)[..., 3]
        y, x = np.nonzero(alpha)
        assert alpha.max() == alpha_ref
        centre = [(x.min()+x.max()+1)/2, (y.min()+y.max()+1)/2]
        size = [x.max()-x.min()+1, y.max()-y.min()+1]
        print('RGBA before encoding', i, int(alpha_ref), list(map(float, centre)), list(map(int, size)))
        np.testing.assert_allclose(centre, (110+3*i, 92), atol=.5, rtol=0)
        np.testing.assert_allclose(size, (30*side/40, 18*side/40), atol=1, rtol=0)


def _measure(target, path, start=0, end=8):
    data = _ff('-i', path, '-map', '0:V:0', '-fps_mode', 'passthrough',
               '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1')
    images = np.frombuffer(data, np.uint8).reshape(-1, 180, 320, 3)
    assert len(images) == end-start
    observed = []
    for i, img in enumerate(images.astype(int), start):
        selected = ((img.mean(axis=-1) > 40) if target == 'mask'
                    else (img[..., 0] - np.maximum(img[..., 1], img[..., 2]) > 100))
        y, x = np.nonzero(selected)
        if target == 'caption' and not 1 <= i < 7:
            assert not x.size
            continue
        assert x.size > 20
        center = ((x.max()+x.min()+1)/2, (y.max()+y.min()+1)/2)
        size = (x.max()-x.min()+1, y.max()-y.min()+1)
        observed.append([i, *map(float, center), *map(int, size)])
        np.testing.assert_allclose(center, (110+3*i, 92), atol=2, rtol=0, err_msg=f'frame {i}')
        if target == 'mask':
            np.testing.assert_allclose(size, (80, 80), atol=2, rtol=0)
            assert selected[92, 110+3*i] and not selected[2, 2]
        elif target == 'sticker':
            # 4:2:0 spreads red across *pairs* of pixels. Integrate both
            # edges at the original alpha instead of rounding each to a pair.
            redness = img[..., 0] - (img[..., 1] + img[..., 2]) / 2
            redness = np.maximum(0, redness) / (.85*255)
            cx, cy = 110+3*i, 92
            width = redness[cy-3:cy+3].sum(axis=1).mean()
            height = redness[:, cx-3:cx+3].sum(axis=0).mean()
            print('decoded red coverage', i, float(width), float(height))
            np.testing.assert_allclose((width, height), (30*SIDES[i]/40, 18*SIDES[i]/40), atol=2, rtol=0)
    print('rendered', target, start, end, sha256(data).hexdigest(), observed)


@pytest.mark.parametrize('target', ['mask', 'caption', 'sticker'])
@pytest.mark.parametrize('fps', [Fraction(24), Fraction(30000, 1001)])
def test_actual_tracking_pixel_location_and_size_after_reopen(tmp_path, fps, target):
    editor = Editor(_project(tmp_path, fps, target))
    source = Path(editor.project.media[0].path)
    digest = sha256(source.read_bytes()).hexdigest()
    initial = deepcopy(editor.project.to_dict())
    _edit(editor, target)
    applied = deepcopy(editor.project.to_dict())
    assert initial != applied
    editor.undo()
    assert editor.project.to_dict() == initial
    editor.redo()
    assert editor.project.to_dict() == applied
    path = tmp_path/'tracked.lumen'
    editor.project.save(path)
    reopened = Project.load(path)
    assert reopened.to_dict() == applied
    if target == 'sticker':
        _sticker_raster(reopened)
    engine = RenderEngine()
    try:
        _measure(target, engine.preview(reopened))
        _measure(target, engine.render(reopened, tmp_path/'out.mp4'))
        _measure(target, engine.render(reopened, tmp_path/'range.mp4', frame_window=(2, 7)), 2, 7)
    finally:
        engine.close()
    assert reopened.to_dict() == applied
    assert sha256(source.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize('target', ['caption', 'sticker'])
def test_mirrored_translated_late_clip_and_shorter_target(tmp_path, target):
    """Compare bound RGB against an independently decoded plain movie on this canvas."""
    from lumen.clip_transform import ClipTransform

    project = _project(tmp_path, Fraction(30000, 1001), target)
    clip = project.clips[0]
    clip.start = 3
    clip.transform = ClipTransform(mirror_x=True, x=8, y=8)
    item = (project.captions or project.overlays)[0]
    item.start, item.duration = 5, 5
    project.validate()
    plain = deepcopy(project)
    plain.captions, plain.overlays = [], []
    before = deepcopy(project)
    result = track_clip_object(project, clip.id, 4, (215/320, 100/180, 44/320, 44/180))
    assert project == before and result.lost_frames == 0
    assert [p.frame for p in result.points] == list(range(1, 8))
    assert all(p.reliable for p in result.points)
    with pytest.raises(ValueError, match='transforms'):
        bind_track_to_mask(clip, result)
    if target == 'caption':
        project.captions[0] = bind_track_to_caption(item, clip, result)
    else:
        project.overlays[0] = bind_track_to_overlay(item, clip, result, canvas_size=(320, 180))

    def decoded(path):
        data = _ff('-i', path, '-map', '0:V:0', '-fps_mode', 'passthrough',
                   '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1')
        return np.frombuffer(data, np.uint8).reshape(-1, 180, 320, 3).astype(int)

    def centre(selected):
        y, x = np.nonzero(selected)
        assert x.size > 20
        return np.array([(x.max()+x.min()+1)/2, (y.max()+y.min()+1)/2])

    engine = RenderEngine()
    try:
        baseline = decoded(engine.render(plain, tmp_path/'plain.mp4'))
        actual = decoded(engine.render(project, tmp_path/'transformed.mp4'))
        window = decoded(engine.render(project, tmp_path/'range.mp4', frame_window=(6, 11)))
    finally:
        engine.close()
    assert len(baseline) == len(actual) == 11 and len(window) == 5
    for start, pictures in ((0, actual), (6, window)):
        for i, image in enumerate(pictures, start):
            red = image[..., 0] - np.maximum(image[..., 1], image[..., 2]) > 100
            if not 5 <= i < 10:
                assert not red.any()
                continue
            marker = centre(baseline[i].mean(axis=-1) > 152)
            expected = (320 - (110+3*(i-3)) + 8, 100)
            observed = centre(red)
            print('transformed', target, start, i, expected, marker.tolist(), observed.tolist())
            np.testing.assert_allclose(marker, expected, atol=1, rtol=0)
            np.testing.assert_allclose(observed, marker, atol=2, rtol=0)
