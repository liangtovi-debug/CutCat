"""Measure reframing against independent decodes of a synthetic moving target."""
from fractions import Fraction
import json
import subprocess
from threading import Event

import numpy as np
import pytest

from lumen.auto_reframe import analyze_clip_reframe
from lumen.clip_composite import ClipComposite
from lumen.clip_motion import evaluate_clip_motion
from lumen.clip_transform import ClipTransform
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.render import RenderEngine
from lumen.timing import ClipTimeMap
from test_movie_music import pulse_file


FPS, COUNT = 24, 48
SOURCE, PORTRAIT, SCOPE = (320, 180), (144, 256), (478, 200)
HIDDEN = (16, 17, 18)


def _target(folder, size=SOURCE, *, vertical_pan=False, speed=1, start=0):
    path = folder / 'target.mp4'
    width, height = size
    frames = np.empty((start + int(COUNT * speed), height, width, 3), np.uint8)
    frames[:] = (65, 83, 130)
    for i, frame in enumerate(frames):
        local = (i - start) / speed
        # Preserve the same three hidden timeline frames after floor sampling.
        if int(HIDDEN[0] * speed) <= i - start < int((HIDDEN[-1] + 1) * speed):
            continue
        t = local / (COUNT - 1)
        x = round(width * (.22 + .56 * t))
        y = round(height * (.28 + .44 * t if vertical_pan else .5))
        frame[y-15:y+15, x-15:x+15] = (245, 235, 35)
    subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{width}x{height}', '-framerate', str(FPS), '-i', 'pipe:0',
        '-c:v', 'libx264', '-threads:v', '1', '-crf', '8', '-pix_fmt', 'yuv420p', str(path),
    ], input=frames.tobytes(), check=True, timeout=30)
    return probe(path)


def _keys(media, size, clip, **options):
    if clip.speed != 1:
        options['source_out_frame'] = clip.timing.source_out
    if not clip.transform.is_identity() or clip.composite.opacity != 1:
        options.update(transform=clip.transform, opacity=clip.composite.opacity)
    return analyze_clip_reframe(
        media.path, src_w=media.width, src_h=media.height, target_w=size[0], target_h=size[1],
        source_in_frame=clip.source_in, duration_frames=clip.duration, project_fps=Fraction(FPS),
        speed=clip.speed, sample_step=8, smoothing=.35, **options,
    )


def _decode(path, *args):
    return subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-i', str(path), *args, 'pipe:1',
    ], timeout=30)


def _measure(path, size, count):
    video = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-show_streams', '-select_streams', 'v:0',
        '-of', 'json', str(path),
    ], timeout=20))['streams'][0]
    assert (video['width'], video['height']) == size
    assert Fraction(video['avg_frame_rate']) == FPS and video['codec_name'] == 'h264'
    raw = _decode(path, '-map', '0:v:0', '-pix_fmt', 'rgb24', '-threads:v', '1',
                  '-fps_mode', 'passthrough', '-f', 'rawvideo')
    frames = np.frombuffer(raw, np.uint8).reshape(count, size[1], size[0], 3)
    centers = np.full((count, 2), np.nan)
    edges = []
    for i, frame in enumerate(frames):
        r, g, b = frame.transpose(2, 0, 1)
        # A hard chroma threshold biases the center after 4:2:0 upscaling.
        # Locate the full-resolution luma patch and verify its color separately.
        y, x = np.nonzero(.2126 * r + .7152 * g + .0722 * b > 145)
        if len(x):
            mx, my = int(x.mean()), int(y.mean())
            assert r[my, mx] > 145 and g[my, mx] > 145 and b[my, mx] < 96
            centers[i] = (x.mean() + .5, y.mean() + .5)
        # Check each pixel in the outside row/column, including all four corners.
        edges.append([round(float(side.mean(axis=-1).min()), 2) for side in
                      (frame[:, 0], frame[:, -1], frame[0], frame[-1])])
    return centers, np.array(edges)


def _audio(path):
    return np.frombuffer(_decode(path, '-map', '0:a:0', '-ar', '48000', '-ac', '1',
                                 '-f', 'f32le'), '<f4')


def _project_centers(src, size, keys, transform, source_size=SOURCE):
    # Independent forward model. Fit into integer pixels, center-pad, then
    # mirror and rotate about canvas center before scale and translation.
    canvas = np.array(size)
    fitted = np.rint(np.array(source_size) * min(canvas / source_size))
    offsets = src / source_size * fitted + (canvas - fitted) // 2 - canvas / 2
    offsets *= [-1 if transform.mirror_x else 1, -1 if transform.mirror_y else 1]
    angle = np.deg2rad(transform.rotation)
    c, s = np.cos(angle), np.sin(angle)
    oriented = offsets @ np.array([[c, s], [-s, c]])
    motion = np.array([evaluate_clip_motion(keys, i) for i in range(len(src))])
    return canvas / 2 + oriented * motion[:, 2:3] + motion[:, :2]


def _centers(values):
    return [pair.round(3).tolist() if np.isfinite(pair[0]) else None for pair in values]


@pytest.mark.parametrize('size,rotation,mirror_y,speed,opacity,count', [
    (PORTRAIT, 0, False, 1, 1., COUNT),
    (SCOPE, 0, False, 1, 1., COUNT),
    (PORTRAIT, 180, True, 2, .8, COUNT),
    (PORTRAIT, 8, False, Fraction(3, 2), 1., COUNT),
    (PORTRAIT, 90, False, 1, 1., COUNT),
    ((1080, 1920), 0, False, 1, 1., 2),
    ((1912, 800), 0, False, 1, 1., 2),
], ids=['9x16', '2.39x1', 'retimed-mirrored-half-turn', 'fractional-tilt',
        'quarter-turn', 'full-portrait', 'full-scope'])
def test_reframe_export(tmp_path, size, rotation, mirror_y, speed, opacity, count, record_property):
    scope = size[0] > size[1]
    start = 6 if speed != 1 else 0
    media = _target(tmp_path, vertical_pan=scope, speed=speed, start=start)
    pulse_path = tmp_path / 'calibration.wav'
    pulse_file(pulse_path)
    pulse = probe(pulse_path)
    transform = ClipTransform(rotation=rotation, mirror_y=mirror_y)
    clip = Clip('video', media.id, 0, 0, start, count, transform=transform,
                time_map=ClipTimeMap(start, start + count * speed, speed),
                composite=ClipComposite(opacity=opacity))
    editor = Editor(Project(
        width=320, height=180, fps_num=FPS, fps_den=1, media=[media, pulse],
        clips=[clip, Clip('audio', pulse.id, 2, 0, 0, count)],
    ))
    before = editor.project.to_dict()
    keys = _keys(media, size, clip)
    assert keys == _keys(media, size, clip)
    assert all(k.opacity == opacity and 1 <= k.scale <= 4 for k in keys)
    assert editor.apply_auto_reframe('video', keys, *size)
    after = editor.project.to_dict()
    saved = tmp_path / 'tracked.lumen.json'
    editor.project.save(saved)
    project = Project.load(saved)
    assert project.to_dict() == after
    assert after['clips'][1] == before['clips'][1] and project.clips[0].composite.opacity == opacity
    assert project.clips[0].timing == ClipTimeMap(start, start + count * speed, speed)
    assert project.clips[0].transform == transform and project.clips[0].motion_keyframes == keys
    engine = RenderEngine(timeout=45)
    try:
        output = engine.render(project, tmp_path / 'tracked.mp4')
    finally:
        engine.close()
    src, _ = _measure(media.path, SOURCE, start + int(COUNT * speed))
    src = src[[start + int(i * speed) for i in range(count)]]
    dst, edges = _measure(output, size, count)
    expected = _project_centers(src, size, keys, transform)
    error = float(np.nanmax(np.abs(dst - expected)))
    evidence = dict(size=size, frames=count, start=start, speed=str(speed), rotation=rotation,
                    mirror_y=mirror_y, source=_centers(src), output=_centers(dst),
                    min_edge_rgb=edges.tolist(), max_position_error=error,
                    keys=[(k.frame, k.x, k.y, k.scale, k.opacity) for k in keys])
    if count == COUNT:
        pcm = _audio(output)
        ref = _audio(pulse.path)[:96000]
        assert len(ref) <= len(pcm) < len(ref) + 1024
        evidence.update(samples=len(pcm), correlation=float(np.corrcoef(pcm[:len(ref)], ref)[0, 1]))
        assert evidence['correlation'] > .98
    record_property('decoded', json.dumps(evidence, allow_nan=False))
    hidden = [i for i in HIDDEN if i < count]
    assert np.where(np.isnan(src[:, 0]))[0].tolist() == hidden
    assert np.where(np.isnan(dst[:, 0]))[0].tolist() == hidden
    np.testing.assert_allclose(edges, 91 * opacity, atol=15, rtol=0)
    np.testing.assert_allclose(dst, expected, atol=1.5, rtol=0, equal_nan=True)
    if rotation == 90:
        # Quarter-turn already fills the target. Source x should now increase downwards.
        np.testing.assert_allclose(dst[:, 1] / size[1], src[:, 0] / SOURCE[0], atol=.02, rtol=0)
    else:
        axis = 1 if scope else 0
        assert np.nanmax(np.abs(dst[:, axis] / size[axis] - .5)) < .22
        if count == COUNT:
            assert src[-1, axis] > src[0, axis]
            direction = -1 if rotation == 180 else 1
            pan = [direction * (k.y if scope else k.x) for k in keys]
            assert pan[0] > 0 > pan[-1]
    assert editor.undo() and editor.project.to_dict() == before and not editor.can_undo
    assert editor.redo() and editor.project.to_dict() == after and not editor.can_redo


def test_scope_to_portrait_requires_more_than_4x(tmp_path):
    media = _target(tmp_path, SCOPE)
    clip = Clip('video', media.id, 0, 0, 0, COUNT)
    with pytest.raises(ValueError, match=r'4[×x]'):
        _keys(media, PORTRAIT, clip)


def test_short_media_must_not_reuse_previous_detection(tmp_path):
    media = _target(tmp_path)
    clip = Clip('video', media.id, 0, 0, 0, COUNT + 1)
    with pytest.raises(ValueError, match='decode'):
        _keys(media, PORTRAIT, clip)


def test_cancel_at_final_sample_discards_path(tmp_path):
    media = _target(tmp_path)
    clip = Clip('video', media.id, 0, 0, 0, COUNT)
    cancel = Event()

    def stop_at_end(fraction):
        if fraction == 1:
            cancel.set()

    with pytest.raises(RuntimeError, match='[Cc]ancel'):
        _keys(media, PORTRAIT, clip, cancel=cancel, progress=stop_at_end)
    assert cancel.is_set()


@pytest.mark.parametrize('metadata', ['display-rotation', 'non-square-sar'])
def test_reframe_source_display_geometry(tmp_path, metadata, record_property):
    """Display rotation and sample aspect ratio precede the editor's own transform."""
    original = _target(tmp_path)
    source = tmp_path / 'source.mp4'
    rotated = metadata == 'display-rotation'
    before = ['-display_rotation', '90'] if rotated else []
    after = (['-c', 'copy'] if rotated else
             ['-vf', 'setsar=3/4', '-c:v', 'libx264', '-threads:v', '1', '-crf', '8'])
    subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        *before, '-i', original.path, *after, str(source),
    ], check=True, timeout=20)
    media = probe(source)
    assert (media.width, media.height) == ((180, 320) if rotated else SOURCE)
    clip = Clip('subject', media.id, 0, 0, 0, COUNT)
    editor = Editor(Project(width=media.width, height=media.height, fps_num=FPS, fps_den=1,
                            media=[media], clips=[clip]))
    size = (256, 144) if rotated else PORTRAIT
    keys = _keys(media, size, clip)
    assert editor.apply_auto_reframe(clip.id, keys, *size)
    engine = RenderEngine(timeout=45)
    try:
        path = engine.render(editor.project, tmp_path / 'reframed.mp4')
    finally:
        engine.close()
    src, _ = _measure(original.path, SOURCE, COUNT)
    dst, edges = _measure(path, size, COUNT)
    if rotated:
        # FFmpeg's display matrix maps source +x to display -y.
        displayed = np.column_stack((src[:, 1], SOURCE[0] - src[:, 0]))
        display_size = (180, 320)
        assert keys[0].y < 0 < keys[-1].y
    else:
        displayed = src * [.75, 1]
        display_size = (240, 180)
        assert keys[0].x > 0 > keys[-1].x
    expected = _project_centers(displayed, size, keys, clip.transform, display_size)
    record_property('decoded', json.dumps(dict(
        size=size, frames=COUNT, source=_centers(displayed), output=_centers(dst),
        min_edge_rgb=edges.tolist(), max_position_error=float(np.nanmax(np.abs(dst - expected))),
        keys=[(k.frame, k.x, k.y, k.scale, k.opacity) for k in keys]), allow_nan=False))
    axis = 1 if rotated else 0
    assert np.nanmax(np.abs(dst[:, axis] / size[axis] - .5)) < .22
    np.testing.assert_allclose(dst, expected, atol=1.5, rtol=0, equal_nan=True)
    np.testing.assert_allclose(edges, 91, atol=15, rtol=0)
