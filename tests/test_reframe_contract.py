"""Auto-Reframe protection and affine coverage independent of the UI."""
from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from lumen import auto_reframe as ar, face_detect
from lumen.clip_composite import ClipComposite
from lumen.clip_mask import ClipMask, SpatialKeySettings
from lumen.clip_motion import ClipMotionKeyframe as Key, evaluate_clip_motion
from lumen.clip_transform import ClipTransform
from lumen.effect_track import EffectTrackClip
from lumen.model import Clip, ClipEffect, Editor, Media, Project
from lumen.video_transition import VideoTransition


def _editor():
    p = Project(width=320, height=180, fps_num=24, fps_den=1,
                media=[Media('m', 'video.mp4', 'video', 20., 320, 180, True, True, 24, 1)],
                clips=[Clip('a', 'm', 0, 0, 0, 48), Clip('b', 'm', 0, 48, 72, 48),
                       Clip('audio', 'm', 2, 0, 0, 96)])
    editor = Editor(p)
    editor.update_clip('b', gain_db=-3.)
    editor.update_clip('b', muted=True)
    assert editor.undo() and editor.can_redo
    return editor


def _keys():
    return [Key(0, scale=3.2), Key(47, x=60, scale=3.2)]


def _history(ed):
    return deepcopy((ed.project, ed.revision, ed.session_id, ed._undo, ed._redo))


@pytest.mark.parametrize('kind', [
    'chroma_key_green', 'chroma_key_blue', 'chroma_key:#aabbcc', 'mirror_split',
    'fisheye_lens', 'portrait_cutout', 'matte_layer', 'motion', 'mask', 'key',
    'blend', 'split', 'pip', 'interpolation', 'stabilization', 'transition',
    'lock', 'lock_audio', 'audio',
])
def test_reframe_refuses_unsafe_edit_before_decoding_and_at_commit(kind):
    ed = _editor()
    p = ed.project
    a = p.clips[0]
    if kind == 'matte_layer':
        p.effect_clips.append(EffectTrackClip('fg', 'Foreground', 0, 47, 5,
                                             [ClipEffect('m', 'portrait_cutout', .6)]))
    elif kind == 'motion':
        a.motion_keyframes = [Key(-1, opacity=.1, interpolation='bezier(0.2,0,0.8,1)'), Key(55)]
    elif kind == 'mask':
        a.mask = ClipMask('ellipse')
    elif kind == 'key':
        a.spatial_key = SpatialKeySettings(mode='chroma')
    elif kind == 'blend':
        a.composite = ClipComposite(blend_mode='multiply')
    elif kind == 'split':
        a.composite = ClipComposite(split_side='bottom')
    elif kind == 'pip':
        a.transform = ClipTransform(x=20, scale=.5)
    elif kind == 'interpolation':
        a.frame_interpolation = 'blend'
    elif kind == 'stabilization':
        a.stabilization.enabled = True
    elif kind == 'transition':
        p.video_transitions.append(VideoTransition('v', 'a', 'b', 8))
    elif kind in ('lock', 'lock_audio'):
        p.track_edit_locks[0 if kind == 'lock' else 2] = True
    elif kind != 'audio':
        a.effects.append(ClipEffect('effect', kind, .5))
    p.validate()
    before = _history(ed)
    target = 'audio' if kind == 'audio' else 'a'
    with pytest.raises(ValueError):
        ed.check_auto_reframe(target, 144, 256)
    with pytest.raises(ValueError):
        ed.apply_auto_reframe(target, _keys(), 144, 256)
    assert ed.project is p and _history(ed) == before


def test_unaffected_layer_and_disabled_fx_are_not_fences():
    ed = _editor()
    p = ed.project
    p.clips[0].effects.append(ClipEffect('fx', 'chroma_key_blue', .5, enabled=False))
    p.effect_clips.append(EffectTrackClip('fg', 'Later', 0, 48, 5,
                                         [ClipEffect('m', 'portrait_cutout', .6)]))
    p.track_edit_locks[2] = True
    p.validate()
    before = deepcopy(p)
    assert ed.apply_auto_reframe('a', _keys(), 320, 180)
    assert ed.project.effect_clips == before.effect_clips
    assert ed.undo() and ed.project == before


@pytest.mark.parametrize('size,keys', [
    ((True, 320), _keys()), ((145, 256), _keys()), ((144, 7690), _keys()),
    ((0, 10), _keys()), ((144, 256), []), ((144, 256), [Key(0)]),
    ((144, 256), [Key(-1), Key(47)]), ((144, 256), [Key(0), Key(48)]),
    ((144, 256), [Key(0), Key(0), Key(47)]), ((144, 256), [Key(0), Key(47, opacity=.1)]),
    ((144, 256), [Key(0), Key(47, scale=1.3)]),
])
def test_bad_result_keeps_prior_undo_and_redo(size, keys):
    ed = _editor()
    before = _history(ed)
    with pytest.raises(ValueError):
        ed.apply_auto_reframe('a', keys, *size)
    assert _history(ed) == before


@pytest.mark.parametrize('notify', ['nested', 'mutate', 'raise'])
def test_publication_rollback_preserves_project_identity_and_both_history_stacks(notify):
    ed = _editor()
    p = ed.project
    before = _history(ed)

    def changed():
        assert ed.project is not p
        assert (ed.project.width, ed.project.height) == (144, 256)
        assert ed.project.clips[0].motion_keyframes == _keys()
        if notify == 'nested':
            ed.undo()
        elif notify == 'mutate':
            ed.project.name = "unexpected"
        else:
            raise ValueError("refresh error")

    with pytest.raises(ValueError):
        ed.apply_auto_reframe('a', _keys(), 144, 256, on_changed=changed)
    assert ed.project is p and _history(ed) == before
    assert ed.redo() and ed.project.clips[1].muted


@pytest.mark.parametrize('width,height,aw,ah', [
    (144, 256, 144, 81), (1080, 1920, 1080, 608), (478, 200, 356, 200),
    (256, 144, 81, 144), (1920, 1080, 1920, 1080), (480, 480, 267, 480),
])
@pytest.mark.parametrize('angle', [-180, -90, -27, 0, 31, 90, 180])
@pytest.mark.parametrize('mirror_x,mirror_y', [(False, False), (True, False), (False, True), (True, True)])
def test_every_interpolated_inverse_corner_hits_real_pixels(width, height, aw, ah, angle, mirror_x, mirror_y):
    transform = ClipTransform(rotation=angle, mirror_x=mirror_x, mirror_y=mirror_y)
    samples = [(0, 0., 1.), (7, 1., 0.), (12, 0., 0.), (22, 1., 1.)]
    keys = ar.build_reframe_keyframes(samples, aw, ah, width, height, active_size=(aw, ah),
                                      transform=transform, opacity=.43)
    corners = np.array([[0, 0], [0, height-1], [width-1, 0], [width-1, height-1]])
    origin = np.array([(width-1)/2, (height-1)/2])
    padding = np.array([(width-aw)//2, (height-ah)//2])
    a = math.radians(angle)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    signs = [-1 if mirror_x else 1, -1 if mirror_y else 1]
    for i in range(23):
        x, y, scale, opacity = evaluate_clip_motion(keys, i)
        assert 1 <= scale <= 4 and opacity == .43
        coords = ((corners - origin - [x, y]) @ rotation) * signs / scale + origin - padding
        assert np.all(coords >= -1e-8)
        assert np.all(coords <= np.array([aw-1, ah-1]) + 1e-8)


def test_yunet_entry_point_and_blank_occlusion(monkeypatch):
    blank = np.full((90, 160, 3), 127, np.uint8)
    landmark = (30., 20.)
    face = face_detect.DetectedFace(0, 20, 10, 40, 50, *([landmark]*5), .96)
    monkeypatch.setattr(face_detect, 'detect_faces_rgb_u8', lambda rgb: (face,))
    x, y, gray = ar.estimate_subject_center_norm(blank)
    assert x == .25 and y == pytest.approx(32.5 / 90)
    monkeypatch.setattr(face_detect, 'detect_faces_rgb_u8', lambda rgb: ())
    gray[20:40, 10:50] = 255
    assert ar.estimate_subject_center_norm(blank, gray)[:2] == (None, None)


def test_fractional_origin_and_slow_motion_share_one_sample():
    seek, filters, indices = ar._sample_plan(Fraction(7, 3), Fraction(1, 4),
                                             list(range(8)), 8, Fraction(24000, 1001), Fraction(13, 3))
    assert not seek and indices == [0, 0, 0, 1, 1, 1, 1, 2]
    assert 'fps=fps=24000/1001:start_time=0' in filters
    assert 'trim=start_frame=2:end_frame=5' in filters


def test_limit_and_cancellation_before_open(tmp_path):
    cancel = Event()
    args = dict(src_w=320, src_h=180, target_w=144, target_h=256,
                source_in_frame=0, duration_frames=1, project_fps=Fraction(24))
    for location in ('https://example.invalid/x.mov', '//share/test.mp4'):
        with pytest.raises(ValueError):
            ar.analyze_clip_reframe(location, **args)
    with pytest.raises(ValueError, match='18000'):
        ar.analyze_clip_reframe(tmp_path / 'missing.mp4', **dict(args, duration_frames=18001))
    cancel.set()
    with pytest.raises(RuntimeError, match='cancelled'):
        ar.analyze_clip_reframe(Path('missing.mp4'), cancel=cancel, **args)


@pytest.mark.parametrize('stride,speed', [(1, Fraction(1)), (3, Fraction(3, 2)), (8, Fraction(1, 4))])
def test_long_sampler_parses_and_returns_exact_indices(stride, speed):
    import subprocess
    from lumen.media import ffmpeg_binary

    # Track the identity of all 384 samples via a lossless constant luma index.
    frames = list(range(0, 384*stride, stride))
    rate = Fraction(24)
    origin = Fraction(0)
    duration = frames[-1] + 1
    seek, filters, indices = ar._sample_plan(origin, speed, frames, duration, rate, duration*speed)
    assert not seek
    numbers = [math.floor(f*speed) for f in frames]
    values = np.arange(numbers[-1]+1, dtype=np.uint16).astype(np.uint8)
    raw = np.broadcast_to(values[:, None, None], (len(values), 4, 4)).tobytes()
    result = subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'gray',
        '-s', '4x4', '-framerate', str(rate), '-protocol_whitelist', 'pipe', '-i', 'pipe:0',
        '-vf', ','.join(filters), '-fps_mode', 'passthrough', '-threads:v', '1',
        '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1',
    ], input=raw, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr[:125]
    out = np.frombuffer(result.stdout, np.uint8).reshape(-1, 4, 4)
    assert len(out) == len(set(numbers))
    np.testing.assert_array_equal(out[indices, 0, 0], values[numbers])


def test_missing_face_is_not_replaced_by_larger_bystander(tmp_path, monkeypatch):
    from test_face_tracking import face
    from dataclasses import replace
    from test_reframe_media import _target
    media = _target(tmp_path)
    # The smaller continuous track goes behind an obstruction for two samples.
    # A distant bystander briefly appears there. Pixel saliency must not
    # substitute the moving yellow test target for the established track.
    bystander = replace(face(180), w=90, h=90)
    detections = iter([(face(35),), (face(39),), (bystander,), (bystander,),
                       (face(43), bystander), (face(48),), (face(51),)])
    monkeypatch.setattr(face_detect, 'detect_faces_rgb_u8', lambda *a, **kw: next(detections))
    keys = ar.analyze_clip_reframe(media.path, src_w=320, src_h=180, target_w=144, target_h=256,
                                   source_in_frame=0, duration_frames=48, project_fps=Fraction(24))
    assert all(k.x > 95 for k in keys)


def test_decode_caps_and_rejects_file_changed_during_analysis(tmp_path, monkeypatch):
    from lumen import media_process
    from lumen.source_viewer import SAFE_INPUT_FORMATS, MAX_SOURCE_PIXELS
    from test_reframe_media import _target
    media = _target(tmp_path)
    invoked = []
    launch = media_process.Popen

    def checked(command, **options):
        for key, value in (('-protocol_whitelist', 'file,pipe'), ('-format_whitelist', SAFE_INPUT_FORMATS),
                           ('-max_pixels', str(MAX_SOURCE_PIXELS)), ('-filter_threads', '1')):
            assert command.count(key) == 1
            assert command[command.index(key)+1] == value and command.index(key) < command.index('-i')
        invoked.append(command)
        return launch(command, **options)

    def change(fraction):
        if fraction == 1:
            Path(media.path).write_bytes(b'changed')

    monkeypatch.setattr(media_process, 'Popen', checked)
    with pytest.raises(ValueError, match='Source changed'):
        ar.analyze_clip_reframe(media.path, src_w=320, src_h=180, target_w=144, target_h=256,
                                source_in_frame=0, duration_frames=48, project_fps=Fraction(24),
                                progress=change)
    assert len(invoked) == 2


def test_replacement_between_submit_and_worker_is_rejected(tmp_path):
    from lumen.color_picker_source import _source_identity
    path = tmp_path / 'submitted.mov'
    path.write_bytes(b'first')
    identity = _source_identity(path)
    other = tmp_path / 'replacement.mov'
    other.write_bytes(b'other')
    other.replace(path)
    with pytest.raises(ValueError, match='Source changed'):
        ar.analyze_clip_reframe(path, src_w=320, src_h=180, target_w=144, target_h=256,
                                source_in_frame=0, duration_frames=48, project_fps=Fraction(24),
                                expected_identity=identity)
