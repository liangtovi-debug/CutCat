"""Geometric reference fit, bounded interchange and draft-only publication."""
from copy import deepcopy
from dataclasses import replace
import json
import shutil
from threading import Event
import time

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from lumen import reference_motion as motion, media_process
from lumen.clip_motion import ClipMotionKeyframe, evaluate_clip_motion
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.motion_plan import (BrandKit, MotionPoint, Shot, Storyboard, board_draft,
                               encode_motion, read_document, slice_motion)
from lumen.render import RenderEngine
from lumen.ui_motion_plan import MotionPlanDialog
from test_caption_render import latin_font
from test_ui import app, window, pump_until

W, H = 256, 144
RATE = '30000/1001'


def _sequence(kind='pan'):
    rng = np.random.default_rng(92)
    plane = cv2.GaussianBlur(rng.integers(0, 256, (H, W), dtype=np.uint8), (3, 3), .75)
    if kind == 'flat':
        plane[:] = 64
    if kind == 'local':
        plane[:80, :] = 64
        plane[:, 80:] = 64
    frames = []
    for i in range(16):
        phase = 0 if kind == 'static' else i
        transform = cv2.getRotationMatrix2D(((W-1)/2, (H-1)/2), 1.1*i if kind == 'rotation' else 0,
                                            1. + .0035*phase)
        transform[:, 2] += [1.125*phase, -.55*phase]
        frame = cv2.warpAffine(plane, transform, (W, H), borderMode=cv2.BORDER_REFLECT101)
        if kind == 'cut' and i >= 7:
            frame = rng.integers(0, 256, frame.shape, dtype=np.uint8)
        frames.append(frame)
    return np.stack(frames)


def _ff(*args, raw=None):
    return media_process.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                              '-filter_threads', '1', *map(str, args)], input=raw, check=True,
                             capture_output=True, timeout=30).stdout


def _write(path, frames):
    _ff('-f', 'rawvideo', '-s', f'{W}x{H}', '-r', RATE, '-pix_fmt', 'rgb24', '-i', 'pipe:0',
        '-vf', 'setsar=1', '-c:v', 'libx264', '-preset', 'ultrafast', '-threads:v', '1', '-pix_fmt', 'yuv420p',
        '-crf', '8', '-color_trc', 'bt709', '-color_primaries', 'bt709', '-colorspace', 'bt709',
        '-color_range', 'tv', path, raw=frames.tobytes())


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp('independent motion')
    ref, target = root / 'PRIVATE-reference.mp4', root / 'PRIVATE-target.mp4'
    _write(ref, np.repeat(_sequence()[..., None], 3, axis=3))
    images = np.full((18, H, W, 3), [12, 18, 53], dtype=np.uint8)
    images[:, 31:47, 120:136] = [240, 24, 17]
    _write(target, images)
    media = probe(target)
    p = Project(width=W, height=H, fps_num=30000, fps_den=1001, media=[media],
                clips=[Clip('target', media.id, 0, 7, 2, 14)])
    p.validate()
    return ref, p


@pytest.fixture(scope='module')
def fit(sources):
    ref, p = sources
    before = deepcopy(p)
    selected = motion.extract_reference_motion(p, p.clips[0], ref, 2, 12)
    assert selected.is_current() and p == before
    return selected


def board(keys=()):
    return Storyboard(30000, 1001, BrandKit(), (Shot(4, 7, 'Title'), Shot(0, 12, 'Motion', motion=keys)))


def test_reference_translation_scale_and_clock_against_known_ground_truth(fit):
    assert fit.min_points >= 20 and fit.max_residual <= 1.35
    assert [key.frame for key in fit.keys] == list(range(12))
    for key in fit.keys:
        f = key.frame + 2
        scale = (1 + .0035*f) / (1 + .0035*2)
        assert key.scale == pytest.approx(scale, abs=.0025)
        assert key.x*W == pytest.approx(1.125*(f - 2*scale), abs=.3)
        assert key.y*H == pytest.approx(-.55*(f - 2*scale), abs=.3)


@pytest.mark.parametrize('case', ['flat', 'static', 'local', 'cut', 'rotation'])
def test_no_keyframes_from_untrusted_motion(case):
    with pytest.raises(motion.ReferenceError):
        motion._estimate(_sequence(case), 7, Event(), lambda _: None, time.monotonic()+10)


@pytest.mark.parametrize('case', ['same', 'copy', 'cancel', 'start', 'count', 'short', 'existing', 'transform'])
def test_no_duplicate_motion_or_overwrite_of_source(sources, tmp_path, case):
    ref, original = sources
    p = deepcopy(original)
    c = p.clips[0]
    start, count, stop = 0, 12, Event()
    if case == 'same':
        ref = p.media[0].path
    if case == 'copy':
        ref = shutil.copyfile(p.media[0].path, tmp_path/'copy.mp4')
    if case == 'cancel': stop.set()
    if case == 'start': start = 10000
    if case == 'count': count = 3
    if case == 'short': start = 10
    if case == 'existing': c.motion_keyframes = [ClipMotionKeyframe(0, x=3.)]
    if case == 'transform': c.transform.scale = 1.3
    before = deepcopy(p)
    with pytest.raises(InterruptedError if case == 'cancel' else ValueError) as error:
        motion.extract_reference_motion(p, c, ref, start, count, cancel=stop)
    if case in ('same', 'copy'):
        assert str(error.value) == motion.SAME
    assert p == before


def test_legacy_file_keys_optional_and_pathless_v2_round_trip(tmp_path, fit, sources):
    path = tmp_path/'Motion.md'
    legacy = encode_motion(board())
    assert '"schema": "cutcat-motion-v1"' in legacy and '"motion"' not in legacy
    path.write_text(legacy, encoding='utf-8')
    assert read_document(path) == board()
    payload = encode_motion(board(fit.keys))
    assert '"schema": "cutcat-motion-v2"' in payload
    assert all(x not in payload for x in ('PRIVATE-', 'identity', 'source_path', str(sources[0].parent)))
    path.write_text(payload, encoding='utf-8')
    loaded = read_document(path)
    assert loaded == board(fit.keys)
    p = deepcopy(sources[1])
    p.width *= 2
    p.height *= 2
    before = deepcopy(p)
    draft = board_draft(p, p.clips[0], loaded)
    assert p == before and draft.duration_frames == 15
    assert not draft.clips[0].motion_keyframes
    clip = draft.clips[1]
    assert (clip.start, clip.duration, clip.source_in) == (3, 12, 2)
    assert clip.motion_keyframes[-1].x == pytest.approx(fit.keys[-1].x * p.width)
    assert clip.motion_keyframes[-1].y == pytest.approx(fit.keys[-1].y * p.height)
    assert clip.motion_keyframes[-1].scale == fit.keys[-1].scale
    assert Project.from_dict(draft.to_dict()) == draft
    p.clips[0].motion_keyframes = [ClipMotionKeyframe(0, x=2.)]
    with pytest.raises(ValueError):
        board_draft(p, p.clips[0], loaded)
    assert board_draft(p, p.clips[0], board()).clips[1].motion_keyframes


@pytest.mark.parametrize('bad', ['v1', 'duplicate', 'order', 'beyond', 'bool', 'huge', 'nan', 'path'])
def test_untrusted_motion_file_is_rejected(tmp_path, bad):
    raw = encode_motion(board((MotionPoint(0, 0., 0., 1.), MotionPoint(8, .1, -.1, 1.08))))
    record = json.loads(raw.split('```json\n')[1].split('\n```')[0])
    points = record['shots'][1]['motion']
    if bad == 'v1': record['schema'] = 'cutcat-motion-v1'
    if bad == 'duplicate': points[1]['frame'] = 0
    if bad == 'order': points.reverse()
    if bad == 'beyond': points[1]['frame'] = 12
    if bad == 'bool': points[0]['scale'] = True
    if bad == 'huge': points[0]['x'] = 1e17
    if bad == 'nan': points[0]['y'] = float('nan')
    if bad == 'path': points[0]['reference'] = '/external'
    path = tmp_path/'Motion.md'
    path.write_text('# Motion.md\n\n```json\n'+json.dumps(record)+'\n```\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid storyboard'):
        read_document(path)


def test_sparse_splits_interpolate_without_motion_discontinuity():
    keys = (MotionPoint(0, 0., 0., 1.), MotionPoint(9, .18, .09, 1.27))
    a, b = slice_motion(keys, 0, 5), slice_motion(keys, 5, 10)
    assert a[-1].frame == 4 and a[-1].x == pytest.approx(.08)
    assert b[0].frame == 0 and b[0].x == pytest.approx(.10)
    assert b[-1].frame == 4 and b[-1].scale == 1.27


def test_partial_solver_cancellation_returns_no_curve(sources):
    ref, p = sources
    cancelled = Event()
    before = deepcopy(p)
    def stop(progress):
        if progress > .45:
            cancelled.set()
    with pytest.raises(InterruptedError):
        motion.extract_reference_motion(p, p.clips[0], ref, 2, 12,
                                        cancel=cancelled, progress=stop)
    assert cancelled.is_set() and p == before


def test_reference_changed_before_review_does_not_enter_the_storyboard(
        sources, tmp_path, window, app, monkeypatch):
    ref, original = sources
    copy = shutil.copyfile(ref, tmp_path/'temporary.mp4')
    window.editor = Editor(deepcopy(original))
    window.refresh()
    form = MotionPlanDialog(window, window.project.clips[0], board())
    form.show()
    form.table.setCurrentCell(1, 3)
    form.motion_button.click()
    dialog = form.motion_dialog
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(copy), ''))
    dialog.extract.click()
    pump_until(app, lambda: not window.jobs, timeout=25)
    assert dialog.table.rowCount() == 12
    copy.write_bytes(b'replaced after analysis')
    dialog.use.click()
    assert form.motion_dialog is dialog and not form._read().shots[1].motion
    assert window.project == original
    dialog.reject()
    form.reject()


def test_real_draft_motion_survives_save_reopen_and_export(sources, fit, tmp_path, latin_font):
    _, p = sources
    draft = board_draft(p, p.clips[0], board(fit.keys))
    draft.caption_style.font_family = latin_font
    draft.caption_style.font_size = 16
    draft.caption_style.margin_bottom = 8
    path = tmp_path/'draft.lumen'
    draft.save(path)
    reopened = Project.load(path)
    engine = RenderEngine(timeout=35)
    try:
        output = engine.render(reopened, tmp_path/'animated.mp4')
    finally:
        engine.close()
    raw = _ff('-i', output, '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1')
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(frames) == 15
    for f in (0, 5, 11):
        rgb = frames[3+f]
        y, x = np.where((rgb[..., 0] > 170) & (rgb[..., 1] < 72) & (rgb[..., 2] < 72))
        dx, dy, scale, _ = evaluate_clip_motion(reopened.clips[1].motion_keyframes, f)
        assert x.mean() == pytest.approx((W-1)/2 + dx, abs=1.6)
        assert y.mean() == pytest.approx((H-1)/2 + (38.5-(H-1)/2)*scale + dy, abs=1.6)
    assert not p.clips[0].motion_keyframes


def test_ui_explicit_edit_remove_split_and_review_loaded_document(window, app, sources, tmp_path, monkeypatch):
    ref, original = sources
    window.editor = Editor(deepcopy(original))
    window.refresh()
    before = deepcopy(window.project)
    drafts = []
    monkeypatch.setattr(window, '_open_movie_draft', lambda draft, **kw: drafts.append(draft))
    form = MotionPlanDialog(window, window.project.clips[0], board())
    form.show()
    app.processEvents()
    form.table.setCurrentCell(1, 3)
    form.motion_button.click()
    dialog = form.motion_dialog
    assert dialog.table.rowCount() == 0 and not window.jobs
    dialog.first.setValue(2)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(ref), ''))
    dialog.extract.click()
    pump_until(app, lambda: not window.jobs, timeout=25)
    assert dialog.table.rowCount() == 12, dialog.status.text()
    dialog.table.selectRow(3)
    dialog.remove.click()
    dialog.table.item(10, 1).setText('7.5')
    dialog.use.click()
    stored = form._read()
    assert len(stored.shots[1].motion) == 11 and stored.shots[1].motion[-1].x == .075
    form.move(-1)
    form.split()
    split = form._read()
    assert split.shots[0].motion and split.shots[1].motion
    path = tmp_path/'Motion.md'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(path), ''))
    form.save('motion')
    form.clear_motion.click()
    assert not form._read().shots[1].motion
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    form.load(False)
    assert form._read() == split and not form.confirm_import.isHidden()
    form.publish()
    assert not drafts
    form.confirm_import.setChecked(True)
    form.publish()
    assert len(drafts) == 1 and drafts[0].clips[1].motion_keyframes
    assert window.project == before and not window.editor.can_undo
