"""Moving local details, confidence gates, source-time brushes and real outputs."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from threading import Event

import numpy as np
import pytest

from lumen import foreground_matting, matte_refine as matte, matte_tracking as motion
from lumen.alpha_webm import export_portrait_webm
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.media import ffmpeg_binary, probe
from lumen import media_process
from lumen.model import Clip, ClipEffect, Editor, Project
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from lumen.timing import ClipTimeMap
from test_ui import app, window, pump_until

W, H = 160, 96


def _ff(*args, data=None):
    return media_process.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                              '-filter_threads', '1', *map(str, args)], input=data,
                             check=True, capture_output=True, timeout=25).stdout


def center(source_index):
    return 32 + source_index * 4, 34 + source_index


def points(index):
    x, y = center(index)
    return [[x/(W-1), y/(H-1)], [(x+2)/(W-1), (y+1)/(H-1)]]


@pytest.fixture(scope='module')
def movie(tmp_path_factory):
    path = tmp_path_factory.mktemp('moving-stroke')/'detail.mp4'
    tile = np.random.default_rng(112).integers(30, 230, (25, 25), dtype=np.uint8)
    pixels = np.full((14, H, W, 3), [232, 8, 7], np.uint8)
    for n, image in enumerate(pixels):
        x, y = center(n)
        image[y-12:y+13, x-12:x+13, 1] = tile
    _ff('-f', 'rawvideo', '-pix_fmt', 'rgb24', '-r', '24', '-s', '160x96', '-i', 'pipe:0',
        '-c:v', 'libx264', '-threads:v', '1', '-preset', 'ultrafast', '-crf', '0',
        '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-pix_fmt', 'yuv420p', path, data=pixels.tobytes())
    media = probe(path)
    clip = Clip('v', media.id, 0, 3, 2, 8, effects=[ClipEffect('cut', 'portrait_cutout', 1.)])
    item = Project(width=W, height=H, fps_num=24, media=[media], clips=[clip])
    item.validate()
    return item


def follow(p, data, selected=0, anchor=3, first=1, end=7, **kwargs):
    return motion.follow_stroke(p, 'v', data, selected, anchor, first, end,
                                cancel=kwargs.pop('cancel', Event()), progress=lambda _: None, **kwargs)


@pytest.mark.parametrize('keep', [True, False])
def test_original_order_reverse_time_and_outside_intervals_preserved(movie, keep):
    clip = movie.clips[0]
    old = matte.make_stroke(clip, 0, 8, keep, .04, points(5))
    other = matte.make_stroke(clip, 0, 8, not keep, .04, [[.2, .2]])
    data = dict(matte.defaults(), strokes=[other, old, other])
    before = deepcopy(data)
    result = follow(movie, data, 1)
    assert data == before and len(result.strokes) == 10
    assert result.strokes[0] == result.strokes[-1] == other
    assert result.strokes[1] == dict(old, end='3')
    assert result.strokes[-2] == dict(old, first='9')
    assert result.strokes[result.selected]['points'] == old['points']
    assert result.confidence >= .76
    for local in range(1, 7):
        actual = result.strokes[local+1]
        assert actual['keep'] == keep and actual['radius'] == old['radius']
        np.testing.assert_allclose(actual['points'], points(2+local), atol=1e-6)
        assert actual['first'] == str(2+local)
        assert actual['end'] == str(3+local)


def test_fractional_retime_reuses_decoded_frames_and_preserves_clock(movie):
    clip = replace(movie.clips[0], time_map=ClipTimeMap(2, 6, Fraction(1, 2)))
    p = replace(movie, clips=[clip])
    p.validate()
    data = dict(matte.defaults(), strokes=[matte.make_stroke(clip, 3, 4, True, .04, points(3))])
    result = follow(p, data, first=0, end=8)
    assert len(result.strokes) == 8
    for i, s in enumerate(result.strokes):
        assert Fraction(s['first']) == 2 + Fraction(i, 2)
        assert Fraction(s['end']) == 2 + Fraction(i+1, 2)
        np.testing.assert_allclose(s['points'], points(2+i//2), atol=1e-6)
    assert matte.active_strokes(dict(data, strokes=result.strokes), clip, 5) == [(5, result.strokes[5])]


def test_long_range_rejected_before_decoder_start(movie, monkeypatch):
    p = replace(movie, clips=[replace(movie.clips[0], duration=80)])
    clip = p.clips[0]
    data = dict(matte.defaults(), strokes=[matte.make_stroke(clip, 3, 4, True, .04, points(5))])
    monkeypatch.setattr(motion, '_decode', lambda *args: pytest.fail('Out-of-budget decode'))
    with pytest.raises(motion.TrackingError, match='60 frames'):
        follow(p, data, first=0, end=61)


def test_replacement_after_decode_rejects_all_tracked_frames(movie, monkeypatch):
    clip = movie.clips[0]
    data = dict(matte.defaults(), strokes=[matte.make_stroke(clip, 3, 4, True, .04, points(5))])
    before = deepcopy(data)
    identity = motion._source_identity(movie.media[0].path)
    identities = iter([identity, ('replaced',)])
    monkeypatch.setattr(motion, '_source_identity', lambda _: next(identities))
    with pytest.raises(motion.TrackingError, match='Source changed'):
        follow(movie, data)
    assert data == before


@pytest.mark.parametrize('case', ['flat', 'ambiguous', 'occluded', 'edge', 'cancel',
                                   'full', 'span', 'inactive', 'changed', 'geometry'])
def test_doubtful_proposals_do_not_change_original(movie, monkeypatch, case):
    p = deepcopy(movie)
    clip = p.clips[0]
    data = dict(matte.defaults(), strokes=[matte.make_stroke(clip, 3, 4, False, .04, points(5))])
    params = {}
    if case == 'full': data['strokes'] *= 128
    if case == 'span': params['end'] = 2
    if case == 'inactive': params['anchor'] = 4
    if case == 'changed': params['expected_source'] = ('other',)
    if case == 'geometry':
        clip.beauty.enabled = True
        clip.beauty.slim_face = .4
    if case == 'edge': data['strokes'][0]['points'] = [[0., .5]]
    if case == 'cancel':
        token = Event()
        token.set()
        params['cancel'] = token
    if case in ('flat', 'ambiguous', 'occluded'):
        images = np.zeros((6, H, W), np.uint8)
        if case == 'ambiguous':
            pattern = np.random.default_rng(7).integers(0, 255, (H, 6), dtype=np.uint8)
            images[:] = np.tile(pattern, (1, W//6+1))[:, :W]
        if case == 'occluded':
            images[:] = np.random.default_rng(8).integers(0, 255, (H, W), dtype=np.uint8)
            images[-1] = 0
        monkeypatch.setattr(motion, '_decode', lambda *_args: images)
    before = deepcopy(data), deepcopy(p)
    with pytest.raises(InterruptedError if case == 'cancel' else motion.TrackingError) as caught:
        follow(p, data, **params)
    if case in ('occluded', 'ambiguous'):
        assert 'Tracking lost' in str(caught.value)
    assert (data, p) == before


def _open(w, app, movie, monkeypatch):
    monkeypatch.setattr(foreground_matting, 'portrait_matte_rgb_u8',
                        lambda rgb, **kw: np.zeros(rgb.shape[:2], np.float32))
    w.editor = Editor(deepcopy(movie))
    w.refresh()
    w.select_clip('v')
    w.select_clip_effect('cut')
    w.seek_frame(6)
    w.show()
    d = w._refine_cutout()
    pump_until(app, lambda: not w.jobs, timeout=18)
    assert d._frame == 3 and d.canvas.isEnabled(), d.note.text()
    d.radius.setValue(4)
    d._paint(points(5))
    assert not d.track.isEnabled()
    d.scope.setCurrentIndex(2)
    d.first.setValue(1)
    d.last.setValue(6)
    assert d.track.isEnabled()
    return d


def test_editor_cancel_and_lost_target_keep_original(movie, window, app, monkeypatch):
    d = _open(window, app, movie, monkeypatch)
    original = deepcopy(d._data)
    d.track.click()
    assert d._tracking and not d.apply.isEnabled()
    d.track.click()
    pump_until(app, lambda: not window.jobs, timeout=12)
    assert not d._tracking and d._data == original
    assert not window.editor.can_undo
    monkeypatch.setattr(motion, '_decode', lambda *_args: np.zeros((6, H, W), np.uint8))
    d.track.click()
    pump_until(app, lambda: not window.jobs, timeout=12)
    assert d._data == original
    assert '纹理' in d.note.text() or 'textured' in d.note.text()
    d.reject()
    assert not window.editor.can_undo


def test_user_can_follow_an_earlier_stroke_without_touching_a_later_one(movie, window, app, monkeypatch):
    d = _open(window, app, movie, monkeypatch)
    d.tool.setCurrentIndex(1)
    d._paint([[.78, .42]])
    untouched = deepcopy(d._data['strokes'][1])
    assert d.stroke.currentData() == 1
    d.stroke.setCurrentIndex(0)
    d.stroke.activated.emit(0)
    assert d.canvas.highlight == d._data['strokes'][0]
    d.track.click()
    pump_until(app, lambda: not window.jobs, timeout=12)
    assert len(d._data['strokes']) == 7 and d._data['strokes'][-1] == untouched
    assert d._data['strokes'][d.stroke.currentData()]['points'] == points(5)
    monkeypatch.setattr(d, '_same_source', lambda _: False)
    d.commit()
    assert window.matte_dialog is d and not window.editor.can_undo
    d.reject()


def _decode(path, *, webm=False):
    pixels = _ff(*(['-c:v', 'libvpx-vp9'] if webm else []), '-i', path, '-an',
                 '-pix_fmt', 'rgba', '-f', 'rawvideo', 'pipe:1')
    return np.frombuffer(pixels, np.uint8).reshape(-1, H, W, 4)


def test_editor_tracking_undo_save_preview_and_transparent_delivery(movie, window, app, monkeypatch, tmp_path):
    w = window
    d = _open(w, app, movie, monkeypatch)
    before = w.project.to_dict()
    original = deepcopy(d._data)
    for attempt in range(2):
        d.track.click()
        pump_until(app, lambda: not w.jobs, timeout=15)
        assert len(d._data['strokes']) == 6, d.note.text()
        assert d._data['strokes'][d.stroke.currentData()]['points'] == points(5)
        assert w.project.to_dict() == before and not w.editor.can_undo
        if attempt == 0:
            d.undo.click()
            assert d._data == original
    d.sample.setValue(6)
    d.read.click()
    pump_until(app, lambda: not w.jobs, timeout=15)
    d.view.setCurrentIndex(1)
    d._render()
    assert d.canvas.image.pixelColor(*center(8)).red() == 255
    assert d.canvas.image.pixelColor(*center(5)).red() == 0
    d.apply.click()
    assert w.matte_dialog is None and len(w.editor._undo) == 1
    result = w.project.to_dict()
    w.undo()
    assert w.project.to_dict() == before
    w.redo()
    assert w.project.to_dict() == result
    path = tmp_path / 'tracked.lumen'
    w.project.save(path)
    p = Project.load(path)
    assert p.to_dict() == result
    engine = RenderEngine(timeout=40)
    try:
        delivery = _decode(engine.render(p, tmp_path/'tracked.mp4'))[3:11]
        preview = _decode(engine.preview(p))[3:11]
        source_alpha = _decode(export_portrait_webm(p, 'v', tmp_path/'tracked.webm'), webm=True)
        snap = capture_range_preview(p, 3, 11)
        try:
            interval = _decode(snap.path)
        finally:
            snap.close()
        still = capture_final_frame_preview(p, 9)
        assert np.frombuffer(still.rgb_bytes, np.uint8).reshape(H, W, 3)[42, 64, 0] > 150
        for i in range(8):
            x, y = center(2+i)
            assert source_alpha[i, y, x, 3] == (255 if 1 <= i <= 6 else 0)
            for output in (preview, interval, delivery):
                assert (output[i, y, x, 0] > 150) == (1 <= i <= 6)
            if i == 6:
                assert source_alpha[i, 39, 52, 3] == 0
                assert all(output[i, 39, 52, 0] < 40 for output in (preview, interval, delivery))
    finally:
        engine.close()
