"""Regression coverage for worker-driven, project-frame caption playback."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import threading

import numpy as np
import pytest

from lumen import live_captions as live, media_process
from lumen.caption_render import caption_filters, CaptionRenderError, font_identity
from lumen.media import ffmpeg_available, ffmpeg_binary
from lumen.model import CAPTION_ANIMATIONS, Caption, CaptionStyle, Project
from lumen.render import RenderCancelled


@pytest.fixture(scope='module')
def style():
    directory = os.environ.get('LUMEN_TEST_CJK_FONT_DIR')
    if directory is not None:
        from scripts.provision_test_font import FONT_FAMILY, verify_fixture
        selected = verify_fixture(directory)
        return CaptionStyle(font_family=FONT_FAMILY, font_directory=selected['font_directory'],
                            font_size=30, margin_bottom=28)
    for family in ('Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'DejaVu Sans', 'Arial'):
        value = CaptionStyle(font_family=family, font_size=30, margin_bottom=28)
        try:
            font_identity(value)
        except CaptionRenderError:
            continue
        return value
    pytest.skip('Install a local test face or set LUMEN_TEST_CJK_FONT_DIR')


def _project(style, *captions):
    return Project(width=640, height=360, fps_num=30000, fps_den=1001,
                   captions=list(captions), caption_style=style)


def _frame(width=640, height=360, alpha=255):
    frame = np.zeros((height, width, 4), dtype=np.uint8)
    frame[:, :, 3] = alpha
    return frame


def _box(frame):
    red = frame[:, :, 0]
    assert red.max() > 0
    y, x = np.nonzero(red > int(red.max()) * .45)
    return np.array((x.min(), y.min(), x.max() + 1, y.max() + 1))


def test_preflight_is_bounded_and_empty_frames_are_contiguous(monkeypatch):
    project = Project()
    cancel = threading.Event()
    assert live.supports(project)
    stage = live.CaptionStage(project, 32, 18, cancel)
    source = _frame(64, 18)[:, ::2]
    try:
        result = stage.apply(0, source, cancel)
        assert result.flags.c_contiguous and np.array_equal(result, source)
        for invalid in (source[:, :, :3], source.astype('f'), source[:-1]):
            with pytest.raises(CaptionRenderError):
                stage.apply(0, invalid, cancel)
        cancel.set()
        with pytest.raises(RenderCancelled):
            stage.apply(0, source, cancel)
        with pytest.raises(RenderCancelled):
            live.CaptionStage(project, 32, 18, cancel)
    finally:
        stage.close()
        stage.close()
    cancel.clear()
    with pytest.raises(CaptionRenderError, match='closed'):
        stage.apply(0, source, cancel)

    project.captions = [Caption('a', 0, 20, 'text')]
    assert live.supports(project)
    project.captions.append(Caption('b', 1, 10, 'overlap'))
    assert not live.supports(project)
    project.captions[1].layer = 1
    assert live.supports(project)
    project.caption_style.animation = 'unsupported'
    assert not live.supports(project)
    project.caption_style.animation = 'fade'
    project.captions[0].text = 'a' * 2049
    assert not live.supports(project)
    project.captions[0].text = 'a'
    from lumen.caption_layout import features
    monkeypatch.setattr(features, 'check_feature', lambda name: False)
    assert not live.supports(project)


def test_seek_hold_multiple_layers_and_worker_snapshot(style, monkeypatch):
    keys = [dict(frame=k, x=x, y=.24, interpolation=mode)
            for k, x, mode in [(0, .22, 'linear'), (10, .5, 'linear'), (20, .78, 'hold')]]
    cue = Caption('tracking', 123, 25, 'Track', tracking_keyframes=keys)
    bottom = Caption('title', 126, 10, 'Second', layer=2)
    project = _project(style, bottom, cue)
    cancel = threading.Event()
    source = _frame(320, 180, 50)
    before = source.copy()

    def blocked(*args, **kwargs):
        pytest.fail('Warm playback cannot start a subprocess')

    with ThreadPoolExecutor(max_workers=1) as pool:
        stage = pool.submit(live.CaptionStage, project, 320, 180, cancel).result(timeout=30)
        try:
            font_dir = Path(stage._tmp.name)
            monkeypatch.setattr(media_process, 'Popen', blocked)
            # A UI-side edit after handoff must not mutate the worker snapshot.
            cue.tracking_keyframes[0]['x'] = .95
            bottom.text = 'Edited'
            project.caption_style = CaptionStyle(font_size=1)
            frames = {n: pool.submit(stage.apply, n, source, cancel).result(timeout=10)
                      for n in (123, 122, 143, 148, 133, 142, 128, 147)}
            assert np.array_equal(frames[122], before) and np.array_equal(frames[148], before)
            assert np.array_equal(source, before)
            assert all(a.flags.c_contiguous and a.dtype == np.uint8 for a in frames.values())
            assert np.array_equal(frames[143], frames[147])
            assert np.array_equal(frames[133][:90], frames[142][:90])
            for n, x in ((123, .22), (128, .36), (133, .5), (142, .5), (143, .78)):
                l, t, r, b = _box(frames[n][:90])
                assert abs((l + r) / 2 - x * 320) <= 3
                assert abs((t + b) / 2 - .24 * 180) <= 3
            assert frames[128][90:, :, 0].max() > 220
            assert frames[142][90:, :, 0].max() == 0
            assert frames[128][:, :, 3].min() == 50 and frames[128][:, :, 3].max() == 255
            cancel.set()
            with pytest.raises(RenderCancelled):
                stage.apply(128, source, cancel)
        finally:
            stage.close()
    assert not font_dir.exists()


def test_wrapping_safe_margins_and_scaled_geometry(style):
    if style.font_family in ('Arial', 'DejaVu Sans'):
        pytest.skip('Chinese test face required')
    from scripts.verify_caption_layout import CHINESE, verify_bounds
    project = _project(style, Caption('wrapped', 0, 10, CHINESE, pos_x=1.0),
                       Caption('single', 10, 1, '一'))
    project.caption_style = replace(style, safe_margin_percent=10)
    cancel = threading.Event()
    bounds = []
    for factor in (1, 2):
        w, h = project.width // factor, project.height // factor
        stage = live.CaptionStage(project, w, h, cancel)
        try:
            frame = stage.apply(0, _frame(w, h), cancel)
            full = stage.apply(10, _frame(w, h), cancel)
            if factor == 1:
                verify_bounds(frame, project)
            bounds.append(_box(frame) * factor)
            assert _box(frame)[0] >= w * .10 and _box(frame)[2] <= w * .90
            assert abs(_box(full)[3] * factor - (360 - style.margin_bottom)) <= 3
            assert len(next(iter(stage._layouts.values()))[0].lines) > 1
        finally:
            stage.close()
    assert np.max(np.abs(bounds[0] - bounds[1])) <= 3
    assert project.captions[0].text == CHINESE


def test_failed_font_or_layout_is_never_a_silent_blank(style, monkeypatch):
    cancel = threading.Event()
    project = _project(style, Caption('too_many', 0, 10, 'Test\nTest'))
    project.caption_style = replace(style, max_lines=1)
    stage = live.CaptionStage(project, 640, 360, cancel)
    try:
        with pytest.raises(CaptionRenderError, match='cannot fit safely'):
            stage.apply(0, _frame(), cancel)
    finally:
        stage.close()
    paths = []

    def reject(style, cues, cache, *, check, run_process):
        paths.append(Path(cache))
        if len(paths) == 2:
            cancel.set()
            check()
        raise CaptionRenderError('Missing glyphs')

    monkeypatch.setattr(live, 'prepare_font', reject)
    with pytest.raises(CaptionRenderError, match='Missing glyphs'):
        live.CaptionStage(project, 640, 360, cancel)
    with pytest.raises(RenderCancelled):
        live.CaptionStage(project, 640, 360, cancel)
    assert all(not p.exists() for p in paths)


def test_lru_memory_repeated_seek_and_cancel_during_layout(style, monkeypatch):
    project = _project(style, *[Caption(str(i), i, 1, f'Line {i}') for i in range(6)])
    cancel = threading.Event()
    monkeypatch.setattr(live, '_CACHE_ITEMS', 2)
    monkeypatch.setattr(live, '_CACHE_BYTES', 20000)
    stage = live.CaptionStage(project, 640, 360, cancel)
    try:
        original = stage.apply(0, _frame(), cancel)
        for i in range(1, 5):
            stage.apply(i, _frame(), cancel)
            assert len(stage._cache) <= 2 and len(stage._layouts) <= 2
            assert 0 <= stage._bytes <= 20000
        assert np.array_equal(stage.apply(0, _frame(), cancel), original)
        monkeypatch.setattr(live, '_MAX_TILE_PIXELS', 1)
        with pytest.raises(CaptionRenderError, match='memory'):
            stage.apply(5, _frame(), cancel)
        from lumen import caption_layout

        def interrupt(*args, **kwargs):
            cancel.set()
            kwargs['check']()

        monkeypatch.setattr(caption_layout, 'layout_caption', interrupt)
        with pytest.raises(RenderCancelled):
            stage.apply(1, _frame(), cancel)
    finally:
        stage.close()
    assert not stage._cache and not stage._bytes


@pytest.mark.parametrize('animation', CAPTION_ANIMATIONS)
@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg needed as independent drawtext reference')
def test_animation_matches_drawtext_at_absolute_frame_boundaries(style, tmp_path, animation):
    cue = Caption('motion', 37, 16, 'Motion', pos_x=.53, pos_y=.45, slide_easing='ease-in-out')
    project = _project(replace(style, animation=animation, animation_frames=6), cue)
    filters = caption_filters(project, tmp_path, frame_offset=37)
    graph = tmp_path / 'drawtext.txt'
    graph.write_text(','.join(filters), encoding='utf-8')
    run = media_process.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
        'color=black:s=640x360:r=30000/1001,format=rgba', '-filter_script:v', str(graph),
        '-frames:v', '16', '-threads', '1', '-pix_fmt', 'rgba', '-f', 'rawvideo', 'pipe:1',
    ], capture_output=True, timeout=30, check=True)
    reference = np.frombuffer(run.stdout, np.uint8).reshape(16, 360, 640, 4)
    cancel = threading.Event()
    stage = live.CaptionStage(project, 640, 360, cancel)
    try:
        base = _frame()
        assert not stage.apply(36, base, cancel)[:, :, 0].any()
        assert not stage.apply(53, base, cancel)[:, :, 0].any()
        for i in (15, 0, 1, 3, 5, 7, 10, 13, 14):
            live_frame = stage.apply(37 + i, base, cancel)
            assert np.max(np.abs(_box(live_frame) - _box(reference[i]))) <= 3, (animation, i)
            assert abs(int(live_frame[:, :, 0].max()) - int(reference[i, :, :, 0].max())) <= 6
            delta = np.abs(live_frame[:, :, 0].astype('i2') - reference[i, :, :, 0])
            assert delta.mean() < 2.5
    finally:
        stage.close()
