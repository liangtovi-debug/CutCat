"""Shared text, shape and project-clock contracts. No audio or network."""
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from lumen import gpu_titles, hdr_captions, live_captions
from lumen.caption_render import caption_filters
from lumen.media import ffmpeg_binary
from lumen.media_process import run
from lumen.model import CAPTION_ANIMATIONS, Caption
from lumen.render import RenderCancelled, RenderError
from test_live_captions import _frame, _project, style
from test_hdr_captions import _white


def _scene(style, *cues, **options):
    return _project(replace(style, animation='karaoke', color='#00FF00', outline_width=0,
                            karaoke_highlight_color='#FF0000', **options), *cues)


def test_gpu_stage_uses_the_same_cached_tile_and_same_clock(style):
    p = _scene(style, Caption('a', 12, 9, 'Test Test'))
    assert gpu_titles.supports(p)
    evt = Event()
    stage = gpu_titles.TitleStage(p, 640, 360, evt)
    try:
        a, = stage.tiles(12, evt)
        b, = stage.tiles(16, evt)
        assert a.tile is not b.tile
        assert a.tile is stage.tiles(15, evt)[0].tile
        assert b.tile is stage.tiles(20, evt)[0].tile
        assert stage.tiles(21, evt) == ()
        assert (a.x, a.y, a.alpha) == (b.x, b.y, b.alpha)
        assert a.alpha == 1
        for tile, lit in ((a, False), (b, True)):
            rgba = np.asarray(tile.tile.image)
            assert rgba[..., 0].max() == 255
            assert rgba[..., 1].max() == (0 if lit else 255)
    finally:
        stage.close()


@pytest.mark.parametrize('transfer', ['smpte2084', 'arib-std-b67'])
def test_hdr_highlight_is_an_independent_color_coefficient(style, transfer):
    pytest.importorskip('PyOpenColorIO')
    p = _scene(style, Caption('a', 1, 4, 'M M', pos_y=.5))
    p.width, p.height = 224, 104
    p.caption_style.color = '#000000'
    p.caption_style.karaoke_highlight_color = '#FFFFFF'
    p.caption_style.font_size = 52
    stage = hdr_captions.HDRCompositor(p, transfer, 203, Event())
    try:
        for t in (0, 4, 2, 3, 1, 5):
            data = np.full(224*104*3//2, 512, '<u2')
            y = data[:224*104].reshape(104, 224)
            y[:] = 64
            stage.apply(t, data, lambda: None)
            expected = _white(transfer, 203)
            assert abs(int(y[:, :112].max()) - (expected if 1 <= t < 5 else 64)) <= 1
            assert abs(int(y[:, 112:].max()) - (expected if 3 <= t < 5 else 64)) <= 1
            assert np.all(data[224*104:] == 512)
    finally:
        stage.close()


@pytest.mark.parametrize('effect', ['box_enabled', 'shadow_enabled'])
def test_hdr_never_mixes_additional_colors_into_glyph_weights(style, effect):
    p = _scene(style, Caption('a', 0, 4, 'ABC'), **{effect: True})
    with pytest.raises(RenderError, match='[Kk]araoke'):
        hdr_captions.check_captions(p, 4)



def test_hdr_mask_distinguishes_outline_body_highlight_even_without_ocio(style):
    p = _scene(style, Caption('a', 2, 5, 'M M', pos_y=.5))
    p.caption_style.outline_width = 2
    p.caption_style = hdr_captions._coverage_style(p.caption_style)
    evt = Event()
    stage = hdr_captions._Coverage(p, 640, 360, evt)
    try:
        for t in (1, 2, 3, 4, 6, 7, 2):
            rgba = stage.apply(t, _frame(alpha=0), evt)
            assert rgba[..., 0].max() == (255 if 2 <= t < 4 else 0)
            assert rgba[..., 1].max() == (255 if 2 <= t < 7 else 0)
            for part, start in ((rgba[:, :320], 2), (rgba[:, 320:], 4)):
                assert part[..., 2].max() == (255 if start <= t < 7 else 0)
    finally:
        stage.close()


def test_cluster_cuts_timing_and_graph_bound():
    from lumen.caption_karaoke import boundaries
    groups = ['剪', '辑', 'e\u0301', 'e\u0301', '👩\u200d💻', '口\ufe00']
    text = '剪辑 e\u0301\ne\u0301\t👩\u200d💻口\ufe00'
    steps = boundaries(text, 17)
    assert [n for n, _ in steps] == [0, 2, 5, 8, 11, 14]
    assert [text[a:b].strip() for a, b in zip([0] + [k for _, k in steps],
                                              [k for _, k in steps])] == groups
    assert boundaries(text, 1) == ((0, len(text)),)
    assert boundaries('abc', 30) == ((0, 3),)
    assert boundaries('A B C D', 2) == ((0, 3), (1, 7))
    assert boundaries('字' * 2000, 1000) == tuple((50*i, (i+1)*100) for i in range(20))


def test_auto_wrap_preserves_clusters_and_source_clock(style):
    from PIL import ImageFont
    from lumen.caption_layout import layout_caption
    from lumen.caption_karaoke import plan
    text = 'e\u0301' * 12 + ' ABC'
    p = _scene(style, Caption('a', 0, 31, text))
    stage = live_captions.CaptionStage(p, 640, 360, Event())
    try:
        face = ImageFont.truetype(str(stage._font), 30, layout_engine=ImageFont.Layout.RAQM)
        for width in (100, 550):
            layout = layout_caption(text, stage._font, 30, width, 340)
            spec = plan(p.captions[0], layout, face)
            assert (len(layout.lines) > 1) == (width == 100)
            assert spec.starts == (0, 15)
            assert ''.join(r.text for r in spec.runs if r.start == 0) == 'e\u0301' * 12
            assert [r.text for r in spec.runs if r.start == 15] == ['ABC']
            assert all(not r.text.startswith('\u0301') for r in spec.runs)
    finally:
        stage.close()


@pytest.mark.parametrize('scale', [1, 2])
def test_seek_hold_and_step_do_not_mix_same_text_on_different_clocks(style, scale, monkeypatch):
    from lumen import media_process
    p = _scene(style, Caption('a', 1, 4, 'Test Test'), Caption('b', 5, 9, 'Test Test'))
    cancel = Event()
    stage = live_captions.CaptionStage(p, 640//scale, 360//scale, cancel)
    base = _frame(640//scale, 360//scale, 50)
    try:
        def blocked(*args, **kwargs):
            pytest.fail('Warm playback cannot shell out.')
        monkeypatch.setattr(media_process, 'run', blocked)
        monkeypatch.setattr(live_captions, '_CACHE_ITEMS', 1)
        partial = stage.apply(1, base, cancel)
        full = stage.apply(3, base, cancel)
        assert partial[..., 1].max() > 220 and full[..., 1].max() == 0
        assert full[..., 0].max() > 220
        for t in [0, 1, 2, 2, 3, 4, 5, 8, 9, 13, 14, 6, 2, 9]:
            got = stage.apply(t, base, cancel)
            expected = base if t in (0, 14) else partial if t in (1, 2, 5, 6, 8) else full
            np.testing.assert_array_equal(got, expected)
            assert len(stage._karaoke) <= 1 and len(stage._cache) <= 1
        cancel.set()
        with pytest.raises(RenderCancelled):
            stage.apply(2, base, cancel)
        np.testing.assert_array_equal(base, _frame(640//scale, 360//scale, 50))
    finally:
        stage.close()
    assert not stage._cache and not stage._karaoke


def _render_frames(project, folder, offset, count):
    folder.mkdir()
    graph = ','.join(caption_filters(project, folder, frame_offset=offset))
    cmd = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
           'color=black:s=640x360:r=30000/1001,format=rgba', '-vf', graph,
           '-frames:v', str(count), '-threads', '1', '-pix_fmt', 'rgba',
           '-f', 'rawvideo', 'pipe:1']
    result = run(cmd, capture_output=True, timeout=30, check=True)
    return np.frombuffer(result.stdout, np.uint8).reshape(count, 360, 640, 4)


@pytest.mark.parametrize('animation', CAPTION_ANIMATIONS)
def test_still_rebased_filters_match_full_movie_for_all_animations(style, tmp_path, animation):
    from lumen.media import ffmpeg_available
    if not ffmpeg_available():
        pytest.skip('Requires local FFmpeg')
    keys = [dict(frame=n, x=x, y=.5, interpolation='linear') for n, x in ((0, .25), (11, .75))]
    p = _project(replace(style, animation=animation, animation_frames=6),
                 Caption('a', 17, 12, 'Test Test', tracking_keyframes=keys))
    full = _render_frames(p, tmp_path / 'full', 0, 30)
    assert not full[16, ..., :3].any() and not full[29, ..., :3].any()
    assert full[20, ..., :3].max() > 0
    for frame in (20, 28):
        still = _render_frames(p, tmp_path / str(frame), frame, 1)
        np.testing.assert_array_equal(still[0], full[frame])
