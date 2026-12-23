"""Title sprite parity and bounded GPU caching on the monitor worker."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from lumen import gpu_titles
from lumen.caption_render import CaptionRenderError
from lumen.gpu_layers import MonitorGPU
from lumen.model import CAPTION_ANIMATIONS, Caption, ClipEffect, EffectTrackClip, Overlay
from lumen.render import RenderCancelled
from test_gpu_picture import _layer, _solid
from test_live_captions import style, _project


def _scene(style, animation):
    keys = [dict(frame=f, x=x, y=.24, interpolation=mode)
            for f, x, mode in [(0, .08, 'linear'), (8, .62, 'linear'), (17, .9, 'hold')]]
    return _project(replace(style, animation=animation, animation_frames=8,
                            color='#E05F83', outline_color='#0A2789', outline_width=3),
                    Caption('a', 34, 22, 'Follow me', layer=0, tracking_keyframes=keys),
                    Caption('b', 38, 12, 'Lower line', layer=1, pos_x=.57, pos_y=.25))


def test_rejects_unsupported_combinations_before_staging(style):
    p = _scene(style, 'none')
    assert gpu_titles.supports(p)
    p.effect_clips = [EffectTrackClip('fx', 'fx', 0, 0, 1, [ClipEffect('effect','negative',1.)])]
    assert not gpu_titles.supports(p)
    with pytest.raises(CaptionRenderError):
        gpu_titles.TitleStage(p,640,360,Event())
    p.effect_clips.clear()
    p.overlays.append(Overlay('o', 'sticker.png', '0'*64, 0, 12))
    assert not gpu_titles.supports(p)
    p.overlays.clear()
    p.caption_style.animation = 'not-an-animation'
    assert not gpu_titles.supports(p)


def test_tiles_are_cached_and_do_not_depend_on_playback_order(style):
    cancel = Event()
    stage = gpu_titles.TitleStage(_scene(style,'fade'), 640,360,cancel)
    try:
        assert not stage.tiles(33,cancel)
        first, = stage.tiles(34,cancel)
        top, lower = stage.tiles(42,cancel)
        assert first.tile is top.tile and first.x != top.x
        assert first.alpha < top.alpha and top.tile is not lower.tile
        assert not stage.tiles(56,cancel)
        assert first == stage.tiles(34,cancel)[0]
        assert stage._bytes <= 24*1024**2
        with pytest.raises(CaptionRenderError):
            stage.tiles(-1,cancel)
        cancel.set()
        with pytest.raises(RenderCancelled):
            stage.tiles(42,cancel)
    finally:
        stage.close()
        stage.close()
    with pytest.raises(CaptionRenderError,match='closed'):
        stage.tiles(42,Event())


def _verify_titles(device, style):
    base = [_layer(_solid(120, 'nv12', 640, 360))]
    cancel = Event()
    source = device.render(base)
    for animation in CAPTION_ANIMATIONS:
        p = _scene(style, animation)
        assert gpu_titles.supports(p)
        stage = gpu_titles.TitleStage(p,640,360,cancel)
        try:
            for frame in (34, 37, 38, 41, 45, 49, 55, 56, 34):
                titles = stage.tiles(frame,cancel)
                expected = stage.apply(frame,source,cancel)
                actual = device.render(base, titles=titles)
                assert actual.shape == source.shape
                # GL_RGBA8 premultiplied source-over can round twice where
                # two antialiased, partially transparent outlines overlap.
                np.testing.assert_allclose(actual,expected,atol=2 if len(titles)>1 else 1,rtol=0)
                if frame < 56 and titles:
                    assert np.any(actual != source)
            if animation == 'none':
                count = device.title_renderer.uploads
                a = device.render(base, titles=stage.tiles(34,cancel))
                b = device.render(base, titles=stage.tiles(55,cancel))
                assert device.title_renderer.uploads == count
                assert not np.array_equal(a,b)
                at = stage.tiles(42,cancel)
                full = device.render(base,titles=at)
                small = device.render(base,titles=at,viewport=(320,180))
                assert device.size == (640,360)
                np.testing.assert_allclose(small,full.reshape(180,2,320,2,4).mean(axis=(1,3)),atol=1)
                black = np.zeros_like(source)
                black[...,3] = 255
                empty = device.render([],canvas=(640,360),titles=at)
                np.testing.assert_allclose(empty,stage.apply(42,black,cancel),atol=2,rtol=0)
            assert device.title_renderer.bytes <= gpu_titles._MAX_BYTES
            assert len(device.title_renderer.cache) <= gpu_titles._MAX_TEXTURES
        finally:
            stage.close()
    np.testing.assert_array_equal(device.render(base),source)


def test_native_title_shader_or_platform_fallback(style):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    gpu=MonitorGPU()
    if not gpu.prepare_surface():
        assert gpu.disabled
        if app.platformName()=='windows':
            pytest.skip('Windows GL surface unavailable')
        return
    with ThreadPoolExecutor(1) as pool:
        try:
            if not pool.submit(gpu.ensure_device).result():
                pytest.skip('Native GPU unavailable')
            pool.submit(_verify_titles,gpu.device,style).result()
        finally:
            pool.submit(gpu.close).result()
    app.processEvents()
