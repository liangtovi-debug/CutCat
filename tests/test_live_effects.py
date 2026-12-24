"""Playback-stage pixel, ordering, timeline and cancellation contracts."""
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from lumen.clip_motion import ClipMotionKeyframe
from lumen.color import apply_grade
from lumen.color_look_presets import COLOR_LOOK_PRESETS
from lumen.effect_track import EffectTrackClip
from lumen.live_effects import EffectStage, supports_clip, supports_track
from lumen.model import Clip, ClipEffect, Grade, Project
from lumen.qualifier import QualifierSettings, WindowKeyframe
from lumen.window_animation import evaluate_grade


W, H = 127, 85
ASSETS = Path(__file__).resolve().parents[1] / 'lumen/assets/luts'


def picture():
    return np.random.default_rng(2026).integers(0, 256, (H, W, 4), np.uint8)


def clip(**kwargs):
    return Clip('clip', 'media', 0, 23, 11, 150, **kwargs)


def stage(*layers):
    cancel = Event()
    return EffectStage(Project(width=W, height=H, effect_clips=list(layers)), W, H, cancel), cancel


def expected_grade(src, grade):
    raw = apply_grade(src[..., :3].astype(np.float32) / 255, grade)
    return np.rint(np.clip(raw, 0, 1) * 255)


def test_original_rgba_and_disabled_adjustments_are_pixel_exact():
    s, cancel = stage()
    im = picture()[:, ::-1]
    original = im.copy()
    c = clip(grade=Grade(enabled=False, lut_path='missing.cube', exposure=2),
             effects=[ClipEffect('disabled', 'portrait_cutout', 1, enabled=False),
                      ClipEffect('zero', 'sharpen', 0)])
    assert supports_clip(c)
    for result in (s.grade(c, 23, im, cancel), s.clip_effects(c, 23, im, cancel),
                   s.track_effects(23, im, cancel)):
        assert result.flags.c_contiguous and result.dtype == np.uint8
        np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(im, original)


@pytest.mark.parametrize('look', list(COLOR_LOOK_PRESETS))
def test_all_monitor_looks_follow_float_reference(look):
    s, cancel = stage()
    c = clip(grade=Grade(**COLOR_LOOK_PRESETS[look]))
    src = picture()
    out = s.grade(c, 24, src, cancel)
    assert out.flags.c_contiguous and out.dtype == np.uint8
    np.testing.assert_array_equal(out[..., 3], src[..., 3])
    error = np.abs(out[..., :3] - expected_grade(src, c.grade))
    assert error.mean() < .05 and error.max() <= 1
    if look != 'neutral':
        assert not np.array_equal(out[..., :3], src[..., :3])


@pytest.mark.parametrize('before', [True, False])
def test_lut_strength_order_invalidation_and_invalid_data(before, tmp_path):
    s, cancel = stage()
    path = tmp_path / 'example.cube'
    from test_lut_workflow import cube
    cube(path, lambda r, g, b: (.1 + .8 * r, g ** 1.3, b ** .9), size=17,
         headers='# Input: Rec.709. Output: Rec.709.')
    c = clip(grade=Grade(temperature=.23, saturation=1.08, lut_strength=.66,
                         lut_before_grade=before, lut_path=str(path)))
    src = picture()
    a = s.grade(c, 23, src, cancel)
    assert supports_clip(c)
    assert np.abs(a[..., :3] - expected_grade(src, c.grade)).mean() < .2
    np.testing.assert_array_equal(a[..., 3], src[..., 3])
    c.grade.lut_before_grade = not before
    b = s.grade(c, 24, src, cancel)
    assert np.abs(b[..., :3] - expected_grade(src, c.grade)).mean() < .2
    assert not np.array_equal(a, b)
    c.grade.lut_before_grade = before
    path.write_bytes((ASSETS/'Rec709_Neutral.cube').read_bytes())
    assert not np.array_equal(s.grade(c, 25, src, cancel), a)
    path.write_text('invalid LUT', encoding='utf8')
    with pytest.raises(ValueError):
        s.grade(c, 26, src, cancel)
    c.grade.lut_strength = 0
    np.testing.assert_allclose(s.grade(c, 27, src, cancel)[..., :3],
                               expected_grade(src, c.grade), atol=1)
    c.grade.lut_path = str(tmp_path / 'gone.cube')
    c.grade.lut_strength = 1
    assert not supports_clip(c)
    with pytest.raises(FileNotFoundError):
        s.grade(c, 28, src, cancel)


def test_per_channel_curve_color_normalization_and_disabled_creative_controls():
    s, cancel = stage()
    src = picture()
    c = clip(grade=Grade(input_encoding='srgb', white_balance_enabled=True,
                         white_balance_gains=[1.1, 1., .9], linear_exposure=.2,
                         red_curve=[[0, 0], [.2, .74], [1, 1]], tint=.05))
    for enabled in (True, False):
        c.grade.enabled = enabled
        out = s.grade(c, 23, src, cancel)
        np.testing.assert_array_equal(out[..., :3], expected_grade(src, c.grade))
        np.testing.assert_array_equal(out[..., 3], src[..., 3])
        assert not np.array_equal(src, out)


def test_warmed_lut_reuses_its_native_grid_across_two_layers(tmp_path, monkeypatch):
    import lumen.live_effects as live
    path = tmp_path / 'sharp.cube'
    # Eighteen knots put each interior peak between the usual monitor samples.
    rows = [f'{r % 2} {g / 17} {b / 17}' for b in range(18)
            for g in range(18) for r in range(18)]
    path.write_text('LUT_3D_SIZE 18\n' + '\n'.join(rows), encoding='utf8')
    c = clip(grade=Grade(lut_path=str(path)))
    s, cancel = stage()
    s.prepare(c, cancel)
    monkeypatch.setattr(live, '_compile_grade', lambda *args: pytest.fail('Unnecessary grade rebuild'))
    src = picture()
    expected = expected_grade(src, c.grade)
    for layer in (c, replace(c, id='second', track=1)):
        out = s.grade(layer, 23, src, cancel)
        np.testing.assert_allclose(out[..., :3], expected, atol=1)
        np.testing.assert_array_equal(out[..., 3], src[..., 3])


def test_animated_grade_window_is_clip_relative():
    s, cancel = stage()
    src = np.full((H, W, 4), 100, np.uint8)
    q = QualifierSettings(enabled=True, hue_enabled=False, exposure=.75, window_shape='ellipse',
                          window_keyframes=[WindowKeyframe(0, .2), WindowKeyframe(10, .8)])
    c = clip(grade=Grade(qualifier=q))
    for offset in (0, 5, 10):
        out = s.grade(c, c.start + offset, src, cancel)
        expected = expected_grade(src, evaluate_grade(c.grade, offset))
        np.testing.assert_array_equal(out[..., :3], expected)
        np.testing.assert_array_equal(out[..., 3], src[..., 3])
        assert out[H//2, round((.2 + offset*.06)*W), 0] > 120


@pytest.mark.parametrize('color_key', [False, True])
def test_inverted_feathered_window_does_not_drop_a_selective_key(color_key):
    s, cancel = stage()
    src = picture()
    q = QualifierSettings(enabled=True, hue_enabled=color_key, hue_center=.5, exposure=-.6,
                          window_shape='rectangle', window_invert=True, window_feather=.35)
    c = clip(grade=Grade(qualifier=q))
    out = s.grade(c, c.start, src, cancel)
    expected = expected_grade(src, c.grade)
    np.testing.assert_allclose(out[..., :3], expected, atol=1)
    np.testing.assert_array_equal(out[..., 3], src[..., 3])
    assert not np.array_equal(src, out)


@pytest.mark.parametrize('kind', [
    'blur', 'vignette', 'rgb_split', 'film_grain', 'directional_blur',
    'dream_glow', 'portrait_glow', 'vhs_retro', 'neon_edge', 'pixel_mosaic',
    'fisheye_lens', 'mirror_split', 'portrait_silhouette', 'portrait_soften',
    'face_brighten', 'face_clarity', 'sepia_tone', 'monochrome', 'sharpen',
    'saturation_boost', 'negative', 'chroma_key_green', 'chroma_key_blue', 'chroma_key:#ff00cc',
])
def test_each_spatial_effect_changes_pixels_as_clip_and_adjustment_layer(kind):
    effect = ClipEffect('fx', kind, 3 if kind == 'blur' else .65)
    c = clip(effects=[effect])
    fx = EffectTrackClip('layer', 'FX', 1, 23, 4, [effect])
    assert supports_clip(c) and supports_track(fx)
    s, cancel = stage(fx)
    src = picture()
    out = s.clip_effects(c, 23, src, cancel)
    layer = s.track_effects(23, src, cancel)
    for result in (out, layer):
        assert result.flags.c_contiguous and result.dtype == np.uint8
        assert not np.array_equal(result, src)
        if kind.startswith('chroma_key'):
            assert (result[..., 3] <= src[..., 3]).all()
            assert (result[..., 3] < src[..., 3]).any()
        else:
            np.testing.assert_array_equal(result[..., 3], src[..., 3])
    if kind not in ('film_grain', 'vhs_retro'):
        np.testing.assert_array_equal(out, layer)
    np.testing.assert_array_equal(src, picture())
    np.testing.assert_array_equal(s.track_effects(27, src, cancel), src)


def test_stacked_keys_multiply_incoming_alpha_even_after_blur():
    c = clip(effects=[ClipEffect('g', 'chroma_key_green', .3),
                      ClipEffect('b', 'chroma_key_blue', .3),
                      ClipEffect('blur', 'blur', 3)])
    src = np.zeros((H, W, 4), np.uint8)
    src[..., 3] = 117
    src[:, :34, 1] = 255
    src[:, 34:77, 2] = 255
    src[:, 77:, 0] = 255
    s, cancel = stage()
    out = s.clip_effects(c, 23, src, cancel)
    assert not out[:, :77, 3].any()
    assert (out[:, 77:, 3] == 117).all()


def test_spatial_order_and_project_scale_preserve_straight_alpha():
    src = picture()
    split = ClipEffect('split', 'rgb_split', .5)
    mirror = ClipEffect('mirror', 'mirror_split', 1)
    c = clip(effects=[split, mirror])
    cancel = Event()
    s = EffectStage(Project(width=W*2, height=H*2), W, H, cancel)
    result = s.clip_effects(c, c.start, src, cancel)
    # Sixteen project pixels become eight proxy pixels. A full-strength
    # mirror copies the left half, including the central odd-width sample.
    x = np.minimum(np.arange(W), np.arange(W)[::-1])
    expected = src.copy()
    expected[..., 0] = src[:, np.maximum(0, x-8), 0]
    expected[..., 1] = src[:, x, 1]
    expected[..., 2] = src[:, np.minimum(W-1, x+8), 2]
    np.testing.assert_array_equal(result, expected)
    c.effects.reverse()
    assert not np.array_equal(s.clip_effects(c, c.start, src, cancel), result)


def test_grain_phase_is_deterministic_after_a_seek():
    s, cancel = stage()
    c = clip(effects=[ClipEffect('grain', 'film_grain', .8)])
    src = picture()
    first = s.clip_effects(c, 24, src, cancel)
    assert not np.array_equal(s.clip_effects(c, 25, src, cancel), first)
    np.testing.assert_array_equal(s.clip_effects(c, 24, src, cancel), first)


def test_track_order_mix_key_clock_and_half_open_gate():
    fx0 = EffectTrackClip('a', 'A', 0, 28, 6, [ClipEffect('a', 'negative', 1)])
    fx1 = EffectTrackClip('b', 'B', 1, 29, 4, [ClipEffect('b', 'sepia_tone', .8)],
                          mix_keys=[ClipMotionKeyframe(0, opacity=0), ClipMotionKeyframe(2, opacity=1)])
    off = replace(fx0, id='off', track=2, enabled=False)
    s, cancel = stage(fx1, off, fx0)
    src = picture()
    inv = src.copy()
    inv[..., :3] = 255 - inv[..., :3]
    top = s.clip_effects(clip(effects=fx1.effects), 29, inv, cancel)
    for t in (27, 34):
        np.testing.assert_array_equal(s.track_effects(t, src, cancel), src)
    for t in (28, 29, 33):
        np.testing.assert_array_equal(s.track_effects(t, src, cancel), inv)
    np.testing.assert_array_equal(s.track_effects(31, src, cancel), top)
    np.testing.assert_allclose(s.track_effects(30, src, cancel),
                               (top.astype(np.float32) + inv) / 2, atol=.5)


@pytest.mark.parametrize('feather', [.6, 1.1])
def test_temporal_replay_seeks_and_independent_layers(feather):
    trail = ClipEffect('echo', 'ghost_trail', .7, feather=feather)
    c = clip(effects=[trail])
    s, cancel = stage(EffectTrackClip('layer', 'FX', 0, 20, 30, [trail]))
    white = np.full((H, W, 4), 240, np.uint8)
    black = np.zeros_like(white)
    s.clip_effects(c, 23, white, cancel)
    s.track_effects(23, black, cancel)
    echo = s.clip_effects(c, 24, black, cancel)
    assert echo[..., :3].mean() > 20 and not echo[..., 3].any()
    np.testing.assert_array_equal(echo, s.clip_effects(c, 24, black, cancel))
    np.testing.assert_array_equal(black, s.track_effects(24, black, cancel))
    np.testing.assert_array_equal(black, s.clip_effects(c, 37, black, cancel))
    s.clip_effects(c, 38, white, cancel)
    np.testing.assert_array_equal(black, s.clip_effects(c, 35, black, cancel))


@pytest.mark.parametrize('kind', ['portrait_cutout', 'unknown'])
def test_unsupported_effect_is_never_silently_bypassed(kind):
    c = clip(effects=[ClipEffect('e', kind, .25)])
    fx = EffectTrackClip('a', 'A', 0, 23, 6, c.effects)
    assert not supports_clip(c) and not supports_track(fx)
    s, cancel = stage(fx)
    with pytest.raises(ValueError):
        s.clip_effects(c, 23, picture(), cancel)
    with pytest.raises(ValueError):
        s.track_effects(23, picture(), cancel)


def test_cancellation_session_close_and_bad_input():
    s, session = stage()
    src = picture()
    with pytest.raises(ValueError):
        s.grade(clip(), 23, src[:, :, :3], session)
    cancelled = Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        s.track_effects(23, src, cancelled)
    session.set()
    with pytest.raises(InterruptedError):
        s.clip_effects(clip(), 23, src, Event())
    s.close()
    s.close()
    with pytest.raises(InterruptedError):
        s.grade(clip(), 23, src, Event())
    with pytest.raises(InterruptedError):
        EffectStage(Project(), W, H, session)
