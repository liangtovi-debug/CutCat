"""Tests for alpha-aware straight & premultiplied RGBA compositing across all 27 blend modes."""
import numpy as np
import pytest

from lumen.blend_modes_27 import (
    BLEND_MODES_27,
    composite_rgba_f32,
    composite_rgba_u8,
    to_premultiplied_rgba,
    to_straight_rgba,
)


def test_straight_premultiplied_roundtrip_and_zero_alpha_safety():
    rgba = np.array([
        [[1.0, 0.5, 0.25, 0.8], [0.9, 0.1, 0.3, 0.0]],
        [[0.2, 0.8, 0.4, 0.5], [0.0, 0.0, 0.0, 1.0]],
    ], dtype=np.float32)
    premul = to_premultiplied_rgba(rgba)
    assert np.allclose(premul[0, 0, :3], [0.8, 0.4, 0.2], atol=1e-5)
    assert np.allclose(premul[0, 1], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

    back = to_straight_rgba(premul)
    assert np.isfinite(back).all()
    assert np.allclose(back[0, 0], rgba[0, 0], atol=1e-5)
    assert np.allclose(back[1, 0], rgba[1, 0], atol=1e-5)
    assert np.allclose(back[0, 1], [0.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_composite_rgba_exact_screen_and_premul_straight_parity():
    bg_s = np.full((8, 8, 4), [0.2, 0.4, 0.6, 0.5], dtype=np.float32)
    fg_s = np.full((8, 8, 4), [0.8, 0.3, 0.2, 0.5], dtype=np.float32)

    out_from_straight = composite_rgba_f32(bg_s, fg_s, mode='screen', fg_alpha_mode='straight', bg_alpha_mode='straight')
    out_from_premul = composite_rgba_f32(
        to_premultiplied_rgba(bg_s),
        to_premultiplied_rgba(fg_s),
        mode='screen',
        fg_alpha_mode='premultiplied',
        bg_alpha_mode='premultiplied',
    )
    assert np.allclose(out_from_straight, out_from_premul, atol=1e-5)

    # Verify analytical W3C Screen over semi-transparent background
    a_b, a_s = 0.5, 0.5
    c_b = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    c_s = np.array([0.8, 0.3, 0.2], dtype=np.float32)
    expected_a = a_s + a_b * (1.0 - a_s)  # 0.75
    screen_rgb = 1.0 - (1.0 - c_b) * (1.0 - c_s)
    expected_rgb = ((1.0 - a_b) * a_s * c_s + (1.0 - a_s) * a_b * c_b + a_s * a_b * screen_rgb) / expected_a
    assert np.allclose(out_from_straight[0, 0, :3], expected_rgb, atol=1e-5)
    assert np.isclose(out_from_straight[0, 0, 3], expected_a, atol=1e-5)


def test_no_dark_fringe_on_translucent_white_over_transparent():
    bg = np.zeros((4, 4, 4), dtype=np.float32)
    fg = np.full((4, 4, 4), [1.0, 1.0, 1.0, 0.25], dtype=np.float32)
    out = composite_rgba_f32(bg, fg, mode='normal', out_alpha_mode='straight')
    # Straight RGB must remain pure white (1, 1, 1), never darkened by alpha
    assert np.allclose(out[..., :3], 1.0, atol=1e-5)
    assert np.allclose(out[..., 3], 0.25, atol=1e-5)


def test_all_27_modes_rgba_u8_finite_and_bounded():
    rng = np.random.default_rng(42)
    bg = rng.integers(0, 256, size=(12, 12, 4), dtype=np.uint8)
    fg = rng.integers(0, 256, size=(12, 12, 4), dtype=np.uint8)
    for mode_key, _ in BLEND_MODES_27:
        out = composite_rgba_u8(bg, fg, mode=mode_key, opacity=0.75)
        assert out.shape == (12, 12, 4)
        assert out.dtype == np.uint8


def test_invalid_alpha_mode_raises():
    arr = np.zeros((2, 2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        composite_rgba_f32(arr, arr, fg_alpha_mode='invalid')
