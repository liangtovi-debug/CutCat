"""Independent reference cases for fitting display-oriented scene-linear RGB."""
from fractions import Fraction
import math

import numpy as np
import pytest

from lumen.log_fit import centered_canvas, fit_linear


def _coverage(i, source, target):
    left, right = Fraction(i * source, target), Fraction((i + 1) * source, target)
    for j in range(math.floor(left), math.ceil(right)):
        yield j, (min(right, j + 1) - max(left, j)) / (right - left)


def _reference(pixels, width, height):
    """Intersect each input square with each output footprint using rational coordinates."""
    out = np.empty((height, width, 3), np.float32)
    for y in range(height):
        for x in range(width):
            sums = [0., 0., 0.]
            for sy, fy in _coverage(y, pixels.shape[0], height):
                for sx, fx in _coverage(x, pixels.shape[1], width):
                    for channel, sample in enumerate(pixels[sy, sx]):
                        sums[channel] += float(sample) * float(fy * fx)
            out[y, x] = sums
    return out


@pytest.mark.parametrize('src,dst', [
    ((12, 8), (6, 4)), ((18, 12), (6, 4)), ((8, 5), (7, 4)),
    ((13, 9), (5, 7)), ((17, 9), (7, 9)), ((17, 11), (17, 6)),
    ((26, 19), (3, 2)), ((23, 18), (1, 1)),
    ((1, 8192), (1, 3)), ((8192, 1), (3, 1)),
    ((73, 34), (8, 2)), ((7, 11), (2, 8)),
])
def test_matches_fractional_pixel_intersections(src, dst):
    w, h = src
    rng = np.random.default_rng(1706)
    pixels = rng.uniform(-.0564, 7.5, (w, h, 3)).astype(np.float32)
    # Both directions have reversed strides, as can occur after a quarter turn.
    for rotation in (1, -1):
        view = np.rot90(pixels, rotation)
        before = view.copy()
        view.flags.writeable = False
        actual = fit_linear(view, *dst)
        assert actual.dtype == np.float32 and actual.shape == (dst[1], dst[0], 3)
        np.testing.assert_array_max_ulp(actual, _reference(view, *dst), maxulp=1)
        np.testing.assert_array_equal(view, before)


def test_area_conserves_scene_light_across_tiles():
    rng = np.random.default_rng(867)
    pixels = rng.uniform(-.0564, 9., (263, 719, 3)).astype(np.float32)
    pixels[81, :, 0] = 12.
    pixels[:, 332, 2] = 18.
    fitted = fit_linear(pixels, 337, 221)
    np.testing.assert_allclose(fitted.mean(axis=(0, 1), dtype=np.float64),
                               pixels.mean(axis=(0, 1), dtype=np.float64), rtol=0, atol=5e-9)
    # Odd output dimensions hit many partial boundaries in both axes.
    np.testing.assert_array_max_ulp(fitted, np.rot90(fit_linear(np.rot90(pixels), 221, 337), -1),
                                    maxulp=1)


def test_native_float_codes_and_no_clipping():
    pixels = np.array([[[-.05, .4, 3.1], [-.05, .40001, 3.1]]], np.float32)
    expected = pixels.copy()
    np.testing.assert_array_equal(fit_linear(pixels, 2, 1), expected)
    np.testing.assert_array_equal(centered_canvas(pixels, 2, 1), expected)
    np.testing.assert_array_equal(fit_linear(pixels, 1, 1), expected.mean(1, keepdims=True))


def test_fractional_boundary_impulse_and_dark_pixel():
    pixels = np.zeros((3, 5, 3), np.float32)
    pixels[1, 2] = (15., -3., 0.)
    pixels[0, 0, 2] = 1.
    # The central sample is split into four equal areas. Each footprint is 15/4.
    expected = np.full((2, 2, 3), [1., -.2, 0.], np.float32)
    expected[0, 0, 2] = 4 / 15
    np.testing.assert_array_equal(fit_linear(pixels, 2, 2), expected)


@pytest.mark.parametrize('canvas,active', [((14, 12), (14, 8)), ((20, 8), (12, 8)),
                                            ((20, 16), (14, 8)), ((6, 12), (6, 2))])
def test_black_padding_is_centered_outside_active_picture(canvas, active):
    pixels = np.full((10, 16, 3), [-.01, .23, 4.], np.float32)
    fitted = fit_linear(pixels, *active)
    before = fitted.copy()
    result = centered_canvas(fitted, *canvas)
    assert result.shape == (canvas[1], canvas[0], 3) and result.dtype == np.float32
    x, y = (canvas[0] - active[0]) // 2, (canvas[1] - active[1]) // 2
    expected = np.zeros_like(result)
    expected[y:y + active[1], x:x + active[0]] = pixels[0, 0]
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(fitted, before)


@pytest.mark.parametrize('fn', [fit_linear, centered_canvas])
@pytest.mark.parametrize('bad', [None, [], np.empty((1, 1, 3), np.float64),
                                 np.empty((0, 4, 3), np.float32),
                                 np.empty((4, 4, 4), np.float32),
                                 np.empty((4, 4), np.float32)])
def test_requires_native_float_rgb(fn, bad):
    with pytest.raises(ValueError):
        fn(bad, 4, 4)


@pytest.mark.parametrize('fn', [fit_linear, centered_canvas])
@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_source_rejected_even_without_resize(fn, bad):
    pixels = np.zeros((9, 16, 3), np.float32)
    pixels[-1, -1, -1] = bad
    with pytest.raises(ValueError):
        fn(pixels, 16, 9)


@pytest.mark.parametrize('fn', [fit_linear, centered_canvas])
@pytest.mark.parametrize('size', [(0, 2), (2, -1), (2., 2), (True, 2), (2, None),
                                  (8194, 2), (8192, 8192)])
def test_invalid_dimensions_fail_before_allocation(fn, size):
    with pytest.raises(ValueError):
        fn(np.ones((2, 2, 3), np.float32), *size)


@pytest.mark.parametrize('size', [(5, 4), (4, 5), (2, 5), (5, 2)])
def test_never_upscales(size):
    with pytest.raises(ValueError):
        fit_linear(np.ones((4, 4, 3), np.float32), *size)


@pytest.mark.parametrize('size', [(3, 6), (6, 3), (5, 5), (2, 8), (8, 2)])
def test_never_crops_or_guesses_half_pixel_offsets(size):
    with pytest.raises(ValueError):
        centered_canvas(np.ones((4, 4, 3), np.float32), *size)


def test_oversized_source_rejected_even_if_view_uses_no_storage():
    view = np.broadcast_to(np.float32(.5), (8192, 8192, 3))
    with pytest.raises(ValueError):
        fit_linear(view, 1, 1)


def test_cancel_mid_fit_preserves_owned_values():
    pixels = np.full((512, 1024, 3), -.043, np.float32)
    # One full validation pass is also made for identity frames. Stop only
    # once the first real fit stripe has already been computed.
    validation = []
    fit_linear(pixels, 1024, 512, cancel_check=lambda: validation.append(1))
    stop_at = len(validation) + 2
    attempts = []

    def check():
        attempts.append(1)
        if len(attempts) == stop_at:
            raise InterruptedError('stop fit')

    with pytest.raises(InterruptedError, match='stop fit'):
        fit_linear(pixels, 471, 307, cancel_check=check)
    assert len(attempts) == stop_at
    assert np.all(pixels == np.float32(-.043))


@pytest.mark.parametrize('quarter_turn', [1, -1])
def test_rotated_fit_uses_analysis_even_floor_and_exact_center(quarter_turn):
    from lumen.stabilization_analysis import _fit_even

    # 360 * 360 / 640 = 202.5 active pixels, leaving two 219-pixel bars.
    assert _fit_even(360, 640, 640, 360, upscale=False) == (202, 360)
    assert _fit_even(640, 360, 360, 640, upscale=False) == (360, 202)
    pixels = np.full((360, 640, 3), [.125, .25, .5], np.float32)
    pixels[:180, :320] = [-.01, .0625, 2.]
    active = fit_linear(np.rot90(pixels, quarter_turn), 202, 360)
    canvas = centered_canvas(active, 640, 360)
    assert not canvas[:, :219].any() and not canvas[:, 421:].any()
    assert np.all(canvas[:, 219:421, 1] > .01)
    if quarter_turn == 1:
        np.testing.assert_array_equal(canvas[359, 219], pixels[0, 0])
    else:
        np.testing.assert_array_equal(canvas[0, 420], pixels[0, 0])
    other = centered_canvas(fit_linear(pixels, 360, 202), 360, 640)
    np.testing.assert_array_equal(canvas, np.rot90(other, quarter_turn))


def test_linear_ramp_retains_fine_step_and_zero_mean_texture():
    ramp = (np.arange(1024, dtype=np.float32) / 1024)[None, :, None]
    rgb = np.broadcast_to(ramp, (4, 1024, 3)).copy()
    rgb[::2] -= np.float32(.03125)
    rgb[1::2] += np.float32(.03125)
    result = fit_linear(rgb, 512, 2)
    expected = (np.arange(0, 1024, 2, dtype=np.float32) + .5) / 1024
    assert np.unique(result[0, :, 0]).size == 512
    np.testing.assert_array_equal(result, np.broadcast_to(expected[None, :, None], result.shape))
