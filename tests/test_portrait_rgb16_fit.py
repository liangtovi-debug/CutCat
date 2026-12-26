"""Native RGB16 picture fitting and original Log conversion checks."""
import numpy as np
import pytest

from lumen.apple_log import apple_log_to_rec709
from lumen.color_media import fitted_picture_filters
from lumen.media import ffmpeg_available


def test_log_matrix_does_not_raise_spurious_floating_point_errors():
    # Compare the frame to independent per-vector evaluation. This frame size
    # triggers the Accelerate batched matmul implementation on Apple Silicon.
    data = np.broadcast_to(np.linspace(0., 1., 1024)[None, :, None], (192, 1024, 3)).copy()
    data[40:120, 200:300] = [.521, .435, .302]
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        result = apple_log_to_rec709(data)
        assert np.isfinite(result).all()
        for y, x in ((0, 0), (0, 511), (0, 1023), (65, 257)):
            np.testing.assert_array_equal(result[y, x], apple_log_to_rec709(data[y, x]))


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
@pytest.mark.parametrize('canvas, sar, fitted', [
    ((1280, 720), '1', (1280, 720)), ((72, 60), '1', (72, 41)),
    ((100, 100), '4/3', (100, 42)), ((128, 72), '1', (128, 72)),
])
def test_already_decoded_rgb16_fit_keeps_constant_patch_codes(canvas, sar, fitted):
    from test_color_highbit_reference import ff
    colors = np.array([[18001, 13202, 10493], [64327, 0, 64399],
                       [32017, 40973, 38002], [30001, 28122, 25372]], '<u2')
    pixels = np.broadcast_to(np.repeat(colors, 32, axis=0), (72, 128, 3))
    filters = [f'setsar={sar}', *fitted_picture_filters(*canvas)]
    raw = ff('-threads', '1', '-filter_threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb48le',
             '-s', '128x72', '-i', 'pipe:0', '-vf', ','.join(filters), '-frames:v', '1',
             '-pix_fmt', 'rgb48le', '-f', 'rawvideo', 'pipe:1', data=pixels.tobytes())
    w, h = fitted
    view = np.frombuffer(raw, '<u2').reshape(h, w, 3)
    sampled = view[h//2, np.arange(1, 8, 2) * w // 8]
    np.testing.assert_array_equal(sampled, colors)
