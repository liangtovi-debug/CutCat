"""Independent RGB code-value and time oracles for real PNG sequence delivery."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import zlib

import cv2
import numpy as np
import pytest

from lumen.export_extra import export_png_sequence
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.clip_composite import ClipComposite
from lumen.clip_motion import ClipMotionKeyframe
from lumen.clip_transform import ClipTransform
from lumen.model import Clip, ClipEffect, Grade, Overlay, OverlayKeyframe, Project
from lumen.sticker_assets import load_sticker
from lumen.timing import ClipTimeMap


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')


def _ff(*args, data=None):
    return subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                           *map(str, args)], input=data, capture_output=True, check=True,
                          timeout=60).stdout


def _source(directory, name, frames, fps=Fraction(24), *, apple_log=False):
    """FFV1 preserves original full-range samples; independently verify before export."""
    count, height, width, channels = frames.shape
    assert channels == 3
    if frames.dtype == np.uint8:
        raw, stored = 'rgb24', 'bgr0'
        data = frames.tobytes()
    else:
        assert frames.dtype == np.uint16
        raw = stored = 'gbrp16le'
        data = np.moveaxis(frames[..., [1, 2, 0]], -1, 1).astype('<u2').tobytes()
    tags = ['-colorspace', 'rgb', '-color_range', 'pc']
    tags += (['-color_primaries', 'bt2020'] if apple_log else
             ['-color_trc', 'bt709', '-color_primaries', 'bt709'])
    path = directory / f'{name}.mkv'
    _ff('-f', 'rawvideo', '-pix_fmt', raw, '-s', f'{width}x{height}',
        '-r', f'{fps.numerator}/{fps.denominator}', *tags, '-i', 'pipe:0',
        '-frames:v', count, '-c:v', 'ffv1', '-level', '3', '-pix_fmt', stored, *tags, path,
        data=data)
    actual = _ff('-i', path, '-map', '0:V:0', '-fps_mode', 'passthrough',
                 '-pix_fmt', raw, '-f', 'rawvideo', 'pipe:1')
    assert actual == data
    return probe(path, input_encoding='apple_log_bt2020') if apple_log else probe(path)


def _timeline(media, count, fps=Fraction(24)):
    return Project(width=media.width, height=media.height, fps_num=fps.numerator,
                   fps_den=fps.denominator, media=[media],
                   clips=[Clip('bottom', media.id, 0, 0, 0, count, muted=True)])


def _decode(path):
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3
    return bgr[..., ::-1]


def test_default_checkerboard_keeps_every_single_pixel_chroma_sample(tmp_path):
    y, x = np.indices((64, 96))
    colors = np.array([[235, 16, 16], [16, 16, 235]], dtype=np.uint8)
    rgb = np.stack([colors[(x + y + i) % 2] for i in range(8)])
    source = _source(tmp_path, 'red-and-blue', rgb)
    project = _timeline(source, len(rgb))
    before = deepcopy(project.to_dict())
    dest, count = export_png_sequence(project, tmp_path / 'png')
    assert project.to_dict() == before
    assert count == len(rgb)
    files = sorted(dest.glob('*.png'))
    assert [f.name for f in files] == [f'frame_{i+1:06d}.png' for i in range(count)]
    decoded = np.stack([_decode(f) for f in files])
    print('checkerboard', rgb[0, 0, :2].tolist(), 'decoded', decoded[0, 0, :2].tolist(),
          'MAE', np.abs(rgb.astype(int) - decoded).mean())
    assert decoded.dtype == rgb.dtype
    np.testing.assert_array_equal(decoded, rgb)
    for f in files:
        _check_png(f, 96, 64, 8)


def _check_png(path, width, height, depth):
    """Check raw chunks without accepting the image library's converted defaults."""
    data = path.read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    offset = 8
    kinds = []
    while offset < len(data):
        size, kind = struct.unpack_from('>I4s', data, offset)
        kinds.append(kind)
        payload = data[offset + 8:offset + 8 + size]
        crc, = struct.unpack_from('>I', data, offset + 8 + size)
        assert zlib.crc32(kind + payload) == crc
        offset += size + 12
        if kind == b'IHDR':
            w, h, bits, colour, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            assert (w, h, bits, colour) == (width, height, depth, 2)  # Truecolor, no alpha.
            assert compression == filtering == 0 and interlace in (0, 1)
        elif kind == b'cICP':
            assert payload == bytes((1, 1, 0, 1))  # BT.709 primaries/TRC, RGB matrix, full range.
        elif kind == b'IEND':
            assert size == 0
    assert offset == len(data)
    assert kinds[0] == b'IHDR' and kinds[-1] == b'IEND'
    assert kinds.count(b'IHDR') == kinds.count(b'IEND') == kinds.count(b'cICP') == 1
    assert kinds.index(b'cICP') < kinds.index(b'IDAT')
    assert not {b'sRGB', b'tRNS', b'acTL'} & set(kinds)


def _fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _compare(project, folder, expected16, bits, window=None):
    """The oracle is a complete RGB16 timeline. Quantize only at final PNG output."""
    assert expected16.dtype == np.uint16
    if window is not None:
        expected16 = expected16[slice(*window)]
    expected = (expected16 if bits == 16 else
                ((expected16.astype(np.uint32) + 128) // 257).astype(np.uint8))
    project.validate()
    before = deepcopy(project)
    sources = [m.path for m in project.media] + [o.asset_path for o in project.overlays]
    hashes = [_fingerprint(path) for path in sources]
    dest, count = export_png_sequence(project, folder, prefix='片段-',
                                      frame_window=window, bit_depth=bits)
    assert project == before and project.to_dict() == before.to_dict()
    assert [_fingerprint(path) for path in sources] == hashes
    assert dest == folder and count == len(expected)
    files = sorted(dest.iterdir())
    assert [f.name for f in files] == [f'片段-{i+1:06d}.png' for i in range(count)]
    for path in files:
        _check_png(path, project.width, project.height, bits)
    got = np.stack([_decode(path) for path in files])
    assert got.dtype == expected.dtype and got.shape == expected.shape
    print('RGB', bits, 'frames', len(files), 'I/O', window, 'shape', got.shape,
          'expected', hashlib.sha256(expected.tobytes()).hexdigest(),
          'decoded', hashlib.sha256(got.tobytes()).hexdigest(),
          'max abs error', int(np.abs(got.astype(np.int32) - expected).max()))
    np.testing.assert_array_equal(got, expected)
    return got


@pytest.mark.parametrize('source_bits', [8, 16])
@pytest.mark.parametrize('output_bits', [8, 16])
def test_all_codes_original_levels_and_exact_final_rounding(tmp_path, source_bits, output_bits):
    # Every code per channel, including adjacent values near black and white.
    # For the 16-bit source, an 8-bit intermediate loses 65,280 codes outright.
    codes = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    frame = np.stack([codes, 65535 - codes, codes.T], axis=-1)
    if source_bits == 8:
        frame = (frame >> 8).astype(np.uint8)
    frames = np.stack((frame, frame[:, ::-1], frame[::-1]))
    source = _source(tmp_path, 'gradient', frames)
    project = _timeline(source, len(frames))
    original = frames if source_bits == 16 else frames.astype(np.uint16) * 257
    got = _compare(project, tmp_path / 'all-codes', original, output_bits)
    levels = np.unique(got[0, :, :, 0])
    assert len(levels) == 1 << min(source_bits, output_bits)
    if output_bits == 16 and source_bits == 16:
        assert levels[1] == 1 and levels[-2] == 65534
        quantized = ((original.astype(np.uint32) + 128) // 257) * 257
        assert np.count_nonzero(got[0, :, :, 0] != quantized[0, :, :, 0]) == 65280


def _pixels(n):
    # Independent frame, X and Y stamps. Values span very different RGB channels.
    t, y, x = np.indices((n, 64, 96))
    return np.stack((1001 + 701 * t + 5 * x, 31000 + 31 * t + y,
                     51013 - 17 * t - 3 * x - 9 * y), axis=-1).astype(np.uint16)


@pytest.mark.parametrize('bits', [8, 16])
def test_fractional_rate_retime_crop_overlap_gaps_and_exact_in_out(tmp_path, bits):
    fps = Fraction(30000, 1001)
    lower = _pixels(24)
    upper = 65535 - _pixels(11)
    upper[:, :3, -3:] = 0  # Actual black opaque picture content must hide the lower track.
    bg = _source(tmp_path, 'lower', lower, fps)
    fg = _source(tmp_path, 'upper', upper, fps)
    project = Project(width=96, height=64, fps_num=30000, fps_den=1001, media=[bg, fg], clips=[
        Clip('base', bg.id, 0, 1, 1, 9, muted=True, time_map=ClipTimeMap(1, 19, 2)),
        Clip('pip', fg.id, 1, 3, 0, 4, muted=True,
             transform=ClipTransform(x=7, y=3, mirror_x=True),
             composite=ClipComposite(transparent_outside_transform=True)),
        Clip('tail', bg.id, 0, 11, 0, 1, muted=True),
    ])
    expected = np.zeros((12, 64, 96, 3), dtype=np.uint16)
    expected[1:10] = lower[1:19:2]
    expected[3:7, 3:, 7:] = upper[:4, :61, ::-1][:, :, :89]
    expected[11] = lower[0]
    assert not expected[3, 3, 7].any() and expected[3, 3, 6].any()
    full = _compare(project, tmp_path / 'full', expected, bits)
    for a, b in ((4, 9), (11, 12)):
        cut = _compare(project, tmp_path / f'cut-{a}', expected, bits, (a, b))
        np.testing.assert_array_equal(cut, full[a:b])


@pytest.mark.parametrize('bits', [8, 16])
def test_exposure_then_negative_effect_has_exact_rgb_values(tmp_path, bits):
    frames = _pixels(5)
    project = _timeline(_source(tmp_path, 'graded', frames), len(frames))
    project.clips[0].grade = Grade(exposure=1.0)
    project.clips[0].effects = [ClipEffect('invert', 'negative', 1.0)]
    # A stop of encoded exposure doubles each code, saturating at white.
    desired = (65535 - np.minimum(frames.astype(np.uint32) * 2, 65535)).astype(np.uint16)
    _compare(project, tmp_path / 'grade-fx', desired, bits, (1, 4))


@pytest.mark.parametrize('bits', [8, 16])
def test_translucent_picture_is_mixed_in_rgb_without_precision_loss(tmp_path, bits):
    frames = _pixels(6)
    top = np.full_like(frames, (43121, 713, 1525))
    # Force exact thirds, eliminating ambiguity about sub-code rounding.
    frames -= frames % 3
    top -= top % 3
    project = _timeline(_source(tmp_path, 'base', frames), len(frames))
    second = _source(tmp_path, 'top', top)
    project.media.append(second)
    project.clips.append(Clip('top', second.id, 1, 1, 0, 3, muted=True,
                              composite=ClipComposite(True, 1 / 3)))
    desired = frames.copy()
    desired[1:4] = (frames[1:4] // 3) * 2 + top[:3] // 3
    _compare(project, tmp_path / 'third', desired, bits)


@pytest.mark.parametrize('bits', [8, 16])
def test_center_crop_left_half_and_animated_sticker_are_composited_in_order(tmp_path, bits):
    lower = _pixels(7)
    upper = 65535 - lower
    project = _timeline(_source(tmp_path, 'under', lower), len(lower))
    second = _source(tmp_path, 'over', upper)
    project.media.append(second)
    project.clips.append(Clip('left', second.id, 1, 1, 0, 4, muted=True,
                              transform=ClipTransform(x=-24),
                              composite=ClipComposite(True, split_side='left')))
    sticker = tmp_path / 'sticker.png'
    rgba = np.full((16, 16, 4), (35, 211, 157, 255), dtype=np.uint8)
    rgba[2:5, 6:11] = (0, 0, 0, 0)
    ok, encoded = cv2.imencode('.png', rgba[..., [2, 1, 0, 3]])
    assert ok
    sticker.write_bytes(encoded.tobytes())
    project.overlays.append(Overlay('patch', str(sticker), load_sticker(sticker).digest, 2, 3,
                                    keyframes=[OverlayKeyframe(0, 36, 8), OverlayKeyframe(2, 44, 8)]))
    expected = lower.copy()
    expected[1:5, :, :48] = upper[:4, :, 24:72]
    for frame, x in ((2, 36), (3, 40), (4, 44)):
        stamp = expected[frame, 8:24, x:x+16]
        stamp[rgba[..., 3] == 255] = np.array([35, 211, 157], np.uint16) * 257
    _compare(project, tmp_path / 'split', expected, bits, (1, 6))


@pytest.mark.parametrize('bits', [8, 16])
def test_real_limited_range_yuv420_10bit_neutrals_preserve_fine_steps(tmp_path, bits):
    # Isolate the decoder's legal-to-full conversion from PNG coding. These
    # values are well clear of any integer rounding ties. All chroma is neutral.
    codes = np.array([64, 65, 68, 300, 301, 400, 401, 700, 938, 939, 940], dtype='<u2')
    y = np.tile(np.repeat(codes, 8), (64, 1))
    uv = np.full((32, 44), 512, dtype='<u2')
    data = (y.tobytes() + uv.tobytes() * 2) * 3
    tags = ['-colorspace', 'bt709', '-color_trc', 'bt709', '-color_primaries', 'bt709',
            '-color_range', 'tv']
    path = tmp_path / 'ten-bit-yuv.mkv'
    _ff('-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '88x64', '-r', '24', *tags,
        '-i', 'pipe:0', '-frames:v', 3, '-c:v', 'ffv1', '-level', '3', '-pix_fmt',
        'yuv420p10le', *tags, path, data=data)
    assert _ff('-i', path, '-map', '0:V:0', '-fps_mode', 'passthrough',
               '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', 'pipe:1') == data
    project = _timeline(probe(path), 3)
    levels = np.rint((y.astype(float) - 64) * 65535 / 876).astype(np.uint16)
    expected = np.broadcast_to(levels[..., None], (3, 64, 88, 3))
    _compare(project, tmp_path / 'yuv', expected, bits)


def _apple_log_neutral(code):
    """Scalar oracle for original Apple Log and CutCat's Rec.709 SDR shoulder.

    D65 neutral BT.2020 maps to equal RGB channels in BT.709. This deliberately
    avoids the implementation's chromaticity matrix, evaluator and codec bridge.
    """
    p = code / 65535
    if p < 47.28711236 * (0.01 + 0.05641088) ** 2:
        linear = math.sqrt(p / 47.28711236) - 0.05641088
    else:
        linear = 2 ** ((p - 0.69336945) / 0.08550479) - 0.00964052
    luma = max(0, linear) if linear <= 0.18 else 1 - 0.82 * math.exp(-(linear - 0.18) / 0.82)
    rec709 = 4.5 * luma if luma < 0.018 else 1.099 * luma ** 0.45 - 0.099
    return round(rec709 * 65535)


@pytest.mark.parametrize('bits', [8, 16])
def test_apple_log_1_explicit_input_is_normalized_to_sdr_not_encoded_as_log(tmp_path, bits):
    values = [0, 10000, 20000, 26624, 32010, 32011, 32150, 51000, 65535]
    levels = [_apple_log_neutral(v) for v in values]
    assert levels[4:6] == [26826, 26828]  # Adjacent Log codes, same quantized 8-bit input.
    raw = np.broadcast_to(np.repeat(np.uint16(values), 8)[:, None], (3, 64, 72, 3))
    source = _source(tmp_path, 'log1', raw, apple_log=True)
    assert source.input_encoding == 'apple_log_bt2020' and source.color_primaries == 'bt2020'
    project = _timeline(source, len(raw))
    # Creative bypass must never bypass the explicit camera input transform.
    project.clips[0].grade = Grade(enabled=False, input_encoding=source.input_encoding)
    expected = np.broadcast_to(np.repeat(np.uint16(levels), 8)[:, None], raw.shape)
    assert not np.array_equal(raw, expected)
    _compare(project, tmp_path / 'from-log', expected, bits)


@pytest.mark.parametrize('bits', [8, 16])
def test_motion_follows_clip_clock_not_source_time_or_in_point(tmp_path, bits):
    fps = Fraction(24000, 1001)
    lower = _pixels(12)
    upper = 65535 - _pixels(16)
    project = _timeline(_source(tmp_path, 'floor', lower, fps), len(lower), fps)
    second = _source(tmp_path, 'moving', upper, fps)
    project.media.append(second)
    # At timeline 2..8, local frames 0..6 sample floor(3/2 + n * 3/2).
    # Static x and opacity are deliberately different from the animated values.
    mapping = ClipTimeMap(Fraction(3, 2), 12, Fraction(3, 2))
    project.clips.append(Clip(
        'glide', second.id, 1, 2, mapping.source_in, 7, muted=True, time_map=mapping,
        transform=ClipTransform(x=32), composite=ClipComposite(True, 0.1),
        motion_keyframes=[ClipMotionKeyframe(0, x=-6), ClipMotionKeyframe(6, x=6)]))
    expected = lower.copy()
    for n, (source_frame, x) in enumerate(zip((1, 3, 4, 6, 7, 9, 10), (-6, -4, -2, 0, 2, 4, 6))):
        left = max(0, x)
        right = min(96, 96 + x)
        expected[2+n, :, left:right] = upper[source_frame, :, left-x:right-x]
    full = _compare(project, tmp_path / 'motion-full', expected, bits)
    marked = _compare(project, tmp_path / 'motion-marked', expected, bits, (4, 9))
    np.testing.assert_array_equal(marked, full[4:9])
