"""Independent word positions and frame clocks on actual decoded karaoke deliverables.

Use a silent lossless clip. A non-captioned code stripe identifies the source
frame even when two consecutive words or two complete captions are identical.
The reference never calls CutCat's tokenizer, layout, clock or caption painters.
"""
from contextlib import closing
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
import os
import subprocess
import sys
import threading

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from lumen.export_extra import export_png_sequence
from lumen.final_frame_preview import capture_final_frame_preview, verify_final_frame_preview
from lumen.live_captions import CaptionStage
from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary
from lumen.model import Caption, CaptionStyle
from lumen.range_preview import capture_range_preview, verify_range_preview
from lumen.render import RenderEngine
from scripts.provision_test_font import FONT_FAMILY, verify_fixture
from test_png_sequence_media import _check_png, _decode, _source, _timeline


RATE = Fraction(30000, 1001)
W, H, N = 512, 256, 23
MIDDLE = (7, 18)  # Both cuts inside one animation. Its first word has already advanced.
TEXT = '剪 辑 测 试\nABC ABC E\u0301 E\u0301'
WORDS = (('剪', '辑', '测', '试'), ('ABC', 'ABC', 'E\u0301', 'E\u0301'))
# Eight groups in a 17-frame cue, first active at frame two. The single
# following word is a separate, one-frame cue, separated by two black frames.
ON = (2, 4, 6, 8, 10, 12, 14, 16)
SIZE = 48
pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and FFprobe required')


@pytest.fixture(scope='module')
def fixture_font():
    directory = os.environ.get('LUMEN_TEST_CJK_FONT_DIR')
    if not directory:
        pytest.skip('Requires provisioned CJK test face')
    return verify_fixture(directory)


@pytest.fixture(scope='module')
def scene(tmp_path_factory, fixture_font):
    folder = tmp_path_factory.mktemp('silent')
    source = np.zeros((N, H, W, 3), dtype=np.uint16)
    for i in range(N):
        source[i, :32] = (20 + 9*i) * 257
        # Neighbours within the same 8-bit quantization bucket.
        source[i, :32, :64] = 32768 + 41
        source[i, :32, 64:128] = 32768 + 99
    p = _timeline(_source(folder, 'clock', source, RATE), N, RATE)
    p.captions = [Caption('cue', 2, 17, TEXT, pos_y=.5), Caption('single', 21, 1, 'ABC', pos_y=.5)]
    p.caption_style = CaptionStyle(
        font_family=FONT_FAMILY, font_directory=fixture_font['font_directory'], font_size=SIZE,
        outline_width=0, color='#707070', karaoke_highlight_color='#FFD800', animation='karaoke')
    p.validate()
    return p


def _word_masks(font, rows, *, alpha):
    """Reference positions from whole lines of the independently verified face."""
    lines = [' '.join(row) for row in rows]
    width = max(font.getlength(line) for line in lines)
    top = font.getbbox(lines[0], anchor='ls')[1]
    bottom = font.getbbox(lines[-1], anchor='ls')[3] + (len(lines)-1)*font.font.height
    x = math.floor((W - width) / 2)
    baseline = math.floor((H - bottom - top) / 2)
    masks = []
    for i, line in enumerate(lines):
        image = Image.new('L', (W, H))
        ImageDraw.Draw(image).text((x, baseline + i*font.font.height), line, 255, font=font, anchor='ls')
        ink = np.array(image) >= alpha
        left = 0
        for j in range(1, len(rows[i])+1):
            right = (round(x + font.getlength(' '.join(rows[i][:j])) + font.getlength(' ')/2)
                     if j < len(rows[i]) else W)
            mask = ink.copy()
            mask[:, :left] = mask[:, right:] = False
            assert mask.sum() > 100
            masks.append(mask)
            left = right
    return masks


@pytest.fixture(scope='module')
def oracle(fixture_font):
    font = ImageFont.truetype(fixture_font['font_file'], SIZE, layout_engine=ImageFont.Layout.RAQM)
    # The low threshold of 60 luma units represents about half-coverage
    # of #707070. The highlight threshold, 164, is about 200/255 of
    # #FFD800. Reference the appropriate glyph interior for each check.
    return [(_word_masks(font, rows, alpha=128), _word_masks(font, rows, alpha=200))
            for rows in (WORDS, (('ABC',),))]


def _local_mask_check(actual, expected, label):
    # FFmpeg and Pillow use different FreeType rasterization. Bound displacement
    # both ways, not just a whole-frame average over a mostly black canvas.
    kernel = np.ones((7, 7), dtype=np.uint8)
    for a, b in ((actual, expected), (expected, actual)):
        stray = a & ~cv2.dilate(b.astype(np.uint8), kernel).astype(bool)
        assert not stray.any(), (label, int(stray.sum()), np.argwhere(stray)[:5])
    assert .8 < actual.sum()/expected.sum() < 1.2, label


def _check_pixels(rgb, samples, oracle, name, *, marker_times=None):
    """Inspect every frame including adjacency, duplicate words and both ends."""
    assert rgb.shape == (len(samples), H, W, 3)
    expected_steps, observed_steps = [], []
    times = samples if marker_times is None else marker_times
    for image, n, t in zip(rgb, samples, times, strict=True):
        marker = image[6:25, 170:400].mean()
        assert abs(marker - (20 + 9*t)) < 4, (name, n, marker)
        y = (2126.*image[..., 0] + 7152.*image[..., 1] + 722.*image[..., 2]) / 10000
        y[:40] = 0
        ink = y > 60
        gold = y > 164
        if n not in range(2, 19) and n != 21:
            assert not ink.any(), (name, n, y.max())
            continue
        words, interiors = oracle[1] if n == 21 else oracle[0]
        active = 1 if n == 21 else sum(t <= n for t in ON)
        expected_steps.append(active)
        _local_mask_check(ink, np.logical_or.reduce(words), (name, n, 'text'))
        _local_mask_check(gold, np.logical_or.reduce(interiors[:active]), (name, n, 'highlight'))
        counts = []
        for i, word in enumerate(words):
            area = cv2.dilate(word.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            covered = area & ink
            assert covered.sum() > word.sum() * .75, (name, n, covered.sum(), word.sum())
            counts.append(int(gold[area].sum() > word.sum() * .7))
            if i < active:
                # Be explicit about the configured color. 4:2:0 chroma shared
                # with black edge pixels can reduce saturation of thin strokes.
                core = area & (y > 190)
                assert core.sum() > word.sum() * .55
                r, g, b = np.median(image[core], axis=0)
                assert r >= 229 and abs(g - 216) <= 8 and b <= 46, (name, n, i, r, g, b)
            else:
                assert not gold[area].any()
                core = area & (y > 95)
                assert core.sum() > word.sum() * .55
                np.testing.assert_allclose(np.median(image[core], axis=0), 112, rtol=0, atol=6)
        assert counts == [int(i < active) for i in range(len(words))], (name, n, counts, active)
        observed_steps.append(sum(counts))
    assert observed_steps == expected_steps
    print(name, 'frames', len(samples), 'indices', samples, 'highlighted groups', observed_steps,
          'RGB SHA256', hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(), flush=True)


def _movie(path, samples, rate, *, high=False):
    v = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_frames',
        '-of', 'json', '-protocol_whitelist', 'file,pipe', str(path)], timeout=30))
    stream, = v['streams']
    fmt = 'yuv420p10le' if high else 'yuv420p'
    assert stream['codec_name'] == ('hevc' if high else 'h264')
    if high:
        assert stream['profile'] == 'Main 10' and stream['codec_tag_string'] == 'hvc1'
    count = len(samples)
    tick = Fraction(stream['time_base'])
    assert Fraction(stream['avg_frame_rate']) == rate and stream['duration_ts'] * tick == count / rate
    assert [f['pts'] * tick for f in v['frames']] == [Fraction(i)/rate for i in range(count)]
    for f in [stream, *v['frames']]:
        assert (f['width'], f['height'], f['pix_fmt'], f['color_range']) == (W, H, fmt, 'tv')
        assert f['color_space'] == f['color_transfer'] == f['color_primaries'] == 'bt709'
    data = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe', '-i', str(path),
        '-map', '0:v:0', '-an', '-fps_mode', 'passthrough', '-pix_fmt', '+'+fmt,
        '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'], timeout=30)
    planes = np.frombuffer(data, dtype='<u2' if high else np.uint8).reshape(count, H*W*3//2)
    assert int(planes.max()) < (1024 if high else 256)
    print(stream['codec_name'], fmt, 'rate', rate, 'PTS', [f['pts'] for f in v['frames']],
          'time base', tick, 'decoded SHA256', hashlib.sha256(data).hexdigest(), flush=True)
    scale = 4 if high else 1
    y = (planes[:, :W*H].reshape(count, H, W).astype('f') / scale - 16)/219
    uv = planes[:, W*H:].reshape(count, 2, H//2, W//2)
    cb, cr = ((uv.astype('f')/scale-128)/224).transpose(1, 0, 2, 3).repeat(2, 2).repeat(2, 3)
    r, b = y + 1.5748*cr, y + 1.8556*cb
    g = (y-.2126*r-.0722*b)/.7152
    return np.rint(np.clip(np.stack([r, g, b], axis=-1), 0., 1.) * 255).astype(np.uint8)


def test_live_hold_and_step(scene, oracle):
    before = deepcopy(scene)
    cancel = threading.Event()
    indices = [*range(N), 15, 15, 14, 13, 11, 9, 5, 3, 2, 1, 21, 22]
    with closing(CaptionStage(scene, W, H, cancel)) as stage:
        frames = []
        for n in indices:
            source = np.zeros((H, W, 4), dtype=np.uint8)
            source[:32, :, :3] = 20 + 9*n
            source[:, :, 3] = 255
            frames.append(stage.apply(n, source, cancel)[:, :, :3].copy())
    np.testing.assert_array_equal(frames[15], frames[N])
    np.testing.assert_array_equal(frames[N], frames[N+1])
    assert scene == before
    _check_pixels(np.stack(frames), indices, oracle, 'live')


@pytest.mark.parametrize('depth', [8, 16])
def test_png(scene, oracle, tmp_path, depth):
    before = deepcopy(scene)
    saved = {}
    for select in (None, MIDDLE):
        first, stop = select or (0, N)
        folder, count = export_png_sequence(scene, tmp_path/str(first), frame_window=select, bit_depth=depth)
        assert count == stop-first
        paths = sorted(folder.glob('*.png'))
        assert [f.name for f in paths] == [f'frame_{i+1:06d}.png' for i in range(count)]
        for f in paths:
            _check_png(f, W, H, depth)
        frames = np.stack([_decode(f) for f in paths])
        assert frames.dtype == (np.uint16 if depth == 16 else np.uint8)
        assert scene == before
        saved[first] = frames
        for col, value in ((16, 32809), (80, 32867)):
            np.testing.assert_array_equal(frames[:, :32, col], value if depth == 16 else (value+128)//257)
    np.testing.assert_array_equal(saved[MIDDLE[0]], saved[0][slice(*MIDDLE)])
    for first, frames in saved.items():
        rgb = ((frames.astype('u4')+128)//257).astype(np.uint8) if depth == 16 else frames
        _check_pixels(rgb, list(range(first, first+len(frames))), oracle, f'png{depth}-{first}')


MAIN10 = pytest.mark.skipif(sys.platform != 'darwin', reason='macOS Main 10 delivery profiles')


@pytest.mark.parametrize('route', [
    'preview', 'h264_8bit', pytest.param('hevc_main10_sw', marks=MAIN10),
    pytest.param('hevc_main10_vt', marks=MAIN10),
])
def test_movies(scene, oracle, tmp_path, route):
    before = deepcopy(scene)
    with closing(RenderEngine(timeout=90)) as engine:
        for select in (None, MIDDLE):
            start, end = select or (0, N)
            indices = list(range(start, end))
            if route == 'preview':
                if select is None:
                    video = _movie(engine.preview(scene), indices, RATE)
                else:
                    with closing(capture_range_preview(scene, *select)) as capture:
                        assert verify_range_preview(capture, scene)
                        video = _movie(capture.path, indices, RATE)
            else:
                path = engine.render(scene, tmp_path/f'{start}.mp4', export_profile=route, frame_window=select)
                video = _movie(path, indices, RATE, high=route.startswith('hevc'))
            assert scene == before
            _check_pixels(video, indices, oracle, f'{route}-{start}')


@pytest.mark.parametrize('flow', [False, True])
def test_60fps_in_out_starts_mid_cue_and_never_blends_word_states(scene, oracle, tmp_path, flow):
    first, stop = 7, 22
    rate = Fraction(60)
    before = deepcopy(scene)
    # Even with a generated intermediate background frame, letters should
    # follow the exact project clock. At the end only repeat in-range pixels.
    times = [first + i*RATE/rate for i in range(math.ceil((stop-first)*rate/RATE))]
    samples = [math.floor(t) for t in times]
    assert len(samples) == 31 and samples[:4] == [7, 7, 7, 8] and samples[-2:] == [21, 21]
    with closing(RenderEngine(timeout=90)) as engine:
        target = engine.render(scene, tmp_path/'60.mp4', frame_window=(first, stop),
                               export_profile='h264_8bit', output_rate=rate, optical_flow=flow)
        assert scene == before
        frames = _movie(target, samples, rate)
    _check_pixels(frames, samples, oracle, f'60fps-optical-{flow}',
                  marker_times=[min(stop-1, float(t)) for t in times] if flow else samples)


@pytest.mark.parametrize('animation', ['none', 'karaoke'])
def test_final_still_uses_requested_frame_for_tracking_and_highlight(scene, oracle, animation):
    """A cue gate at frame N is insufficient if the position is still at frame zero."""
    project = deepcopy(scene)
    project.caption_style.animation = animation
    project.captions[0].tracking_keyframes = [
        dict(frame=0, x=.375, y=.5, interpolation='linear'),
        dict(frame=8, x=.5, y=.5, interpolation='linear'),
        dict(frame=16, x=.625, y=.5, interpolation='linear'),
    ]
    project.validate()
    before = deepcopy(project)
    # Seek out of order. Frame 15 is the last one with just seven words
    # highlighted. At frame 16 the final combining cluster changes color.
    for n in (15, 16, 18, 2, 10):
        snap = capture_final_frame_preview(project, n)
        assert snap.identity.timeline_frame == n and snap.work.source_frames == (n,)
        assert verify_final_frame_preview(snap, project, n)
        assert not verify_final_frame_preview(snap, project, n+1)
        assert project == before
        rgb = np.frombuffer(snap.rgb_bytes, np.uint8).reshape(H, W, 3)
        # 64 pixels to either side of the central frame, 8 px/frame.
        shifted = tuple([np.roll(mask, 8*(n-10), axis=1) for mask in group] for group in oracle[0])
        if animation == 'karaoke':
            _check_pixels(rgb[None], [n], [shifted, oracle[1]], f'final-{n}')
        else:
            y = (2126.*rgb[..., 0] + 7152.*rgb[..., 1] + 722.*rgb[..., 2]) / 10000
            y[:40] = 0
            _local_mask_check(y > 60, np.logical_or.reduce(shifted[0]), (animation, n))
            assert not (y > 164).any()


@pytest.mark.parametrize('text', ['\nI I I', 'I I I\n', 'I I I\nI I I', TEXT],
                         ids=['leading-blank', 'trailing-blank', 'two-rows', 'mixed'])
def test_exact_box_around_complete_block(scene, fixture_font, text):
    """Empty rows reserve their line advance even when drawtext sees no glyph."""
    font = ImageFont.truetype(fixture_font['font_file'], SIZE, layout_engine=ImageFont.Layout.RAQM)
    top, bottom = text.split('\n')
    width = math.ceil(max(font.getlength(top), font.getlength(bottom)))
    height = font.font.height + font.getbbox(bottom, anchor='ls')[3] - font.getbbox(top, anchor='ls')[1]
    x0, y0 = (W - width)//2 - 10, (H - height)//2 - 10
    x1, y1 = x0 + width + 20, y0 + height + 20
    expected = (x0, y0, x1 - 1, y1 - 1)

    p = deepcopy(scene)
    p.captions[0].text = text
    p.caption_style.box_enabled = True
    p.caption_style.box_color = '#0000FF'
    p.caption_style.box_opacity = 1
    p.caption_style.box_padding = 10
    p.validate()
    before = deepcopy(p)
    cancel = threading.Event()
    with closing(CaptionStage(p, W, H, cancel)) as stage:
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[:, :, 3] = 255
        live = stage.apply(6, rgba, cancel)[:, :, :3]
    preview = capture_final_frame_preview(p, 6)
    assert verify_final_frame_preview(preview, p, 6)
    final = np.frombuffer(preview.rgb_bytes, 'u1').reshape(H, W, 3)
    assert p == before
    for route, rgb in (('live', live), ('final', final)):
        blue = rgb[:, :, 2].astype(int) - rgb[:, :, 0].astype(int) > 120
        rows, cols = np.where(blue)
        assert len(rows), route
        actual = int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())
        print(route, 'box', actual, 'expected', expected, flush=True)
        assert actual == expected, route
        inner = blue[y0+3:y1-3, x0+3:x1-3]
        assert inner[[0, -1]].all() and inner[:, [0, -1]].all(), route
