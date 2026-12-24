"""Sequence integration checks beyond direct color/range and directory tests."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

from lumen import png_sequence as png
from lumen.clip_composite import ClipComposite
from lumen.clip_motion import ClipMotionKeyframe
from lumen.effect_track import EffectTrackClip
from lumen.export_extra import export_png_sequence
from lumen.media import ffmpeg_available
from lumen.model import Caption, CaptionStyle, Clip, ClipEffect, Project
from lumen.render import RenderCancelled, RenderError
from lumen.video_transition import VideoTransition
from test_png_sequence_media import _compare, _decode, _source, _timeline, _pixels


@pytest.fixture
def sdr(tmp_path):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    rgb = _pixels(7)
    return _timeline(_source(tmp_path, 'ramp', rgb), 7), rgb


@pytest.mark.parametrize('depth', [8, 16])
@pytest.mark.parametrize('kind', ['cross_dissolve', 'dip_to_black'])
def test_transition_handles_and_middle_cut_pixels(tmp_path, depth, kind):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    # [4, 9) overlaps a cut at 6. All samples and the four interpolation
    # steps are integers, so a one-frame shift cannot hide in rounding.
    a = (_pixels(16) // 4) * 4
    b = np.uint16(65532) - a
    left = _source(tmp_path, 'left', a, Fraction(25))
    right = _source(tmp_path, 'right', b, Fraction(25))
    project = Project(width=96, height=64, fps_num=25, fps_den=1, media=[left, right],
                      clips=[Clip('l', left.id, 0, 0, 1, 6, muted=True),
                             Clip('r', right.id, 0, 6, 4, 6, muted=True)],
                      video_transitions=[VideoTransition('join', 'l', 'r', 5, kind)])
    expected = np.concatenate([a[1:7], b[4:10]])
    for i in range(5):
        if kind == 'cross_dissolve':
            frame = (a[5+i] // 4) * (4-i) + (b[2+i] // 4) * i
        else:
            frame = a[5+i] // 2 * (2-i) if i <= 2 else b[2+i] // 2 * (i-2)
        expected[i+4] = frame
    full = _compare(project, tmp_path/'full', expected, depth)
    marked = _compare(project, tmp_path/'trim', expected, depth, (5, 8))
    np.testing.assert_array_equal(marked, full[5:8])


def test_effect_track_mix_clock_is_local_and_ordered(sdr, tmp_path):
    project, frames = sdr
    project.effect_clips = [EffectTrackClip('neg', 'Invert', 0, 1, 5,
        effects=[ClipEffect('neg', 'negative', 1.)],
        mix_keys=[ClipMotionKeyframe(frame=0, opacity=0.), ClipMotionKeyframe(frame=4, opacity=1.)])]
    expected = frames.copy()
    for i in range(5):
        a = frames[i + 1].astype(np.float64)
        expected[i+1] = a + ((65535 - a) - a) * (i / 4)
    full = _compare(project, tmp_path/'full', expected, 16)
    marked = _compare(project, tmp_path/'selection', expected, 16, (3, 7))
    np.testing.assert_array_equal(marked, full[3:])


def test_caption_draws_last_and_preserves_unchanged_low_bits(tmp_path):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    frames = np.broadcast_to(np.uint16([12345, 29876, 34001]), (5, 180, 320, 3))
    project = _timeline(_source(tmp_path, 'picture', frames), len(frames))
    family = 'Arial' if sys.platform in ('darwin', 'win32') else 'DejaVu Sans'
    project.caption_style = CaptionStyle(font_family=family, font_size=32, margin_bottom=18,
                                         color='#FF0000', outline_width=0)
    project.captions = [Caption('words', 1, 2, 'RGB')]
    before = deepcopy(project)
    def draw(name, window):
        folder, count = export_png_sequence(project, tmp_path/name, bit_depth=16, frame_window=window)
        return np.stack([_decode(folder / f'frame_{i+1:06d}.png') for i in range(count)])
    full = draw('full', None)
    assert project == before
    np.testing.assert_array_equal(full[[0, 3, 4]], frames[[0, 3, 4]])
    np.testing.assert_array_equal(full[:, :32], frames[:, :32])
    assert all(np.count_nonzero((f[..., 0] > 64000) & (f[..., 1] < 1000)) > 50 for f in full[1:3])
    np.testing.assert_array_equal(draw('range', (2, 4)), full[2:4])


def test_no_lossy_sink_or_auto_scaler_even_on_range(sdr, tmp_path, monkeypatch):
    project, frames = sdr
    calls = []
    real = png._stream
    def trace(command, *args):
        calls.append(command)
        return real(command, *args)
    monkeypatch.setattr(png, '_stream', trace)
    _compare(project, tmp_path/'range', frames, 8, (3, 4))
    command, = calls
    assert command[-1] == 'pipe:1' and '-noauto_conversion_filters' in command
    assert command[command.index('-pix_fmt')+1] == 'gbrp16le'
    assert '-an' in command
    assert all(s not in ' '.join(command) for s in ('libx26', '.mp4', 'yuv420', 'yuv422', 'rgb24'))


@pytest.mark.parametrize('window', [(-1, 1), (0, 0), (4, 3), (1, 8), (True, 2), (0.5, 2), [0, 3]])
def test_invalid_selection_rejected_without_writes(tmp_path, sdr, window):
    p, _ = sdr
    with pytest.raises(RenderError, match='range'):
        export_png_sequence(p, tmp_path/'frames', frame_window=window)
    assert not (tmp_path/'frames').exists()


@pytest.mark.parametrize('bits', [0, 10, '16', 16., True, None])
def test_invalid_depth_is_not_a_fallback(tmp_path, bits):
    with pytest.raises(RenderError, match='8 or 16'):
        export_png_sequence(Project(), tmp_path/'no', bit_depth=bits)
    assert not (tmp_path/'no').exists()


@pytest.mark.parametrize('issue', ['unsupported', 'truncated', 'cancel', 'cancel-read', 'space', 'changed'])
def test_real_failure_rollback_and_inputs(sdr, tmp_path, monkeypatch, issue):
    project, _ = sdr
    root = tmp_path/'frames'
    root.mkdir()
    cancel = threading.Event()
    source = Path(project.media[0].path)
    original = source.read_bytes()
    if issue == 'unsupported':
        project.clips[0].effects = [ClipEffect('edge', 'sharpen', 1.)]
    if issue == 'truncated':
        # Exercise short/extra output checks and process reaping on real pipes.
        prepare = png._prepare
        def truncate(*args):
            command = prepare(*args)
            command[-1:-1] = ['-frames:v', '3']
            return command
        monkeypatch.setattr(png, '_prepare', truncate)
    if issue == 'space':
        monkeypatch.setattr(png, 'png_required_bytes', lambda *a: 1 << 60)
    before = deepcopy(project)
    seen = []
    def progress(value):
        seen.append(value)
        if issue == 'cancel' and value > 0:
            cancel.set()
        if issue == 'cancel-read' and value > .56:
            cancel.set()
        if issue == 'changed' and len(seen) == 1:
            source.touch()
    with pytest.raises(RenderCancelled if issue.startswith('cancel') else RenderError) as exc:
        export_png_sequence(project, root, cancel=cancel, progress=progress)
    assert issue != 'space' or 'RGB render cache' in str(exc.value)
    assert issue != 'changed' or 'changed' in str(exc.value)
    assert 1 not in seen and before == project and original == source.read_bytes()
    assert not list(root.iterdir())


@pytest.mark.parametrize('tag', ['smpte2084', 'arib-std-b67', 'bt2020-10', 'log100'])
def test_unsupported_color_interpretation_is_explicit(tag):
    from lumen.color_source import source_color_from_stream
    info = source_color_from_stream(dict(pix_fmt='yuv420p10le', color_transfer=tag, color_primaries='bt2020'))
    with pytest.raises(RenderError, match='SDR input'):
        png.precise_rgb_filters(info, [])


def test_real_both_depth_smoke(tmp_path):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    from lumen.png_smoke import png_checks
    assert png_checks(tmp_path) == dict(passed=True, pixel_errors=0,
                                         files=['rgb8/frame_000001.png', 'rgb16/frame_000001.png'])


@pytest.mark.parametrize('side,axis,size', [('left', 'width', 1), ('right', 'width', 63),
                                           ('top', 'height', 1), ('bottom', 'height', 47)])
def test_uneven_split_guard(tmp_path, sdr, side, axis, size):
    project, _ = sdr
    setattr(project, axis, size)
    project.clips[0].composite = ClipComposite(True, split_side=side)
    project.validate()
    with pytest.raises(RenderError, match='even'):
        export_png_sequence(project, tmp_path/'split')
    assert not (tmp_path/'split').exists()


def test_captions_without_movie(tmp_path):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    family = 'Arial' if sys.platform in ('darwin', 'win32') else 'DejaVu Sans'
    project = Project(width=320, height=180, captions=[Caption('words', 1, 2, 'RGB')],
                      caption_style=CaptionStyle(font_family=family, font_size=32, margin_bottom=18))
    folder, count = export_png_sequence(project, tmp_path/'type', bit_depth=16)
    assert count == 3
    assert not _decode(folder / 'frame_000001.png').any()
    assert _decode(folder / 'frame_000002.png').max() > 60000


def test_long_graph_distinct_one_frame_cuts(tmp_path):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    frames = _pixels(34)
    media = _source(tmp_path, 'many', frames)
    project = _timeline(media, len(frames))
    project.clips = [Clip(str(i), media.id, 0, i, i, 1, muted=True) for i in range(len(frames))]
    _compare(project, tmp_path/'many-cuts', frames, 16)


@pytest.mark.parametrize('transfer', ['smpte2084', 'arib-std-b67'])
def test_tagged_hdr_source_cannot_be_relabelled_as_sdr(tmp_path, transfer):
    if not ffmpeg_available():
        pytest.skip('FFmpeg and ffprobe required')
    from test_png_sequence_media import _ff
    from lumen.media import probe
    src = tmp_path / 'tagged.mkv'
    _ff('-f', 'lavfi', '-i', 'color=gray:size=64x32:rate=24', '-frames:v', 3,
        '-vf', f'format=yuv420p10le,setparams=range=tv:color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc',
        '-c:v', 'ffv1', '-pix_fmt', 'yuv420p10le', '-color_range', 'tv',
        '-color_primaries', 'bt2020', '-color_trc', transfer, '-colorspace', 'bt2020nc', src)
    media = probe(src)
    assert media.color_transfer == transfer and media.color_primaries == 'bt2020'
    project = _timeline(media, 3)
    with pytest.raises(RenderError, match='SDR input'):
        export_png_sequence(project, tmp_path/'hdr', bit_depth=16)
    assert not (tmp_path/'hdr').exists()


@pytest.mark.parametrize('depth', [8, 16])
def test_creative_lut_rgb_permutation_and_change_during_export(tmp_path, sdr, depth):
    cube = tmp_path / 'channels.cube'
    cube.write_text('# Input: Rec.709. Output: Rec.709.\nLUT_3D_SIZE 2\n' + ''.join(
        f'{g} {b} {r}\n' for b in (0, 1) for g in (0, 1) for r in (0, 1)), encoding='ascii')
    project, pixels = sdr
    grade = project.clips[0].grade
    grade.enabled, grade.lut_path, grade.lut_strength = True, str(cube), 1
    _compare(project, tmp_path/'lut', pixels[..., [1, 2, 0]], depth)
    before = deepcopy(project)
    changed = []
    def change_table(t):
        if t > .55 and not changed:
            cube.write_text(cube.read_text().replace('1 1 1', '0 0 0'))
            changed.append(t)
    with pytest.raises(RenderError, match='changed'):
        export_png_sequence(project, tmp_path/'changing', bit_depth=depth, progress=change_table)
    assert changed and not (tmp_path/'changing').exists() and project == before
