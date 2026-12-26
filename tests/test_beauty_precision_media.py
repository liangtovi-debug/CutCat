"""Synthetic 10-bit portrait sources. Fixed face geometry, real decode, edit and export.

The grade bridge is lossless RGB16. Judge ProRes on native 10-bit planes and
H.264 on its 8-bit display output, with separate tolerances for each codec.
"""
from contextlib import closing
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from lumen import beauty
from lumen.beauty import BeautySettings
from lumen.face_detect import DetectedFace
from lumen.final_frame_preview import FinalFramePreviewError, capture_final_frame_preview
from lumen.media import ffmpeg_available, probe
from lumen.model import Clip, Grade, Project
from lumen.range_preview import RangePreviewError, capture_range_preview
from lumen.render import RenderEngine, RenderError
from test_color_highbit_reference import PROFILE, ff, video_metadata, yuv422


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
W, H, N = 1024, 192, 4
LOG = 'apple_log_bt2020'
FACE = DetectedFace(0, 430, 48, 160, 112, (472, 85), (544, 85), (510, 107),
                    (492, 132), (528, 132), .99)
CHEEK = np.s_[:, 100:124, 462:488]
FLAT = np.s_[:, 96:112, 536:552]
MARKER = np.s_[:, 88:120, 872:920]
LOW, HIGH = np.s_[:, 88:120, 48:144], np.s_[:, 88:120, 208:304]


def _input(path, encoding):
    # Legal-range neutral ramp, textured cheeks, two flat near-neutrals and
    # a frame marker. The two neutrals collapse to one RGB8 value after the
    # SDR transform. They test precision even if codec ringing adds levels.
    log = encoding == LOG
    data = np.full((N, 3, H, W), 512, '<u2')
    y, cb, cr = data.transpose(1, 0, 2, 3)
    y[:] = np.rint(np.linspace(64, 940, W))
    y[:, 64:144, 16:176], y[:, 64:144, 176:336] = (350, 352) if log else (327, 330)
    y[:, 64:144, 848:944] = np.array([310, 420, 540, 640])[:, None, None]
    skin = np.s_[:, 48:160, 430:590]
    base, cb[skin], cr[skin] = (528, 490, 532) if log else (518, 438, 606)
    noise = np.random.default_rng(71).normal(0, 12 if log else 24, y[skin].shape)
    y[skin] = np.rint(base + noise)
    # Inside the other cheek, alternate two nearly identical skin colours
    # which also round to one RGB8 triplet, including after Log normalization.
    flat = np.s_[:, 64:144, 512:576]
    pair, cb[flat], cr[flat] = ((528, 529), 489, 528) if log else ((520, 523), 434, 612)
    y[flat] = np.array(pair * 2)[:, None, None]
    matrix, primaries, transfer = ('bt2020nc', 'bt2020', 'unknown') if log else ('bt709',) * 3
    tags = ['-colorspace', matrix, '-color_range', 'tv', '-color_primaries', primaries,
            '-color_trc', transfer]
    fmt = 'yuv444p10le'
    ff('-f', 'rawvideo', '-pix_fmt', fmt, '-s', f'{W}x{H}', '-r', '30', *tags,
       '-i', 'pipe:0', '-c:v', 'ffv1', '-level', '3', '-threads', '1', '-pix_fmt', fmt,
       *tags, path, data=data.tobytes())
    info = video_metadata(path)
    assert (info['pix_fmt'], info['color_space'], info['color_primaries'], info['color_range']) == (
        fmt, matrix, primaries, 'tv')
    assert info.get('color_transfer', 'unknown') == transfer
    assert ff('-i', path, '-pix_fmt', fmt, '-f', 'rawvideo', 'pipe:1') == data.tobytes()
    return probe(path, input_encoding=encoding)


@pytest.fixture(params=['rec709', LOG])
def scene(request, tmp_path, monkeypatch):
    media = _input(tmp_path / 'source.mkv', request.param)
    monkeypatch.setattr(beauty, 'detect_faces_rgb_u8', lambda *_a, **_kw: (FACE,))

    def project(**settings):
        clip = Clip('portrait', media.id, 0, 0, 0, N, grade=Grade(input_encoding=request.param),
                    beauty=BeautySettings(enabled=True, **settings))
        return Project(width=W, height=H, fps_num=30, media=[media], clips=[clip])

    original = project()
    edited = project(smooth=.38, even_tone=.3)
    saved = tmp_path / 'portrait.lumen'
    edited.save(saved)
    reopened = Project.load(saved)
    assert reopened == edited
    with closing(RenderEngine(timeout=45)) as engine:
        yield engine, original, reopened


def _stage(engine, project):
    path = engine._graded_segment(project.media[0], project.clips[0], project, None)
    info = video_metadata(path)
    assert (info['codec_name'], info['pix_fmt']) == ('ffv1', 'gbrp16le')
    raw = ff('-i', path, '-pix_fmt', 'rgb48le', '-f', 'rawvideo', 'pipe:1')
    return np.frombuffer(raw, '<u2').reshape(N, H, W, 3)


def test_lossless_grade_cache_untouched_background_and_local_texture(scene):
    engine, original, edited = scene
    before, after = _stage(engine, original), _stage(engine, edited)
    ramp = np.unique(after[0, 8, :, 1]).size
    background = np.ones((H, W), bool)
    background[32:184, 400:624] = False
    error = np.abs(after[:, background].astype(np.int32) - before[:, background]).max()
    ratio = after[CHEEK].std(axis=(1, 2)) / before[CHEEK].std(axis=(1, 2))
    # Independent marker references for the four codes above, obtained
    # with the scalar Apple Log curve, SDR shoulder and Rec.709 OETF.
    markers = ([7364, 17639, 34137, 50091] if edited.media[0].input_encoding == LOG
               else [18404, 26633, 35610, 43092])
    np.testing.assert_allclose(before[MARKER].mean(axis=(1, 2, 3)), markers, atol=3, rtol=0)
    flat = before[FLAT].mean(axis=(1, 2))
    np.testing.assert_array_equal(np.rint(flat[1::2] / 257), np.rint(flat[::2] / 257))
    assert (flat[1::2] - flat[::2]).min() > 100
    processed = after[FLAT].mean(axis=(1, 2))
    retention = (processed[1::2] - processed[::2]) / (flat[1::2] - flat[::2])
    print(f'{edited.media[0].input_encoding} RGB16 ramp={ramp} background_max={error} '
          f'cheek_texture_ratio={ratio.min():.3f}..{ratio.max():.3f} '
          f'skin_pair_retention={retention.min():.3f}..{retention.max():.3f}')
    assert error == 0
    assert np.all((retention > .65) & (retention < 1.35))
    assert ramp > 400
    assert np.all((ratio > .25) & (ratio < .97))
    # Tiny nonzero intensity must not apply a full-frame quantization step.
    edited.clips[0].beauty = BeautySettings(enabled=True, even_tone=.0001)
    tiny = _stage(engine, edited)
    np.testing.assert_array_equal(tiny[:, background], before[:, background])
    tiny_error = np.abs(tiny.astype(np.int32) - before).max()
    print(f'even_tone=.0001 RGB16 maximum change={tiny_error}')
    assert tiny_error <= 5


def test_prores_native_luma_precision_and_visible_skin_effect(scene, tmp_path):
    engine, original, edited = scene
    control = _stage(engine, original)
    pair = np.stack([control[LOW], control[HIGH]])
    assert np.unique(np.rint(pair / 257)).size == 1
    assert pair[1].mean() - pair[0].mean() > 150

    def luma(project, name):
        output = engine.render(project, tmp_path / name, export_profile=PROFILE)
        info = video_metadata(output)
        assert (info['codec_name'], info['profile'], info['pix_fmt']) == ('prores', 'HQ', 'yuv422p10le')
        assert all(info[key] == 'bt709' for key in ('color_space', 'color_transfer', 'color_primaries'))
        y, _, _ = yuv422(output, W, H)
        assert y.shape == (N, H, W)
        return y

    before, after = luma(original, 'before.mov'), luma(edited, 'after.mov')
    ramp = np.unique(after[0, 8]).size
    # For neutral RGB, legal 10-bit luma is 64 + 876 * normalized intensity.
    expected = 64 + 876 * (control[:, 8, :, 1] / 65535)
    ramp_error = np.abs(after[:, 8] - expected).mean()
    delta = after[HIGH].mean(axis=(1, 2)) - after[LOW].mean(axis=(1, 2))
    background = np.abs(after[:, :24] - before[:, :24]).mean()
    skin = after[FLAT].mean(axis=(1, 2))
    skin_delta = skin[1::2] - skin[::2]
    cheek = np.abs(after[CHEEK] - before[CHEEK]).mean(axis=(1, 2))
    print(f'{edited.media[0].input_encoding} ProRes HQ yuv422p10le frames={len(after)} '
          f'ramp={ramp} ramp_mae={ramp_error:.3f} pair_delta={delta.min():.2f} background_mae={background:.3f} '
          f'cheek_mae={cheek.min():.2f}..{cheek.max():.2f} skin_delta={skin_delta}')
    assert ramp > 300 and ramp_error < .65
    assert skin_delta.min() > 1
    assert delta.min() >= 1.5
    assert background < .5
    assert cheek.min() > 3


def _proxy(path, frames):
    info = video_metadata(path)
    assert (info['codec_name'], info['pix_fmt']) == ('h264', 'yuv420p')
    raw = ff('-i', path, '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1')
    return np.frombuffer(raw, np.uint8).reshape(frames, H, W, 3).astype(np.float32)


def test_real_frames_range_and_delivery(scene, tmp_path):
    engine, original, edited = scene
    before = _proxy(engine.preview(original), N)
    after = _proxy(engine.preview(edited), N)
    cheek = np.abs(after[CHEEK] - before[CHEEK]).mean(axis=(1, 2, 3))
    assert cheek.min() > 1
    assert np.abs(after[:, :24] - before[:, :24]).mean() < 1
    markers = after[MARKER].mean(axis=(1, 2, 3))
    assert np.diff(markers).min() > 12
    for i in range(N):
        with Image.open(BytesIO(engine.frame(edited, i, width=W))) as png:
            still = np.asarray(png.convert('RGB'))
            np.testing.assert_allclose(still, after[i], atol=1, rtol=0)

    def check_range(path):
        frames = _proxy(path, 2)
        np.testing.assert_allclose(frames[MARKER].mean(axis=(1, 2, 3)), markers[1:3], atol=3, rtol=0)
        active_error = np.abs(frames[CHEEK] - after[CHEEK][1:3]).mean()
        raw_error = np.abs(frames[CHEEK] - before[CHEEK][1:3]).mean()
        assert active_error < raw_error

    check_range(engine.render(edited, tmp_path / 'range.mp4', frame_window=(1, 3)))
    with pytest.raises(RenderError, match='whole timeline'):
        engine.render(edited, tmp_path / 'range.mov', export_profile=PROFILE, frame_window=(1, 3))
    if edited.media[0].input_encoding == LOG:
        with pytest.raises(RangePreviewError, match='Apple Log'):
            capture_range_preview(edited, 1, 3)
        with pytest.raises(FinalFramePreviewError, match='Apple Log'):
            capture_final_frame_preview(edited, 1)
    else:
        with closing(capture_range_preview(edited, 1, 3)) as snapshot:
            check_range(snapshot.path)
        still = capture_final_frame_preview(edited, 1)
        rgb = np.frombuffer(still.rgb_bytes, np.uint8).reshape(H, W, 3)
        assert np.abs(rgb - after[1]).mean() < 5
        local = rgb[CHEEK[1:]]
        assert np.abs(local - after[CHEEK][1]).mean() < np.abs(local - before[CHEEK][1]).mean()
    print(f'{edited.media[0].input_encoding} H.264 yuv420p frames={N} '
          f'cheek_mae={cheek.min():.2f}..{cheek.max():.2f} range[1:3]={markers[1:3]}')
