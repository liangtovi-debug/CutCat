"""End-to-end In/Out checks against decoded, non-musical source markers."""
from fractions import Fraction
import json
from math import ceil
import platform
import subprocess
import sys
import threading
import wave

import numpy as np
import pytest

from lumen.color_output import (av1_target_bitrate_blocked, detect_hardware_h264_encoder,
                                detect_hardware_hevc_encoder, validate_video_bitrate)
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Project
from lumen.render import RenderCancelled, RenderEngine, RenderError
from lumen.timing import sample_boundary


def run(*args, **kwargs):
    return subprocess.check_output(args, timeout=30, **kwargs)


def markers(folder, rate=Fraction(24)):
    # A steep luminance step on BOTH sides of the select, and unique audible
    # markers throughout. A shifted start/end or padding with adjacent media
    # must not produce the same signal.
    w, h = 256, 144
    levels = np.array([30]*24 + [85]*8 + [142]*8 + [192]*8 + [224]*24, np.uint8)
    frames = np.full((72, w*h*3//2), 128, np.uint8)
    frames[:, :w*h] = levels[:, None]
    video, audio = folder/'levels.mp4', folder/'cue.wav'
    run(ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
        '-s', f'{w}x{h}', '-framerate', str(rate), '-i', 'pipe:0', '-c:v', 'libx264',
        '-threads:v', '1', '-crf', '0', '-color_primaries', 'bt709', '-color_trc',
        'bt709', '-colorspace', 'bt709', str(video), input=frames.tobytes())
    rng = np.random.default_rng(107)
    noise = rng.uniform(-1, 1, sample_boundary(72, rate)+100)
    pcm = np.convolve(noise, [1, 2, 3, 2, 1], 'same')
    pcm = np.rint(2600*pcm).astype('<i2')
    with wave.open(str(audio), 'wb') as out:
        out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        out.writeframes(pcm.tobytes())
    v, a = probe(video), probe(audio)
    p = Project(width=w, height=h, fps_num=rate.numerator, fps_den=rate.denominator,
                media=[v, a], clips=[Clip('v', v.id, 0, 0, 0, 72),
                                    Clip('a', a.id, 2, 0, 0, 72)])
    p.validate()
    return p, levels, pcm


@pytest.fixture
def engine():
    renderer = RenderEngine(timeout=45)
    try:
        yield renderer
    finally:
        renderer.close()


def decode(target, project, window, rate, levels, pcm, record_property):
    start, end = window or (0, 72)
    count = ceil((end-start) * rate / project.fps)
    streams = json.loads(run(ffprobe_binary(), '-v', 'error', '-count_frames',
                             '-show_streams', '-of', 'json', str(target)))['streams']
    v, a = streams
    assert v['codec_tag_string'] == {'h264': 'avc1', 'hevc': 'hvc1', 'av1': 'av01'}[v['codec_name']]
    stamps = json.loads(run(ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0',
                            '-show_frames', '-show_entries', 'frame=pts',
                            '-of', 'json', str(target)))['frames']
    base = (ffmpeg_binary(), '-v', 'error', '-i', str(target))
    video = run(*base, '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-threads:v', '1',
                '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1')
    size = project.width * project.height
    y = np.frombuffer(video, np.uint8).reshape(-1, size*3//2)[:, :size].mean(axis=1)
    data = run(*base, '-map', '0:a:0', '-ac', '1', '-ar', '48000',
               '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1')
    samples = np.frombuffer(data, '<f4')
    first, stop = (int(Fraction(i*48000, 1) / project.fps + Fraction(1, 2))
                   for i in (start, end))
    n = stop-first
    presented = int(a['duration_ts'])*Fraction(a['time_base'])*48000
    correlations = [float(np.corrcoef(samples[:n][s], pcm[first:stop][s])[0, 1])
                    for s in (slice(None), slice(0, 700), slice(-700, None))]
    record_property('decoded', json.dumps(dict(
        codec=v['codec_name'], tag=v['codec_tag_string'], rate=v['avg_frame_rate'], frames=len(y),
        luma=np.round(y, 2).tolist(), start=first, stop=stop, presented=str(presented),
        decoded_pcm=len(samples), correlation=correlations)))
    assert int(v['start_pts']) == int(a['start_pts']) == 0
    assert len(y) == int(v['nb_read_frames']) == count
    assert Fraction(v['avg_frame_rate']) == rate
    assert int(v['duration_ts']) * Fraction(v['time_base']) == count / rate
    assert [int(f['pts'])*Fraction(v['time_base']) for f in stamps] == [
        Fraction(i)/rate for i in range(count)]
    expected = [levels[start + int(i*project.fps/rate)] for i in range(count)]
    np.testing.assert_allclose(y, expected, rtol=0, atol=4)
    assert int(a['sample_rate']) == 48000 and presented == n
    # AAC decoders may return the unused tail of the last 1024-sample packet.
    assert n <= len(samples) < n+1024
    assert min(correlations) > .95
    return v['codec_name']


@pytest.mark.parametrize('profile,codec,detector', [
    ('h264_8bit', 'h264', None), ('hevc_8bit', 'hevc', None), ('av1_8bit', 'av1', None),
    ('h264_hw_8bit', 'h264', detect_hardware_h264_encoder),
    ('hevc_hw_8bit', 'hevc', detect_hardware_hevc_encoder),
])
@pytest.mark.parametrize('fps', [None, Fraction(30), Fraction(60)])
def test_middle_second(engine, tmp_path, profile, codec, detector, fps, record_property, monkeypatch):
    from lumen import media_process
    # Observe the actual invocation and forward it unchanged. Stream type
    # alone cannot distinguish VideoToolbox from the CPU encoders.
    launched = []
    original = media_process.Popen

    def observe(cmd, *args, **kwargs):
        if '-progress' in cmd:
            launched.append(cmd[cmd.index('-c:v') + 1])
        return original(cmd, *args, **kwargs)

    monkeypatch.setattr(media_process, 'Popen', observe)
    if detector:
        encoder = detector(ffmpeg_binary())
        if encoder is None:
            pytest.skip('No working hardware encoder for '+codec)
    else:
        encoder = {'h264': 'libx264', 'hevc': 'libx265', 'av1': 'libaom-av1'}[codec]
    p, levels, pcm = markers(tmp_path)
    before = p.to_dict()
    window = (24, 48)
    target = engine.render(p, tmp_path/'output.mp4', export_profile=profile,
                           output_rate=fps, frame_window=window)
    assert p.to_dict() == before
    assert launched == [encoder]
    record_property('encoder', launched[0])
    assert decode(target, p, window, fps or p.fps, levels, pcm, record_property) == codec


@pytest.mark.parametrize('rate,window,output', [
    (Fraction(24), (24, 25), None), (Fraction(24), (71, 72), Fraction(60)),
    (Fraction(30000, 1001), (1, 2), Fraction(60)), (Fraction(24), None, None),
    (Fraction(60), (24, 25), Fraction(24)), (Fraction(60), (22, 50), Fraction(24)),
    (Fraction(24000, 1001), (23, 48), Fraction(30000, 1001)),
    (Fraction(24), (0, 72), None),
])
def test_clocks(engine, tmp_path, rate, window, output, record_property):
    p, levels, pcm = markers(tmp_path, rate)
    before = p.to_dict()
    target = engine.render(p, tmp_path/'out.mp4', frame_window=window, output_rate=output)
    assert p.to_dict() == before
    decode(target, p, window, output or rate, levels, pcm, record_property)


def test_reject_bad_windows_and_protect_destination(engine, tmp_path):
    p, _, _ = markers(tmp_path)
    before = p.to_dict()
    target = tmp_path/'out.mp4'
    for window in ((), (2,), (2, 2), (10, 4), (-1, 1), (0, 73), (True, 5),
                   (0, 3.0), (0, 1, 2), '12'):
        with pytest.raises(RenderError):
            engine.render(p, target, frame_window=window)
        assert not target.exists()
    stop = threading.Event()
    stop.set()
    with pytest.raises(RenderCancelled):
        engine.render(p, target, frame_window=(24, 48), cancel=stop)
    assert not target.exists()
    target.write_bytes(b'existing destination')
    with pytest.raises(RenderError, match='already exists'):
        engine.render(p, target, frame_window=(24, 48))
    assert target.read_bytes() == b'existing destination'
    assert p.to_dict() == before
    assert not list(tmp_path.glob('.lumen-render-*'))


def test_av1_auto_only_on_apple_silicon():
    validate_video_bitrate('av1_8bit', None)
    if sys.platform == 'darwin' and platform.machine().lower() in ('arm64', 'aarch64'):
        assert av1_target_bitrate_blocked('av1_8bit')
        with pytest.raises(ValueError):
            validate_video_bitrate('av1_8bit', 5000)


def test_one_sample_difference_is_not_a_valid_fractional_window(engine, tmp_path):
    from lumen.export_timing import ExportTiming
    p, _, _ = markers(tmp_path, Fraction(30000, 1001))
    # Same frame count, same rate, one real extra sample (1602 instead of 1601).
    path = engine.render(p, tmp_path/'longer.mp4', frame_window=(0, 1))
    audio = json.loads(run(ffprobe_binary(), '-v', 'error', '-select_streams', 'a:0',
                           '-show_streams', '-of', 'json', str(path)))['streams'][0]
    assert Fraction(audio['time_base']) * int(audio['duration_ts']) == Fraction(1602, 48000)
    with pytest.raises(RenderError, match='selected frame rate and audio duration'):
        engine._verify_delivery_timing(path, p, ExportTiming(), frame_window=(1, 2))


def test_delivery_beyond_preview_budget_and_high_bit_guard(engine, tmp_path):
    from lumen.color_output import PRORES_RANGE_ERROR
    from lumen.range_preview import RangePreviewError
    p, levels, _ = markers(tmp_path)
    for clip in p.clips:
        clip.start = 640
    p.validate()
    before = p.to_dict()
    window = (1, 642)
    with pytest.raises(RangePreviewError, match='at most 10 seconds'):
        engine.render(p, tmp_path/'preview.mp4', preview=True, frame_window=window)
    with pytest.raises(RenderError) as error:
        engine.render(p, tmp_path/'blocked.mov', frame_window=window,
                      export_profile='prores_422_hq_10bit')
    assert str(error.value) == PRORES_RANGE_ERROR
    assert not (tmp_path/'preview.mp4').exists() and not (tmp_path/'blocked.mov').exists()
    path = engine.render(p, tmp_path/'long.mp4', frame_window=window)
    data = run(ffmpeg_binary(), '-v', 'error', '-i', str(path), '-map', '0:v:0',
               '-vf', 'scale=32:18', '-pix_fmt', 'yuv420p', '-threads:v', '1',
               '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1')
    y = np.frombuffer(data, np.uint8).reshape(641, 32*18*3//2)[:, :32*18].mean(axis=1)
    np.testing.assert_allclose(y[:639], 16, rtol=0, atol=2)
    np.testing.assert_allclose(y[639:], levels[:2], rtol=0, atol=2)
    assert p.to_dict() == before


@pytest.mark.parametrize('flow', [False, True])
def test_delivery_screen_layers_keep_source_phase(engine, tmp_path, flow, record_property):
    from PIL import Image
    from PySide6.QtWidgets import QApplication
    from lumen.model import Caption, CaptionStyle, Overlay, OverlayKeyframe
    from lumen.sticker_assets import load_sticker

    app = QApplication.instance() or QApplication([])
    p, _, _ = markers(tmp_path)
    sticker = tmp_path/'square.png'
    Image.new('RGBA', (24, 18), (250, 250, 250, 255)).save(sticker)
    digest = load_sticker(sticker).digest
    p.overlays = [Overlay('mark', str(sticker), digest, 25, 3,
                          keyframes=[OverlayKeyframe(x=38, y=32)])]
    p.caption_style = CaptionStyle(font_family='Arial' if sys.platform in ('win32', 'darwin')
                                   else 'DejaVu Sans', font_size=20, margin_bottom=15)
    p.captions = [Caption('past', 15, 3, 'PAST'), Caption('head', 23, 3, 'IN'),
                  Caption('tail', 30, 4, 'OUT'), Caption('future', 35, 4, 'NEXT')]
    p.validate()
    before = p.to_dict()
    target = engine.render(p, tmp_path/'layers.mp4', frame_window=(24, 32),
                           optical_flow=flow, output_rate=Fraction(60))
    raw = run(ffmpeg_binary(), '-v', 'error', '-i', str(target), '-map', '0:v:0',
              '-pix_fmt', 'gray', '-threads:v', '1', '-fps_mode', 'passthrough',
              '-f', 'rawvideo', 'pipe:1')
    y = np.frombuffer(raw, np.uint8).reshape(20, p.height, p.width)
    # The background is constant throughout [24,32). The immediately adjacent
    # frames have different values and must not influence the optical tail.
    np.testing.assert_allclose(y[:, :12].mean(axis=(1, 2)), (85-16)*255/219, rtol=0, atol=3)
    upper = np.flatnonzero((y[:, :65] > 180).sum(axis=(1, 2)) > 200).tolist()
    lower = np.flatnonzero((y[:, 85:] > 180).sum(axis=(1, 2)) > 25).tolist()
    record_property('layer_ticks', json.dumps(dict(sticker=upper, caption=lower)))
    assert upper == list(range(3, 10))
    assert lower == list(range(5)) + list(range(15, 20))
    assert p.to_dict() == before and app is not None


@pytest.mark.parametrize('rate', [Fraction(8), Fraction(24), Fraction(30000, 1001),
                                  Fraction(30), Fraction(60)])
def test_preview_and_delivery_keep_every_original_frame(engine, tmp_path, rate, record_property):
    from lumen.range_preview import capture_range_preview

    levels = np.array([32, 74, 127, 208, 65, 178, 112, 44, 205, 73, 149, 51, 190, 91], np.uint8)
    frames = np.full((len(levels), 96*64*3//2), 128, np.uint8)
    frames[:, :96*64] = levels[:, None]
    path = tmp_path/'numbered.mkv'
    run(ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', '96x64',
        '-framerate', str(rate), '-i', 'pipe:0', '-c:v', 'libx264', '-threads:v', '1',
        '-crf', '0', str(path), input=frames.tobytes())
    media = probe(path)
    p = Project(width=96, height=64, fps_num=rate.numerator, fps_den=rate.denominator,
                media=[media], clips=[Clip('clock', media.id, 0, 0, 0, len(levels))])
    start, end = 3, 11
    before = p.to_dict()

    def inspect(file, label, expected):
        raw = run(ffmpeg_binary(), '-v', 'error', '-i', str(file), '-map', '0:v:0',
                  '-pix_fmt', 'yuv420p', '-threads:v', '1', '-fps_mode', 'passthrough',
                  '-f', 'rawvideo', 'pipe:1')
        y = np.frombuffer(raw, np.uint8).reshape(-1, 96*64*3//2)[:, :96*64].mean(axis=1)
        record_property(label, json.dumps(y.tolist()))
        np.testing.assert_allclose(y, expected, atol=4, rtol=0)

    shot = capture_range_preview(p, start, end, timeout=30)
    try:
        inspect(shot.path, 'preview_y', levels[start:end])
    finally:
        shot.close()
    assert not shot.path.exists()
    whole = engine.render(p, tmp_path/'whole.mp4')
    inspect(whole, 'whole_y', levels)
    cut = engine.render(p, tmp_path/'cut.mp4', frame_window=(start, end))
    inspect(cut, 'cut_y', levels[start:end])
    assert before == p.to_dict()
