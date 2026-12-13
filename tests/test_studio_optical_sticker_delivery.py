"""Ensure sticker alpha stays tied to discrete timeline frames during delivery."""
from fractions import Fraction
from math import ceil

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from lumen.export_timing import check_optical_flow
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Overlay, OverlayKeyframe, Project
from lumen.render import RenderEngine
from lumen.sticker_assets import load_sticker
from test_studio_optical_caption_delivery import ff


@pytest.mark.parametrize(('source_rate', 'target', 'resize'), [
    (Fraction(30), Fraction(60), None),
    (Fraction(25), Fraction(60), (640, 360)),
    (Fraction(30000, 1001), Fraction(60000, 1001), None),
])
def test_flow_samples_sticker_layers_without_interpolating_them(tmp_path, monkeypatch, source_rate, target, resize):
    if not ffmpeg_available():
        pytest.skip('Requires FFmpeg and ffprobe')
    try:
        check_optical_flow(ffmpeg_binary())
    except ValueError as exc:
        pytest.skip(str(exc))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    width, height, frames = 320, 180, 12
    pixels = np.full((frames, height, width, 3), 40, dtype=np.uint8)
    for frame, sample in enumerate(pixels):
        x = 46 + frame * 4
        sample[20:43, x:x+30] = 190
    source = tmp_path / 'moving.mp4'
    ff(['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
        '-r', str(source_rate), '-i', 'pipe:0',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000', '-t', '0.55',
        '-c:v', 'libx264', '-threads:v', '1', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(source)],
       input=pixels.tobytes())
    media = probe(source)
    project = Project(width=width, height=height, fps_num=source_rate.numerator,
                      fps_den=source_rate.denominator, media=[media],
                      clips=[Clip('v', media.id, 0, 0, 0, frames)])
    sticker_path = tmp_path / 'alpha.png'
    Image.new('RGBA', (24, 18), (250, 250, 250, 222)).save(sticker_path)
    sticker_digest = load_sticker(sticker_path).digest
    overlays = [
        Overlay('s1', str(sticker_path), sticker_digest, 4, 4,
                keyframes=[OverlayKeyframe(x=132, y=125),
                           OverlayKeyframe(frame=2, x=132, y=125, opacity=.9)]),
        Overlay('s2', str(sticker_path), sticker_digest, 10, 2,
                keyframes=[OverlayKeyframe(x=132, y=125)]),
    ]
    ow, oh = resize or (width, height)
    frame_count = ceil(frames * target / source_rate)
    ratio = target / source_rate
    active = np.zeros(frame_count, dtype=bool)
    for o in overlays:
        active[ceil(o.start * ratio):ceil(o.end * ratio)] = True
    images, audio = {}, {}
    engine = RenderEngine(timeout=60)
    try:
        for flow, has_stickers in [(False, False), (False, True), (True, False), (True, True)]:
            project.overlays = overlays if has_stickers else []
            dest = tmp_path / f'{flow}-{has_stickers}.mp4'
            engine.render(project, dest, output_rate=target, optical_flow=flow, output_size=resize)
            raw = ff(['-i', str(dest), '-map', '0:v:0', '-pix_fmt', 'gray',
                      '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'], capture_output=True)
            images[flow, has_stickers] = np.frombuffer(raw, np.uint8).reshape(
                frame_count, oh, ow).astype(np.int16)
            audio[flow, has_stickers] = ff(['-i', str(dest), '-map', '0:a:0',
                                            '-f', 's16le', 'pipe:1'], capture_output=True)
    finally:
        engine.close()
    scale = ow // width
    signal = {}
    for flow in (False, True):
        delta = images[flow, True] - images[flow, False]
        signal[flow] = delta[:, 129*scale:139*scale, 137*scale:151*scale].mean(axis=(1, 2))
    assert np.max(np.abs(signal[False][~active])) < 4, signal[False].tolist()
    assert np.min(signal[False][active]) > 140, signal[False].tolist()
    assert signal[False][ceil(4 * ratio)] - signal[False][ceil(6 * ratio)] > 10
    assert np.max(np.abs(signal[True][~active])) < 4, signal[True].tolist()
    # Independently encoded H.264 outputs differ slightly around an
    # opacity change. Compare the active overlay against the CFR control.
    assert np.max(np.abs(signal[True][active] - signal[False][active])) < 8, signal[True].tolist()
    assert np.abs(images[True, True][1, :oh//3] - images[False, True][1, :oh//3]).max() > 30
    assert audio[False, False] and all(a == audio[False, False] for a in audio.values())

