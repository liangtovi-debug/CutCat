"""Decoded delivery tests for optical flow with screen-space captions."""
from fractions import Fraction
from math import ceil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lumen.export_timing import check_optical_flow
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Caption, CaptionStyle, Clip, Project
from lumen.render import RenderEngine


def ff(args, **kw):
    return subprocess.run([ffmpeg_binary(), '-nostdin', '-v', 'error', *args],
                          check=True, timeout=40, **kw).stdout


@pytest.mark.parametrize(('source_rate', 'target', 'resize'), [
    (Fraction(30), Fraction(60), None),
    (Fraction(25), Fraction(60), (640, 360)),
    (Fraction(30000, 1001), Fraction(60000, 1001), None),
])
def test_optical_flow_keeps_burned_captions_on_exact_frames(tmp_path, monkeypatch, source_rate, target, resize):
    if not ffmpeg_available():
        pytest.skip('Requires FFmpeg and ffprobe')
    try:
        check_optical_flow(ffmpeg_binary())
    except ValueError as exc:
        pytest.skip(str(exc))
    drawtext = ff(['-h', 'filter=drawtext'], capture_output=True)
    if b'Filter drawtext' not in drawtext:
        pytest.skip('Requires drawtext in the FFmpeg build')

    # Isolate timing and drawtext placement from font layout. The fixed,
    # short ASCII fixture cannot wrap. FFmpeg still renders the actual glyphs.
    from lumen import caption_layout
    from lumen.caption_render import CaptionRenderError, font_identity
    monkeypatch.setattr(caption_layout, 'layout_caption',
                        lambda text, *args, **kw: SimpleNamespace(text=text, line_spacing=0))
    style = CaptionStyle(font_family='Arial' if sys.platform in ('win32', 'darwin') else 'DejaVu Sans',
                         font_size=20, margin_bottom=17, outline_width=1)
    try:
        font_identity(style)
    except CaptionRenderError as exc:
        pytest.skip(str(exc))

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
                      clips=[Clip('v', media.id, 0, 0, 0, frames)], caption_style=style)
    output_width, output_height = resize or (width, height)
    first, end = [ceil(frame * target / source_rate) for frame in (4, 8)]
    frame_count = ceil(frames * target / source_rate)
    images, audio = {}, {}
    engine = RenderEngine(timeout=60)
    try:
        for flow, captions in [(False, False), (False, True), (True, False), (True, True)]:
            project.captions = [Caption('c', 4, 4, 'CAPTION')] if captions else []
            dest = tmp_path / f'{flow}-{captions}.mp4'
            engine.render(project, dest, output_rate=target, optical_flow=flow, output_size=resize)
            raw = ff(['-i', str(dest), '-map', '0:v:0', '-pix_fmt', 'gray',
                      '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'], capture_output=True)
            images[flow, captions] = np.frombuffer(raw, np.uint8).reshape(
                frame_count, output_height, output_width).astype(np.int16)
            audio[flow, captions] = ff(['-i', str(dest), '-map', '0:a:0',
                                        '-f', 's16le', 'pipe:1'], capture_output=True)
    finally:
        engine.close()
    reference = images[False, True] - images[False, False]
    mask = reference[first] > 100
    mask[:output_height // 2] = False
    assert mask.sum() > 250
    for flow in (False, True):
        delta = images[flow, True] - images[flow, False]
        signal = delta[:, mask].mean(axis=1)
        assert np.max(np.abs(signal[:first])) < 4, signal.tolist()
        assert np.min(signal[first:end]) > 165, signal.tolist()
        assert np.max(np.abs(signal[end:])) < 4, signal.tolist()
    # The picture really interpolates, rather than passing only by
    # duplicating source frames. The top half is outside the caption.
    top = slice(0, output_height // 3)
    assert np.abs(images[True, True][1, top] - images[False, True][1, top]).max() > 30
    assert audio[False, False] and all(a == audio[False, False] for a in audio.values())

