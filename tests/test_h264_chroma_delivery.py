"""Real x264 delivery, already sampled at 4:2:0. No change to proxy or target rates."""
from fractions import Fraction
import platform
import sys

import numpy as np
import pytest

from lumen import media_process
from lumen.media import ffmpeg_available, probe
from test_clip_composite_render import (FPS, decode, engine, ff, independent_samples,
                                        sources, timeline_project, video_metadata)


@pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg and ffprobe required")
def test_h264_auto_chroma_preserves_compatibility_and_audio(tmp_path, sources, engine, monkeypatch):
    p = timeline_project(sources)
    p.clips[0].muted = False
    before = p.to_dict()
    original = media_process.Popen
    commands = []

    def record(args, *a, **kw):
        if '-progress' in args:
            commands.append(args)
        return original(args, *a, **kw)

    monkeypatch.setattr(media_process, 'Popen', record)
    decoded_audio = []
    for mode, suffix, options in (
        ('preview', '.mp4', {'preview': True}), ('bitrate', '.mp4', {'video_bitrate_kbps': 750}),
        ('auto', '.mp4', {}), ('auto', '.mov', {}),
    ):
        count = len(commands)
        output = engine.render(p, tmp_path / (mode + suffix), **options)
        assert len(commands) == count + 1
        args = commands[-1]
        assert args[args.index('-c:v') + 1] == 'libx264'
        assert args[args.index('-preset') + 1] == ('ultrafast' if mode == 'preview' else 'medium')
        if mode == 'bitrate':
            assert '-crf' not in args and args[args.index('-b:v') + 1] == '750k'
        else:
            assert '-b:v' not in args
            assert args[args.index('-crf') + 1] == ('20' if mode == 'preview' else '18')
        if sys.platform == 'win32' and mode != 'preview':
            assert args[args.index('-x264-params') + 1] == 'cpu-independent=1'
        info = video_metadata(output)
        assert (info['codec_name'], info['pix_fmt'], info['color_space'], info['color_range']) == (
            'h264', 'yuv420p', 'bt709', 'tv')
        media = probe(output)
        assert Fraction(media.fps_num, media.fps_den) == FPS
        assert len(decode(output)) == p.duration_frames
        pcm = ff('-i', output, '-map', '0:a:0', '-f', 'f32le', 'pipe:1')
        samples = np.frombuffer(pcm, '<f4').reshape(-1, 2)
        expected = independent_samples(p.duration_frames)
        assert expected <= len(samples) < expected + 1024
        assert np.max(np.abs(samples[:expected]), axis=0).min() > .05
        decoded_audio.append(pcm)
        if mode == 'auto' and sys.platform == 'darwin' and platform.machine().lower() in ('arm64', 'aarch64'):
            assert args.count('-chromaoffset') == 1 and args[args.index('-chromaoffset') + 1] == '-1'
        else:
            assert '-chromaoffset' not in args
    assert all(data == decoded_audio[0] for data in decoded_audio)
    assert p.to_dict() == before
