"""Real media checks for command bounds, input reuse, and export cancellation."""
import shutil
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from threading import Event, Lock

import numpy as np
import pytest

from lumen import media_process, render
from lumen.audio_timing import compile_audio_timing
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Media, Project
from lumen.render import RenderCancelled, RenderEngine
from lumen.render_command import render_command


def ff(args):
    return subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', *map(str, args)],
                          capture_output=True, check=True, timeout=90).stdout


def source(path, color):
    ff(['-f', 'lavfi', '-i', f'color={color}:s=64x64:r=30:d=0.2',
        '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=48000:duration=0.2',
        '-c:v', 'ffv1', '-c:a', 'pcm_s16le', path])
    return probe(path)


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
def test_plain_140_cut_timeline_exports_every_picture(tmp_path, monkeypatch):
    folder = tmp_path / "长路径's [ordinary], cuts"
    folder.mkdir()
    colors = [source(folder / (color + '.mkv'), color) for color in ('red', 'blue')]
    media = []
    for i in range(24):
        original = colors[i % 2]
        file = folder / f"独立源 [{i}], '.mkv"
        shutil.copyfile(original.path, file)
        media.append(replace(original, id=f'm{i}', name=file.name, path=str(file)))
    clips = [Clip(str(i), media[i % len(media)].id, 0, i, 0, 1) for i in range(140)]
    project = Project(width=64, height=64, media=media, clips=clips)
    commands = []
    original = media_process.Popen
    def capture(args, **kwargs):
        if '-progress' in args:
            commands.append(args)
        return original(args, **kwargs)
    monkeypatch.setattr(media_process, 'Popen', capture)
    engine = RenderEngine(timeout=90)
    try:
        output = engine.render(project, folder / 'delivery.mp4')
    finally:
        engine.close()
    assert len(commands) == 1 and '-/filter_complex' in commands[0]
    assert len(subprocess.list2cmdline(commands[0]).encode('utf-16-le')) // 2 < 32767
    if sys.platform == 'win32':
        assert commands[0][commands[0].index('-x264-params') + 1] == 'cpu-independent=1'
    pixels = np.frombuffer(ff(['-i', output, '-an', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']), np.uint8)
    colors = pixels.reshape(140, 64, 64, 3)[:, 32, 32, :].astype(int)
    assert np.all(colors[::2, 0] > colors[::2, 2] + 100)
    assert np.all(colors[1::2, 2] > colors[1::2, 0] + 100)
    sound = np.frombuffer(ff(['-i', output, '-vn', '-ac', '1', '-ar', '48000',
                              '-f', 'f32le', '-']), dtype='<f4')
    assert len(sound) >= 140 * 1600
    assert np.all(np.abs(sound[:140 * 1600].reshape(140, 1600)).max(axis=1) > .01)


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
def test_many_distinct_inputs_keep_exact_decoded_video_and_audio(tmp_path):
    base = tmp_path / 'source.mkv'
    # Coarse container PTS, a different source rate and a deliberate audio
    # gap exercise the exact renderer normalization on both decode paths.
    ff(['-f', 'lavfi', '-i', 'color=red:s=64x64:r=30:d=0.4',
        '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=44100:duration=0.4',
        '-af', "aselect='not(between(t,0.09,0.17))'",
        '-c:v', 'ffv1', '-c:a', 'pcm_s16le', base])
    # Every input has an independent path. The final repeated file also exercises
    # split/asplit when the sources are moved inside the private graph file.
    paths = []
    for i in range(34):
        f = tmp_path / f"媒体 [{i}], ;' clip.mkv"
        shutil.copyfile(base, f)
        paths.append(f)
    paths.append(paths[0])
    inputs = []
    reference_inputs = []
    chains = []
    labels = []
    for i, path in enumerate(paths):
        options = ['-protocol_whitelist', 'file,pipe', '-i', str(path)]
        inputs.extend(options)
        reference_inputs.extend(['-threads', '1', *options])
        timing = compile_audio_timing(Clip(str(i), 'source', 0, 0, 0, 9), Fraction(30))
        chains.extend([f'[{i}:V:0]trim=end_frame=9,setpts=PTS-STARTPTS[v{i}]',
                       f'[{i}:a:0]' + ','.join(timing.filters) + f'[a{i}]'])
        labels.append(f'[v{i}][a{i}]')
    chains.append(''.join(labels) + f'concat=n={len(paths)}:v=1:a=1[picture][sound]')
    graph = ';'.join(chains)
    prefix = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_complex_threads', '1']
    suffix = ['-map', '[picture]', '-map', '[sound]', '-threads:v', '1', '-f', 'framemd5', 'pipe:1']
    compiled = render_command(prefix, inputs, graph, suffix, tmp_path, Lock())
    assert '-i' not in compiled and '-/filter_complex' in compiled
    def checksums(args):
        return subprocess.run(args, capture_output=True, check=True, timeout=45).stdout.splitlines()
    actual = checksums(compiled)
    assert actual == checksums([*prefix, *reference_inputs, '-filter_complex', graph, *suffix])
    assert len([line for line in actual if line.startswith(b'0,')]) == 9 * len(paths)


def test_cancel_from_first_source_probe_stops_before_next_source_and_encoder(tmp_path, monkeypatch):
    stop = Event()
    media = []
    for i in range(3):
        file = tmp_path / f'{i}.mkv'
        file.touch()
        media.append(Media(f'm{i}', str(file), file.name, 1, 64, 64, True, False))
    project = Project(width=64, height=64, media=media,
                      clips=[Clip(str(i), m.id, 0, i, 0, 1) for i, m in enumerate(media)])
    seen = []
    def cancel_on_first(path, **kwargs):
        seen.append(path)
        stop.set()
        return media[0]
    monkeypatch.setattr(render, 'ffmpeg_available', lambda: True)
    monkeypatch.setattr(render, 'probe', cancel_on_first)
    monkeypatch.setattr(render.subprocess, 'Popen', lambda *a, **kw: pytest.fail('encoder started'))
    engine = RenderEngine()
    try:
        with pytest.raises(RenderCancelled):
            engine.render(project, tmp_path / 'cancelled.mp4', cancel=stop)
    finally:
        engine.close()
    assert seen == [Path(media[0].path)]
    assert not (tmp_path / 'cancelled.mp4').exists()


def test_inflight_probe_is_reaped_when_cancelled(tmp_path, monkeypatch):
    ready = tmp_path / 'ready'
    children = []
    original = media_process.Popen
    def capture(*args, **kwargs):
        children.append(original(*args, **kwargs))
        return children[-1]
    def check():
        if ready.is_file():
            raise RenderCancelled('stopped')
    monkeypatch.setattr(media_process, 'Popen', capture)
    script = "import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); time.sleep(60)"
    with pytest.raises(RenderCancelled):
        media_process.run_cancellable([sys.executable, '-c', script, str(ready)],
                                      timeout=10, check_cancel=check, capture_output=True)
    assert len(children) == 1 and children[0].poll() is not None
