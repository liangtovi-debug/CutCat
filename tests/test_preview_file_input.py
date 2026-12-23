"""Win32 delete sharing must preserve random frame access and waveform fidelity."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import threading
from types import SimpleNamespace

import pytest

from lumen import audio_waveform as wave
from lumen import media_process as media
from lumen import preview_file_input as shared
from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary

windows = pytest.mark.skipif(os.name != 'nt', reason='Windows file sharing')


@pytest.fixture(scope='module')
def thumb():
    pytest.importorskip('PySide6')
    from lumen import ui_thumbnails
    return ui_thumbnails


@pytest.fixture(scope='module')
def movie(tmp_path_factory):
    if not ffmpeg_available():
        pytest.skip('Local FFmpeg required')
    target = tmp_path_factory.mktemp('seekable') / 'video.mov'
    media.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
               'testsrc2=s=320x180:r=30:d=4', '-f', 'lavfi', '-i',
               'sine=f=440:r=48000:d=4', '-map', '0:v:0', '-map', '1:a:0',
               '-c:v', 'libx264', '-g', '30', '-threads', '1', '-pix_fmt', 'yuv420p',
               '-c:a', 'pcm_s16le', '-ac', '2', str(target)],
              timeout=30, capture_output=True, check=True)
    data = target.read_bytes()
    assert data.index(b'moov') > data.index(b'mdat')  # requires seeking
    return target


def test_existing_non_windows_launch_and_process_helpers_are_unchanged(monkeypatch):
    synthetic = ['helper', 'no-file-argument']
    with shared.preview_input(synthetic) as (actual, stream):
        assert actual is synthetic and stream is None
    monkeypatch.setattr(shared, '_WINDOWS', False)
    cmd = ['ffmpeg', '-protocol_whitelist', 'file,pipe', '-i', '/tmp/normal.mov']
    with shared.preview_input(cmd) as (actual, stream):
        assert actual is cmd and stream is None


@windows
@pytest.mark.parametrize('probe', [True, False])
def test_simulated_file_removable_while_decoder_has_seekable_input(tmp_path, probe):
    target = tmp_path / 'video.mov'
    payload = b'original AV source' * 100
    target.write_bytes(payload)
    cmd = ['ffprobe' if probe else 'ffmpeg', '-protocol_whitelist', 'file,pipe']
    cmd += [str(target)] if probe else ['-i', str(target), '-f', 'rawvideo', 'pipe:1']
    original = cmd[:]
    with shared.preview_input(cmd) as (actual, stream):
        assert actual[actual.index('-protocol_whitelist') + 1] == 'fd,pipe'
        assert 'fd:' in actual and str(target) not in actual and cmd == original
        assert stream.seekable() and not os.get_inheritable(stream.fileno())
        target.unlink()  # Same unconditional operation as the staged Qt failure case.
        stream.seek(29)
        assert stream.read() == payload[29:]
    assert stream.closed and not target.exists()


@windows
def test_reject_network_devices_and_alternate_streams_before_filesystem_io(thumb, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Nonlocal preview input must not contact the filesystem or a decoder')

    with monkeypatch.context() as patch:
        patch.setattr(shared._kernel, 'GetDriveTypeW', lambda root: 4)  # DRIVE_REMOTE
        patch.setattr(Path, 'lstat', forbidden)
        patch.setattr(Path, 'stat', forbidden)
        patch.setattr(media, 'run', forbidden)
        patch.setattr(media, 'Popen', forbidden)
        for target in (r'\\host.invalid\share\file.mov', r'\\?\UNC\host.invalid\share\file.mov',
                       r'\\.\pipe\feed', r'X:\mapped\file.mov', r'C:\file.mov:stream',
                       r'C:\NUL', 'https://host.invalid/file.mov'):
            assert thumb._extract_rgb(target, 0, 64, 39) is None
            with pytest.raises(wave.WaveformError):
                wave.extract_peaks(target)


@windows
def test_redirected_parent_is_not_followed(tmp_path, monkeypatch):
    folder = tmp_path / 'redirect'
    original = Path.lstat

    def inspect(path, *args, **kwargs):
        if path == folder:
            return SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        if path.parent == folder:
            pytest.fail('Do not follow a reparse point to check the target')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'lstat', inspect)
    with pytest.raises(OSError, match='redirected'):
        shared.local_file(folder / 'video.mov')


@windows
def test_snapshot_change_rejected_and_descriptor_closed(tmp_path):
    target = tmp_path / 'video.mov'
    target.write_bytes(b'first')
    _, snapshot = shared.local_file(target)
    target.write_bytes(b'changed source')
    with pytest.raises(OSError, match='changed'):
        shared._open_shared(target, snapshot)
    target.unlink()


@pytest.mark.parametrize(('when', 'width', 'height'), [(0., 124, 70), (.5, 124, 70), (.75, 64, 39),
                                                      (1.25, 64, 39), (2.2, 64, 39), (3.9, 64, 39)])
def test_real_mov_frame_seeks_match_direct_path(thumb, movie, when, width, height):
    vf = (f'scale=iw*sar:ih,scale={width}:{height}:force_original_aspect_ratio=increase,'
          f'crop={width}:{height},setsar=1')
    ref = media.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
                     '-ss', f'{when:.3f}', '-i', str(movie), '-map', '0:V:0', '-an', '-frames:v', '1',
                     '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                    capture_output=True, check=True, timeout=15)
    assert len(ref.stdout) == width * height * 3
    assert thumb._run_extract(movie, when, width, height) == ref.stdout


def test_real_mov_waveform_reads_all_samples(movie):
    result = wave.extract_peaks(movie)
    assert result.identity == wave.identity(movie)
    assert result.sample_count == 48000 * 4
    assert .08 < result.levels[-1][0] < .10


@windows
@pytest.mark.parametrize('probe', [False, True])
def test_real_decoder_can_finish_after_source_unlink(movie, tmp_path, probe):
    target = tmp_path / 'video.mov'
    target.write_bytes(movie.read_bytes())
    cmd = ([ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
            '-select_streams', 'a:0', '-show_entries', 'stream=channels', '-of', 'json', str(target)]
           if probe else [ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
                          '-ss', '1.25', '-i', str(target), '-map', '0:V:0', '-an', '-frames:v', '1',
                          '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'])
    expected = media.run(cmd, capture_output=True, timeout=15, check=True).stdout
    with shared.preview_input(cmd) as (actual, stream):
        target.unlink()
        result = media.run(actual, stdin=stream, capture_output=True, timeout=15, check=True)
        assert result.stdout == expected and expected
    assert not target.exists() and stream.closed


@windows
@pytest.mark.parametrize('failure', ['timeout', 'unsupported', 'launch'])
def test_failed_thumbnail_releases_input_without_reopening_path(thumb, tmp_path, monkeypatch, failure):
    target = tmp_path / 'video.mov'
    target.write_bytes(b'not a movie')
    streams = []

    def fail(cmd, **kwargs):
        streams.append(kwargs['stdin'])
        assert 'fd:' in cmd and str(target) not in cmd
        if failure == 'timeout':
            raise media.TimeoutExpired(cmd, 5)
        if failure == 'launch':
            raise OSError('cannot start')
        return SimpleNamespace(returncode=1, stdout=b'')

    monkeypatch.setattr(media, 'run', fail)
    assert thumb._extract_rgb(str(target), .5, 64, 39) is None
    assert len(streams) == 1 and streams[0].closed
    target.unlink()


@windows
@pytest.mark.parametrize('cancelled', [True, False], ids=['cancel', 'timeout'])
def test_real_waveform_stalled_process_releases_child_and_stream(movie, monkeypatch, cancelled):
    children, streams = [], []
    start = media.Popen
    cancel = threading.Event()

    def record(cmd, **kwargs):
        assert 'fd:' in cmd and str(movie) not in cmd
        streams.append(kwargs['stdin'])
        child = start(cmd, **kwargs)
        children.append(child)
        if cancelled:
            cancel.set()
        return child

    monkeypatch.setattr(media, 'Popen', record)
    cmd = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-re', '-protocol_whitelist', 'file,pipe',
           '-i', str(movie), '-map', '0:a:0', '-f', 'null', '-']
    exc = wave.WaveformCancelled if cancelled else wave.WaveformError
    with pytest.raises(exc, match='cancelled' if cancelled else 'timed out'):
        list(wave._stream_process(cmd, wave._Budget(10 if cancelled else .25, cancel), 1024))
    assert len(children) == 1 and children[0].poll() is not None
    assert children[0].stdout.closed and streams[0].closed


@windows
@pytest.mark.parametrize('method', ['capture_quick_frame', 'capture_scrub_frame', 'capture_crisp_still_frame'])
def test_monitor_seek_allows_atomic_replacement_and_rejects_stale_rgb(movie,tmp_path,monkeypatch,method):
    """Hold an actual seekable MOV descriptor, replace the file before decode."""
    from lumen import color_picker_source as picker, source_playback as preview
    from lumen.media import probe
    from lumen.model import Clip, Project
    from lumen.range_preview import RangePreviewError

    source = tmp_path / '短片.mov'
    source.write_bytes(movie.read_bytes())
    media_item = probe(source)
    project = Project(width=320,height=180,fps_num=30,media=[media_item],
                      clips=[Clip('seek',media_item.id,0,0,0,120)])
    capture = getattr(preview,method)
    preview.clear_realtime_caches()
    expected = capture(project,61)
    assert len(expected[2])==expected[0]*expected[1]*3
    preview.clear_realtime_caches()
    replacement = tmp_path/'new.mov'
    replacement.write_bytes(movie.read_bytes())
    original = picker._run
    inputs = []

    def replace_while_reading(command,*args,**kwargs):
        stream = kwargs['stdin']
        assert stream.seekable() and command[command.index('-i')+1]=='fd:'
        assert command[command.index('-protocol_whitelist')+1]=='fd,pipe'
        assert str(source) not in command
        inputs.append(stream)
        os.replace(replacement,source)
        return original(command,*args,**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(picker,'_run',replace_while_reading)
        with pytest.raises(RangePreviewError,match='changed'):
            capture(project,61)
    assert len(inputs)==1 and inputs[0].closed
    assert capture(project,61)==expected
    preview.clear_realtime_caches()


@windows
def test_large_monitor_input_is_seekable_without_a_snapshot(movie,tmp_path,monkeypatch):
    from lumen import color_picker_source as picker, source_playback as preview
    from lumen.media import probe
    from lumen.model import Clip, Project

    source = tmp_path / 'camera.mov'
    padding = 1024**2
    source.write_bytes(movie.read_bytes() + (padding+8).to_bytes(4,'big') + b'free' + bytes(padding))
    item = probe(source)
    project = Project(width=320,height=180,fps_num=30,media=[item],
                      clips=[Clip('seek',item.id,0,0,0,120)])
    original = picker._run
    streams = []
    def inspect(command,*args,**kwargs):
        stream = kwargs['stdin']
        assert os.path.samestat(os.fstat(stream.fileno()),source.stat())
        assert stream.seekable() and command[command.index('-i')+1]=='fd:'
        streams.append(stream)
        return original(command,*args,**kwargs)
    monkeypatch.setattr(picker,'_run',inspect)
    width,height,data = preview.capture_quick_frame(project,65)
    assert len(data)==width*height*3 and len(streams)==1 and streams[0].closed
