"""Original-resolution playback clocks and bounded decoder ownership.

Controlled planar frames keep the mandatory suite independent of optional
PyAV, GPU drivers and protected media. The reader still runs actual workers.
"""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import sys
from threading import Barrier, Event, Lock, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import uhd_reader as read
from lumen.model import Clip, Media, Project


class Plane(bytearray):
    def __init__(self, rows, columns, value, wide):
        dtype = '<u2' if wide else 'u1'
        samples = np.full((rows, columns+4), 99, dtype=dtype)
        samples[:, :columns] = value
        super().__init__(samples.tobytes())
        self.height = rows
        self.line_size = samples.strides[0]


def image(index, fmt='yuv420p'):
    wide = fmt in ('yuv420p10le', 'p010le')
    interleaved = fmt in ('nv12', 'p010le')
    planes = [Plane(8, 16, index, wide)]
    if interleaved:
        planes.append(Plane(4, 16, 27, wide))
    else:
        planes.extend([Plane(4, 8, 27, wide), Plane(4, 8, 55, wide)])
    return SimpleNamespace(pts=index*1001, time_base=Fraction(1,30000),
                           width=16, height=8, format=SimpleNamespace(name=fmt), planes=planes,
                           rotation=90, color_range=2 if fmt=='yuvj420p' else 1,
                           colorspace=9, color_trc=18, color_primaries=9,
                           is_corrupt=False, decode_error_flags=0, interlaced_frame=False)


def first_luma(picture):
    data = picture.pixels
    return data[0][0,0] if isinstance(data, tuple) else data[0,0]


@pytest.mark.parametrize('fmt', ['yuv420p', 'yuvj420p', 'nv12', 'yuv420p10le', 'p010le'])
def test_plane_padding_removed_without_scaling_or_conversion(fmt):
    value = {'yuv420p10le': 701, 'p010le': 701 << 6}.get(fmt, 211)
    frame = image(value, fmt)
    pixels = read._pack(frame)
    assert pixels.shape == (12, 16)
    assert pixels.dtype == np.dtype('<u2' if value > 255 else 'u1')
    assert not pixels.flags.writeable and pixels.flags.c_contiguous
    assert np.all(pixels[:8] == value)
    assert np.all(pixels[8:10] == 27)
    assert np.all(pixels[10:] == (27 if fmt in ('nv12', 'p010le') else 55))
    borrowed = read._pack(frame, allow_views=True)
    assert isinstance(borrowed, tuple) and len(borrowed) == len(frame.planes)
    assert all(not plane.flags.writeable and plane.strides[0] == raw.line_size
               for plane, raw in zip(borrowed, frame.planes))
    assert b''.join(plane.tobytes() for plane in borrowed) == pixels.tobytes()
    assert all(np.shares_memory(data, np.frombuffer(plane,np.uint8))
               for data, plane in zip(borrowed, frame.planes))
    frame.planes[0][:] = bytes(len(frame.planes[0]))
    assert pixels[0, 0] == value


@pytest.fixture
def native(tmp_path, monkeypatch):
    items = []
    for i in range(2):
        path = tmp_path / f'{i}.mp4'
        path.write_bytes(b'controlled fixture identity')
        items.append(Media(str(i), str(path), path.name, 4.004, 8, 16,
                           fps_num=30000, fps_den=1001, color_transfer='arib-std-b67',
                           color_space='bt2020nc', color_primaries='bt2020', color_range='tv'))
    project = Project(width=2160, height=3840, fps_num=60000, fps_den=1001, media=items,
                      clips=[Clip('a','0',0,0,0,120), Clip('b','1',1,0,0,120)])
    info = SimpleNamespace(project=project, opens=[], closes=[], requests=[], barrier=None,
                           resolve=image, stall=None, arrived=Event(), hardware=False)

    class Input:
        def __init__(self, path, mode, *, format, hwaccel, timeout, options):
            assert mode == 'r' and format == 'mov' and options['protocol_whitelist'] == 'file'
            assert options['enable_drefs'] == '0' and min(timeout)>0
            self.path = path
            self.next = 0
            self.owner = current_thread()
            info.opens.append((path, self.owner))
            cc = SimpleNamespace(name='h264', sample_aspect_ratio=Fraction(1),
                                 is_hwaccel=info.hardware and hwaccel is not None)
            self.streams = SimpleNamespace(video=[SimpleNamespace(
                codec_context=cc, frames=120, duration=120*1001, time_base=Fraction(1,30000),
                start_time=0, average_rate=Fraction(30000,1001), base_rate=Fraction(30000,1001))])

        def seek(self, stamp, *, stream, backward, any_frame):
            assert current_thread() is self.owner and backward and not any_frame
            self.next = max(0, stamp//1001-2)

        def decode(self, stream):
            assert current_thread() is self.owner
            if info.barrier:
                info.barrier.wait(timeout=4)
            while self.next < 120:
                info.arrived.set()
                if info.stall:
                    assert info.stall.wait(5)
                idx = self.next
                info.requests.append((self.path, idx))
                self.next += 1
                yield info.resolve(idx, 'nv12' if stream.codec_context.is_hwaccel else 'yuv420p')

        def close(self):
            assert current_thread() is self.owner
            info.closes.append((self.path, self.owner))

    monkeypatch.setattr(read, 'find_spec', lambda name: object())
    monkeypatch.setitem(sys.modules, 'av', SimpleNamespace(__version__=read.PYAV_VERSION,
                                                          FFmpegError=OSError, open=Input))
    monkeypatch.setitem(sys.modules, 'av.codec.hwaccel', SimpleNamespace(
        HWAccel=lambda name, allow_software_fallback: name if not allow_software_fallback else None))
    return info


def test_same_original_deduplicates_across_aliases_and_2997_to_5994(native):
    p = native.project
    p.media[1].path = p.media[0].path
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        reader.prepare(0, p.clips)
        last = None
        for i in range(120):
            first, duplicate = reader.read(i, p.clips)
            assert first is duplicate
            assert first_luma(first) == i//2 and first.display_size == (8, 16)
            assert first.transfer == 'arib-std-b67' and first.matrix == 'bt2020nc'
            if i % 2:
                assert first is last
            last = first
        assert (reader.opens, reader.decoder_frames, reader.decoded_frames, reader.reused_frames) == (1,60,60,180)
    finally:
        reader.close()
    assert native.opens == native.closes


def test_two_originals_open_in_parallel_and_keep_per_layer_times(native):
    p = native.project
    p.fps_num = 30000
    p.clips[1].source_in = 8
    p._monitor_proxy_root = 'never-used'
    native.barrier = Barrier(2)
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        reader.prepare(0, p.clips)
        for i in range(10):
            a, b = reader.read(i, p.clips)
            assert (first_luma(a), first_luma(b)) == (i, 8+i)
            assert a is not b
        assert reader.backend == 'software' and reader.opens == 2
        assert reader.decoded_frames == 20 and not reader.reused_frames
        assert {path for path, _ in native.opens} == {m.path for m in p.media}
    finally:
        reader.close()
    assert len(native.closes) == 2


def test_trimmed_cuts_seek_to_preroll_without_reopening_same_source(native):
    p = native.project
    p.fps_num = 30000
    left = replace(p.clips[0], duration=4)
    right = replace(left, id='next', start=4, source_in=25)
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        for i in range(4):
            assert first_luma(reader.read(i, [left])[0]) == i
        for i in range(4,8):
            assert first_luma(reader.read(i, [right])[0]) == 25+i-4
        assert first_luma(reader.read(0, [left])[0]) == 0
        assert reader.opens == 1 and reader.decoder_frames > reader.decoded_frames
        assert reader.read(1, []) == ()
    finally:
        reader.close()


def test_overlapping_offsets_on_same_file_keep_independent_frames(native):
    p = native.project
    second = replace(p.clips[0], id='offset', track=1, source_in=21)
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        for i in range(12):
            a, b = reader.read(i, [p.clips[0], second])
            assert first_luma(a) == i//2 and first_luma(b) == (i+21)//2
        assert reader.opens == 2
    finally:
        reader.close()


def test_prepare_next_cut_keeps_current_decoder_and_native_picture(native):
    p = native.project
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        a, b = p.clips
        first = reader.read(0,[a])[0]
        reader.prepare(6,[b])
        assert reader.read(1,[a])[0] is first
        assert first_luma(reader.read(6,[b])[0]) == 3
        assert reader.opens == 2
        Path(p.media[1].path).write_bytes(b'changed on disk')
        with pytest.raises(read.OriginalChanged, match='changed'):
            reader.read(7,[b])
    finally:
        reader.close()


@pytest.mark.parametrize('fault', ['missing-pts','gap','corrupt','interlaced','color','rotation','shape'])
def test_wrong_clock_or_format_never_exposes_a_picture(native, fault):
    def damaged(i, fmt):
        frame = image(i,fmt)
        if fault == 'missing-pts': frame.pts = None
        if fault == 'gap': frame.pts += 1001
        if fault == 'corrupt': frame.is_corrupt = True
        if fault == 'interlaced': frame.interlaced_frame = True
        if fault == 'color': frame.color_trc = 16
        if fault == 'rotation': frame.rotation = 0
        if fault == 'shape': frame.width += 2
        return frame
    native.resolve = damaged
    reader = read.UHDReader(native.project, Event(), backend='software')
    try:
        with pytest.raises(ValueError):
            reader.read(0,native.project.clips[:1])
    finally:
        reader.close()


def test_cancel_during_pending_decode_closes_only_on_owner_worker(native):
    token = Event()
    native.stall = Event()
    reader = read.UHDReader(native.project, token, backend='software')
    try:
        reader.prepare(0, native.project.clips[:1])
        assert native.arrived.wait(4)
        token.set()
        with pytest.raises(InterruptedError):
            reader.read(0, native.project.clips[:1])
    finally:
        native.stall.set()
        reader.close()
        reader.close()
    assert native.opens == native.closes and len(native.closes) == 1


def test_hardware_fallback_is_reported_and_never_uses_a_proxy(native, monkeypatch):
    monkeypatch.setattr(read, 'sys', SimpleNamespace(platform='win32'))
    reader = read.UHDReader(native.project, Event())
    try:
        result = reader.read(0,native.project.clips[:1])[0]
        assert result.format == 'yuv420p'
        assert reader.backend == 'software' and reader.fallbacks == ['RuntimeError']
    finally:
        reader.close()
    forced = read.UHDReader(native.project, Event(), backend='d3d11va')
    try:
        with pytest.raises(RuntimeError, match='D3D11VA'):
            forced.read(0,native.project.clips[:1])
    finally:
        forced.close()


def test_missing_optional_decoder_and_incompatible_version(native, monkeypatch):
    monkeypatch.setattr(sys.modules['av'], '__version__', '0.0.0')
    with pytest.raises(ValueError, match='PyAV version'):
        read.UHDReader(native.project, Event())
    monkeypatch.setattr(read, 'find_spec', lambda _: None)
    assert not read.supports(native.project)
    with pytest.raises(ValueError, match='unavailable'):
        read.UHDReader(native.project, Event())


@pytest.mark.parametrize('when', [1,2,3], ids=['preparation','open','delivery'])
@pytest.mark.parametrize('error', [FileNotFoundError, PermissionError, ValueError])
def test_unreadable_source_is_distinct_from_a_device_failure(native, monkeypatch, when, error):
    original = read._source_identity
    attempts = []
    def check(path):
        attempts.append(path)
        if len(attempts) == when:
            raise error('identity unavailable')
        return original(path)
    monkeypatch.setattr(read, '_source_identity', check)
    p = native.project
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        with pytest.raises(read.OriginalChanged) as exc:
            reader.prepare(0, p.clips[:1])
            reader.read(0, p.clips[:1])
        assert isinstance(exc.value.__cause__, error)
        assert not reader.fallbacks
    finally:
        reader.close()


def test_prewarm_refuses_an_original_changed_after_the_first_frame(native):
    p = native.project
    reader = read.UHDReader(p, Event(), backend='software')
    try:
        reader.read(0, p.clips[:1])
        Path(p.media[0].path).unlink()
        with pytest.raises(read.OriginalChanged):
            reader.prepare(2, p.clips[:1])
    finally:
        reader.close()


def test_repeated_source_has_one_fresh_descriptor_check_per_delivery(native, monkeypatch):
    original = read._source_identity
    calls = []
    def record(path):
        calls.append(str(path))
        return original(path)
    monkeypatch.setattr(read, '_source_identity', record)
    clip = native.project.clips[0]
    reader = read.UHDReader(native.project, Event(), backend='software')
    try:
        reader.prepare(0, [clip, clip])
        reader.read(0, [clip, clip])
        calls.clear()
        for frame in (1, 2, 3):
            reader.read(frame, [clip, clip])
        assert calls == [native.project.media[0].path] * 3
    finally:
        reader.close()


@pytest.mark.parametrize('engine', ['pyav', 'ffmpeg'])
@pytest.mark.parametrize('outcome', ['success', 'cancel', 'failed-close', 'abandoned-failure'])
def test_preparing_a_fifth_lane_does_not_stall_playback_or_open_a_fifth_decoder(
        native, tmp_path, monkeypatch, engine, outcome):
    from lumen import uhd_pipe
    reader_type = read.UHDReader if engine == 'pyav' else uhd_pipe.UHDReader
    p = native.project
    for index in range(2, 5):
        path = tmp_path/f'{index}.mp4'
        path.write_bytes(b'controlled fixture identity')
        p.media.append(replace(p.media[0], id=str(index), path=str(path)))
    p.clips = [Clip('v'+m.id, m.id, 0, 2*i, 0, 2) for i,m in enumerate(p.media)]
    blocked, release, finished = Event(), Event(), Event()
    lock = Lock()
    live, opened, disposed, workers = set(), [], [], []

    class SlowLane(reader_type._lane_type):
        def _decode(self, target):
            self.check()
            if self.media.id == '4':
                assert finished.is_set(), 'The old pool was not completely shut down'
            with lock:
                if self.media.id not in live:
                    live.add(self.media.id)
                    opened.append(self.media.id)
                    workers.append(current_thread())
                assert len(live) <= 4
            return self.media.id, target

        def _dispose(self):
            if self.media.id == '0':
                blocked.set()
                assert release.wait(8), 'Test did not release old decoder'
            with lock:
                disposed.append(self.media.id)
                live.discard(self.media.id)
            if self.media.id == '0' and outcome in ('failed-close','abandoned-failure'):
                raise RuntimeError('old release failed')

        def close(self):
            super().close()
            if self.media.id == '0':
                assert not workers[0].is_alive()
                finished.set()

    monkeypatch.setattr(reader_type, '_lane_type', SlowLane)
    cancel = Event()
    reader = reader_type(p, cancel, backend='software')
    try:
        for i in range(4):
            assert reader.read(i*2,[p.clips[i]]) == ((str(i),0),)
        with ThreadPoolExecutor(max_workers=1) as caller:
            try:
                warm = caller.submit(reader.prepare, 8, [p.clips[4]])
                assert blocked.wait(3)
                # The scheduler has returned even though old decoder disposal
                # remains gated. The currently playing layer can still advance.
                assert warm.result(timeout=2) is None
                assert reader.read(7,[p.clips[3]]) == (('3',0),)
                assert opened == ['0','1','2','3']
                if outcome in ('cancel','abandoned-failure'):
                    cancel.set()
                    release.set()
                    if outcome == 'cancel':
                        reader.close()
                    else:
                        with pytest.raises(RuntimeError, match='old release failed'):
                            reader.close()
                else:
                    release.set()
                    if outcome == 'failed-close':
                        with pytest.raises(RuntimeError, match='old release failed'):
                            reader.read(8,[p.clips[4]])
                    else:
                        assert reader.read(8,[p.clips[4]]) == (('4',0),)
            finally:
                release.set()
    finally:
        release.set()
        reader.close()
    assert ('4' in opened) == (outcome == 'success')
    assert sorted(disposed) == ['0','1','2','3','4']
    assert not live and all(not thread.is_alive() for thread in workers)
