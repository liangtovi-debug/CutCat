"""Optional native-frame reader for the playback worker.

Only original local MOV/MP4 pictures enter this path. One serial codec per
source clock, two simultaneous source clocks and at most one upcoming cut.
There is no resize, RGB conversion or implicit proxy substitution here.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
import sys
from threading import Event, Lock

import numpy as np

from .color_picker_source import _source_identity
from .gpu_picture import NativePicture
from .timing import round_half_up


PYAV_VERSION = '19.1.0'
_MAX_ACTIVE = 2
_MAX_OPEN = _MAX_ACTIVE * 2
_FORMATS = ('yuv420p', 'yuvj420p', 'nv12', 'yuv420p10le', 'p010le')
_TRANSFERS = {1: 'bt709', 2: 'bt709', 16: 'smpte2084', 18: 'arib-std-b67'}
_CLOCK_ERROR = 'Native preview requires a complete, zero-based constant-rate video stream'


class OriginalChanged(ValueError):
    """An original went offline or its identity no longer matches this job."""


def _original(path, expected=None, *, phase='during playback'):
    try:
        current = _source_identity(path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise OriginalChanged(f'Native media changed {phase}') from exc
    if expected is not None and current != expected:
        raise OriginalChanged(f'Native media changed {phase}')
    return current


def available():
    """Do not load DLLs or open source files in the Qt event loop."""
    return find_spec('av') is not None


def _supported_media(item):
    return (item.has_video and not item.compound_id and item.input_encoding == 'rec709'
            and Path(item.path).suffix.lower() in ('.mp4', '.mov', '.m4v')
            and not str(item.path).startswith(('//', '\\\\'))
            and 1 <= Fraction(item.fps_num, item.fps_den) <= 120
            and 0 < item.width <= 8192 and 0 < item.height <= 8192
            and item.width * item.height <= 16_777_216 and not (item.width % 2 or item.height % 2)
            and item.color_transfer in ('unknown', 'bt709', 'arib-std-b67', 'smpte2084')
            and item.color_space in ('unknown', 'bt709', 'bt2020nc')
            and item.color_primaries in ('unknown', 'bt709', 'bt2020'))


def supports(project):
    """Structural video check only. Admission of effects belongs to the graph."""
    if not available() or not 1 <= project.fps <= 60:
        return False
    media = {m.id: m for m in project.media}
    clips = [c for c in project.clips if project.is_video_track(c.track)]
    return bool(clips) and all(
        c.media_id in media and _supported_media(media[c.media_id])
        and c.frame_interpolation == 'none' and c.speed > 0 for c in clips)


def sample_clock(clip,media,fps):
    """Exact source sample number is (offset + stride * frame) // period."""
    from math import lcm
    ratio=Fraction(media.fps_num,media.fps_den)/fps
    origin=(clip.timing.source_in-clip.start*clip.speed)*ratio
    stride=clip.speed*ratio
    period=lcm(origin.denominator,stride.denominator)
    return int(origin*period),int(stride*period),period


def repeats_next(clock,frame):
    offset,stride,period=clock
    return stride<period and (offset+frame*stride)%period+stride<period


def _plane_views(frame):
    """Keep the buffer exporter for every plane alive, never join raw pointers.

    PyAV's VideoPlane owns a reference to its VideoFrame. Each NumPy view
    retains that plane even after the codec advances or the container closes.
    Luma and chroma are not necessarily adjacent in memory.
    """
    fmt = frame.format.name
    if fmt not in _FORMATS:
        raise ValueError('Unsupported native decoder pixel format')
    w, h = frame.width, frame.height
    interleaved = fmt in ('nv12', 'p010le')
    rows = [(h, w)] + ([(h//2, w)] if interleaved else [(h//2, w//2)] * 2)
    dtype = np.dtype('<u2' if fmt in ('p010le', 'yuv420p10le') else 'u1')
    result = []
    for plane, (height, width) in zip(frame.planes, rows, strict=True):
        stride = plane.line_size
        if stride < width*dtype.itemsize or plane.height != height:
            raise ValueError('Incomplete native picture plane')
        data = np.ndarray((height, width), dtype=dtype, buffer=memoryview(plane).toreadonly(),
                          strides=(stride, dtype.itemsize))
        result.append(data)
    return tuple(result)


def _pack(frame, *, allow_views=False):
    """Use lifetimed planes when supported, otherwise make one packed copy."""
    planes = _plane_views(frame)
    interleaved = len(planes) == 2
    if allow_views and all(p.strides[0] % (p.itemsize * (2 if i and interleaved else 1)) == 0
                           for i, p in enumerate(planes)):
        return planes
    pixels = np.empty((frame.height*3//2, frame.width), dtype=planes[0].dtype)
    flat = pixels.ravel()
    at = 0
    for source in planes:
        flat[at:at+source.size].reshape(source.shape)[:] = source
        at += source.size
    pixels.setflags(write=False)
    return pixels


def _description(frame, media):
    rotation = frame.rotation % 360
    w, h = frame.width, frame.height
    size = (h, w) if rotation in (90, 270) else (w, h)
    if (rotation % 90 or size != (media.width, media.height)
            or frame.format.name not in _FORMATS or frame.interlaced_frame):
        raise ValueError('Native picture geometry or format changed')
    transfer = _TRANSFERS.get(frame.color_trc)
    hdr = transfer in ('arib-std-b67', 'smpte2084')
    primaries = frame.color_primaries
    matrix = frame.colorspace
    if (transfer is None or primaries not in (2, 9 if hdr else 1)
            or matrix not in (2, 9 if hdr else 1) or frame.color_range not in (0, 1, 2)):
        raise ValueError('Unsupported native color metadata')
    matrix_name = 'bt2020nc' if hdr else 'bt709'
    full = frame.color_range == 2 or (frame.color_range == 0 and frame.format.name == 'yuvj420p')
    if (media.color_space not in ('unknown', matrix_name)
            or media.color_transfer not in ('unknown', transfer)
            or media.color_primaries not in ('unknown', 'bt2020' if hdr else 'bt709')
            or media.color_range not in ('unknown', 'pc' if full else 'tv')):
        raise ValueError('Native color metadata changed since import')
    fmt = 'yuv420p' if frame.format.name == 'yuvj420p' else frame.format.name
    return fmt, transfer, matrix_name, rotation, full


class _Lane:
    """All libav objects are opened, advanced and disposed on the same worker."""

    def __init__(self, owner, identity, media):
        self.owner, self.identity, self.media = owner, identity, media
        self.rate = Fraction(media.fps_num, media.fps_den)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-uhd')
        self.stop = Event()
        self.container = self.frames = self.stream = None
        self.position = self.description = None
        self.pending = self.cached = None
        self._retiring = None
        self._retirement_observed = False
        self.reported = False
        self.hardware = owner.requested == 'd3d11va' or (owner.requested == 'auto' and sys.platform == 'win32')

    def check(self):
        self.owner._check()
        if self.stop.is_set():
            raise InterruptedError('Native reader retired')

    def _dispose(self):
        self.frames = self.stream = None
        self.position = self.description = None
        self.reported = False
        container, self.container = self.container, None
        if container is not None:
            container.close()

    def _open(self):
        self.check()
        _original(self.media.path, self.identity, phase='before decoder startup')
        import av
        accel = None
        if self.hardware:
            from av.codec.hwaccel import HWAccel
            accel = HWAccel('d3d11va', allow_software_fallback=False)
        self.container = av.open(
            self.identity[0], 'r', format='mov', hwaccel=accel, timeout=(5., 3.),
            options={'protocol_whitelist': 'file', 'enable_drefs': '0',
                     'probesize': '32768', 'analyzeduration': '20000'})
        self.check()
        streams = self.container.streams.video
        if len(streams) != 1:
            raise ValueError('Ambiguous native video selection')
        self.stream = stream = streams[0]
        codec = stream.codec_context
        if (codec.name not in ('h264', 'hevc') or stream.start_time != 0 or not stream.frames
                or not stream.time_base or not stream.average_rate or not stream.base_rate
                or Fraction(stream.average_rate) != self.rate or Fraction(stream.base_rate) != self.rate
                or stream.duration is None or abs(stream.duration*Fraction(stream.time_base)
                                                  - stream.frames/self.rate) > Fraction(stream.time_base)):
            raise ValueError(_CLOCK_ERROR)
        if self.hardware and not codec.is_hwaccel:
            raise RuntimeError('D3D11VA is unavailable')
        codec.thread_count = 1 if self.hardware else 4
        if not self.hardware:
            codec.thread_type = 'AUTO'

    def _read(self, target):
        if self.container is None:
            self._open()
        if not 0 <= target < self.stream.frames:
            raise ValueError(_CLOCK_ERROR)
        if ((self.position is None and target > 0)
                or (self.position is not None and not self.position < target <= self.position + 8)):
            stamp = int(Fraction(target, 1) / self.rate / Fraction(self.stream.time_base))
            self.frames = None
            self.container.seek(stamp, stream=self.stream, backward=True, any_frame=False)
            self.position = None
        if self.frames is None:
            self.frames = self.container.decode(self.stream)
        while True:
            self.check()
            frame = next(self.frames, None)
            self.check()
            if (frame is None or frame.pts is None or frame.is_corrupt or frame.decode_error_flags
                    or not frame.time_base):
                raise ValueError(_CLOCK_ERROR)
            tick = Fraction(frame.time_base)
            seconds = frame.pts * tick
            number = round_half_up(seconds*self.rate)
            if (number < 0 or number > target or tick <= 0 or tick > 1/self.rate
                    or abs(seconds - number/self.rate) > tick/2
                    or (self.position is not None and number != self.position+1)):
                raise ValueError(_CLOCK_ERROR)
            description = _description(frame, self.media)
            if not self.reported:
                if self.hardware and frame.format.name not in ('nv12', 'p010le'):
                    raise RuntimeError('D3D11VA surface unavailable')
                self.owner._opened('d3d11va' if self.hardware else 'software')
                self.reported = True
            if self.description is None:
                aspect = self.stream.codec_context.sample_aspect_ratio
                if aspect and Fraction(aspect) != 1:
                    raise ValueError('Native video requires square pixels')
                self.description = description
            if description != self.description:
                raise ValueError('Native picture format changed during playback')
            self.position = number
            self.owner._decoded()
            if number == target:
                pixels = _pack(frame, allow_views=getattr(NativePicture, 'supports_plane_views', False))
                self.check()
                return NativePicture(frame.width, frame.height, pixels, *description)

    def _decode(self, target):
        self.check()
        try:
            return self._read(target)
        except OriginalChanged:
            raise
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.check()
            _original(self.media.path, self.identity)
            # A timestamp, stream or shape violation is not a device failure.
            import av
            if (not self.hardware or self.owner.requested != 'auto'
                    or (isinstance(exc, ValueError) and not isinstance(exc, av.FFmpegError))):
                raise
            self._dispose()
            self.hardware = False
            self.owner._fallback(type(exc).__name__)
            return self._read(target)

    def _stop_requests(self):
        self.stop.set()
        if self.pending is not None:
            self.pending[1].cancel()

    def replace_lane(self, old):
        # Never close a slow demuxer on the playback scheduler. This job
        # cannot be cancelled when a speculative picture is superseded.
        old._stop_requests()
        self._retiring = self.pool.submit(old.close)

    def _decode_after(self, retirement, target):
        # Retiring a lane and opening its replacement share a serial pool.
        # Queue order alone would silently ignore a failed release.
        retirement.result()
        self.check()
        return self._decode(target)

    def request(self, target):
        if self.cached is not None and self.cached[0] == target:
            return
        if self.pending is not None:
            if self.pending[0] == target:
                return
            self.pending[1].cancel()
        if self._retiring is None:
            job = self.pool.submit(self._decode, target)
        else:
            job = self.pool.submit(self._decode_after, self._retiring, target)
        self.pending = target, job

    def _wait(self, future):
        while True:
            self.check()
            try:
                return future.result(timeout=.05)
            except TimeoutError:
                if future.done():
                    return future.result()

    def take(self, target):
        if self.cached is not None and self.cached[0] == target:
            return self.cached[1], False
        number, future = self.pending
        if number != target:
            raise RuntimeError('Native reader lost its request')
        if self._retiring is not None:
            try:
                self._wait(self._retiring)
            except BaseException as exc:
                if self._retiring.done() and self._retiring.exception() is exc:
                    self._retirement_observed = True
                raise
            self._retiring = None
        result = self._wait(future)
        self.pending = None
        self.cached = (target, result)
        return result, True

    def close(self):
        self._stop_requests()
        self.pending = self.cached = None
        try:
            cleanup = self.pool.submit(self._dispose)
        finally:
            self.pool.shutdown(wait=True)
        cleanup.result()
        if self._retiring is not None and not self._retirement_observed:
            self._retiring.result()


class UHDReader:
    """Serial caller interface. prepare() schedules work, read() joins it.

    decoded_frames counts distinct requested source pictures delivered, not
    display refreshes. decoder_frames includes keyframe preroll and lookahead.
    """

    _lane_type = _Lane

    def __init__(self, project, cancel, backend='auto'):
        self.cancel = cancel
        self.closed = False
        self._check()
        if backend not in ('auto', 'software', 'd3d11va') or not supports(project):
            raise ValueError('Native picture reader unavailable')
        import av
        if av.__version__ != PYAV_VERSION:
            raise ValueError('Unexpected PyAV version')
        self.requested = backend
        self.fps = project.fps
        self.media = {item.id:item for item in project.media}
        self._proofs = {}
        self._lanes = OrderedDict()
        self._active = set()
        self.decoded_frames = self.reused_frames = self.decoder_frames = self.opens = 0
        self.backends = set()
        self.fallbacks = []
        self._lock = Lock()

    def _check(self):
        if self.closed or self.cancel.is_set():
            raise InterruptedError('Native playback cancelled')

    def _opened(self, name):
        with self._lock:
            self.backends.add(name)
            self.opens += 1

    def _decoded(self):
        with self._lock:
            self.decoder_frames += 1

    def _fallback(self, reason):
        with self._lock:
            self.fallbacks.append(reason)

    @property
    def backend(self):
        with self._lock:
            return '+'.join(sorted(self.backends))

    def _requests(self, frame, layers, *, preparing=False):
        self._check()
        if type(frame) is not int or frame < 0:
            raise ValueError('Expected a nonnegative timeline frame')
        unique, order, checked = {}, [], {}
        for clip in layers:
            item = self.media[clip.media_id]
            path = item.path
            if path not in checked:
                # Pin the original alias and opened file. The full identity
                # check just before delivery covers both fresh and held
                # pictures without repeating two descriptor opens per tick.
                if preparing or path not in self._proofs:
                    self._proofs[path] = _original(path, self._proofs.get(path))
                checked[path] = self._proofs[path]
            identity = checked[path]
            rate = Fraction(item.fps_num, item.fps_den)
            slope = clip.speed * rate / self.fps
            origin = (clip.timing.source_in - clip.start*clip.speed) * rate / self.fps
            target = (origin + frame * slope).__floor__()
            token = (identity, target)
            # Distinct offsets on one source need distinct cursors. Coincident
            # samples at the same timestamp still share one picture.
            key = (identity, origin, slope)
            unique.setdefault(token, (key, item, clip.end))
            order.append(token)
        if len(unique) > _MAX_ACTIVE:
            raise ValueError('Too many simultaneous native picture streams')
        return unique, order, checked

    def _lane(self, key, item, reserved):
        if key in self._lanes:
            self._lanes.move_to_end(key)
            return self._lanes[key]
        # Relabel a same-source decoder after a trim, retaining its open
        # demuxer and codec. Never move a cursor still used by another layer.
        idle = [k for k in self._lanes if k not in reserved]
        same = next((k for k in idle if k[0] == key[0]), None)
        if same is not None:
            lane = self._lanes.pop(same)
        else:
            lane = self._lane_type(self, key[0], item)
            if len(self._lanes) >= _MAX_OPEN:
                # Keep the old lane reachable if submission itself fails.
                try:
                    lane.replace_lane(self._lanes[idle[0]])
                except BaseException:
                    lane.pool.shutdown(wait=True)
                    raise
                del self._lanes[idle[0]]
        self._lanes[key] = lane
        return lane

    def prepare(self, frame, layers):
        unique, _, _ = self._requests(frame, layers, preparing=True)
        reserved = self._active | {key for key, _, _ in unique.values()}
        for (_, target), (key, item, _) in unique.items():
            if key not in self._active:
                self._lane(key, item, reserved).request(target)

    def read(self, frame, layers):
        unique, order, checked = self._requests(frame, layers)
        self._active = {key for key, _, _ in unique.values()}
        jobs = []
        for token, (key, item, end) in unique.items():
            lane = self._lane(key, item, self._active)
            lane.request(token[1])
            jobs.append((token, lane, key, end))
        result, new_count = {}, 0
        for token, lane, key, end in jobs:
            picture, fresh = lane.take(token[1])
            new_count += int(fresh)
            result[token] = picture
            if frame+1 < end:
                # On a doubled clock the very next timeline picture is
                # already cached. Spend both display intervals decoding the
                # following source sample instead of stalling every other tick.
                upcoming = max(token[1]+1, (key[1]+(frame+1)*key[2]).__floor__())
                if upcoming <= key[1]+(end-1)*key[2]:
                    lane.request(upcoming)
        self._check()
        for path, identity in checked.items():
            _original(path, identity)
        self.decoded_frames += new_count
        self.reused_frames += len(order) - new_count
        return tuple(result[token] for token in order)

    def close(self):
        if not self.closed:
            self.closed = True
            with ExitStack() as cleanup:
                for lane in self._lanes.values():
                    cleanup.callback(lane.close)
                    lane._stop_requests()
                self._lanes.clear()
                self._active.clear()
