"""Original-size FFmpeg pipe for the native monitor without the PyAV wheel.

The producer writes raw camera YUV, with a separate showinfo record for every
picture. Never use an fps/scale filter here. The shared source-clock scheduler
owns sampling, deduplication, prefetch and the original-file identity checks.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
import json
import os
import re
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from . import media_process
from .color_picker_source import _run
from .gpu_picture import NativePicture
from .media import ffmpeg_binary, ffprobe_binary
from .uhd_reader import OriginalChanged, UHDReader as _Scheduler, _Lane, _original, _supported_media


_ERROR = 'Cannot verify the native video clock, format or color'
_TAGS = ('color_range', 'color_space', 'color_primaries', 'color_transfer')
_FILE = ['-protocol_whitelist', 'file', '-format_whitelist', 'mov']
_PIPE_BYTES = 1024 * 1024


def _open_decoder(job, command):
    """One bounded stdout pipe per decoder. Keep diagnostics independent."""
    options = dict(stdin=media_process.DEVNULL, stderr=media_process.PIPE)
    if os.name != 'nt':
        child = job.watch(media_process.Popen(command, stdout=media_process.PIPE, **options))
        return child, child.stdout

    import _winapi
    import msvcrt
    # Both ends stay non-inheritable in this process. Popen duplicates only
    # the selected writer into the child's inherited standard handles.
    read, write = _winapi.CreatePipe(None, _PIPE_BYTES)
    try:
        fd = msvcrt.open_osfhandle(read, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
        read = None  # ownership transferred to the CRT
        try:
            output = os.fdopen(fd, 'rb')
        except BaseException:
            os.close(fd)
            raise
        try:
            writer = msvcrt.open_osfhandle(write, os.O_WRONLY | os.O_BINARY | os.O_NOINHERIT)
            write = None
            try:
                child = job.watch(media_process.Popen(command, stdout=writer, **options))
            finally:
                os.close(writer)  # allow EOF immediately on child termination
        except BaseException:
            output.close()
            raise
        return child, output
    finally:
        for handle in (read, write):
            if handle is not None:
                _winapi.CloseHandle(handle)


def supports(project):
    if not 1 <= project.fps <= 60:
        return False
    media = {m.id:m for m in project.media}
    clips = [c for c in project.clips if project.is_video_track(c.track)]
    return bool(clips) and all(
        c.media_id in media and _supported_media(media[c.media_id])
        and c.frame_interpolation == 'none' and c.speed > 0 for c in clips)


@dataclass(frozen=True)
class _Video:
    w: int
    h: int
    count: int
    tick: Fraction
    rate: Fraction
    fmt: str
    rotation: int
    tags: tuple
    transfer: str
    matrix: str
    full: bool

    def pixel_format(self, hardware):
        if hardware:
            return 'p010le' if self.fmt == 'yuv420p10le' else 'nv12'
        return self.fmt


def _inspect(stream, media):
    rate = Fraction(stream['avg_frame_rate'])
    tick = Fraction(stream['time_base'])
    count = int(stream['nb_frames'])
    side = stream.get('side_data_list', ())
    angles = [Fraction(str(block['rotation'])) for block in side if 'rotation' in block]
    if len(angles) > 1 or any('display matrix' in b.get('side_data_type','').lower()
                             and 'rotation' not in b for b in side):
        raise ValueError(_ERROR)
    rotation = angles[0] % 360 if angles else Fraction(0)
    for block in side:
        if 'displaymatrix' in block:
            rows = [[int(x) for x in line.split(':', 1)[1].split()]
                    for line in block['displaymatrix'].splitlines() if ':' in line]
            if len(rows) != 3 or any(len(row) != 3 for row in rows):
                raise ValueError(_ERROR)
            (a,b,u),(c,d,v),(_,_,s) = rows
            if (u or v or s != 1 << 30 or a*d-b*c != 65536**2
                    or any(abs(x) not in (0,65536) for x in (a,b,c,d))):
                raise ValueError(_ERROR)
    w, h = stream['width'], stream['height']
    size = (h,w) if rotation in (90,270) else (w,h)
    fmt = stream['pix_fmt']
    if (stream['codec_name'] not in ('h264','hevc') or fmt not in ('yuv420p','yuvj420p','yuv420p10le')
            or rotation % 90 or size != (media.width,media.height)
            or stream.get('sample_aspect_ratio') not in (None,'1:1')
            or stream.get('field_order') not in ('progressive','unknown',None)
            or count <= 0 or stream['start_pts'] != 0
            or rate != Fraction(media.fps_num,media.fps_den) or rate != Fraction(stream['r_frame_rate'])
            or not 0 < tick <= 1/rate or abs(Fraction(stream['duration_ts'])*tick-count/rate) > tick):
        raise ValueError(_ERROR)
    tags = tuple(stream.get(k, 'unknown') for k in _TAGS)
    color_range, matrix, primaries, transfer = tags
    hdr = transfer in ('arib-std-b67', 'smpte2084')
    if (color_range not in ('unknown','pc','tv')
            or (fmt == 'yuvj420p' and color_range == 'tv')
            or (not hdr and transfer not in ('unknown','bt709'))
            or matrix not in ('unknown','bt2020nc' if hdr else 'bt709')
            or primaries not in ('unknown','bt2020' if hdr else 'bt709')
            or any(getattr(media, k) not in ('unknown',value) for k,value in zip(_TAGS,tags))):
        raise ValueError(_ERROR)
    return _Video(w,h,count,tick,rate,fmt,int(rotation),tags,transfer if hdr else 'bt709',
                  'bt2020nc' if hdr else 'bt709',color_range=='pc' or fmt=='yuvj420p')


def _probe(path, media, cancel):
    fields = ('stream=codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,nb_frames,time_base,'
              'duration_ts,start_pts,sample_aspect_ratio,field_order,' + ','.join(_TAGS)
              + ':stream_side_data=side_data_type,rotation,displaymatrix')
    raw = _run([ffprobe_binary(), '-v', 'error', '-threads', '1', *_FILE, '-select_streams', 'V',
                '-show_entries', fields, '-of', 'json', path], 65536, cancel, monotonic()+10, require_clean=True)
    try:
        stream, = json.loads(raw)['streams']
        return _inspect(stream, media)
    except (TypeError, KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(_ERROR) from exc


def _command(path, video, start, hardware):
    # Seek inside the preceding frame. -copyts and passthrough retain the
    # actual source clock; showinfo and the byte count must both agree.
    seek = max(0, Fraction(2*start-1,2)/video.rate)
    fmt = video.pixel_format(hardware)
    options = ['-hwaccel','d3d11va','-hwaccel_output_format','d3d11'] if hardware else []
    filters = f'hwdownload,format={fmt},' if hardware else ''
    return [ffmpeg_binary(), '-hide_banner','-nostats','-v','info','-nostdin','-xerror',
            '-copyts','-filter_threads','1',*_FILE,'-threads','2','-noautorotate',*options,
            '-ss',f'{float(seek):.6f}','-i',path,'-map','0:V:0','-an','-sn','-dn',
            '-vf',filters+'showinfo=checksum=0','-fps_mode','passthrough',
            '-threads:v','1','-c:v','rawvideo','-pix_fmt','+'+fmt,'-f','rawvideo',
            *(['-thread_queue_size','1'] if os.name == 'nt' else []), 'pipe:1']


_PREFIX = re.compile(rb'^\[Parsed_showinfo_\d+ @ [0-9a-fA-Fx]+\]\s*')
_CLOCK = re.compile(rb'config in time_base:\s*(\d+/\d+),\s*frame_rate:\s*(\d+/\d+)')
_FRAME = re.compile(rb'n:\s*(\d+)\s+pts:\s*(-?\d+)\s+.*?\bfmt:(\S+).*?\bsar:(\S+)\s+s:(\d+)x(\d+)\s+i:(\S+)')
_COLOR = re.compile(rb'color_range:(\S+)\s+color_space:(\S+)\s+color_primaries:(\S+)\s+color_trc:(\S+)')
_ROTATION = re.compile(rb'rotation of ([+-]?\d+(?:\.\d+)?) degrees')


class _Proof:
    """Count a picture only after its complete metadata record was checked."""

    def __init__(self, video, start, fmt):
        self.video, self.start, self.fmt = video, start, fmt
        self.clock = self.pending = False
        self.rotation = 0
        self.count = 0

    def feed(self, line):
        prefix = _PREFIX.match(line)
        if prefix is None:
            return
        msg = line[prefix.end():]
        video = self.video
        if msg.startswith(b'config in'):
            match = _CLOCK.match(msg)
            if (self.clock or match is None or Fraction(match[1].decode()) != video.tick
                    or Fraction(match[2].decode()) != video.rate):
                raise ValueError(_ERROR)
            self.clock = True
        elif msg.startswith(b'n:'):
            match = _FRAME.match(msg)
            expected = self.start+self.count
            if (not self.clock or self.pending or not match or int(match[1]) != self.count
                    or expected >= video.count or abs(int(match[2])*video.tick - expected/video.rate) > video.tick/2
                    or match[3].decode() != self.fmt or match[4] not in (b'1/1', b'0/1')
                    or (int(match[5]),int(match[6])) != (video.w,video.h) or match[7] != b'P'):
                raise ValueError(_ERROR)
            self.pending = True
            self.rotation = 0
        elif b'displaymatrix:' in msg:
            match = _ROTATION.search(msg)
            if not self.pending or not match:
                raise ValueError(_ERROR)
            self.rotation = Fraction(match[1].decode()) % 360
        elif msg.startswith(b'color_range:'):
            match = _COLOR.match(msg)
            if (not self.pending or not match or self.rotation != video.rotation
                    or tuple(v.decode() for v in match.groups()) != video.tags):
                raise ValueError(_ERROR)
            self.pending = False
            self.count += 1

class _Pipe:
    def __init__(self, video, start, lane):
        self.lane, self.video = lane, video
        self.fmt = video.pixel_format(lane.hardware)
        self.next = start
        self.proof = _Proof(video, start, self.fmt)
        self.failure = None
        self.closed = Event()
        self.proof_done = Event()
        self.deadline = monotonic()+12
        self.job = media_process.EncoderJob()
        self.job.__enter__()
        self.process = self.output = None
        self.audit = self.watch = None
        try:
            command = _command(lane.identity[0], video, start, lane.hardware)
            self.process, self.output = _open_decoder(self.job, command)
            self.audit = Thread(target=self._audit, daemon=True, name='cutcat-raw-proof')
            self.watch = Thread(target=self._watch, daemon=True, name='cutcat-raw-guard')
            self.audit.start()
            self.watch.start()
        except BaseException:
            self.close()
            raise

    def _audit(self):
        try:
            while not self.closed.is_set():
                line = self.process.stderr.readline(65536)
                if not line:
                    break
                if len(line) == 65536 and not line.endswith(b'\n'):
                    raise ValueError(_ERROR)
                self.proof.feed(line)
        except (OSError, ValueError, ZeroDivisionError) as exc:
            self.failure = exc
        finally:
            self.proof_done.set()

    def _watch(self):
        while not self.closed.wait(.025):
            if self.lane.is_set() or self.failure is not None or monotonic()>self.deadline:
                self._finish_job()
                return

    def _finish_job(self):
        # On Windows terminate the private job, including children of a
        # command shim, without spawning taskkill on every interrupted cut.
        # close() joins the watcher before calling this method itself.
        if self.job is not None:
            job, self.job = self.job, None
            job.__exit__(None,None,None)

    def _check(self):
        self.lane.check()
        if self.failure is not None or monotonic()>self.deadline:
            raise ValueError(_ERROR) from self.failure

    def frame(self):
        v = self.video
        self.deadline = monotonic()+12
        self._check()
        if self.next >= v.count:
            raise ValueError(_ERROR)
        dtype = '<u2' if self.fmt in ('p010le','yuv420p10le') else 'u1'
        pixels = np.empty((v.h*3//2,v.w), dtype=dtype)
        # BufferedReader can read directly into the final texture payload.
        # Never make a bytes object or intermediate RGBA copy for a 4K frame.
        if self.output.readinto(pixels) != pixels.nbytes:
            self._check()
            raise ValueError('Incomplete native FFmpeg picture')
        self.next += 1
        count = self.next-self.proof.start
        while self.proof.count < count:
            self._check()
            if self.proof_done.wait(.002) and self.proof.count < count:
                raise ValueError(_ERROR)
        if self.next == v.count:
            if (self.output.read(1) or self.process.wait(timeout=5)
                    or not self.proof_done.wait(3) or self.proof.count != count or self.proof.pending):
                raise ValueError(_ERROR)
        self._check()
        # A warmed decoder may legitimately wait behind a paused audio clock.
        self.deadline = float('inf')
        pixels.setflags(write=False)
        name = 'yuv420p' if self.fmt == 'yuvj420p' else self.fmt
        return NativePicture(v.w,v.h,pixels,name,v.transfer,v.matrix,v.rotation,v.full)

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        if self.watch is not None and self.watch.ident is not None:
            self.watch.join()
        self._finish_job()
        if self.audit is not None and self.audit.ident is not None:
            self.audit.join()
        if self.process is not None:
            self.output.close()
            self.process.stderr.close()


class _PipeLane(_Lane):
    """Reuse the source clock queue and worker lifetime, without importing av."""
    video = pipe = None

    def is_set(self):
        return self.stop.is_set() or self.owner.cancel.is_set() or self.owner.closed

    def _dispose(self):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None

    def _read(self, target):
        if self.pipe is None or not self.pipe.next <= target < self.pipe.next+8:
            self._dispose()
            self.check()
            _original(self.media.path, self.identity, phase='before decoder startup')
            self.pipe = _Pipe(self.video, target, self)
            self.reported = False
        while True:
            picture = self.pipe.frame()
            if not self.reported:
                self.owner._opened('ffmpeg-d3d11va' if self.hardware else 'ffmpeg-software')
                self.reported = True
            self.owner._decoded()
            if self.pipe.next == target+1:
                return picture

    def _decode(self, target):
        self.check()
        if self.video is None:
            try:
                self.video = _probe(self.identity[0],self.media,self)
            except (ValueError, OSError, media_process.SubprocessError):
                self.check()
                _original(self.media.path, self.identity)
                raise
        if not 0 <= target < self.video.count:
            raise ValueError(_ERROR)
        try:
            return self._read(target)
        except OriginalChanged:
            raise
        except (ValueError, OSError, media_process.SubprocessError) as exc:
            self.check()
            _original(self.media.path, self.identity)
            if self.owner.requested != 'auto' or not self.hardware:
                raise
            self._dispose()
            self.hardware = False
            self.owner._fallback(type(exc).__name__)
            return self._read(target)


class UHDReader(_Scheduler):
    """Same read/prepare/close interface as the optional in-process reader."""

    _lane_type = _PipeLane

    def __init__(self, project, cancel, backend='auto'):
        self.cancel = cancel
        self.closed = False
        self._check()
        if backend not in ('auto','software','d3d11va') or not supports(project):
            raise ValueError('Native FFmpeg picture reader unavailable')
        self.requested = backend
        self.fps = project.fps
        self.media = {m.id:m for m in project.media}
        self._proofs = {}
        self._lanes = OrderedDict()
        self._active = set()
        self.decoded_frames = self.reused_frames = self.decoder_frames = self.opens = 0
        self.backends = set()
        self.fallbacks = []
        self._lock = Lock()
