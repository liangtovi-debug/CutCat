"""Sample-clocked, bounded playback. No mux, player restart or per-frame seek.

The serial monitor worker owns GL, readers and the detached project. The GUI
owns the audio device. The only shared media is an ordered queue of complete
RGBA pictures paired with exact intervals of the 48 kHz stereo timeline.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from queue import Full, Queue
from threading import Event, Thread
from time import perf_counter as monotonic

import numpy as np

from . import gpu_playback as proxy, media_process, qtav_reader
from .audio_mix import compile_audio_mix
from .gpu_layers import _layer_parameters
from .media import ffmpeg_binary
from .render import verify_generated_sources
from .source_playback import _proxy_geometry, _is_grade_active
from .timing import sample_boundary

RATE = 48000
BYTES_PER_SAMPLE = 4


@dataclass(frozen=True)
class Packet:
    frame: int
    pixels: np.ndarray
    pcm: bytes
    first: int
    stop: int


def spans(project, start):
    """Cuts change the source readers, not the clock, mixer or GL context."""
    if project.video_transitions:
        from . import live_transition
        yield from live_transition.spans(project,start)
        return
    videos = [c for c in project.clips if project.is_video_track(c.track) and c.end > start]
    points = sorted({start, project.duration_frames} |
                    {f for c in videos for f in (c.start, c.end) if f > start})
    order = {t:i for i,t in enumerate(project.video_tracks)}
    for left, right in zip(points,points[1:]):
        layers = sorted((c for c in videos if c.start <= left < c.end), key=lambda c:order[c.track])
        yield left, right, layers


def supports(project, start):
    """Cheap structural check, without opening media, LUTs or model files."""
    from .gpu_layers import _SHAPES
    if (type(start) is not int or not 0 <= start < project.duration_frames
            or not 1 <= project.fps <= 60 or len(project.clips) > 96
            or len(project.overlays)>256):
        return False
    if project.video_transitions:
        from . import live_transition
        if not live_transition.supports(project):
            return False
    media = {m.id:m for m in project.media}
    for c in project.clips:
        m = media.get(c.media_id)
        if m is None or m.compound_id:
            return False
        if not project.is_video_track(c.track) or c.end <= start:
            continue
        if (not m.has_video or c.time_map is not None or c.speed != 1
                or c.mask.shape not in _SHAPES or c.frame_interpolation != 'none'
                or c.transform is None
                or (c.composite.blend_mode != 'normal' and (c.motion_keyframes or not c.transform.is_identity()))
                or c.spatial_key.is_active() or c.stabilization.enabled or c.restoration.enabled
                or c.composite.split_side or c.grade.input_encoding != 'rec709'
                or m.input_encoding != 'rec709' or m.color_transfer not in
                    ('bt709','unknown','arib-std-b67','smpte2084')):
            return False
    # Gaps use a black canvas and keep the same audio and caption clock.
    return (any(project.is_video_track(c.track) for c in project.clips)
            and all(len(layers)<=8 for _,_,layers in spans(project,start)))


def _geometry(project, quality='auto'):
    from .beauty import has_active_beauty
    portrait = any(has_active_beauty(c) for c in project.clips)
    matte = any(e.enabled and e.kind == 'portrait_cutout' and e.amount
                for c in (*project.clips,*project.effect_clips) for e in c.effects)
    # Keep the project canvas and all timing in original coordinates. Only
    # the interactive preview is reduced to reserve time for CPU inference.
    bounds = (384,216) if portrait and matte else (480,270) if portrait or matte else (640,360)
    if quality == 'native':
        if (max(project.width,project.height)>4096 or min(project.width,project.height)>2160
                or project.width%2 or project.height%2):
            raise ValueError('Original-resolution monitoring requires an even UHD canvas')
        return _proxy_geometry(project,project.width,project.height)
    if quality in ('384','640','960','1280'):
        bounds = (int(quality),int(quality)*9//16)
    return _proxy_geometry(project,*(bounds[::-1] if project.height>project.width else bounds))


def _checked_sources(project, gpu, deps, guard, spatial, *, original=False):
    from .color_source import source_color_from_stream
    from .color_media import source_rgb_filters
    media = {m.id:m for m in project.media}
    filters = {}
    # Keep file inspection off Qt and cap simultaneous ffprobe processes.
    missing = tuple(dict.fromkeys(i for _,i in deps if i not in gpu.media_proofs))
    def inspect(identity):
        guard.check()
        return proxy._metadata(identity[0],guard)

    if len(gpu.media_proofs)+len(missing)>96:
        gpu.media_proofs = {i:gpu.media_proofs[i] for _,i in deps if i in gpu.media_proofs}
    if len(missing)>1:
        with ThreadPoolExecutor(max_workers=3,thread_name_prefix='cutcat-probe') as pool:
            for identity,meta in zip(missing,pool.map(inspect,missing)):
                gpu.media_proofs[identity]=meta
    elif missing:
        gpu.media_proofs[missing[0]]=inspect(missing[0])
    for key, identity in deps:
        guard.check()
        video,audio = gpu.media_proofs[identity]
        m = media[key]
        if bool(video)!=m.has_video or bool(audio)!=m.has_audio:
            raise ValueError('Stream layout changed')
        if not video:
            continue
        rate = Fraction(m.fps_num,m.fps_den) if original else project.fps
        if (float(video['start_time'])!=0 or Fraction(video['avg_frame_rate'])!=rate
                or Fraction(video['r_frame_rate'])!=rate
                or video['pix_fmt'] not in ('yuv420p','yuvj420p','yuv420p10le')
                or (audio and abs(float(audio['start_time'])-m.audio_offset) > 1e-5)):
            raise ValueError('Unsupported clock or video format')
        info = source_color_from_stream(video)
        if (info.primaries_zscale not in ('709','2020') or info.matrix not in ('709','2020_ncl')
                or (not info.needs_tonemap and info.transfer_zscale!='709')):
            raise ValueError('Unverified preview conversion')
        # Preserve the YUV range while fitting. Convert the small surface to
        # display RGB with the same transfer and tone map as final rendering.
        limited = info.range == 'limited'
        matrix = 'bt2020' if info.matrix == '2020_ncl' else 'bt709'
        fit = spatial.replace(',setsar=1', f':in_color_matrix={matrix}:out_color_matrix={matrix}'
                              f':in_range={"tv" if limited else "pc"}:out_range=tv,setsar=1')
        if info.needs_tonemap or info.primaries_zscale!='709' or info.matrix!='709':
            fit += ',format=yuv420p10le,' + ','.join(source_rgb_filters(
                m.path,10,ValueError,replace(info,range='limited')))
        else:
            fit += ',format=yuv420p,scale=in_color_matrix=bt709:in_range=tv:out_range=pc'
        filters[key]=fit
    return media,filters


def _picture_sources(project, media, deps, gpu, root, guard):
    """Accept only same-clock proxies. The original mix and model never change."""
    if root is None or project.video_transitions:
        return media, {}
    from .proxy_media import ProxyMediaStore
    from .color_picker_source import _source_identity
    from pathlib import Path
    if not (Path(root)/'registry.json').is_file():
        return media, {}
    try:
        store = ProxyMediaStore(root)
    except (OSError,ValueError):
        return media, {}
    pictures = dict(media)
    bound = {}
    for key,identity in deps:
        guard.check()
        item = media[key]
        if not item.has_video:
            continue
        original = gpu.media_proofs[identity][0]
        # HDR and RGB range conversion must be evaluated on the correct
        # source. Do not assume a conventional H.264 proxy preserves either.
        if not original or original.get('color_transfer') in ('arib-std-b67','smpte2084'):
            continue
        try:
            path = store.resolve(item.path)
            if not path:
                continue
            before = _source_identity(path)
            candidate,_ = proxy._metadata(path,guard)
            if (not candidate or candidate['pix_fmt']!='yuv420p'
                    or abs(candidate['width']*item.height/item.width-candidate['height'])>2
                    or float(candidate['start_time'])!=0
                    or Fraction(candidate['avg_frame_rate'])!=project.fps
                    or Fraction(candidate['r_frame_rate'])!=project.fps
                    or int(candidate['nb_frames'])!=int(original['nb_frames'])
                    or any(original.get(tag,'unknown')!=candidate.get(tag,'unknown') for tag in
                           ('color_space','color_primaries','color_transfer'))
                    or candidate.get('color_range','tv')!='tv'
                    or original.get('color_range','tv')!='tv'
                    or _source_identity(path)!=before):
                continue
        except (ValueError,KeyError,TypeError,ZeroDivisionError,OSError,media_process.SubprocessError):
            guard.check()
            continue
        pictures[key] = replace(item,path=str(path))
        bound[str(path)] = before
    return pictures,bound


def _audio_command(project, media, start):
    mix = compile_audio_mix(project, media)
    # Convert before the seek trim, on the original full-mix packet grid.
    graph = (mix.graph + ';[aout]aformat=sample_fmts=s16,'
             f'atrim=start_sample={sample_boundary(start, project.fps)},asetpts=N/SR/TB[pcm]')
    return [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-filter_complex_threads', '1',
            *mix.inputs, '-filter_complex', graph, '-map', '[pcm]', '-vn', '-ac', '2', '-ar', str(RATE),
            '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1']


@contextmanager
def _pipe(command, cancel):
    """A process belongs to this reader only. Unblock a canceled native read."""
    done = Event()
    # BufferedReader.close() takes the same lock as a blocking read(). On a
    # missed deadline reap this pipe's writer first, then close the read end.
    with ExitStack() as cleanup, media_process.EncoderJob() as job:
        child = job.watch(media_process.Popen(command, stdin=media_process.DEVNULL,
                                               stdout=media_process.PIPE, stderr=media_process.DEVNULL))
        cleanup.callback(child.stdout.close)
        def watch():
            while not done.wait(.03):
                if cancel.is_set():
                    media_process.terminate_process_tree(child)
                    return
        watcher = Thread(target=watch, daemon=True, name='cutcat-live-reader')
        watcher.start()
        try:
            yield child.stdout
            # The expected bytes have all been consumed. Bound the encoder
            # exit before probing for excess data, even if it never sends EOF.
            if not cancel.is_set() and (child.wait(timeout=5) or child.stdout.read(1)):
                raise ValueError('Invalid stream length or decoder failure')
        finally:
            done.set()
            watcher.join()


def _windowed(project):
    # Stateful bus inserts, very long clips and retimed sources keep the
    # original full-timeline mixer and all of its filter history.
    # Window dependencies omit audio handles beyond picture boundaries.
    if project.audio_crossfades:
        from .audio_crossfade import has_overlap
        if has_overlap(project):
            return False
    if (project.audio_strips or project.video_transitions or
            len({c.media_id for c in project.clips}) < 5):
        return False
    return all(c.duration <= 30*project.fps and c.source_in+c.duration<=300*project.fps
               and c.speed==1 and not c.audio_preset for c in project.clips)


class _Windows:
    """Prefetch verified eight-second audio/metadata windows in order.

    Each sound block is a slice of the original mix, not a newly trimmed
    project. Only full, validated PCM is admitted. The audio device and
    picture decoder do not restart on these boundaries.
    """
    def __init__(self, stream, deps, spatial):
        self.stream = stream
        self.deps = deps
        self.spatial = spatial
        self.first = self.stop = stream.start
        self.data = None
        self.pos = 0
        self.bound = {}
        from collections import deque
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='cutcat-audio')
        self._windows = deque()
        self._scheduled = stream.start
        self._schedule()

    def _schedule(self):
        # A device buffer must survive a stalled video transport, including
        # stalls at the end of an audio block. A single ordered mix worker
        # feeds the PCM queue independently for up to five windows. The
        # lane's 32-second byte cap provides backpressure before the fifth.
        count = 5 if self.stream.audio is not None else 1
        while len(self._windows) < count and self._scheduled < self.stream.end:
            begin = self._scheduled
            self._scheduled = min(self.stream.end,begin+max(1,int(self.stream.fps*8)))
            self._windows.append(self.pool.submit(self._load_checked,begin))

    @property
    def future(self):
        return self._windows[0]

    def _load_checked(self, left):
        try:
            return self._load(left)
        except Exception as exc:
            if self.stream.audio is not None:
                self.stream.fail(exc)
            raise

    def _load(self, left):
        from .range_audio_mix import compile_range_audio_mix
        stream = self.stream
        project = stream.project
        guard = proxy._guard(stream.cancel,30)
        guard.check()
        stop = min(stream.end,left+max(1,int(stream.fps*8)))
        ids = {c.media_id for c in project.clips if c.start<stop and c.end>left}
        deps = tuple(d for d in self.deps if d[0] in ids)
        media,filters = _checked_sources(project,stream.gpu,deps,guard,self.spatial,original=stream.native_decode)
        pictures,bound = _picture_sources(project,media,deps,stream.gpu,stream.proxy_root,guard)
        mix = compile_range_audio_mix(project,media,left,stop)
        graph = proxy._pcm_window_graph(project, mix, left, stop)
        args = [ffmpeg_binary(),'-v','error','-nostdin','-xerror','-filter_complex_threads','1',
                *mix.inputs,'-filter_complex',graph,'-map','[pcm]','-vn','-ac','2',
                '-ar',str(RATE),'-c:a','pcm_s16le','-f','s16le','pipe:1']
        result = media_process.run_cancellable(args,check_cancel=guard.check,
                                                capture_output=True,check=True,timeout=30)
        total = sample_boundary(stop,stream.fps)-sample_boundary(left,stream.fps)
        if (result.stderr or len(result.stdout)!=total*BYTES_PER_SAMPLE
                or any(proxy._source_identity(proof[0])!=proof for _,proof in deps)):
            raise ValueError('Invalid audio block or stale input')
        if stream.audio is not None:
            stream.audio.publish(sample_boundary(left,stream.fps)-stream.offset,result.stdout)
        return stop,pictures,bound,filters,result.stdout

    def advance(self, frame):
        if frame < self.stop:
            return
        if frame!=self.stop or (self.data is not None and len(self.data)!=self.pos):
            raise ValueError('Broken audio window boundary')
        self.stop,self.pictures,bound,self.filters,data = self.future.result()
        if any(path in self.bound and self.bound[path]!=proof for path,proof in bound.items()):
            self.stream.invalidate()
            raise ValueError('Proxy replaced during playback')
        self.bound.update(bound)
        self.stream.proxy_count = len(self.bound)
        self.stream.proxy_proofs = tuple(self.bound.items())
        self.first,self.pos,self.data = frame,0,memoryview(data)
        self._windows.popleft()
        if self.stop < self.stream.end:
            self._schedule()

    def read(self, count):
        start = self.pos
        self.pos += count
        # Do not pin an entire eight-second block in every queued packet.
        return b'' if self.stream.audio is not None else bytes(self.data[start:self.pos])

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)


@contextmanager
def _soundtrack(stream, deps, spatial, guard):
    project = stream.project
    if _windowed(project):
        windows = _Windows(stream,deps,spatial)
        try:
            yield windows
        except BaseException as exc:
            # Feed may be waiting for space. Wake it before joining, even
            # when the failing stage was the renderer rather than audio.
            stream.fail(exc)
            raise
        finally:
            windows.close()
    else:
        from types import SimpleNamespace
        media,filters = _checked_sources(project,stream.gpu,deps,guard,spatial,original=stream.native_decode)
        if project.audio_crossfades:
            from .audio_crossfade import verify_overlap_sources
            verify_overlap_sources(project, media, check_cancel=guard.check)
        pictures,bound = _picture_sources(project,media,deps,stream.gpu,stream.proxy_root,guard)
        stream.proxy_count = len(bound)
        stream.proxy_proofs = tuple(bound.items())
        with _pipe(_audio_command(project, media, stream.start),stream.cancel) as pcm:
            original = SimpleNamespace(pictures=pictures, filters=filters, bound=bound,
                                       read=pcm.read, advance=lambda frame:None)
            if stream.audio is None:
                yield original
                return
            original.read=lambda count:b''
            stream.audio.start_reader(pcm)
            try:
                yield original
            except BaseException as exc:
                stream.fail(exc)
                raise
            finally:
                stream.audio.join()


def _video_source(project,cut,geometry,pictures,filters):
    left,right,layers = cut
    # Deduplicate picture reads without merging effects, grade or mask state.
    sources, indices = {}, []
    for clip in layers:
        key = (clip.media_id,clip.source_in-clip.start)
        if key not in sources:
            sources[key] = (len(sources),clip)
        indices.append(sources[key][0])
    inputs = [c for _,c in sources.values()]
    cmd,w,h = proxy.video_command(project,inputs,pictures,left,right,
                                   geometry=geometry,color_filters=filters)
    return cmd,indices,w*h*4*len(inputs),len(inputs)


class _Reposition(Exception):
    """Discard an intentionally superseded FFmpeg pipe without expecting EOF."""

    def __init__(self, target, *, prepared=False):
        super().__init__(target)
        self.target = target
        self.prepared = prepared


class _Standby:
    """One speculative same-cut pipe with a bounded head of decoded pictures."""
    _MAX_HEAD_BYTES = 48 * 1024**2

    def __init__(self, command, target, stride, cancel, *, head=1):
        from collections import deque
        self.command, self.target, self.stride = command, target, stride
        self.cancel = cancel
        self.retired = False
        self.stack = ExitStack()
        try:
            # LIFO: reap the process (unblocking read) before joining the worker.
            pool = self.stack.enter_context(ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='cutcat-live-prime'))
            self.pipe = self.stack.enter_context(_pipe(command, self))
            self.cursor = target
            count = max(1, min(head, self._MAX_HEAD_BYTES // stride))
            self.primed = deque(pool.submit(self._prime, target+i) for i in range(count))
            self.first = self.primed[0]
        except BaseException:
            self.close()
            raise

    def is_set(self):
        return self.retired or self.cancel.is_set()

    @property
    def closed(self):
        return self.pipe.closed

    def close(self):
        self.retired = True
        self.stack.close()

    def _prime(self, frame):
        if self.is_set():
            raise InterruptedError('Standby retired')
        return self.pipe.read(self.stride)

    def read(self, count):
        if count != self.stride:
            raise ValueError('Invalid standby picture size')
        if self.primed:
            self.first = None
            return self.primed.popleft().result()
        return self.pipe.read(count)

    def ready(self):
        """Detach the complete prefix without waiting on another native read."""
        from collections import deque
        prefix = deque()
        while self.primed and self.primed[0].done():
            raw = self.read(self.stride)
            if len(raw) != self.stride:
                raise ValueError('Incomplete standby picture')
            prefix.append(raw)
        self.cursor += len(prefix)
        return prefix


class _Readers:
    """Keep at most the active decoder and one back-pressured next decoder."""
    _START_LIMIT = 50.
    _READ_LIMIT = 20.

    def __init__(self, stream, geometry):
        self.stream = stream
        self.geometry = geometry
        self.pending = None
        self._pool = None
        self._standby = None
        self._reserve = False
        self._recent = []
        self._attempted_cut = None
        self._recovery = None
        self._warm_clock = None
        self._replacement = None

    def _replace_blocked(self, old, command, target, stride):
        """Reap a blocked spare off the transport thread, then open its replacement.

        Never start a third decoder. A verified reader can still deliver
        usable pictures while the OS drains the old writer's handles.
        """
        cancel = self.stream.cancel
        retired = Event()
        head = min(len(old.primed), max(1,round(float(self.stream.fps)*.5)))
        def replace():
            old.close()
            if not cancel.is_set() and not retired.is_set():
                try:
                    return _Standby(command,target,stride,cancel,head=head)
                except (OSError,ValueError,RuntimeError,media_process.SubprocessError):
                    return None
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-live-recover')
        try:
            future = pool.submit(replace)
        except BaseException:
            pool.shutdown(wait=True)
            raise
        self._standby = None
        self._replacement = target, future, pool, retired

    def _adopt(self, *, retire=False):
        if self._replacement is None:
            return
        _,future,pool,retired = self._replacement
        if not retire and not future.done():
            return
        if retire:
            retired.set()
        self._replacement = None
        try:
            self._standby = future.result()
        finally:
            pool.shutdown(wait=True)

    def _retire(self):
        self._adopt(retire=True)
        backup, self._standby = self._standby, None
        if backup is not None:
            self._recovery = None
            backup.close()

    def observe_read(self, frame, right, layers, elapsed, audio):
        """One speculative seek after a sustained decline from a healthy queue."""
        s = self.stream
        rate = float(s.fps)
        if (s.audio is None or s.native_decode or not layers or s.queue.maxsize <= 3*rate
                or self._standby is not None or self.pending is not None or self._replacement is not None
                or self._attempted_cut == right or s.cancel.is_set()):
            return
        depth = s.queue.qsize()
        if depth > 3*rate:
            self._reserve = True
            self._recent.clear()
            return
        if not self._reserve or right-frame <= 2*rate or not s.played_samples:
            return
        self._recent.append((frame, elapsed, s.played_samples))
        if len(self._recent) > 8:
            self._recent.pop(0)
        if (len(self._recent) < 4 or frame-self._recent[0][0] != len(self._recent)-1
                or sum(dt*rate > 1 for _,dt,_ in self._recent) < 3
                or sum(dt for _,dt,_ in self._recent)*rate < len(self._recent)*1.25):
            return
        # Extrapolate when the queue will empty. If the first new frame
        # is too early the primary reaches it while the GOP is still warming.
        # Clamp speculation so a bad estimate never creates a long jump.
        cost = sum(dt for _,dt,_ in self._recent)*rate/len(self._recent)
        played = int((s.offset+s.played_samples)*s.fps/RATE)
        end = min(right,getattr(audio,'stop',right))
        if depth > .8*rate:
            # Large sustained depletion leaves time to decode a reserve.
            # Pace the forecast by the actual sample clock, including the
            # cost of processing and displaying each incoming picture.
            spend = (s.played_samples-self._recent[0][2])*rate/(RATE*(len(self._recent)-1))
            if len(self._recent)<8 or spend<1.75 or depth>2.4*rate:
                return
            # Queue.qsize() excludes the packet already staged by the
            # presenter. Use the verified end of the last complete frame
            # instead, and ceil the first replacement beyond that horizon.
            # Forecasting even one frame early can stall *both* decoders
            # on the last delayed read, before the reserve has been built.
            from math import ceil
            horizon = (sample_boundary(frame+1,s.fps)-s.offset-s.played_samples)*rate/RATE
            # Leave the primary one observed read period to complete its
            # last in-flight frame. Do not make both readers wait on it.
            margin = min(ceil(rate*.10),max(1,ceil(cost-1)))
            target = frame + max(1, ceil(horizon/(spend-1))) + margin
            if target >= right-int(rate):
                return
        else:
            left = round(depth/(cost-1))
            target = max(played+round(rate),min(frame+left,played+round(1.24*rate),end-1))
        # Never cross an unverified audio window or occupy the next-cut slot.
        if (target <= frame or target >= end
                or (s.last_seek_clock is not None and s.played_samples-s.last_seek_clock < 3*RATE)):
            return
        self._reserve = False
        self._attempted_cut = right
        try:
            cmd,_,stride,_ = self._command((target,right,layers), audio.pictures, audio.filters)
            # Stay within the same verified picture span. Audio windows
            # are consumed separately on the presentation timeline.
            head = min(right-target-1, round(4.5*rate))
            self._warm_clock = s.played_samples
            self._standby = _Standby(cmd, target, stride, s.cancel, head=head)
            self._recovery = (target, right, layers)
        except (OSError, ValueError, RuntimeError, media_process.SubprocessError):
            # A speculative decoder is optional. Keep the verified primary.
            return

    def _follow_up(self, frame, right, audio):
        """A warmed GOP may encounter the very same run of slow reads.

        When that happens, start one more verified seek in parallel with
        the active read instead of paying another cold-start delay after
        the deadline. Never make the primary wait for the speculative head.
        """
        s = self.stream
        if not self._recovery or self.pending is not None or self._replacement is not None:
            return
        start, end, layers = self._recovery
        backup = self._standby
        if right != end or frame-start > s.fps:
            self._recovery = None
            return
        if frame < start and backup is None:
            return
        lag = s.played_samples - (sample_boundary(frame,s.fps)-s.offset)
        if not s.played_samples or s.cancel.is_set():
            return
        if backup is not None:
            # After an unusually slow warmup, don't let both pipes sit
            # on the same byte until the clock has drained the last frame.
            # The active pipe stays live until the new target is verified.
            slow_open = (self._warm_clock is not None and
                         s.played_samples-self._warm_clock >= RATE*1.25)
            until = sample_boundary(start,s.fps)-s.offset-s.played_samples
            blocked = (slow_open and until <= RATE*1.45) or (lag >= RATE*.17 and until <= 0)
            if backup.first.done() or not blocked:
                return
        elif lag<RATE*.125:
            return
        self._recovery = None
        played = int((s.offset+s.played_samples)*s.fps/RATE)
        target = max(played,start)+round(float(s.fps))
        if backup is not None:
            # Leave a small decoder-open margin in addition to the ordinary
            # cold-start interval. No cue is dropped until it has expired.
            from math import ceil
            target += max(2, ceil(.15*float(s.fps)))
        if target >= min(right-int(s.fps),getattr(audio,'stop',right)):
            return
        try:
            cmd,_,stride,_ = self._command((target,right,layers),audio.pictures,audio.filters)
            if backup is not None:
                self._replace_blocked(backup,cmd,target,stride)
            else:
                self._standby = _Standby(cmd,target,stride,s.cancel)
        except (OSError,ValueError,RuntimeError,media_process.SubprocessError):
            return

    def catch_up(self, frame, right, audio):
        self._adopt()
        self._follow_up(frame,right,audio)
        backup = self._standby
        if backup is not None or self._replacement is not None:
            # A sudden outage may move us far away from the predicted
            # depletion point. Never extend the normal seek horizon for it.
            s = self.stream
            target = backup.target if backup is not None else self._replacement[0]
            due = sample_boundary(target,s.fps)-s.offset
            lateness = s.played_samples+s.offset-sample_boundary(frame,s.fps)
            if s.played_samples < due+RATE*.30 and (lateness <= RATE*.30 or due-s.played_samples <= RATE*1.15):
                return frame
            self._retire()
        return self.stream._catch_up(frame,right,audio)

    def ready(self, frame):
        if self.pending is not None:
            reader = self.pending[1]
            if isinstance(reader,_Standby) and reader.cursor == frame:
                prefix = reader.ready()
                if self._recovery is not None:
                    # Measure the one-second follow-up window from the first
                    # real read, not from the beginning of the preloaded head.
                    _,right,layers = self._recovery
                    self._recovery = frame+len(prefix),right,layers
                return prefix
        return ()

    def usable(self, right, stop):
        """A bounded late picture is preferable to freezing during catch-up."""
        s=self.stream
        return (s.audio is not None and self._attempted_cut == right
                and s.played_samples-s.last_queued_clock>=RATE*.09
                and s.played_samples-stop<=RATE*.09)

    def handoff(self, frame, audio):
        self._adopt()
        backup = self._standby
        if backup is None:
            return
        s = self.stream
        target = backup.target
        boundary = sample_boundary(target, s.fps) - s.offset
        # When both pipes reach the same slow byte, the reserve may finish
        # a burst just after the primary passed its first picture. Retain
        # the verified suffix rather than reopening the decoder again.
        if (frame>target or s.played_samples-boundary>RATE*.09) and len(backup.primed)>1:
            played=int((s.offset+s.played_samples)*s.fps/RATE)
            wanted=min(played, getattr(audio,'stop',s.end)-1)
            while (target<wanted and len(backup.primed)>1 and
                   backup.primed[0].done() and backup.primed[1].done()):
                if len(backup.read(backup.stride))!=backup.stride:
                    raise ValueError('Incomplete picture or PCM block')
                backup.cursor+=1
                target=backup.cursor
                backup.first=backup.primed[0]
            boundary=sample_boundary(target,s.fps)-s.offset
        if frame > target or s.played_samples-boundary > RATE*.30:
            # Both readers may encounter the same source delay. Retain
            # the single follow-up opportunity for the remainder of this
            # second even if the primary beat the spare by one request.
            recovery = self._recovery
            self._retire()
            self._recovery = recovery
            return
        if not backup.first.done():
            return
        try:
            complete = len(backup.first.result()) == backup.stride
        except (OSError, ValueError, RuntimeError, media_process.SubprocessError):
            complete = False
        if not complete:
            self._retire()
            return
        if frame < target and s.played_samples < boundary:
            return
        if target > frame:
            # Only already expired pictures may be skipped. PCM has its own
            # lane, but advance this verified window's cursor exactly once.
            audio.advance(frame)
            audio.read((boundary+s.offset-sample_boundary(frame,s.fps))*BYTES_PER_SAMPLE)
            s.discarded += target-frame
        # Only cold restarts need the GOP cooldown. The standby is
        # already decoded; if its following reads also stall, a deadline
        # must still be able to retire it. _attempted_cut prevents churn.
        s.repositions += 1
        self.pending = backup.command, backup, backup.stack
        self._standby = None
        raise _Reposition(target, prepared=True)

    def read_frame(self, video, stride, frame, right, audio):
        """Wait off the GUI thread. A late picture need not stop the PCM clock.

        Only the owner of the active cut submits work, once per picture. A
        reposition unwinds open() before the next read, leaving any separately
        preheated pipe and the stream cancellation flag alone.
        """
        stream = self.stream
        if stream.cancel.is_set():
            raise InterruptedError('Preview cancelled')
        if video is None:
            return b''
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-live-picture')
        deadline = monotonic() + (self._READ_LIMIT if stream.produced else self._START_LIMIT)
        complete = Event()
        future = self._pool.submit(video.read, stride)
        future.add_done_callback(lambda _: complete.set())
        while not complete.wait(.015):
            if stream.cancel.is_set():
                raise InterruptedError('Preview cancelled')
            if future.done():
                break
            if monotonic() >= deadline:
                raise TimeoutError('Video frame read timed out')
            self.handoff(frame, audio)
            self._follow_up(frame,right,audio)
            if (stream.audio is None or not stream.played_samples or frame == stream.start
                    or frame + 1 >= stream.end):
                continue
            first = sample_boundary(frame, stream.fps) - stream.offset
            if stream.played_samples - first <= RATE * .30:
                continue
            # Reuse the normal seek cooldown, end clamp and exact mix-window
            # accounting. This is the only thread allowed to advance audio.
            target = self.catch_up(frame, right, audio)
            if target > frame:
                # Do not hide a real short read or decoder exception that
                # finished while advancing across an audio window.
                if future.done() and len(future.result()) != stride:
                    raise ValueError('Incomplete picture or PCM block')
                raise _Reposition(target)
        if stream.cancel.is_set():
            raise InterruptedError('Preview cancelled')
        raw = future.result()
        if len(raw) != stride:
            raise ValueError('Incomplete picture or PCM block')
        return raw

    def _command(self, cut, pictures, filters):
        return _video_source(self.stream.project,cut,self.geometry,pictures,filters)

    def prepare(self, cut, audio):
        if not cut[2] or self.pending is not None or self.stream.cancel.is_set():
            return
        self._retire()
        pictures,filters = audio.pictures,audio.filters
        if isinstance(audio,_Windows) and cut[0]>=audio.stop:
            if not audio.future.done():
                return
            stop,pictures,_,filters,_ = audio.future.result()
            if cut[0]>=stop:
                return
        cmd,_,_,_ = self._command(cut,pictures,filters)
        stack = ExitStack()
        try:
            stream = stack.enter_context(_pipe(cmd,self.stream.cancel))
            self.pending = cmd,stream,stack
        except BaseException:
            stack.close()
            raise

    @contextmanager
    def open(self, cut, audio):
        if not cut[2]:
            yield None,(),0,0
            return
        if self.pending is not None and isinstance(self.pending[1],_Standby):
            backup = self.pending[1]
            if cut[0] != backup.cursor:
                raise ValueError('Standby picture sequence changed')
            # Revalidate the command at its true seek origin even when
            # the first frames have already arrived in a primed buffer.
            cut = (backup.target,cut[1],cut[2])
        cmd,indices,stride,count = self._command(cut,audio.pictures,audio.filters)
        if self.pending is not None:
            previous,reader,stack = self.pending
            self.pending = None
            with stack:
                if cmd!=previous:
                    raise ValueError('Source changed during prefetch')
                yield reader,indices,stride,count
        else:
            with _pipe(cmd,self.stream.cancel) as reader:
                yield reader,indices,stride,count

    def close(self):
        try:
            self._retire()
            if self.pending is not None:
                _,_,stack = self.pending
                self.pending = None
                self.stream.cancel.set()
                stack.close()
        finally:
            # The active pipe has left its context and released the native
            # read. This join runs on the stream producer, never on Qt.
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None


class LiveGraph:
    """Keep stateful operations alive across frame boundaries and hard cuts."""
    def __init__(self, project, gpu, width, height, cancel):
        from . import live_effects, live_portrait, live_captions
        from .beauty import has_active_beauty
        self.project, self.gpu, self.cancel = project,gpu,cancel
        self.w,self.h = width,height
        self.viewport=None
        self.native_layers=False
        self.gpu_titles=False
        self.portrait_size=None
        self._analysis_cache={}
        self._field_pool=None
        self._fields={}
        self.defer=False
        self._repeat_phase={}
        import os
        self._reuse_hdr=os.environ.get('CUTCAT_DISABLE_HDR_REUSE')!='1'
        self.caption = self.portrait = self.effects = self.stickers = None
        self.transitions = None
        if project.video_transitions:
            from .live_transition import TransitionStage
            self.transitions = TransitionStage(project,width,height)
        self.clips = {}
        self.warmed = set()
        direct_matte = False
        def only(obj, matte):
            return replace(obj,effects=[e for e in obj.effects if (e.kind=='portrait_cutout')==matte])
        tracks = [only(f,False) for f in project.effect_clips]
        if not all(live_effects.supports_track(f) for f in tracks):
            raise ValueError('Track effect requires final rendering')
        self.has_track_effects = any(f.enabled and f.effects for f in tracks)
        fx_matte = any(f.enabled and only(f,True).effects for f in project.effect_clips)
        for c in project.clips:
            if not project.is_video_track(c.track):
                continue
            fx, portrait = only(c,False),only(c,True)
            if not live_effects.supports_clip(fx) or not live_portrait.supports(portrait):
                raise ValueError('Clip effect requires final rendering')
            uses_matte = bool(fx_matte or portrait.effects or has_active_beauty(c))
            direct_matte |= uses_matte
            self.clips[c.id]=(fx,portrait if uses_matte else None)
        try:
            if any(o.enabled for o in project.overlays):
                from .live_stickers import StickerStage
                self.stickers = StickerStage(project,width,height,cancel)
            if project.captions:
                if not live_captions.supports(project):
                    raise ValueError('Captions require final rendering')
                self.caption = live_captions.CaptionStage(project,width,height,cancel)
            if direct_matte:
                self.portrait = live_portrait.PortraitStage(project,width,height,
                    session_pool=getattr(gpu,'sessions',None))
            self.effects = live_effects.EffectStage(replace(project,effect_clips=tracks),width,height,cancel)
        except BaseException:
            self.close()
            raise

    def direct_planes(self):
        """Only the native GL monitor can decode before a CPU or shader pass."""
        return self.transitions is None and getattr(self.gpu.device,'shader_looks',False)

    def _repeats_base(self, layers, frame):
        """Predict a second use only when both sample indices match.

        The GL device still requires the same immutable source picture and
        an unchanged base. Never infer a repeated picture from equal pixels.
        """
        if not self._reuse_hdr or len(layers)!=2 or frame+1>=min(c.end for c in layers):
            return False
        lower=layers[0]
        from .uhd_reader import sample_clock,repeats_next
        if lower.id not in self._repeat_phase:
            item=next(m for m in self.project.media if m.id==lower.media_id)
            self._repeat_phase[lower.id]=sample_clock(lower,item,self.project.fps)
        return repeats_next(self._repeat_phase[lower.id],frame)

    def prepare_portraits(self):
        """Keep source texture detail, using a smaller portrait analysis raster.

        Reapplying a brightness delta after a geometry warp can show both the
        old and new face. For such edits retain the original per-pixel stage.
        """
        if self.portrait is None or max(self.w,self.h)<=640:
            return
        from . import beauty, live_portrait, gpu_effects
        for fx,portrait in self.clips.values():
            if portrait is None:
                continue
            b=portrait.beauty
            if ((fx.effects and (fx.motion_keyframes or gpu_effects.clip_filter(fx,fx.start) is None)) or
                    (fx.grade.enabled and fx.grade.qualifier.enabled) or
                    (beauty.has_active_beauty(portrait) and (
                        b.needs_body() or any(getattr(b,key) for key in beauty._RESHAPE_FIELDS)))):
                return
        size=_proxy_geometry(self.project,512,512)[:2]
        stage=live_portrait.PortraitStage(self.project,*size,session_pool=getattr(self.gpu,'sessions',None))
        self.portrait.close()
        self.portrait=stage
        self.portrait_size=size

    def _analyse(self,portrait,frame,small):
        """Run only on the ordered CPU lane. The native GL context stays with its owner."""
        styled=self.portrait.apply(portrait,frame,small,self.cancel)
        field=styled.astype(np.float32)
        field[:,:,:3]-=small[:,:,:3]
        field*=np.float32(1./255)
        return field

    def prepare_corrections(self,frame,layers,planes):
        # Only one future picture ahead. No speculative decoding or duplicate
        # state updates. Analysis keeps the existing 512-square model input.
        from .clip_transform import ClipTransform
        from .clip_mask import ClipMask
        for clip,pixels in zip(layers,planes,strict=True):
            fx,portrait=self.clips[clip.id]
            if portrait is None:
                continue
            key=(clip.id,frame)
            if key in self._fields or len(self._fields)>=4:
                raise ValueError('Invalid portrait analysis queue')
            table=self.effects.shader_table(fx,self.cancel) if _is_grade_active(fx.grade) else None
            raw=(pixels,ClipTransform(),1.,ClipMask(),False,0,table)
            field=self._correction(frame,portrait,pixels,table,raw,schedule=True)
            self._fields[key]=(pixels,table,field)

    def _correction(self, frame, portrait, pixels, table, raw, *, schedule=False):
        from .foreground_matting import cutout_spans
        import weakref
        if self._field_pool is not None and not schedule:
            source,look,job=self._fields.pop((portrait.id,frame))
            if source is not pixels or look is not table:
                raise ValueError('Portrait analysis frame mismatch')
            return job.result()
        local=frame-portrait.start
        spans=[s for s in cutout_spans(self.project,portrait) if s[0]<=local<s[1]]
        # Reuse only a verified repeated source sample. Time-varying brush
        # paths must still be evaluated on every timeline frame.
        static=not any(len(s)>3 and s[3] for s in spans)
        previous=self._analysis_cache.pop(portrait.id,None)
        if (static and previous is not None and previous[0]() is pixels
                and previous[1] is table and previous[2]==spans and previous[3]==frame-1):
            field=previous[4]
        else:
            small=self.gpu.device.render([raw],canvas=self.portrait_size,analysis=True)
            if schedule:
                field=self._field_pool.submit(self._analyse,portrait,frame,small)
            else:
                field=self._analyse(portrait,frame,small)
        if static:
            if len(self._analysis_cache)>=2:
                self._analysis_cache.pop(next(iter(self._analysis_cache)))
            self._analysis_cache[portrait.id]=(weakref.ref(pixels),table,spans,frame,field)
        return field

    def _native_layer(self, frame, fx, portrait, pixels):
        from .clip_transform import ClipTransform
        from .clip_mask import ClipMask
        graded=_is_grade_active(fx.grade)
        if self._field_pool is not None and portrait is not None:
            # The grade cache can evict this look while warming another clip.
            # The submitted analysis retains the matching immutable table.
            table=self._fields[(portrait.id,frame)][1]
        else:
            table=self.effects.shader_table(fx,self.cancel) if graded else None
        effect=None
        if fx.effects:
            from .gpu_effects import clip_filter
            effect=clip_filter(fx,frame)
        cpu_effect=bool(fx.effects and effect is None)
        if not effect:
            effect=None
        if portrait is None and not cpu_effect and (not graded or table is not None):
            return pixels,table,None,effect
        raw=(pixels,ClipTransform(),1.,ClipMask(),False,0,table)
        if portrait is not None and self.portrait_size is not None:
            if (graded and table is None) or cpu_effect:
                raise ValueError('Unsupported portrait processing order')
            return pixels,table,self._correction(frame,portrait,pixels,table,raw),effect
        # Preserve the stage order for filters that need real RGB pixels.
        rgba=self.gpu.device.render([raw],canvas=(self.w,self.h))
        if graded and table is None:
            rgba=self.effects.grade(fx,frame,rgba,self.cancel)
        if portrait is not None:
            rgba=self.portrait.apply(portrait,frame,rgba,self.cancel)
        if cpu_effect:
            rgba=self.effects.clip_effects(fx,frame,rgba,self.cancel)
        return rgba,None,None,effect

    def warm(self, layers):
        for clip in layers:
            fx,_ = self.clips[clip.id]
            if fx.id not in self.warmed and _is_grade_active(fx.grade):
                self.effects.prepare(fx,self.cancel)
                self.warmed.add(fx.id)

    def render(self, frame, layers, pictures):
        batch = []
        for clip,pixels in zip(layers,pictures):
            fx,portrait = self.clips[clip.id]
            table = field = effect = None
            if self.native_layers:
                pixels,table,field,effect=self._native_layer(frame,fx,portrait,pixels)
            elif _is_grade_active(fx.grade):
                # Keep the pre-geometry grade on the shader only when no
                # later CPU stage needs the adjusted source pixels.
                if (getattr(self.gpu.device,'shader_looks',False) and portrait is None
                        and not fx.effects and clip.transform.is_identity() and not clip.motion_keyframes):
                    table = self.effects.shader_table(fx,self.cancel)
                if table is None:
                    pixels = self.effects.grade(fx,frame,pixels,self.cancel)
            if not self.native_layers:
                if portrait is not None:
                    pixels = self.portrait.apply(portrait,frame,pixels,self.cancel)
                if fx.effects:
                    pixels = self.effects.clip_effects(fx,frame,pixels,self.cancel)
            item = (pixels,*_layer_parameters(clip,frame,self.w/self.project.width,
                                              self.h/self.project.height))
            if effect is not None or field is not None or table is not None or clip.composite.blend_mode != 'normal':
                from .clip_mask import BLEND_MODES
                item += (BLEND_MODES.index(clip.composite.blend_mode),table)
                if field is not None or effect is not None:
                    item += (field,)
                if effect is not None:
                    item += (effect,)
            batch.append(item)
        if self.transitions is not None:
            batch = self.transitions.compose(frame,layers,batch)
        if batch or self.native_layers:
            if self.native_layers:
                tiles = self.caption.tiles(frame,self.cancel) if self.gpu_titles else ()
                direct=not (self.has_track_effects or self.stickers or (self.caption and not self.gpu_titles))
                extra={'deferred': True} if direct and self.defer else {}
                if direct and not tiles and self._repeats_base(layers,frame):
                    extra['retain_base']=True
                output = self.gpu.device.render(batch,canvas=(self.w,self.h),viewport=self.viewport,
                                                titles=tiles,owned_image=direct,**extra)
            else:
                output = self.gpu.device.render(batch)
        else:
            output = np.zeros((self.h,self.w,4),np.uint8)
            output[...,3] = 255
        if self.has_track_effects:
            output = self.effects.track_effects(frame,output,self.cancel)
        if self.stickers is not None:
            output = self.stickers.apply(frame,output,self.cancel)
        if self.caption is not None and not self.gpu_titles:
            output = self.caption.apply(frame,output,self.cancel)
        return output

    def close(self):
        if self._field_pool is not None:
            self._field_pool.shutdown(wait=True,cancel_futures=True)
            self._field_pool=None
            self._fields.clear()
            self._analysis_cache.clear()
        if self.defer:
            self.gpu.device.pack.close()
        if self.native_layers and hasattr(self.gpu.device,'_read_pool'):
            self.gpu.device._read_pool.clear()
        for stage in (self.caption,self.portrait,self.effects,self.stickers):
            if stage is not None:
                stage.close()


class Stream:
    """One play intent. Do not reuse after an edit, stop or source change."""
    def __init__(self, project, start, gpu, proxy_root=None, *, quality='auto', viewport=None):
        self.quality = quality
        self.proxy_root = None if quality=='native' else proxy_root
        self.viewport = viewport
        self.native_decode=False
        self.decoder=''
        self.decoder_policy='auto'
        self.matte_edge=512
        self.reader=''
        self.prefetch_peak=0
        self.decoded_frames=self.reused_frames=self.layers_drawn=0
        self.composed_frames=0
        self.proxy_count = 0
        self.project = project
        self.start = start
        self.end = project.duration_frames
        self.fps = project.fps
        self.offset = sample_boundary(start, project.fps)
        self.samples = sample_boundary(self.end, project.fps) - self.offset
        self.gpu = gpu
        # Trade the smaller matte preview surface for extra headroom during
        # bursts of compulsory re-segmentation. Bound queued RGBA and PCM to 96 MiB.
        if hasattr(project,'clips'):
            width,height,_ = _geometry(project,quality)
        else:
            width,height = 640,360
        self.canvas=(width,height)
        budget = max(1,96*1024**2 // (width*height*4+4*(int(RATE/self.fps)+1)))
        self.queue = Queue(maxsize=min(budget,max(12,round(9*float(self.fps)))))
        self.cancel = Event()
        self.done = Event()
        self.error = None
        self.audio = None
        self.played_samples = 0
        self.discarded = 0
        self.last_queued_clock = 0
        self.repositions = 0
        self.last_seek_clock = None
        self._seek_streak = 0
        self.worst_read_ms = self.worst_render_ms = self.worst_put_ms = 0.
        self.invalidated = Event()
        self.source_proofs = ()
        self.proxy_proofs = ()
        self._watcher = None
        self.produced = 0
        self.matte_provider = ''
        self.matting = any(e.enabled and e.kind=='portrait_cutout' and e.amount
                           for c in (*getattr(project,'clips',()),*getattr(project,'effect_clips',()))
                           for e in c.effects)
        self.started_at = monotonic()
        self.last_progress = self.started_at

    def invalidate(self):
        self.invalidated.set()
        self.error = 'Source changed'
        self.cancel.set()

    def _check_sources(self, *, force=False):
        try:
            for path,token in self.source_proofs+self.proxy_proofs:
                if self.cancel.is_set() and not force:
                    return
                if proxy._source_identity(path)!=token:
                    raise ValueError('Changed media')
        except (ValueError,OSError,RuntimeError):
            self.invalidate()

    def enable_source_watch(self):
        """Watch through queue drain. No disk I/O on the Qt owner thread."""
        if self._watcher is not None:
            return
        def monitor():
            while not self.cancel.wait(.65):
                self._check_sources()
        self._watcher = Thread(target=monitor,name='cutcat-live-source',daemon=True)
        self._watcher.start()

    def fail(self,error):
        """Classify stale input before Qt can retry a failed render."""
        from .uhd_reader import OriginalChanged
        if isinstance(error,OriginalChanged):
            self.invalidate()
        elif not self.cancel.is_set():
            try:
                if not isinstance(error,MemoryError):
                    self._check_sources(force=True)
                if not self.invalidated.is_set():
                    self.error = type(error).__name__
            finally:
                self.cancel.set()

    def run(self):
        try:
            self._produce()
        except Exception as error:
            self.fail(error)
        finally:
            self.done.set()

    def expired(self,frame,stop):
        if self.audio is not None and self.start<frame<self.end-1 and stop<=self.played_samples:
            # A busy decoder can be just past every deadline for many
            # consecutive frames. Keep moving while the picture is still
            # useful, but never spend time drawing a large stale backlog.
            stale=self.played_samples-stop
            quiet=self.played_samples-self.last_queued_clock
            if quiet>=RATE*.075 and stale<=RATE*.055:
                return False
            # At the pipe bandwidth limit, alternate fresh pictures and
            # catch-up reads instead of dropping every single frame.
            if self.reader in ('ffmpeg','qtav') and quiet>=RATE*.115 and stale<=RATE*.145:
                return False
            self.discarded+=1
            self.last_progress=monotonic()
            return True
        return False

    def _send(self,packet):
        began=monotonic()
        while not self.cancel.is_set():
            try:
                self.queue.put(packet,timeout=.03)
                # A transfer completed after a long driver stall. The UI
                # discards grossly overdue pictures, so this packet must not
                # restart the recovery clock and delay seeking back to audio.
                overdue = (self.native_decode and self.audio is not None
                           and self.start < packet.frame < self.end-1
                           and self.played_samples - packet.stop > RATE//4)
                if not overdue:
                    self.last_queued_clock=max(self.played_samples,packet.stop)
                    self._seek_streak=0
                self.worst_put_ms=max(self.worst_put_ms,(monotonic()-began)*1000)
                self.produced+=1
                self.gpu.playback_frames+=1
                self.last_progress=monotonic()
                return
            except Full:
                pass

    def _paint(self,graph,frame,layers,pictures):
        began=monotonic()
        image=graph.render(frame,layers,pictures)
        self.worst_render_ms=max(self.worst_render_ms,(monotonic()-began)*1000)
        self.composed_frames+=1
        self.layers_drawn+=len(layers)
        if graph.portrait is not None:
            self.matte_provider=getattr(graph.portrait,'provider','')
        return image

    def _catch_up(self, frame, right, audio, *, lead=1.):
        """Jump over a sustained backlog, preserving the audio sample grid.

        Never jump on ordinary jitter. The reader can seek only within the
        same set of source layers. Each new audio window still verifies its
        dependencies and publishes every sample, even across a video seek.
        """
        if self.audio is None or not self.played_samples or frame==self.start:
            return frame
        played = int((self.offset+self.played_samples)*self.fps/RATE)
        lag = played-frame
        # A fresh FFmpeg pipe needs to open the file and decode the GOP.
        # Re-seeking on every late first frame can starve video indefinitely.
        native = self.native_decode
        # An in-process decoder already holds the next source sample.
        # A seek can cost an entire GOP, so let it read through short gaps.
        threshold = 1.1 if native else .31
        if self.reader=='qtav' and self.played_samples-self.last_queued_clock>=RATE*.32:
            # Seek inside the existing codec rather than waiting for a
            # backlog or paying the external-process restart allowance.
            # If the previous short-lead seek still could not deliver a
            # timely frame (e.g. long 4K GOP), widen the lead progressively
            # so recovery lands ahead of audio instead of thrashing.
            threshold=.15
            lead=.12 if self._seek_streak==0 else min(1.5,.42*self._seek_streak)
        elif self.reader=='ffmpeg' and self.played_samples-self.last_queued_clock>=RATE*.6:
            # Serially carrying every obsolete 4K picture over IPC can leave
            # the decoder a fraction of a second behind for many seconds.
            # Pay for a new GOP only after a sustained presentation outage.
            threshold=.17
            lead=.72
        if lag < max(3,round(threshold*float(self.fps))):
            return frame
        limit = min(right,self.end-1)
        if self.last_seek_clock is not None and played<limit:
            elapsed = (self.played_samples-self.last_seek_clock)/RATE
            cooldown = min(4.,1.5+.75*self._seek_streak) if (native and self.reader!='ffmpeg') else 3.
            if elapsed < cooldown or (elapsed<6 and lag<1.65*float(self.fps)):
                return frame
        target = min(limit,played+round(lead*float(self.fps)))
        if target<right:
            self.last_seek_clock=self.played_samples
            self._seek_streak+=1
        if target <= frame:
            return frame
        cursor = frame
        while cursor < target:
            if self.cancel.is_set():
                raise InterruptedError('Preview cancelled')
            audio.advance(cursor)
            stop = min(target,getattr(audio,'stop',target))
            length = sample_boundary(stop,self.fps)-sample_boundary(cursor,self.fps)
            audio.read(length*BYTES_PER_SAMPLE)
            cursor = stop
        self.discarded += target-frame
        self.repositions += 1
        self.last_progress = monotonic()
        return target

    def _open_original_reader(self, module, *, external):
        # On the 780M, transferring two decoded UHD pictures back from
        # D3D11 competes with full-canvas composition and readback. Limit
        # software preference to the workload measured on this adapter.
        cpu=self.decoder_policy=='software'
        if (self.decoder_policy=='auto' and self.canvas[0]*self.canvas[1]>=3840*2160
                and 'radeon 780m' in str(getattr(self.gpu,'renderer','')).lower()):
            import os
            media={m.id:m for m in self.project.media}
            dual=any(len(layers)==2 and all(media[c.media_id].width*media[c.media_id].height>=3840*2160
                                           for c in layers) for _,_,layers in spans(self.project,self.start))
            if external:
                cpu=dual
            elif (dual and module is qtav_reader and self.quality=='native' and self.viewport is None
                  and self.fps==60 and (os.cpu_count() or 1)>=12):
                cpu=all(0 < media[c.media_id].fps_num <= 30*media[c.media_id].fps_den
                        for c in self.project.clips if self.project.is_video_track(c.track) and c.end>self.start)
        if cpu:
            return module.UHDReader(self.project,self.cancel,backend='software')
        # Hardware preference keeps verified software fallback on driver failure.
        return module.UHDReader(self.project,self.cancel)

    def _warm_targets(self, cuts, index):
        """Schedule the two nearest new camera clips independently.

        Opening the next span alone misses a second track cut a few frames
        later. Existing visible layers are retained by the reader. Two new
        camera clocks fit beside them within its four-decoder limit.
        """
        left,right,_=cuts[index]
        horizon=max(1,round(2.6*float(self.fps)))
        plan={}
        queued=0
        for at,_,upcoming in cuts[index+1:]:
            due=max(left,at-horizon)
            if due>=right or queued>=2:
                break
            fresh=[c for c in upcoming if c.start==at][:2-queued]
            if fresh:
                plan.setdefault(due,[]).append((at,fresh))
                queued+=len(fresh)
        return plan

    def _native_frames(self,reader,graph,audio,cuts):
        # Keep the unscaled canvas through compositing. Optional fitting happens
        # inside GL *after* the last full-resolution layer has been drawn.
        if graph.viewport is not None:
            width,height=graph.viewport
            bytes_per_frame=width*height*4 + 4*(int(RATE/self.fps)+1)
            with self.queue.mutex:
                self.queue.maxsize=max(1,min(round(2*float(self.fps)),96*1024**2//bytes_per_frame))
        from collections import deque
        from .gpu_readback import Pending
        pack=getattr(self.gpu.device,'pack',None)
        from os import getenv
        if (graph.portrait_size and self.audio is not None and self.reader=='qtav'
                and getenv('CUTCAT_PORTRAIT_PIPELINE')!='0'):
            graph._field_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='cutcat-skin')
        graph.defer=(pack is not None and self.audio is not None and
                     graph.viewport is None and self.canvas[0]*self.canvas[1]>=1920*1080
                     and not (graph.portrait or graph.has_track_effects or graph.stickers))
        prepared=deque()
        outstanding=deque()
        def present(at,active,data,pcm,start,stop):
            pixels=self._paint(graph,at,active,data)
            packet=Packet(at,pixels,pcm,start,stop)
            if isinstance(pixels,Pending):
                outstanding.append(packet)
                if len(outstanding)>=3:
                    deliver()
            else:
                while outstanding:
                    deliver()
                self._send(packet)
        def deliver():
            packet=outstanding.popleft()
            image=pack.take(packet.pixels)
            self._send(replace(packet,pixels=image))
        for index,(left,right,layers) in enumerate(cuts):
            if self.cancel.is_set():
                return
            audio.advance(left)
            frame=left
            if left>self.start:
                frame=self._catch_up(left,right,audio,lead=.36)
                if frame==right:
                    self._check_sources()
                    continue
            reader.prepare(frame,layers)
            plan=self._warm_targets(cuts,index) if self.reader in ('ffmpeg','qtav') and not hasattr(reader,'peak_bytes') else {}
            graph.warm(layers)
            checked_entry=left>self.start
            while frame<right:
                if self.cancel.is_set():
                    return
                if checked_entry:
                    checked_entry=False
                else:
                    frame=self._catch_up(frame,right,audio,lead=.36)
                first=sample_boundary(frame,self.fps)-self.offset
                if frame==right:
                    self._check_sources()
                    break
                stop=sample_boundary(frame+1,self.fps)-self.offset
                audio.advance(frame)
                count=(stop-first)*BYTES_PER_SAMPLE
                pcm=audio.read(count)
                if self.audio is None and len(pcm)!=count:
                    raise ValueError('Incomplete live audio')
                began=monotonic()
                planes=reader.read(frame,layers)
                self.worst_read_ms=max(self.worst_read_ms,(monotonic()-began)*1000)
                self.decoder=reader.backend
                self.prefetch_peak=getattr(reader,'peak_bytes',0)
                self.decoded_frames=reader.decoded_frames
                self.reused_frames=reader.reused_frames
                if len(planes)!=len(layers):
                    raise ValueError('Missing native layer')
                if plan and frame>=next(iter(plan)):
                    for due in tuple(plan):
                        if frame>=due:
                            for at,fresh in plan.pop(due):
                                reader.prepare(at,fresh)
                                graph.warm(fresh)
                if index+1<len(cuts) and frame==max(left,right-max(1,int(self.fps))):
                    next_start,_,upcoming=cuts[index+1]
                    if self.reader!='ffmpeg':
                        reader.prepare(next_start,upcoming)
                    graph.warm(upcoming)
                if frame==right-1 and (self._watcher is None or right==self.end):
                    self._check_sources()
                if not self.expired(frame,stop):
                    if graph._field_pool is not None:
                        graph.prepare_corrections(frame,layers,planes)
                        prepared.append((frame,layers,planes,pcm,first,stop))
                        if len(prepared)==2:
                            present(*prepared.popleft())
                    else:
                        present(frame,layers,planes,pcm,first,stop)
                elif prepared:
                    present(*prepared.popleft())
                elif outstanding:
                    deliver()
                frame+=1
            # Drain even when the audio clock jumped to the next cut.
            if prepared and not self.cancel.is_set():
                present(*prepared.popleft())
        while outstanding and not self.cancel.is_set():
            deliver()

    def _produce(self):
        project, gpu = self.project, self.gpu
        project.validate()
        if not gpu.ensure_device() or not supports(project, self.start):
            raise ValueError('Unsupported playback graph')
        guard = proxy._guard(self.cancel, 45)
        deps = proxy._identities(project, 0, self.end)
        paths = {item.id:item.path for item in project.media}
        assets = {c.grade.lut_path for c in project.clips if c.grade.enabled
                  and c.grade.lut_path and c.grade.lut_strength and c.end>self.start}
        assets.update(o.asset_path for o in project.overlays if o.enabled and o.end>self.start)
        self.source_proofs = (tuple((paths[key],proof) for key,proof in deps)
                              + tuple((path,proxy._source_identity(path)) for path in assets))
        geometry = _geometry(project,self.quality)
        w,h,spatial = geometry
        verify_generated_sources(project,guard)
        if project.video_transitions:
            from .live_transition import verify_sources
            verify_sources(project,guard)
        self.last_progress = monotonic()
        graph = LiveGraph(project,gpu,w,h,self.cancel)
        readers = _Readers(self,geometry)
        native = None
        try:
            from pathlib import Path
            # Explicit original mode ignores proxies. Automatic mode defers
            # to the normal Media Bin selector if proxies may exist.
            videos={c.media_id for c in project.clips if project.is_video_track(c.track)}
            mixed=any(m.id in videos and Fraction(m.fps_num,m.fps_den)!=project.fps
                      for m in project.media)
            use_originals = self.quality=='native' or (
                self.quality=='auto' and (mixed or self.proxy_root is None or
                not (Path(self.proxy_root)/'registry.json').is_file()))
            if use_originals and graph.direct_planes():
                from . import uhd_reader, uhd_pipe
                # Do not transport two uncompressed 4K pipes to produce a
                # small automatic preview. Keep the fitted FFmpeg fallback.
                if all(len(layers)<=2 for _,_,layers in spans(project,self.start)):
                    # Keep the automatic, fitted preview path for the original
                    # mixed-effects transport. Native and mixed clocks can use
                    # Qt's in-process FFmpeg without shipping a second runtime.
                    choices=[]
                    if self.quality=='native' or mixed:
                        choices.append(('qtav',qtav_reader))
                    choices.append(('pyav',uhd_reader))
                    for name,module in choices:
                        try:
                            if module.supports(project):
                                native=self._open_original_reader(module,external=False)
                                self.reader=name
                                break
                        except (ImportError,OSError,RuntimeError,ValueError):
                            if self.cancel.is_set():
                                raise
                    if (native is None and (self.quality=='native' or mixed)
                            and uhd_pipe.supports(project)):
                        native=self._open_original_reader(uhd_pipe,external=True)
                        self.reader='ffmpeg'
                if native is not None:
                    self.proxy_root=None
                    self.native_decode=graph.native_layers=True
                    graph.prepare_portraits()
                    if graph.caption is not None:
                        from . import gpu_titles
                        if gpu_titles.supports(project):
                            graph.caption.close()
                            graph.caption=gpu_titles.TitleStage(project,w,h,self.cancel)
                            graph.gpu_titles=True
                    if not (graph.stickers or graph.has_track_effects or
                            (graph.caption and not graph.gpu_titles)):
                        graph.viewport=self.viewport
            with _soundtrack(self,deps,spatial,guard) as audio:
                if self.matting and graph.portrait is not None:
                    graph.portrait.matte_edge=self.matte_edge
                    graph.portrait.continuous=self.audio is not None
                    graph.portrait.prepare(self.cancel)
                first = 0
                cuts = tuple(spans(project,self.start))
                if native is not None:
                    import os
                    if (self.quality=='native' and self.audio is not None and self.reader in ('qtav','pyav')
                            and os.environ.get('CUTCAT_DISABLE_UHD_PREFETCH')!='1'
                            and all(m.width*m.height<=4096*2160 for m in project.media if m.has_video)):
                        from .uhd_prefetch import Prefetch
                        native=Prefetch(native,project,cuts,self.cancel)
                    self._native_frames(native,graph,audio,cuts)
                    return
                for cut_index,(left,right,layers) in enumerate(cuts):
                    if self.cancel.is_set():
                        return
                    audio.advance(left)
                    # A replacement may coexist with a preheated next cut.
                    active=readers
                    while left<right:
                        if self.cancel.is_set():
                            return
                        try:
                            ready = active.ready(left)
                            with active.open((left+len(ready),right,layers),audio) as (video,indices,stride,count_inputs):
                                graph.warm(layers)
                                self.last_progress = monotonic()
                                next_check=0.
                                for frame in range(left,right):
                                    if self.cancel.is_set():
                                        return
                                    readers.handoff(frame,audio)
                                    target=readers.catch_up(frame,right,audio)
                                    if target>frame:
                                        raise _Reposition(target)
                                    began=monotonic()
                                    try:
                                        raw=(ready.popleft() if ready else
                                             readers.read_frame(video,stride,frame,right,audio))
                                    finally:
                                        read_elapsed=monotonic()-began
                                        self.worst_read_ms=max(self.worst_read_ms,read_elapsed*1000)
                                    stop = sample_boundary(frame+1,self.fps)-self.offset
                                    count = (stop-first)*BYTES_PER_SAMPLE
                                    audio.advance(frame)
                                    pcm = audio.read(count)
                                    if len(raw)!=stride or (self.audio is None and len(pcm)!=count):
                                        raise ValueError('Incomplete picture or PCM block')
                                    if cut_index+1<len(cuts) and right-frame<=max(2,int(self.fps)):
                                        if readers.pending is None:
                                            readers.prepare(cuts[cut_index+1],audio)
                                        if frame==max(left,right-15):
                                            graph.warm(cuts[cut_index+1][2])
                                    if frame==right-1 or (self._watcher is None and monotonic()>=next_check):
                                        self._check_sources()
                                        if self.cancel.is_set():
                                            return
                                        next_check=monotonic()+.75
                                    # If decoding fell behind the device, do not spend
                                    # more time shading already expired pictures.
                                    if not readers.usable(right,stop) and self.expired(frame,stop):
                                        first=stop
                                        continue
                                    stack = np.frombuffer(raw,np.uint8).reshape(count_inputs,h,w,4)
                                    pixels=self._paint(graph,frame,layers,[stack[i] for i in indices])
                                    self._send(Packet(frame,pixels,pcm,first,stop))
                                    first=stop
                                    readers.observe_read(frame,right,layers,read_elapsed,audio)
                            break
                        except _Reposition as seek:
                            left=seek.target
                            first=sample_boundary(left,self.fps)-self.offset
                            self._check_sources()
                            if seek.prepared:
                                active=readers
                            else:
                                readers._retire()
                                active=_Readers(self,geometry)
        finally:
            try:
                readers.close()
            finally:
                try:
                    if native is not None:
                        native.close()
                finally:
                    graph.close()
