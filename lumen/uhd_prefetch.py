"""Bounded, frame-addressed read-ahead for the two original-picture readers.

Only the producer calls into the decoder. The consumer owns the GL context
and revalidates the original paths at delivery, even for repeated frames.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, replace
from threading import Condition, Event, Thread
from time import monotonic

from .uhd_reader import OriginalChanged, UHDReader as _NativeReader, _original, sample_clock, repeats_next


MAX_BYTES = 128 * 1024 * 1024


class _Signal:
    """Interrupt one transport generation without cancelling the whole edit."""

    def __init__(self, parent):
        self.parent = parent
        self.stop = Event()

    def is_set(self):
        return self.stop.is_set() or self.parent.is_set()

    def wait(self, timeout=None):
        limit = None if timeout is None else monotonic() + timeout
        while not self.is_set():
            remaining = .025 if limit is None else min(.025, limit-monotonic())
            if remaining <= 0:
                return False
            self.stop.wait(remaining)
        return True


def _allocations(picture):
    """Account for decoder row padding and repeated references to each plane."""
    data = picture.pixels
    for plane in data if isinstance(data, tuple) else (data,):
        owner = getattr(plane, 'base', None)
        if owner is None:
            owner = plane
        size = max(plane.nbytes, getattr(owner, 'buffer_size', 0), getattr(owner, 'nbytes', 0))
        yield id(owner), size


@dataclass(frozen=True)
class _Entry:
    frame: int
    pictures: tuple
    proofs: tuple
    allocations: dict
    backend: str
    decoded: int
    reused: int


class Prefetch:
    """A single serial transport worker and a bounded queue of original frames."""

    def __init__(self, reader, project, cuts, cancel):
        self._project = project
        self._media = {m.id:m for m in project.media}
        self._cuts = tuple((lo,hi,tuple(layers)) for lo,hi,layers in cuts)
        if (not self._cuts or any(lo < 0 or hi <= lo or (i and self._cuts[i-1][1] != lo)
                                  for i,(lo,hi,_) in enumerate(self._cuts))):
            raise ValueError('Invalid original picture spans')
        self._points = tuple(cut[0] for cut in self._cuts)
        self._staged = bool(getattr(reader, 'staged_warmup', False))
        self._fresh = tuple(tuple(c for c in layers if c.start==at)
                            for at,_,layers in self._cuts)
        rate = float(project.fps)
        self._header_lead = max(3,round(2.1*rate))
        self._picture_lead = max(2,round(.7*rate)) if self._staged else max(2,int(project.fps))
        self._repeat = tuple(self._repeat_phase(layers) for _,_,layers in self._cuts)
        self._end = self._cuts[-1][1]
        self._cv = Condition()
        self._cancel = cancel
        self._signal = _Signal(cancel)
        # A seekable in-process reader can keep its validated devices and
        # discard the old result by generation. A blocked pipe must be killed.
        self._transport = _Signal(cancel) if getattr(reader,'seek_in_place',False) else None
        self._next = self._points[0]
        self._cursor = self._next
        self._ticket = 0
        self._closed = False
        self._error = self._close_error = None
        self._queue = deque()
        self._refs = {}
        self._sizes = {}
        self._proofs = {}
        self._bytes = self.peak_bytes = 0
        # Silence and long holds must not permit unbounded metadata queues.
        self._limit = max(4, min(120, round(2*float(project.fps))))
        self.backend = ''
        self.decoded_frames = self.reused_frames = 0
        self._worker = Thread(target=self._run, args=(reader,), name='cutcat-uhd-prefetch', daemon=True)
        self._worker.start()

    def _section(self, frame, layers=None):
        if type(frame) is not int or not self._points[0] <= frame < self._end:
            raise ValueError('Original picture request outside the playback range')
        i = bisect_right(self._points,frame)-1
        if layers is not None and tuple(layers) != self._cuts[i][2]:
            raise ValueError('Original picture request does not match the active layers')
        return i

    def _repeat_phase(self, layers):
        # Only the raw source repeats. Masks, motion and titles are still
        # evaluated by the consumer on both exact project timestamps.
        return tuple(sample_clock(clip,self._media[clip.media_id],self._project.fps) for clip in layers)

    def _check(self):
        if self._closed or self._cancel.is_set():
            raise InterruptedError('Original picture transport cancelled')
        if self._error is not None:
            raise self._error

    def _drop(self):
        item = self._queue.popleft()
        for key,size in item.allocations.items():
            self._refs[key] -= 1
            if not self._refs[key]:
                del self._refs[key]
                self._bytes -= size
        return item

    def _clear(self):
        self._queue.clear()
        self._refs.clear()
        self._bytes = 0

    def _size(self, media):
        # Before the first decode, reserve 16-bit storage for all YUV samples.
        return self._sizes.get(media.path, media.width*media.height*3)

    def _reservation(self, reader, layers):
        """Include in-flight reads and each codec's single lookahead picture."""
        sources = {}
        for clip in layers:
            media = self._media[clip.media_id]
            phase = clip.timing.source_in - clip.start*clip.speed
            sources[(media.path, phase, clip.speed)] = self._size(media)
        need = sum(sources.values())
        if isinstance(reader, _NativeReader):
            need *= 2
            paths = {key[0] for key in sources}
            for lane in reader._lanes.values():
                if lane.pending is not None and lane.media.path not in paths:
                    need += self._size(lane.media)
        return need

    def _pending(self, reader):
        if not isinstance(reader, _NativeReader):
            return 0
        return sum(self._size(lane.media) for lane in reader._lanes.values() if lane.pending is not None)

    def _usage(self, pending):
        if self._bytes + pending > MAX_BYTES:
            raise ValueError('Original picture prefetch exceeded its memory budget')
        self.peak_bytes = max(self.peak_bytes,self._bytes+pending)

    def _put(self, item, pending):
        for key,size in item.allocations.items():
            if key not in self._refs:
                self._bytes += size
            self._refs[key] = self._refs.get(key,0)+1
        self._usage(pending)
        self._queue.append(item)
        self._cursor += 1
        self._cv.notify_all()

    def _read(self, reader, frame, layers, base):
        paths = tuple(dict.fromkeys(self._media[c.media_id].path for c in layers))
        for path in paths:
            # prepare() just pinned the original on this same worker. Retain
            # that exact identity, including across seeks, rather than opening
            # the file twice to produce interchangeable snapshots.
            pinned = getattr(reader, '_proofs', {}).get(path)
            if path not in self._proofs:
                self._proofs[path] = pinned if pinned is not None else _original(path)
            elif pinned is not None and pinned != self._proofs[path]:
                raise OriginalChanged('Native media changed during playback')
        pictures = tuple(reader.read(frame,layers))
        if len(pictures) != len(layers):
            raise ValueError('Native reader returned an incomplete layer set')
        allocations = {}
        for clip,picture in zip(layers,pictures):
            media = self._media[clip.media_id]
            sizes = dict(_allocations(picture))
            allocations.update(sizes)
            self._sizes[media.path] = sum(sizes.values())
        return _Entry(frame,pictures,tuple((p,self._proofs[p]) for p in paths),allocations,
                      reader.backend,base[0]+reader.decoded_frames,base[1]+reader.reused_frames)

    def _preopen(self, reader, i, frame, opened):
        """Stage headers only. The pixel queue and four-lane cap stay fixed.

        A second hard cut may be just one timeline frame after the first.
        Stagger those opens and avoid repeatedly touching an ongoing layer.
        """
        used = 0
        for n in (i+1,i+2):
            if n>=len(self._cuts):
                break
            start = self._points[n]
            wanted = self._fresh[n]
            if (start-frame > self._header_lead or used+len(wanted)>2
                    or (n==i+2 and (start-self._points[i+1]>self._picture_lead
                                    or start-frame > self._header_lead-self._picture_lead))):
                break
            used += len(wanted)
            if n not in opened:
                if wanted:
                    reader.prepare_headers(start,wanted)
                opened.add(n)

    def _run(self, reader):
        signal = None
        base = (0,0)
        prepared = set()
        opened = set()
        try:
            while True:
                with self._cv:
                    while not self._closed and not self._cancel.is_set():
                        if self._signal is not signal:
                            break
                        if self._cursor < self._end and len(self._queue) < self._limit:
                            frame = self._cursor
                            i = self._section(frame)
                            left,right,layers = self._cuts[i]
                            budget = self._reservation(reader,layers)
                            warm = False
                            if (i+1<len(self._cuts) and i+1 not in prepared
                                    and right-frame<=self._picture_lead):
                                upcoming = self._cuts[i+1]
                                fresh = self._fresh[i+1] if self._staged else upcoming[2]
                                extra = sum(self._size(self._media[c.media_id]) for c in fresh)
                                # Leave space for the upcoming first samples
                                # before advancing a full queue. Otherwise a
                                # full 4K FIFO could defer all warmups to cuts.
                                if budget+extra <= MAX_BYTES:
                                    budget += extra
                                    warm = True
                            if self._bytes + budget <= MAX_BYTES:
                                break
                            if not self._queue:
                                raise ValueError('Original pictures are too large for prefetch')
                        self._cv.wait(.025)
                    if self._closed or self._cancel.is_set():
                        break
                    generation = self._signal
                if signal is not generation:
                    if signal is not None and self._transport is None and isinstance(reader, _NativeReader):
                        # Pending FFmpeg pipes or codec futures may have been
                        # interrupted. Reopen only on a real discontinuity.
                        base = (base[0]+reader.decoded_frames,base[1]+reader.reused_frames)
                        old,reader = reader,None
                        old.close()
                        reader = type(old)(self._project,generation,backend=old.requested)
                    signal = generation
                    reader.cancel = self._transport or generation
                    prepared.clear()
                    opened.clear()
                    continue
                try:
                    if i not in prepared:
                        reader.prepare(frame,layers)
                        prepared.add(i)
                    item = self._read(reader,frame,layers,base)
                    with self._cv:
                        if signal is self._signal and not signal.is_set():
                            pending = self._pending(reader)
                            self._put(item,pending)
                            if (isinstance(reader, _NativeReader) and self._repeat[i]
                                    and all(repeats_next(clock,frame) for clock in self._repeat[i])
                                    and frame+1 < right and len(self._queue) < self._limit):
                                # Avoid another worker request, allocation scan
                                # and source check for data that was not read
                                # again. Each handoff still verifies the file.
                                self._put(replace(item,frame=frame+1,reused=item.reused+len(layers)),pending)
                                base = base[0], base[1]+len(layers)
                        del item
                    if self._staged and right-frame<=self._header_lead and not signal.is_set():
                        self._preopen(reader,i,frame,opened)
                    if warm and not signal.is_set():
                        if fresh:
                            reader.prepare(upcoming[0],fresh)
                        prepared.add(i+1)
                        with self._cv:
                            if not signal.is_set():
                                self._usage(self._pending(reader))
                except OriginalChanged:
                    raise
                except Exception:
                    if signal.is_set():
                        continue
                    raise
        except BaseException as exc:
            with self._cv:
                self._error = exc.with_traceback(None)
                self._clear()
                self._cv.notify_all()
        finally:
            if reader is not None:
                try:
                    reader.close()
                except BaseException as exc:
                    with self._cv:
                        self._close_error = exc
                        if self._error is None:
                            self._error = exc
            with self._cv:
                self._clear()
                self._cv.notify_all()

    def prepare(self, frame, layers):
        self._section(frame,layers)
        with self._cv:
            self._check()
            # A future cut is a hint, never an instruction to seek past
            # pictures still needed by this transport.
            self._cv.notify_all()

    def read(self, frame, layers):
        self._section(frame,layers)
        with self._cv:
            self._check()
            self._ticket += 1
            ticket = self._ticket
            self._cv.notify_all()
            if frame != self._next:
                if self._next < frame <= self._cursor:
                    # Clock catch-up within buffered frames. Preserve all
                    # later work, but never return an earlier picture.
                    while self._queue and self._queue[0].frame < frame:
                        self._drop()
                else:
                    self._signal.stop.set()
                    self._signal = _Signal(self._cancel)
                    self._cursor = frame
                    self._clear()
                self._next = frame
                self._cv.notify_all()
            while not self._queue:
                self._check()
                if ticket != self._ticket:
                    raise InterruptedError('Original picture request superseded')
                self._cv.wait(.025)
            self._check()
            if ticket != self._ticket:
                raise InterruptedError('Original picture request superseded')
            if self._queue[0].frame != frame:
                raise ValueError('Original picture queue lost its timeline position')
            item = self._drop()
            self._next = frame+1
            self._cv.notify_all()
        try:
            for path,identity in item.proofs:
                _original(path, identity, phase='before presentation')
        except OriginalChanged as exc:
            try:
                self.close()
            except Exception as cleanup:
                raise exc from cleanup
            raise
        with self._cv:
            self._check()
            if ticket != self._ticket:
                raise InterruptedError('Original picture request superseded')
            self.backend = item.backend
            self.decoded_frames = item.decoded
            self.reused_frames = item.reused
        return item.pictures

    def close(self):
        with self._cv:
            if self._closed:
                return
            self._closed = True
            if self._transport is not None:
                self._transport.stop.set()
            self._signal.stop.set()
            self._clear()
            self._cv.notify_all()
        self._worker.join()
        if self._close_error is not None:
            raise self._close_error
