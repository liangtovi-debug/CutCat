"""A bounded stereo lane, independent of render cadence.

The audio source is still the validated project mix. Decoders send whole
sample blocks in timeline order. A temporary picture shortage must never
prevent feeding QAudioSink, or require replaying PCM that was already heard.
"""
from __future__ import annotations

from collections import deque
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter

BLOCK = 3840                         # 20 ms at 48 kHz, stereo s16
RESERVE = 6 * 48000                  # device samples, reset immediately on seek
_LIMIT = 32 * 48000 * 4              # backpressure includes two range lookaheads


class AudioLane:
    def __init__(self, stream):
        self.stream = stream
        self.blocks = Queue(maxsize=_LIMIT // BLOCK)
        self.published = 0
        self.finished = Event()
        self.pending = None
        self.meters = deque()
        self.last_progress = perf_counter()
        self._thread = None

    def publish(self, first, pcm):
        if first != self.published or len(pcm) % 4 or first+len(pcm)//4>self.stream.samples:
            raise ValueError('Discontinuous PCM')
        for i in range(0,len(pcm),BLOCK):
            data=pcm[i:i+BLOCK]
            while not self.stream.cancel.is_set():
                try:
                    self.blocks.put((self.published,data),timeout=.03)
                except Full:
                    continue
                self.published+=len(data)//4
                self.last_progress=perf_counter()
                break
            else:
                raise InterruptedError('Live audio canceled')
        if self.published==self.stream.samples:
            self.finished.set()

    def start_reader(self, source):
        """Run the stateful full-length mix once, including its audio history."""
        def read():
            try:
                while self.published<self.stream.samples and not self.stream.cancel.is_set():
                    n=min(12*BLOCK,(self.stream.samples-self.published)*4)
                    pcm=source.read(n)
                    if len(pcm)!=n:
                        raise ValueError('Short audio read')
                    self.publish(self.published,pcm)
            except Exception as exc:
                self.stream.fail(exc)
        self._thread=Thread(target=read,name='cutcat-mix-feed',daemon=True)
        self._thread.start()

    def join(self):
        if self._thread is not None:
            self._thread.join()

    def prime(self):
        return self.published >= min(self.stream.samples,48000)

    def write(self, io, room, sent):
        """GUI thread. Debit partial writes exactly and retain meter timing."""
        while room>=4:
            if self.pending is None:
                try:
                    first,pcm=self.blocks.get_nowait()
                except Empty:
                    break
                if first*4!=sent:
                    raise ValueError('Discontinuous PCM')
                self.meters.append((first,pcm))
                self.pending=memoryview(pcm)
            size=min(room-room%4,len(self.pending))
            n=io.write(bytes(self.pending[:size]))
            if not 0<=n<=size or n%4:
                raise RuntimeError('PCM write failed')
            if not n:
                break
            room-=n
            sent+=n
            self.pending=self.pending[n:] if n<len(self.pending) else None
        return sent

    def meter(self, clock, callback):
        while self.meters and self.meters[0][0]<=clock:
            _,pcm=self.meters.popleft()
            if callback is not None:
                callback(pcm)
