"""CPU-only checks for delayed sink notifications and failed transport startup."""
from fractions import Fraction
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtMultimedia import QAudio

from lumen import live_stream as live, ui_live_playback as ui, ui_quick_monitor as quick
from lumen.timing import sample_boundary


class Sink:
    """IdleState may outlive the empty buffer that caused it."""
    def __init__(self, *args):
        self.sent = self.consumed = 0
        self.reset_called = False

    def setVolume(self, value): self.volume = value
    def setBufferSize(self, size): self.size = size
    def bufferSize(self): return self.size
    def bytesFree(self): return self.size - 4*(self.sent-self.consumed)
    def start(self): return self
    def state(self): return QAudio.State.IdleState
    def error(self): return QAudio.Error.NoError
    def reset(self): self.reset_called = True
    def deleteLater(self): pass

    def write(self, data):
        self.sent += len(data)//4
        return len(data)


def stage(monkeypatch, frames=1):
    clock = [1.]
    monkeypatch.setattr(ui, 'QAudioSink', Sink)
    monkeypatch.setattr(ui, 'monotonic', lambda: clock[0])
    project = SimpleNamespace(fps=Fraction(30000, 1001), duration_frames=frames)
    s = live.Stream(project, 0, None)
    s.queue = Queue()
    window = SimpleNamespace(audio=SimpleNamespace(isMuted=lambda: True, device=lambda: None),
        video=SimpleNamespace(set_proxy=lambda *a, **kw: None, isVisible=lambda: False),
        display_playhead=lambda f: None)
    output = ui.LiveOutput(SimpleNamespace(window=window, _push_scope_image=lambda img: None), s)
    pixels = np.zeros((8, 8, 4), np.uint8)
    for n in range(frames):
        s.queue.put(live.Packet(n, pixels, b'', sample_boundary(n,s.fps), sample_boundary(n+1,s.fps)))
    s.produced = frames
    return output, s, clock


def test_estimated_clock_at_eof_does_not_discard_device_tail(monkeypatch):
    out, s, now = stage(monkeypatch)
    s.audio.publish(0, bytes(s.samples*4))
    s.done.set()
    assert not out.tick()
    assert out.last_played == out.clock == 0
    assert out.sink.sent == s.samples
    now[0] += .1
    out.sink.consumed = s.samples-120
    assert not out.tick()
    assert out.clock == s.samples and out.last_played == s.samples-120
    assert not out.sink.reset_called
    out.sink.consumed = s.samples
    now[0] += .005
    assert out.tick() and out.last_played == s.samples
    out.close()


@pytest.mark.parametrize('tail, submitted, completes', [(58,True,True),(481,True,False),(58,False,False)])
def test_windows_idle_tail_needs_active_final_batch_and_stable_residual(monkeypatch,tail,submitted,completes):
    out,s,now=stage(monkeypatch)
    s.audio.publish(0,bytes(s.samples*4))
    s.done.set()
    assert not out.tick()
    out.sink.state=lambda:QAudio.State.ActiveState
    out.sink.processedUSecs=lambda:(s.samples if submitted else s.samples-200)*1_000_000//48000
    now[0]+=.05
    out.sink.consumed=s.samples-tail
    assert not out.tick()
    out.sink.state=lambda:QAudio.State.IdleState
    now[0]+=.02
    assert not out.tick()
    now[0]+=.04
    assert not out.tick()
    now[0]+=.05
    assert out.tick() is completes
    assert out.last_played==(s.samples if completes else s.samples-tail)
    out.close()


def test_idle_on_refill_does_not_count_new_samples_as_played(monkeypatch):
    out, s, now = stage(monkeypatch, 90)
    s.audio.publish(0, bytes(48000*4))
    assert not out.tick()
    out.sink.consumed = 48000
    now[0] += 1
    s.audio.publish(48000, bytes((s.samples-48000)*4))
    s.done.set()
    assert not out.tick()
    assert out.stats.samples == s.samples and out.last_played == 48000
    assert out.stats.device_underruns == 1 and out.stats.starvations == 0
    now[0] += .01
    assert not out.tick()
    assert out.last_played == 48000 and out.clock <= 48480
    assert out.stats.device_underruns == 1 and out.stats.min_audio_lead_ms == 0
    out.close()
    assert s.cancel.is_set() and s.queue.empty()


def test_finished_worker_with_missing_pcm_cannot_wait_forever(monkeypatch):
    out, s, _ = stage(monkeypatch)
    s.done.set()
    with pytest.raises(RuntimeError, match='Short playback'):
        out.tick()
    out.close()


def test_null_image_allocation_is_a_memory_failure(monkeypatch):
    out, s, _ = stage(monkeypatch)
    s.audio.publish(0, bytes(s.samples*4))
    class Invalid:
        Format = ui.QImage.Format
        def __init__(self, *args): pass
        def copy(self): return self
        def isNull(self): return True
    monkeypatch.setattr(ui, 'QImage', Invalid)
    with pytest.raises(MemoryError):
        out.tick()
    out.close()


class Monitor:
    _begin_stream = quick.QuickMonitor._begin_stream
    _start_stream = quick.QuickMonitor._start_stream
    _preview_memory_error = quick.QuickMonitor._preview_memory_error
    _stream_tick = quick.QuickMonitor._stream_tick
    _tick = quick.QuickMonitor._tick
    _fail = quick.QuickMonitor._fail
    stop = quick.QuickMonitor.stop

    def __init__(self):
        self.live = self.live_stats = self.work = self.ahead = self.handoff = self.scrub_gpu = None
        self.active = self.local = True
        self.closed = False
        self.generation = 0
        self.labels, self.running = [], []
        self.timer = SimpleNamespace(setTimerType=lambda v: None, setInterval=lambda v: None,
                                     stop=lambda: setattr(self, 'stopped', True))
        self.window = SimpleNamespace(
            video=SimpleNamespace(clear_proxy=lambda: None), workspace_settings=None,
            project=SimpleNamespace(fps=Fraction(30), duration_frames=30),
            play_button=SimpleNamespace(setText=lambda v: None),
            preview_label=SimpleNamespace(setText=self.labels.append),
            update_preview_play_button=lambda: None,
            _media_thumbnails=SimpleNamespace(set_transport_running=self.running.append))
        self.pool = SimpleNamespace(submit=lambda fn: None)

    def _retire_current(self, **kw): pass
    def _retire_local_cache(self): pass
    def _retire_warmed(self): pass


@pytest.mark.parametrize('point', ['copy', 'thumb', 'watch', 'submit', 'submit-memory', 'worker', 'fallback'])
def test_half_start_or_memory_failure_returns_to_idle(monkeypatch, point):
    monitor = Monitor()
    stream = live.Stream(monitor.window.project, 0, None)
    monkeypatch.setattr(quick.live_stream, 'Stream', lambda *a, **kw: stream)
    monkeypatch.setattr(quick, '_proxy_root', lambda settings: None)
    monkeypatch.setattr(quick, 'live_quality', lambda owner: '384')

    def fail(*args):
        if point == 'submit':
            raise RuntimeError('executor unavailable')
        raise MemoryError()

    def cache(value):
        monitor.running.append(value)
        if value and point == 'thumb':
            fail()

    monitor.window._media_thumbnails.set_transport_running = cache
    stream.enable_source_watch = fail if point == 'watch' else lambda: None
    if point == 'copy':
        monkeypatch.setattr(quick, 'deepcopy', fail)
    if point.startswith('submit'):
        monitor.pool.submit = fail
    if point == 'fallback':
        monitor._tick_once = fail
        monitor._tick()
    else:
        monitor._begin_stream(0)
        if point == 'worker':
            stream.error = 'MemoryError'
            monitor._stream_tick()
    assert monitor.live is None and not monitor.active
    assert monitor.pending is None and monitor.detached is None
    assert monitor.labels and monitor.labels[-1]
    if point not in ('copy','fallback'):
        assert monitor.running == [True, False] and stream.cancel.is_set()
    if point != 'submit':
        assert monitor.stopped
        assert 'memory' in monitor.labels[-1].lower()


def _native_stage(monkeypatch):
    out,s,now=stage(monkeypatch,180)
    s.native_decode=True
    s.reader='qtav'
    s.audio.publish(0,bytes(s.samples*4))
    packets=[s.queue.get_nowait() for _ in range(s.end)]
    s.produced=0
    seen=[]
    heads=[]
    out.window.video.set_proxy=lambda image,frame,**kw:seen.append(frame)
    out.window.display_playhead=heads.append
    def push(*indices):
        for frame in indices:
            s.queue.put_nowait(packets[frame])
            s.produced+=1
    return out,s,now,push,packets,seen,heads


def test_single_expired_native_transfer_does_not_rewind_after_long_gui_stall(monkeypatch):
    out,s,now,push,p,seen,heads=_native_stage(monkeypatch)
    try:
        push(0)
        assert not out.tick()
        assert seen==[0]
        # Mimic one completed GPU transfer after a 3.6s system stall.
        push(4)
        now[0]+=3.6
        out.sink.consumed=round(3.6*live.RATE)
        assert not out.tick()
        assert seen==[0] and out.monitor.last_frame==0
        assert out.stats.skipped==4 and out.next_frame==5
        assert s.played_samples==int(out.clock) and heads[-1]==out.audible_frame()
        assert out.waiting_picture and out.stats.picture_waits==1
        # Another expired completion and a future frame arrive. Never
        # present the future early or debit the first expired ticket twice.
        push(5,116)
        now[0]+=.09
        out.sink.consumed+=round(.09*live.RATE)
        assert not out.tick()
        assert seen==[0] and out.stats.skipped==5
        assert out.stats.picture_waits==1 and heads[-1]>heads[-2]
        now[0]+=p[116].first/live.RATE-3.69+.002
        out.sink.consumed=p[116].first+96
        assert not out.tick()
        assert seen==[0,116] and out.stats.skipped==115 and not out.waiting_picture
        assert not out.stats.starvations and not out.buffering
        assert out.last_played==out.sink.consumed
        # End of stream must survive any delay, even after the sound drains.
        push(177,179)
        s.discarded=s.end-s.produced
        s.done.set()
        now[0]+=3
        out.sink.consumed=out.sink.sent
        assert out.tick()
        assert seen==[0,116,179] and heads==sorted(heads) and heads[-1]==179
        assert out.stats.skipped+out.stats.frames==s.end
        assert out.stats.samples==out.last_played==s.samples
    finally:
        out.close()


def test_stale_native_backlog_does_not_hide_current_picture_until_next_tick(monkeypatch):
    out,s,now,push,p,seen,heads=_native_stage(monkeypatch)
    try:
        push(0)
        out.tick()
        push(2,8,9,10,44,106,108)
        now[0]+=(p[106].first+100)/live.RATE
        out.sink.consumed=p[106].first+100
        assert not out.tick()
        assert seen==[0,106] and out.stats.skipped==105
        assert not out.waiting_picture and len(out.pictures)==1
        assert out.pictures[0].frame==108 and out.monitor.last_frame==106
        assert heads[-1]==106
    finally:
        out.close()


@pytest.mark.parametrize('lateness,shown',[(0,True),(11999,True),(12000,False),(13200,False)])
def test_stale_filter_requires_consumed_device_samples_and_keeps_first_and_last(monkeypatch,lateness,shown):
    out,s,now,push,p,seen,heads=_native_stage(monkeypatch)
    try:
        # Both the opening frame and frame 1 are due. Even an unexpectedly
        # delayed first tick has to display the opening frame first.
        push(0,1)
        out.last_played=p[1].stop+lateness
        out.clock=out.last_played+480
        out._present(now[0])
        assert seen==[0]
        out._present(now[0]+.01)
        assert seen==([0,1] if shown else [0])
        assert out.stats.skipped==int(not shown)
        push(s.end-1)
        out.clock=out.last_played=s.samples
        out._present(now[0]+1)
        assert seen[-1]==s.end-1 and heads==sorted(heads)
        assert out.stats.frames+out.stats.skipped==s.end
    finally:
        out.close()
