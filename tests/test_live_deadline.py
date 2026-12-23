"""No-GPU tests of deadline recovery with real, owned, blocking stdout pipes."""
from contextlib import nullcontext
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace
import sys
import threading
import time

import pytest

from lumen import live_stream as live
from lumen.timing import sample_boundary


def stream(start=0, end=80):
    project = SimpleNamespace(fps=Fraction(30000, 1001), duration_frames=end)
    s = live.Stream(project, start, SimpleNamespace(ensure_device=lambda: True, playback_frames=0))
    s.audio = object()
    return s


class Audio:
    """Prove that skipped picture spans consume the exact original PCM grid."""
    def __init__(self, stream, frame):
        self.fps = stream.fps
        self.pos = sample_boundary(frame, self.fps)
        self.stop = frame + 12
        self.opened = []
        self.pictures = self.filters = {}

    def advance(self, frame):
        assert self.pos == sample_boundary(frame, self.fps)
        assert frame <= self.stop
        if frame == self.stop:
            self.opened.append(frame)
            self.stop += 12

    def read(self, count):
        assert count % 4 == 0
        self.pos += count // 4
        assert self.pos <= sample_boundary(self.stop, self.fps)
        return b''


def python(*statements):
    return [sys.executable, '-I', '-B', '-c', ';'.join(statements)]


@pytest.fixture
def children(monkeypatch):
    owned = []
    previous = set(threading.enumerate())
    launch = live.media_process.Popen

    def track(cmd, **options):
        child = launch(cmd, **options)
        owned.append(child)
        return child

    monkeypatch.setattr(live.media_process, 'Popen', track)
    try:
        yield owned
        assert owned and all(p.poll() is not None and p.stdout.closed for p in owned)
        assert not [t for t in set(threading.enumerate()) - previous
                    if t.name.startswith(('cutcat-live-reader', 'cutcat-live-picture',
                                          'cutcat-live-prime', 'cutcat-live-recover'))]
    finally:
        for p in owned:
            if p.poll() is None:
                live.media_process.terminate_process_tree(p)
            p.wait(timeout=3)


@pytest.mark.parametrize('mode', ['start', 'no-clock', 'legacy', 'jitter', 'cooldown', 'last'])
def test_no_false_jump_on_startup_or_without_clock_authority(mode):
    s = stream()
    i = 0 if mode == 'start' else s.end-1 if mode == 'last' else 4
    s.produced = int(mode != 'start')
    s.played_samples = sample_boundary(i + 16, s.fps)
    if mode == 'no-clock':
        s.played_samples = 0
    if mode == 'legacy':
        s.audio = None
    if mode == 'jitter':
        s.played_samples = sample_boundary(i, s.fps) + 14400
    if mode == 'cooldown':
        s.last_seek_clock = s.played_samples - 4800
    readers = live._Readers(s, None)
    if mode == 'start':
        readers._READ_LIMIT = .02
    threads = set()

    def slow(n):
        threads.add(threading.get_ident())
        time.sleep(.06)
        return b'x' * n

    try:
        for _ in range(2):
            assert readers.read_frame(SimpleNamespace(read=slow), 4, i, s.end, Audio(s, i)) == b'xxxx'
        assert len(threads) == 1 and threading.get_ident() not in threads
        assert s.discarded == s.repositions == 0
    finally:
        readers.close()


def test_eof_and_exceptions_are_not_deadline_skips():
    s = stream()
    readers = live._Readers(s, None)
    try:
        with pytest.raises(ValueError, match='Incomplete picture'):
            readers.read_frame(BytesIO(b'ab'), 4, 1, s.end, Audio(s, 1))

        def fail(_):
            raise TimeoutError('decoder failed internally')

        with pytest.raises(TimeoutError, match='internally'):
            readers.read_frame(SimpleNamespace(read=fail), 4, 1, s.end, Audio(s, 1))
        assert s.discarded == s.repositions == 0
    finally:
        readers.close()


@pytest.mark.parametrize('action', ['cancel', 'timeout', 'startup-timeout'])
def test_interrupt_native_read_reaps_child_before_join(children, action):
    s = stream()
    s.produced = int(action != 'startup-timeout')
    readers = live._Readers(s, None)
    readers._READ_LIMIT = .14 if action == 'timeout' else 3
    readers._START_LIMIT = .14 if action == 'startup-timeout' else 3
    cancel = action == 'cancel'
    timer = threading.Timer(.12, s.cancel.set)
    try:
        with pytest.raises(InterruptedError if cancel else TimeoutError,
                           match='cancelled' if cancel else 'timed out'):
            with live._pipe(python('import time', 'time.sleep(7)'), s.cancel) as video:
                if cancel:
                    timer.start()
                start = time.monotonic()
                readers.read_frame(video, 4, 1, s.end, Audio(s, 1))
    finally:
        timer.cancel()
        readers.close()
    assert time.monotonic() - start < 3
    assert s.cancel.is_set() == cancel
    assert s.discarded == s.repositions == 0


def test_short_real_output_cannot_publish_a_partial_picture(children):
    s = stream()
    readers = live._Readers(s, None)
    cmd = python('import os', 'os.write(1, b"XYZ")')
    try:
        with pytest.raises(ValueError, match='Incomplete picture'):
            with live._pipe(cmd, s.cancel) as video:
                readers.read_frame(video, 4, 5, s.end, Audio(s, 5))
    finally:
        readers.close()
    assert s.repositions == 0


def test_preheated_next_pipe_survives_active_deadline(children, monkeypatch):
    s = stream()
    s.produced = 4
    readers = live._Readers(s, None)
    audio = Audio(s, 4)
    current, upcoming = (4, 40, (1,)), (40, 41, (2,))
    blocked = python('import time', 'time.sleep(7)')
    ready = python('import os', 'os.write(1, b"next")')
    monkeypatch.setattr(readers, '_command', lambda cut, *_: (
        blocked if cut == current else ready, [0], 4, 1))
    try:
        with pytest.raises(live._Reposition) as jump:
            with readers.open(current, audio) as (video, _, stride, _):
                readers.prepare(upcoming, audio)
                assert len(children) == 2
                s.played_samples = sample_boundary(26, s.fps)
                readers.read_frame(video, stride, 4, 40, audio)
        assert jump.value.target == 40 and s.discarded == 36
        assert children[0].poll() is not None and children[0].stdout.closed
        assert not s.cancel.is_set()
        assert audio.pos == sample_boundary(40, s.fps)
        with readers.open(upcoming, audio) as (video, _, stride, _):
            assert readers.read_frame(video, stride, 40, 41, audio) == b'next'
        assert len(children) == 2
    finally:
        readers.close()


def test_worker_reopens_after_audio_overtakes_active_read(children, monkeypatch):
    """A real writer sends one picture then stops. No decoder/GPU hardware needed."""
    s = stream(start=3, end=75)
    s.quality = '384'  # explicit non-native FFmpeg path
    s.project.validate = lambda: None
    s.project.clips = s.project.media = s.project.overlays = s.project.video_transitions = []
    audio = Audio(s, s.start)
    graph = SimpleNamespace(portrait=None, direct_planes=lambda: False,
                            warm=lambda layers: None, close=lambda: None,
                            render=lambda frame, layers, images: images[0])
    monkeypatch.setattr(live, 'LiveGraph', lambda *a: graph)
    monkeypatch.setattr(live, 'supports', lambda *a: True)
    monkeypatch.setattr(live, 'verify_generated_sources', lambda *a: None)
    monkeypatch.setattr(live.proxy, '_identities', lambda *a: ())
    monkeypatch.setattr(live, '_geometry', lambda *a: (1, 1, None))
    monkeypatch.setattr(live, '_soundtrack', lambda *a: nullcontext(audio))
    monkeypatch.setattr(live, 'spans', lambda *a: [(s.start, s.end, (1,))])
    starts = []

    def commands(self, cut, *_):
        left, right, _ = cut
        starts.append(left)
        cmd = (python('import os,time', 'os.write(1,b"ABCD")', 'time.sleep(7)') if left == s.start
               else python('import os', f'os.write(1,b"WXYZ"*{right-left})'))
        return cmd, [0], 4, 1

    monkeypatch.setattr(live._Readers, '_command', commands)
    entered = threading.Event()
    initial = live._Readers.read_frame

    def observe(self, video, stride, frame, *args):
        if frame == s.start + 1:
            read = video.read

            def blocking(n):
                entered.set()
                return read(n)

            video = SimpleNamespace(read=blocking)
        return initial(self, video, stride, frame, *args)

    monkeypatch.setattr(live._Readers, 'read_frame', observe)
    worker = threading.Thread(target=s.run)
    worker.start()
    try:
        assert entered.wait(4)
        began = time.monotonic()
        s.played_samples = sample_boundary(20, s.fps) - s.offset + 1
        assert s.done.wait(3), 'Must supersede the stalled writer before its 7s natural EOF'
        assert time.monotonic()-began < 3
    finally:
        s.cancel.set()
        worker.join(4)
    assert not worker.is_alive() and s.error is None
    assert len(children) == len(starts) == 2 and s.repositions == 1
    packets = [s.queue.get_nowait() for _ in range(s.produced)]
    assert [p.frame for p in packets] == [s.start, *range(starts[1], s.end)]
    assert packets[0].pixels.tobytes() == b'ABCD' and packets[1].pixels.tobytes() == b'WXYZ'
    assert all(p.first + s.offset == sample_boundary(p.frame, s.fps) for p in packets)
    assert audio.pos == sample_boundary(s.end, s.fps) and audio.opened
    assert s.produced + s.discarded == s.end - s.start


def pressure(readers, audio, monkeypatch, *, reserve=97, slow=.085, right=350):
    """Rolling, clocked queue depth samples without synthetic wall-clock sleeps."""
    s = readers.stream
    depth = [reserve]
    monkeypatch.setattr(s.queue, 'qsize', lambda: depth[0])
    s.played_samples = sample_boundary(10, s.fps)
    readers.observe_read(110, right, (1,), .02, audio)
    for n, queued in enumerate((44, 36, 28, 22), 197):
        depth[0] = queued
        s.played_samples = sample_boundary(n-queued-1, s.fps) + 1
        readers.observe_read(n, right, (1,), slow if n != 197 else .01, audio)


@pytest.mark.parametrize('case', ['tiny', 'never-full', 'short-cut', 'jitter', 'legacy', 'native',
                                  'cooldown', 'next-cut', 'next-window'])
def test_no_speculation_on_constrained_or_healthy_playback(case, monkeypatch):
    s = stream(end=400)
    readers = live._Readers(s, None)
    audio = Audio(s, 201)
    if case == 'tiny':
        s.queue.maxsize = 3
    elif case == 'legacy':
        s.audio = None
    elif case == 'native':
        s.native_decode = True
    elif case == 'cooldown':
        s.last_seek_clock = sample_boundary(176, s.fps)
    elif case == 'next-window':
        audio.stop = 203
    elif case == 'next-cut':
        readers.pending = object()
    monkeypatch.setattr(readers, '_command', lambda *a: pytest.fail('Unexpected second decoder'))
    try:
        pressure(readers, audio, monkeypatch, reserve=66 if case=='never-full' else 97,
                 slow=.02 if case=='jitter' else .085, right=245 if case=='short-cut' else 350)
        assert readers._standby is None
    finally:
        readers.pending = None
        readers.close()


@pytest.mark.parametrize('overtaken', [False, True])
def test_ready_standby_handoff_serves_exact_first_frame_once(children, monkeypatch, overtaken):
    s = stream(end=400)
    s.produced = 200
    readers = live._Readers(s, None)
    audio = Audio(s, 201)
    primary = python('import time', 'time.sleep(7)')
    warmed = python('import os', 'os.write(1,b"warmnext")')
    monkeypatch.setattr(readers, '_command', lambda cut, *_: (
        primary if cut[0] == 0 else warmed, [0], 4, 1))
    try:
        with pytest.raises(live._Reposition) as seek:
            with readers.open((0,350,(1,)), audio) as (video, _, _, _):
                pressure(readers, audio, monkeypatch)
                backup = readers._standby
                assert backup.target==audio.stop-1  # projected drain clips to the verified window
                assert backup.first.result(timeout=3) == b'warm'
                assert len(children) == 2
                # Even a fully primed pipe cannot drop a future picture.
                readers.handoff(201, audio)
                assert s.discarded == s.repositions == 0
                if overtaken:
                    s.played_samples = sample_boundary(backup.target, s.fps)
                    readers.read_frame(video, 4, 201, 350, audio)
                else:
                    # Natural sequential handover before any frame expires.
                    audio.pos = sample_boundary(backup.target, s.fps)
                    readers.handoff(backup.target, audio)
        assert seek.value.prepared and seek.value.target == backup.target
        assert s.last_seek_clock is None  # preserve the cold restart deadline
        assert audio.pos == sample_boundary(backup.target, s.fps)
        assert s.discarded == (backup.target-201 if overtaken else 0)
        assert s.repositions == 1 and not s.cancel.is_set()
        assert children[0].poll() is not None and children[0].stdout.closed
        with readers.open((backup.target,350,(1,)), audio) as (video, _, stride, _):
            assert readers.read_frame(video, stride, backup.target, 350, audio) == b'warm'
            assert readers.read_frame(video, stride, backup.target+1, 350, audio) == b'next'
        assert len(children) == 2
    finally:
        readers.close()


@pytest.mark.parametrize('case', ['failed', 'overtaken', 'cut-priority', 'cancel'])
def test_unusable_standby_is_reaped_without_stealing_primary_or_next_cut(children, monkeypatch, case):
    s = stream(end=400)
    readers = live._Readers(s, None)
    audio = Audio(s, 201)
    early = python('import os', 'os.write(1,b"x")') if case=='failed' else python('import time', 'time.sleep(7)')
    normal = python('import os', 'os.write(1,b"next")')
    monkeypatch.setattr(readers, '_command', lambda cut, *_: (
        early if cut[0] < 350 else normal, [0], 4, 1))
    try:
        pressure(readers, audio, monkeypatch)
        backup = readers._standby
        assert backup is not None
        start = time.monotonic()
        if case=='failed':
            assert backup.first.result(timeout=3) == b'x'
            readers.handoff(backup.target, audio)
        elif case=='overtaken':
            readers.handoff(backup.target+1, audio)
        elif case=='cut-priority':
            cut = (350,351,(2,))
            readers.prepare(cut, audio)
            assert len(children) == 2
            with readers.open(cut, audio) as (video, _, stride, _):
                assert readers.read_frame(video, stride, 350, 351, audio) == b'next'
        else:
            s.cancel.set()
            readers.close()
        assert time.monotonic() - start < 3
        assert readers._standby is None and children[0].poll() is not None
        assert s.cancel.is_set() == (case=='cancel') and s.repositions == 0
    finally:
        readers.close()


def test_overtaken_prefix_still_delivers_the_ready_suffix(children, monkeypatch):
    s=stream(end=400)
    readers=live._Readers(s,None)
    audio=Audio(s,201)
    audio.stop=350
    command=python('import os','os.write(1,b"00001111222233334444")')
    calls=[]
    def build(cut,*_):
        calls.append(cut[0])
        return command,[0],4,1
    monkeypatch.setattr(readers,'_command',build)
    monkeypatch.setattr(live._Standby,'_MAX_HEAD_BYTES',16)
    try:
        pressure(readers,audio,monkeypatch)
        spare=readers._standby
        start=spare.target
        assert spare.primed[3].result(timeout=3)==b'3333'
        # Primary consumed the original landing frame. The clock has
        # already reached the third buffered picture.
        audio.pos=sample_boundary(start+1,s.fps)
        s.played_samples=sample_boundary(start+2,s.fps)+1
        with pytest.raises(live._Reposition) as seek:
            readers.handoff(start+1,audio)
        assert seek.value.target==start+2 and s.discarded==1
        assert list(readers.ready(seek.value.target))==[b'2222',b'3333']
        with readers.open((start+4,350,(1,)),audio) as (video,_,stride,_):
            assert video.read(stride)==b'4444'
        assert calls==[start,start]
        assert audio.pos==sample_boundary(start+2,s.fps)
    finally:
        readers.close()


def test_changed_commands_are_rejected_at_warm_handoff(children, monkeypatch):
    s = stream(end=400)
    readers = live._Readers(s, None)
    audio = Audio(s, 201)
    command = [python('import os', 'os.write(1,b"warm")')]
    monkeypatch.setattr(readers, '_command', lambda *a: (command[0], [0], 4, 1))
    try:
        pressure(readers, audio, monkeypatch)
        backup = readers._standby
        assert backup.first.result(timeout=3) == b'warm'
        with pytest.raises(live._Reposition):
            readers.handoff(backup.target, audio)
        command[0] = python('import os', 'os.write(1,b"diff")')
        with pytest.raises(ValueError, match='Source changed'):
            with readers.open((backup.target,350,(1,)), audio):
                pytest.fail('Changed source was accepted')
        assert len(children) == 1
    finally:
        readers.close()


def test_primed_prefix_is_verified_consumed_once_and_capped(children, monkeypatch):
    s = stream(end=400)
    readers = live._Readers(s, None)
    audio = Audio(s, 201)
    audio.stop = 350
    command = python('import os', 'os.write(1,b"00001111222233334444")')
    calls = []
    def video_command(cut, *_):
        calls.append(cut[0])
        return command, [0], 4, 1
    monkeypatch.setattr(readers, '_command', video_command)
    monkeypatch.setattr(live._Standby, '_MAX_HEAD_BYTES', 13)
    try:
        pressure(readers, audio, monkeypatch)
        backup = readers._standby
        assert len(backup.primed)==3
        assert backup.primed[-1].result(timeout=3)==b'2222'
        with pytest.raises(live._Reposition) as jump:
            readers.handoff(backup.target,audio)
        assert jump.value.prepared
        start = backup.target
        prefix = readers.ready(start)
        assert list(prefix)==[b'0000',b'1111',b'2222']
        assert not readers.ready(start)
        with readers.open((start+3,350,(1,)),audio) as (video,_,stride,_):
            assert video.read(stride)==b'3333'
            assert video.read(stride)==b'4444'
        assert calls==[start,start]  # command proof retains actual seek origin
    finally:
        readers.close()


def test_short_primed_prefix_fails_before_handoff_can_publish(children, monkeypatch):
    s = stream(end=400)
    readers = live._Readers(s, None)
    audio = Audio(s, 201)
    audio.stop = 350
    command = python('import os', 'os.write(1,b"0000no")')
    monkeypatch.setattr(readers, '_command', lambda *_:(command,[0],4,1))
    try:
        pressure(readers, audio, monkeypatch)
        backup = readers._standby
        assert backup.primed[1].result(timeout=3)==b'no'
        with pytest.raises(live._Reposition):
            readers.handoff(backup.target,audio)
        with pytest.raises(ValueError,match='Incomplete standby'):
            readers.ready(backup.target)
    finally:
        readers.close()


def test_clocked_depletion_predicts_drain_before_last_second(children, monkeypatch):
    s = stream(start=20,end=900)
    readers = live._Readers(s,None)
    audio = Audio(s,200)
    audio.stop = 850
    command = python('import time','time.sleep(6)')
    monkeypatch.setattr(readers,'_command',lambda *_:(command,[0],4,1))
    depth=[99]
    monkeypatch.setattr(s.queue,'qsize',lambda:depth[0])
    try:
        readers.observe_read(150,850,(1,),.01,audio)
        for i in range(8):
            depth[0]=84-i*2
            s.played_samples=sample_boundary(200+i-depth[0],s.fps)-s.offset
            readers.observe_read(200+i,850,(1,),.08,audio)
        standby=readers._standby
        # Seventy frames in the queue plus the staged frame give a
        # 71-frame horizon. At 2 frames lost per read, ceil(71/2) = 36.
        # The active read costs 2.4 frames. Allow two more for completion.
        assert standby is not None and standby.target==245
        assert len(standby.primed)==round(float(s.fps)*4.5)
        assert s.played_samples<sample_boundary(standby.target,s.fps)-s.offset
        assert s.discarded==s.repositions==0
    finally:
        readers.close()


def test_second_slow_run_overlaps_one_fresh_seek_then_falls_back(children, monkeypatch):
    s=stream(start=10,end=450)
    s.produced=20
    audio=Audio(s,160)
    audio.stop=410
    readers=live._Readers(s,None)
    command=python('import os','os.write(1,b"warmnext")')
    monkeypatch.setattr(readers,'_command',lambda *_:(command,[0],4,1))
    readers._recovery=(160,410,(1,))
    try:
        s.played_samples=sample_boundary(162,s.fps)-s.offset
        assert readers.catch_up(160,410,audio)==160 and readers._standby is None
        s.played_samples=sample_boundary(165,s.fps)-s.offset+1
        assert readers.catch_up(160,410,audio)==160
        backup=readers._standby
        assert backup and backup.target==195 and backup.first.result(timeout=2)==b'warm'
        # Prevent a cold restart while a verified backup nears the clock.
        s.played_samples=sample_boundary(185,s.fps)-s.offset
        assert readers.catch_up(161,410,audio)==161
        assert s.last_seek_clock is None
        s.played_samples=sample_boundary(195,s.fps)-s.offset+1
        with pytest.raises(live._Reposition) as seek:
            readers.handoff(160,audio)
        assert seek.value.prepared and s.discarded==35
        assert audio.pos==sample_boundary(195,s.fps)
        with readers.open((195,410,(1,)),audio) as (pipe,*_):
            assert pipe.read(4)==b'warm' and pipe.read(4)==b'next'
        assert readers._recovery is None
        s.played_samples=sample_boundary(220,s.fps)-s.offset+1
        audio.pos=sample_boundary(197,s.fps)
        assert readers.catch_up(197,410,audio)>220 and len(children)==1
    finally:
        readers.close()


@pytest.mark.parametrize('case',['near-cut','new-cut','expired','cancel','near-window'])
def test_follow_up_never_warms_across_a_cut_or_unaudited_window(case,monkeypatch):
    s=stream(end=440)
    audio=Audio(s,150)
    audio.stop=180 if case=='near-window' else 400
    right=195 if case=='near-cut' else 400
    readers=live._Readers(s,None)
    readers._recovery=(100 if case=='expired' else 150, 390 if case=='new-cut' else right,(1,))
    s.played_samples=sample_boundary(160,s.fps)
    if case=='cancel':
        s.cancel.set()
    monkeypatch.setattr(readers,'_command',lambda *_:pytest.fail('unwanted preheat'))
    try:
        readers._follow_up(150,right,audio)
        assert readers._standby is None
    finally:
        readers.close()


def test_bad_forecast_does_not_postpone_a_cold_deadline(children, monkeypatch):
    s=stream(end=850)
    readers=live._Readers(s,None)
    audio=Audio(s,200)
    audio.stop=800
    command=python('import time','time.sleep(6)')
    monkeypatch.setattr(readers,'_command', lambda *_:(command,[0],4,1))
    try:
        readers._standby=live._Standby(command,300,4,s.cancel,head=10)
        s.played_samples=sample_boundary(216,s.fps)+1
        target=readers.catch_up(200,800,audio)
        assert target==246 and readers._standby is None
        assert children[0].poll() is not None and not s.cancel.is_set()
        assert s.discarded==46 and audio.pos==sample_boundary(target,s.fps)
    finally:
        readers.close()


@pytest.mark.parametrize('scenario', ['recover','cancel','failed_open'])
def test_blocked_first_spare_restarts_off_the_hot_path_without_a_third_decoder(
        children, monkeypatch, scenario):
    s=stream(end=400)
    s.produced=150
    readers=live._Readers(s,None)
    audio=Audio(s,150)
    audio.stop=350
    old=live._Standby(python('import time','time.sleep(7)'),152,4,s.cancel,head=12)
    readers._standby=old
    readers._recovery=(152,350,(1,))
    readers._warm_clock=sample_boundary(80,s.fps)
    s.played_samples=sample_boundary(146,s.fps)+1
    cmd=python('import os','os.write(1,b"abcd"*12+b"done")')
    monkeypatch.setattr(readers,'_command',lambda *_:(cmd,[0],4,1))
    entered,release=threading.Event(),threading.Event()
    close=old.close
    def wait_for_release():
        entered.set()
        try:
            assert release.wait(3)
        finally:
            close()
    monkeypatch.setattr(old,'close',wait_for_release)
    popen=live.media_process.Popen
    def guarded_open(*args,**kwargs):
        assert children[0].poll() is not None and children[0].stdout.closed
        if scenario=='failed_open':
            raise OSError('test-only failure')
        return popen(*args,**kwargs)
    monkeypatch.setattr(live.media_process,'Popen',guarded_open)
    try:
        assert readers.catch_up(150,350,audio)==150
        assert entered.wait(2) and not release.is_set()
        assert readers.read_frame(BytesIO(b'live'),4,150,350,audio)==b'live'
        assert s.repositions==0 and not s.discarded and not s.cancel.is_set()
        assert readers._standby is None and readers._replacement
        target,future,*_=readers._replacement
        assert 180<=target<190 and len(children)==1
        if scenario=='cancel':
            s.cancel.set()
        release.set()
        replacement=future.result(timeout=4)
        if scenario!='recover':
            assert replacement is None and len(children)==1
            assert s.cancel.is_set()==(scenario=='cancel')
            return
        assert replacement.primed[-1].result(timeout=3)==b'abcd'
        audio.pos=sample_boundary(151,s.fps)
        readers.handoff(151,audio)
        assert not s.repositions and readers._standby is replacement
        s.played_samples=sample_boundary(target,s.fps)+1
        with pytest.raises(live._Reposition) as jump:
            readers.handoff(151,audio)
        assert jump.value.target==target and jump.value.prepared
        assert audio.pos==sample_boundary(target,s.fps) and s.discarded==target-151
        assert list(readers.ready(target))==[b'abcd']*12
        with readers.open((target+12,350,(1,)),audio) as (video,*_):
            assert video.read(4)==b'done'
        assert s.repositions==1 and readers._recovery is None and len(children)==2
    finally:
        release.set()
        readers.close()
    assert not any(thread.name.startswith('cutcat-live-recover') for thread in threading.enumerate())


@pytest.mark.parametrize('scenario',['healthy','early','cross_window','short_cut','not_warmed'])
def test_late_spare_never_preempts_a_healthy_reader_or_crosses_bounds(
        monkeypatch,scenario):
    from concurrent.futures import Future
    s=stream(end=450)
    readers=live._Readers(s,None)
    right=205 if scenario=='short_cut' else 350
    audio=Audio(s,150)
    audio.stop=173 if scenario=='cross_window' else right
    forecast=200 if scenario=='early' else 152
    readers._standby=SimpleNamespace(first=Future(),close=lambda:None,target=forecast)
    readers._recovery=(forecast,right,(1,))
    readers._warm_clock=sample_boundary(139 if scenario=='not_warmed' else 80,s.fps)
    s.played_samples=sample_boundary(130 if scenario=='early' else 146,s.fps)+1
    if scenario=='healthy':
        readers._standby.first.set_result(b'good')
    monkeypatch.setattr(readers,'_command',lambda *_:pytest.fail('unnecessary extra open'))
    try:
        readers._follow_up(150,right,audio)
        assert readers._replacement is None
        assert not s.discarded and not s.repositions
    finally:
        readers.close()


def test_recovery_window_begins_after_verified_prefix(children,monkeypatch):
    s=stream(end=450)
    audio=Audio(s,150)
    audio.stop=410
    readers=live._Readers(s,None)
    command=python('import os','os.write(1,b"abcd"*60+b"next")')
    try:
        spare=live._Standby(command,150,4,s.cancel,head=60)
        readers.pending=command,spare,spare.stack
        readers._recovery=(150,410,(1,))
        monkeypatch.setattr(readers,'_command',lambda *_:(command,[0],4,1))
        assert spare.primed[-1].result(timeout=3)==b'abcd'
        assert len(readers.ready(150))==60
        assert readers._recovery==(210,410,(1,))
        with readers.open((210,410,(1,)),audio) as (video,*_):
            assert video.read(4)==b'next'
        assert s.discarded==0 and not s.cancel.is_set()
    finally:
        readers.close()


@pytest.mark.parametrize("native,frame,age,reset",[
    (True,23,12001,False),(True,23,12000,True),(False,23,12001,True),
    (True,0,14000,True),(True,79,16000,True)])
def test_only_a_late_native_middle_frame_preserves_underrun_clock(native,frame,age,reset):
    s=stream()
    s.native_decode=native
    stop=sample_boundary(frame+1,s.fps)
    packet=live.Packet(frame,None,b'',stop-1600,stop)
    s.played_samples=stop+age
    s._send(packet)
    assert s.queue.get_nowait() is packet
    assert s.last_queued_clock==(s.played_samples if reset else 0)
    assert s.produced==s.gpu.playback_frames==1
