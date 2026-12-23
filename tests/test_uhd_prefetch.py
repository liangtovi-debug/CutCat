"""CPU-only synchronization tests for the original-picture prefetch wrapper."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import uhd_prefetch as prefetch
from lumen.gpu_picture import NativePicture
from lumen.model import Clip, Media, Project
from test_uhd_pipe import source, _reference


class Decoder:
    def __init__(self, project, cancel):
        self.cancel = cancel
        self.project = project
        self.backend = 'controlled'
        self.decoded_frames = self.reused_frames = 0
        self.calls = []
        self.pictures = {}
        self.stopped = Event()
        self.entered = Event()
        self.release = Event()
        self.block_prepare = self.block_read = self.invalid = None

    def _gate(self, frame, expected):
        if frame == expected:
            self.entered.set()
            while not self.release.is_set():
                if self.cancel.wait(.01):
                    raise InterruptedError('Superseded decoder')

    def prepare(self, frame, layers):
        self.calls.append(('prepare',frame,current_thread()))
        self._gate(frame,self.block_prepare)

    def read(self, frame, layers):
        self.calls.append(('read',frame,current_thread()))
        self._gate(frame,self.block_read)
        if self.invalid == frame:
            raise RuntimeError('Broken frame')
        result = []
        for clip in layers:
            number = int((clip.source_in + frame-clip.start)*30/self.project.fps)
            key = clip.media_id,number
            if key not in self.pictures:
                self.decoded_frames += 1
                pixels = np.full((24,32),number+int(clip.media_id)*100,np.uint8)
                pixels.setflags(write=False)
                self.pictures[key] = NativePicture(32,16,pixels)
            else:
                self.reused_frames += 1
            result.append(self.pictures[key])
        return tuple(result)

    def close(self):
        self.calls.append(('close',None,current_thread()))
        self.stopped.set()


@pytest.fixture
def setup(tmp_path):
    media = []
    for i in range(2):
        path = tmp_path/f'{i}.mov'
        path.write_bytes(b'original sample file identity')
        media.append(Media(str(i),str(path),path.name,10,32,16))
    clips = [Clip('a','0',0,0,0,40), Clip('b','1',0,40,2,20)]
    project = Project(width=32,height=16,media=media,clips=clips)
    cuts = [(0,40,[clips[0]]),(40,60,[clips[1]])]
    cancel = Event()
    raw = Decoder(project,cancel)
    return raw, project, cuts, cancel


def _check_owner(raw):
    threads = {thread for _,_,thread in raw.calls}
    assert len(threads)==1 and current_thread() not in threads
    assert sum(op=='close' for op,_,_ in raw.calls)==1
    assert raw.stopped.is_set()


def test_preparing_next_source_cannot_block_current_ready_frames(setup):
    raw,p,cuts,cancel = setup
    raw.block_prepare = 40
    q = prefetch.Prefetch(raw,p,cuts,cancel)
    try:
        q.prepare(0,cuts[0][2])
        assert raw.entered.wait(3)
        q.prepare(40,cuts[1][2])
        for frame in range(10):
            image, = q.read(frame,cuts[0][2])
            assert image.pixels[0,0] == frame
        raw.release.set()
        for frame in range(10,60):
            image, = q.read(frame,cuts[int(frame>=40)][2])
            assert image.pixels[0,0] == (frame if frame<40 else frame-40+102)
        assert q.decoded_frames==60 and q.reused_frames==0 and q.backend=='controlled'
    finally:
        raw.release.set()
        q.close()
    assert [t for name,t,_ in raw.calls if name=='prepare']==[0,40]
    assert [t for name,t,_ in raw.calls if name=='read']==list(range(60))
    _check_owner(raw)
    assert not cancel.is_set()


def test_duplicate_layers_and_holds_count_only_distinct_allocations(setup,monkeypatch):
    raw,p,_,cancel = setup
    p.fps_num = 60
    layers = [p.clips[0],replace(p.clips[0],id='alias',track=1)]
    size = 32*16*3//2
    monkeypatch.setattr(prefetch,'MAX_BYTES',size*3)
    q = prefetch.Prefetch(raw,p,[(0,32,layers)],cancel)
    try:
        with q._cv:
            assert q._cv.wait_for(lambda:len(q._queue)>=5,timeout=3)
            assert q._bytes == size*3
        old = None
        for frame in range(32):
            first,second=q.read(frame,layers)
            assert first is second and first.pixels[0,0]==frame//2
            if frame%2:
                assert first is old
            old = first
        assert q.peak_bytes<=size*3 and q.decoded_frames==16 and q.reused_frames==48
    finally:
        q.close()
    assert q._bytes==0 and not q._refs and not q._queue
    _check_owner(raw)


def test_seek_retires_in_progress_generation_without_poisoning_the_next(setup):
    raw,p,cuts,cancel = setup
    raw.block_read=0
    q=prefetch.Prefetch(raw,p,cuts,cancel)
    try:
        assert raw.entered.wait(3)
        with ThreadPoolExecutor(max_workers=1) as client:
            stale=client.submit(q.read,0,cuts[0][2])
            with q._cv:
                assert q._cv.wait_for(lambda:q._ticket==1,timeout=2)
            next_picture,=q.read(44,cuts[1][2])
            assert next_picture.pixels[0,0]==106
            with pytest.raises(InterruptedError):
                stale.result(timeout=2)
        earlier,=q.read(7,cuts[0][2])
        assert earlier.pixels[0,0]==7 and not cancel.is_set()
    finally:
        raw.release.set()
        q.close()
    _check_owner(raw)


def test_queued_frame_must_revalidate_the_original_on_delivery(setup):
    raw,p,cuts,cancel=setup
    q=prefetch.Prefetch(raw,p,cuts,cancel)
    try:
        with q._cv:
            assert q._cv.wait_for(lambda:len(q._queue)>=10,timeout=3)
        Path(p.media[0].path).write_bytes(b'changed after decode')
        with pytest.raises(prefetch.OriginalChanged,match='before presentation'):
            q.read(0,cuts[0][2])
        assert not q._worker.is_alive()
    finally:
        q.close()
    _check_owner(raw)


@pytest.mark.parametrize('outcome',['abort','external-cancel','queued-cancel','decode-error'])
def test_shutdown_always_releases_worker_and_waiting_decoder(setup,outcome):
    raw,p,cuts,cancel=setup
    if outcome=='decode-error':
        raw.invalid=1
    elif outcome!='queued-cancel':
        raw.block_read=0
    q=prefetch.Prefetch(raw,p,cuts,cancel)
    try:
        if outcome=='decode-error':
            assert raw.stopped.wait(3)
            with pytest.raises(RuntimeError,match='Broken frame'):
                q.read(0,cuts[0][2])
        elif outcome=='queued-cancel':
            with q._cv:
                assert q._cv.wait_for(lambda:len(q._queue)>=3,timeout=2)
            cancel.set()
        else:
            assert raw.entered.wait(3)
            if outcome=='abort':
                q.close()
                assert not cancel.is_set()
            else:
                cancel.set()
        assert raw.stopped.wait(3)
    finally:
        q.close()
    assert not q._worker.is_alive()
    _check_owner(raw)


def test_mismatched_timeline_layer_or_range_fails_closed(setup):
    raw,p,cuts,cancel=setup
    q=prefetch.Prefetch(raw,p,cuts,cancel)
    try:
        with pytest.raises(ValueError,match='active layers'):
            q.read(1,cuts[1][2])
        with pytest.raises(ValueError,match='range'):
            q.prepare(60,cuts[1][2])
    finally:
        q.close()


def test_real_pipe_and_backward_seek_match_every_native_sample(source):
    from lumen.uhd_pipe import UHDReader
    expected=_reference(source.media[0])
    cancel=Event()
    q=prefetch.Prefetch(UHDReader(source,cancel,backend='software'),source,[(0,32,source.clips)],cancel)
    try:
        for t in (0,1,2,3,12,13,14,15,6,7,8,30,31):
            pic,=q.read(t,source.clips)
            np.testing.assert_array_equal(pic.pixels,expected[t//2])
        assert q.backend=='ffmpeg-software'
    finally:
        q.close()
    assert not cancel.is_set() and not q._worker.is_alive()


def test_true_holds_skip_duplicate_requests_but_recheck_each_handoff(source,monkeypatch):
    from lumen import uhd_reader
    from lumen.uhd_pipe import UHDReader
    cancel=Event()
    raw=UHDReader(source,cancel,backend='software')
    origin=uhd_reader._source_identity
    caller=current_thread()
    deliveries,requests=[],[]
    def identity(path):
        if current_thread() is caller:
            deliveries.append(path)
            if len(deliveries)==4:
                raise FileNotFoundError('media removed between two holds')
        return origin(path)
    original=raw.read
    def read(frame,layers):
        requests.append(frame)
        return original(frame,layers)
    monkeypatch.setattr(uhd_reader,'_source_identity',identity)
    monkeypatch.setattr(raw,'read',read)
    q=prefetch.Prefetch(raw,source,[(0,32,source.clips)],cancel)
    try:
        first=q.read(0,source.clips)
        assert first[0] is q.read(1,source.clips)[0]
        q.read(2,source.clips)
        assert q.decoded_frames==2 and q.reused_frames==1
        with pytest.raises(uhd_reader.OriginalChanged,match='before presentation'):
            q.read(3,source.clips)
        assert len(deliveries)==4 and requests[:2]==[0,2]
        assert not q._worker.is_alive()
    finally:
        q.close()


def test_different_layer_phases_never_skip_a_changed_frame(source):
    from lumen.uhd_pipe import UHDReader
    expected=_reference(source.media[0])
    cancel=Event()
    a=replace(source.clips[0],duration=12)
    b=replace(a,id='b',track=1,source_in=1)
    source.clips=[a,b]
    q=prefetch.Prefetch(UHDReader(source,cancel,backend='software'),source,[(0,12,[a,b])],cancel)
    try:
        for i in range(12):
            x,y=q.read(i,[a,b])
            np.testing.assert_array_equal(x.pixels,expected[i//2])
            np.testing.assert_array_equal(y.pixels,expected[(i+1)//2])
    finally:
        q.close()


@pytest.mark.parametrize('itemsize', [1,2])
def test_two_4k_sources_and_next_cut_stay_within_budget_without_gpu(setup, tmp_path, itemsize):
    _, p, _, cancel = setup
    path = tmp_path/'third.mp4'
    path.write_bytes(b'third file signature')
    p.media.append(replace(p.media[0], id='2', path=str(path)))
    p.media = [replace(m, width=3840, height=2160) for m in p.media]
    p.fps_num = 60
    layers = [Clip('a','0',0,0,0,32), Clip('b','1',1,0,0,32)]
    next_layers = [Clip('c','2',0,32,0,18)]
    p.clips = layers + next_layers
    size = 3840*2160*3//2*itemsize

    class Sized(Decoder, prefetch._NativeReader):
        backend = 'cpu'
        def __init__(self, project, cancel):
            super().__init__(project,cancel)
            self._lanes = {}
        def prepare(self, frame, layers):
            super().prepare(frame,layers)
            for c in layers:
                self._lanes[c.media_id] = SimpleNamespace(media=p.media[int(c.media_id)],pending=True)
        def read(self, frame, layers):
            result=[]
            for c in layers:
                key=(c.media_id,frame//2)
                if key not in self.pictures:
                    # Represent full plane sizes without allocating 100+ MiB in CI.
                    self.pictures[key]=SimpleNamespace(key=key,pixels=SimpleNamespace(nbytes=size))
                    self.decoded_frames+=1
                else:
                    self.reused_frames+=1
                result.append(self.pictures[key])
                if frame+1==c.end:
                    self._lanes[c.media_id].pending=None
            return result

    raw = Sized(p,cancel)
    q=prefetch.Prefetch(raw,p,[(0,32,layers),(32,50,next_layers)],cancel)
    try:
        for i in range(50):
            active = layers if i<32 else next_layers
            packet=q.read(i,active)
            assert [pic.key for pic in packet]==[(c.media_id,i//2) for c in active]
        assert size*2 <= q.peak_bytes <= 128*1024*1024
        assert q.decoded_frames==41 and q.reused_frames==41
    finally:
        q.close()
    _check_owner(raw)


def test_staged_headers_warm_just_the_fresh_clocks_before_two_close_cuts(setup,tmp_path):
    _,p,_,cancel=setup
    for index in (2,3):
        path=tmp_path/f'camera-{index}.mov'
        path.write_bytes(str(index).encode())
        p.media.append(replace(p.media[0],id=str(index),path=str(path)))
    p.fps_num=60
    a=Clip('a','0',0,0,0,180)
    b=Clip('b','1',1,0,0,181)
    c=Clip('c','2',0,180,0,59)
    d=Clip('d','3',1,181,0,58)
    p.clips=[a,b,c,d]
    cuts=[(0,180,[a,b]),(180,181,[c,b]),(181,239,[c,d])]
    class Recorder(Decoder):
        staged_warmup=True
        def __init__(self,*args):
            super().__init__(*args)
            self.pos=-1
            self.events=[]
        def prepare_headers(self,at,layers):
            self.events.append(('header',self.pos,at,[item.id for item in layers]))
        def prepare(self,at,layers):
            self.events.append(('decode',self.pos,at,[item.id for item in layers]))
            super().prepare(at,layers)
        def read(self,frame,layers):
            self.pos=frame
            # These are timing fixtures; each original has its own code.
            return tuple(NativePicture(32,16,np.full((24,32),ord(c.id),np.uint8)) for c in layers)
    raw=Recorder(p,cancel)
    q=prefetch.Prefetch(raw,p,cuts,cancel)
    try:
        for start,end,layers in cuts:
            for i in range(start,end):
                assert [int(pic.pixels[0,0]) for pic in q.read(i,layers)]==[ord(c.id) for c in layers]
        assert raw.events==[
            ('decode',-1,0,['a','b']),
            ('header',54,180,['c']),
            ('header',97,181,['d']),
            ('decode',138,180,['c']),
            ('decode',180,181,['d']),
        ]
    finally:
        q.close()
    _check_owner(raw)
