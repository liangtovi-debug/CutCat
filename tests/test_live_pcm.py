"""Regression for the 4.14 s video starvation / rebuffer incident."""

from fractions import Fraction
from io import BytesIO
from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtMultimedia import QAudio

from lumen import live_stream as live, ui_live_playback as ui
from lumen.live_pcm import AudioLane, BLOCK
from lumen.timing import sample_boundary
from test_gpu_playback import footage, project, ObserveLayers, _ffmpeg


def stream(n=450, start=0, fps=Fraction(30000,1001)):
    return live.Stream(SimpleNamespace(fps=fps,duration_frames=n),start,None)


def test_real_split_mix_matches_export_across_a_cut(project):
    s = live.Stream(project,3,ObserveLayers())
    s.audio = AudioLane(s)
    s.run()
    assert not s.error and s.done.is_set() and s.audio.finished.is_set()
    mix = live.compile_audio_mix(project,{m.id:m for m in project.media})
    original = _ffmpeg(*mix.inputs,'-filter_complex',mix.graph,'-map','[aout]','-f','s16le','-')
    sink = BytesIO()
    assert s.audio.write(sink,s.samples*4,0)==s.samples*4
    assert sink.getvalue()==original[4*s.offset:]
    assert all(not s.queue.get_nowait().pcm for _ in range(s.produced))


@pytest.mark.parametrize('n',[0,2,9,-4,16000])
def test_reject_corrupt_device_writes_or_keep_buffer(n):
    lane = AudioLane(stream())
    lane.publish(0,bytes(BLOCK))
    device = SimpleNamespace(write=lambda data:n)
    if n:
        with pytest.raises(RuntimeError):
            lane.write(device,BLOCK,0)
    else:
        assert lane.write(device,BLOCK,0)==0
        assert lane.write(BytesIO(),BLOCK,0)==BLOCK


def test_explicit_cancellation_unblocks_backpressure():
    s = stream()
    lane = AudioLane(s)
    lane.blocks = Queue(maxsize=1)
    started = Event()
    class Source:
        def read(self,n):
            started.set()
            return bytes(n)
    lane.start_reader(Source())
    assert started.wait(2)
    s.cancel.set()
    lane._thread.join(2)
    assert not lane._thread.is_alive() and not s.error


def test_short_or_discontinuous_mix_fails_closed():
    s = stream()
    lane = AudioLane(s)
    with pytest.raises(ValueError):
        lane.publish(1,bytes(4))
    with pytest.raises(ValueError):
        lane.publish(0,bytes(7))
    lane.start_reader(BytesIO(bytes(4)))
    lane.join()
    assert s.error and s.cancel.is_set() and not lane.finished.is_set()


def test_mix_can_cross_several_window_edges_while_picture_reader_is_stuck(monkeypatch):
    s=stream(30*30,fps=Fraction(30))
    s.audio=AudioLane(s)
    def load(window,first):
        stop=min(first+240,s.end)
        data=bytes([first//240])*((stop-first)*1600*4)
        s.audio.publish(first*1600,data)
        return stop,{}, {}, {},data
    monkeypatch.setattr(live._Windows,'_load',load)
    window=live._Windows(s,(),None)
    try:
        window.advance(0)
        assert s.audio.finished.wait(3)
        assert s.audio.published==s.samples
        output=BytesIO()
        assert s.audio.write(output,s.samples*4,0)==s.samples*4
        assert output.getvalue()[::240*1600*4]==bytes([0,1,2,3])
        assert window.stop==240
    finally:
        s.cancel.set()
        window.close()


def test_picture_failure_wakes_backpressured_mix(monkeypatch):
    s=stream(30*60,fps=Fraction(30))
    s.audio=AudioLane(s)
    hit=Event()
    def load(window,first):
        if first==960:
            hit.set()
        data=bytes(240*1600*4)
        s.audio.publish(first*1600,data)
        return first+240,{}, {}, {},data
    monkeypatch.setattr(live,'_windowed',lambda project:True)
    monkeypatch.setattr(live._Windows,'_load',load)
    with pytest.raises(ValueError, match='decoder'):
        with live._soundtrack(s,(),None,None) as window:
            window.advance(0)
            assert hit.wait(3)
            raise ValueError('decoder failed')
    assert s.cancel.is_set() and s.error=='ValueError'


def test_seek_advances_verified_windows_without_a_sample_gap():
    s = stream(800,start=109)
    s.audio = AudioLane(s)
    s.played_samples = sample_boundary(528,s.fps)-s.offset
    class Windows:
        stop=190
        def __init__(self):
            self.pos=sample_boundary(170,s.fps)
            self.opened=[]
        def advance(self,frame):
            assert self.pos==sample_boundary(frame,s.fps) and frame<=self.stop
            if frame==self.stop:
                self.opened.append(frame)
                self.stop+=120
        def read(self,count):
            assert count%4==0
            self.pos+=count//4
            assert self.pos<=sample_boundary(self.stop,s.fps)
    windows=Windows()
    target=s._catch_up(170,495,windows)
    assert target==495 and windows.opened==[190,310,430]
    assert windows.pos==sample_boundary(target,s.fps)
    target=s._catch_up(target,s.end,windows)
    assert 555<=target<=559
    assert s._catch_up(target,s.end,windows)==target
    assert s.repositions==2 and s.discarded==target-170
    s.played_samples=s.samples
    assert s._catch_up(target,s.end,windows)==s.end-1


def test_overloaded_native_decoder_does_not_seek_for_a_short_lag():
    s=stream()
    s.audio=AudioLane(s)
    s.native_decode=True
    s.played_samples=48000*2
    assert s._catch_up(44,300,None)==44
    assert s.repositions==0
    assert s.expired(42,sample_boundary(43,s.fps))
    assert not s.expired(58,sample_boundary(59,s.fps))
    s.last_queued_clock=s.played_samples
    assert s.expired(58,sample_boundary(59,s.fps))


def test_in_process_decoder_does_not_pay_for_a_new_pipe_on_stall():
    s=stream(1400,fps=Fraction(60))
    s.audio=AudioLane(s)
    s.native_decode=True
    s.reader='qtav'
    s.played_samples=48000
    audio=SimpleNamespace(advance=lambda frame:None,read=lambda n:None)
    assert s._catch_up(15,s.end,audio)==67
    assert s.repositions==1 and s.discarded==52
    s.played_samples+=24000
    assert s._catch_up(68,s.end,audio)==68


def test_repeated_qtav_stalls_widen_seek_lead_and_cooldown_until_recovery():
    s=stream(2400,fps=Fraction(60))
    s.audio=AudioLane(s)
    s.native_decode=True
    s.reader='qtav'
    audio=SimpleNamespace(advance=lambda frame:None,read=lambda n:None)
    # First stall uses the short 0.12s lead.
    s.played_samples=48000
    first=s._catch_up(15,s.end,audio)
    assert first==67 and s._seek_streak==1
    # If recovery still fails to publish a fresh picture, widen cooldown & lead.
    s.played_samples+=int(1.8*48000)
    assert s._catch_up(first,s.end,audio)==first  # still inside widened 2.25s cooldown
    s.played_samples+=int(0.6*48000)  # 2.4s after first seek -> played = 204
    second=s._catch_up(first,s.end,audio)
    assert second==204+round(.42*60) and s._seek_streak==2
    # Publishing a timely frame resets the streak back to 0.
    s.last_queued_clock=s.played_samples
    s._seek_streak=0
    s.last_seek_clock=None
    s.played_samples+=48000
    assert s._catch_up(second,s.end,audio)==264+round(.12*60)


def test_sustained_pipe_delay_must_not_black_out_the_monitor():
    s=stream(1400)
    s.audio=AudioLane(s)
    s.native_decode=True
    s.reader='ffmpeg'
    s.played_samples=48000*4
    s.last_queued_clock=s.played_samples-48000//3
    audio=SimpleNamespace(advance=lambda frame:None,read=lambda n:None)
    assert not s.expired(116,sample_boundary(117,s.fps))
    assert s._catch_up(107,s.end,audio)==107
    s.last_queued_clock-=48000//3
    target=s._catch_up(107,s.end,audio)
    assert target>119 and s.repositions==1
    s.played_samples+=48000
    assert s._catch_up(target,s.end,audio)==target


def test_a_slow_first_gop_cannot_trigger_a_seek_loop():
    s=stream(1400)
    s.audio=AudioLane(s)
    audio=SimpleNamespace(advance=lambda frame:None,read=lambda n:None)
    s.played_samples=48000*4
    target=s._catch_up(40,s.end,audio)
    assert target>120
    for step in range(1,32):
        s.played_samples=48000*4+int(1.13*48000)+step*1602
        assert s._catch_up(target+step,s.end,audio)==target+step
    assert s.repositions==1


@pytest.mark.parametrize('fps',[Fraction(30000,1001),Fraction(60000,1001)])
def test_four_second_video_stall_never_restarts_the_pcm_clock(monkeypatch,fps):
    now=[0.]
    class Device:
        def __init__(self,*args):
            self.sent=bytearray()
        def setBufferSize(self,n): self.capacity=n
        def bufferSize(self): return self.capacity
        def bytesFree(self): return self.capacity-max(0,len(self.sent)-int(now[0]*48000)*4)
        def start(self): return self
        def state(self): return QAudio.State.ActiveState
        def error(self): return QAudio.Error.NoError
        def setVolume(self,v): self.volume=v
        def write(self,data):
            self.sent.extend(data[:888])
            return min(888,len(data))
        def reset(self): self.reset_done=True
        def deleteLater(self): pass
    monkeypatch.setattr(ui,'QAudioSink',Device)
    monkeypatch.setattr(ui,'monotonic',lambda:now[0])
    s=stream(round(10*fps),fps=fps)
    s.queue=Queue()  # simulate the whole producer synchronously between ticks
    shown=[]
    win=SimpleNamespace(audio=SimpleNamespace(isMuted=lambda:True,device=lambda:None),
                        video=SimpleNamespace(set_proxy=lambda img,i,**kw:shown.append(i),isVisible=lambda:False),
                        display_playhead=lambda i:None)
    out=ui.LiveOutput(SimpleNamespace(window=win,_push_scope_image=lambda img:None),s)
    pcm=np.arange(s.samples*2,dtype=np.uint16).tobytes()
    s.audio.publish(0,pcm)
    image=np.zeros((8,8,4),np.uint8)
    first=round(fps)
    def push(left,right):
        for i in range(left,right):
            s.queue.put_nowait(live.Packet(i,image,b'',sample_boundary(i,fps),sample_boundary(i+1,fps)))
            s.produced+=1
    push(0,first)
    for i in range(1028):
        now[0]=i*.005
        assert not out.tick()
    assert shown[-1]==first-1 and not out.buffering
    assert abs(out.clock/48000-5.135)<.011
    assert out.stats.picture_waits==1
    assert out.audible_frame()==int(out.clock*fps/48000)
    assert out.audible_frame()>shown[-1]+4*fps
    target=s._catch_up(first,s.end,SimpleNamespace(advance=lambda frame:None,read=lambda n:None))
    assert 6.05<target/float(fps)<6.2
    push(target,s.end)
    s.done.set()
    for i in range(1028,2020):
        now[0]=i*.005
        if out.tick():
            break
    else:
        pytest.fail('device did not drain')
    assert bytes(out.sink.sent)==pcm and out.sink.volume==0
    assert shown==[*range(first),*range(target,s.end)]
    assert out.stats.skipped==s.discarded and out.stats.starvations==0
    assert out.stats.samples==s.samples
    out.close()
