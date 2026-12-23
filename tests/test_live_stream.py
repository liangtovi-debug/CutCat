"""Continuous playback uses actual decoders, not a concatenation of proxies."""
from copy import deepcopy
from threading import Thread
import time

import numpy as np
import pytest
from PySide6.QtMultimedia import QAudio

from lumen import live_stream, ui_live_playback
from lumen.timing import sample_boundary
from test_gpu_playback import footage, project, ObserveLayers, _ffmpeg


@pytest.mark.parametrize('first', [0, 3, 11])
def test_pcm_matches_original_mix_and_frame_numbers(project,first):
    original = deepcopy(project)
    gpu = ObserveLayers()
    s = live_stream.Stream(project,first,gpu)
    s.run()
    assert s.done.is_set() and s.error is None
    frames = [s.queue.get_nowait() for _ in range(s.produced)]
    assert [f.frame for f in frames] == list(range(first,14))
    for f in frames:
        assert f.first+s.offset == sample_boundary(f.frame,project.fps)
        assert f.stop+s.offset == sample_boundary(f.frame+1,project.fps)
        assert len(f.pcm) == (f.stop-f.first)*4
    mix = live_stream.compile_audio_mix(project,{m.id:m for m in project.media})
    audio = _ffmpeg(*mix.inputs, '-filter_complex', mix.graph, '-map','[aout]','-f','s16le','-')
    assert b''.join(f.pcm for f in frames) == audio[s.offset*4:]
    assert gpu.playback_frames == 14-first and project == original


def test_cancel_while_clock_stopped_unblocks_producer(project):
    s=live_stream.Stream(project,0,ObserveLayers())
    s.queue=live_stream.Queue(maxsize=1)
    worker=Thread(target=s.run)
    worker.start()
    try:
        until=time.monotonic()+8
        while not s.queue.full() and time.monotonic()<until:
            time.sleep(.015)
        assert s.queue.full()
    finally:
        s.cancel.set()
        worker.join(5)
    assert s.done.is_set() and not worker.is_alive() and s.produced==1
    assert s.error is None


def test_invalid_decoding_cannot_publish_a_partial_frame(project, monkeypatch):
    from io import BytesIO
    def pipe(command, cancel):
        return BytesIO(bytes(100))
    monkeypatch.setattr(live_stream, '_pipe', pipe)
    s=live_stream.Stream(project,0,ObserveLayers())
    s.run()
    assert s.error and s.done.is_set() and s.queue.empty()


def test_only_one_audio_device_and_no_boundary_for_fractional_playback(monkeypatch):
    from types import SimpleNamespace
    from fractions import Fraction
    now=[0.]
    devices=[]
    class Sink:
        def __init__(self,*args):
            devices.append(self)
            self.sent=bytearray()
            self.buffer=0
        def setVolume(self,v): self.v=v
        def setBufferSize(self,n): self.buffer=n
        def bufferSize(self): return self.buffer
        def bytesFree(self): return self.buffer - max(0,len(self.sent)-int(now[0]*48000)*4)
        def write(self,b):
            # Include partial writes as well as fractional frame durations.
            data=b[:888]
            self.sent.extend(data)
            return len(data)
        def start(self):return self
        def state(self):return QAudio.State.ActiveState
        def error(self):return QAudio.Error.NoError
        def reset(self):self.reset_done=True
        def deleteLater(self):pass
    monkeypatch.setattr(ui_live_playback,'QAudioSink',Sink)
    monkeypatch.setattr(ui_live_playback,'monotonic',lambda:now[0])
    p=SimpleNamespace(fps=Fraction(30000,1001),duration_frames=358)
    s=live_stream.Stream(p,0,None)
    s.queue=live_stream.Queue()
    s.produced=s.end
    s.done.set()
    pcm=[]
    image=np.zeros((10,10,4),np.uint8)
    for i in range(s.end):
        a,b=sample_boundary(i,p.fps),sample_boundary(i+1,p.fps)
        data=bytes([i%256])*4*(b-a)
        s.queue.put(live_stream.Packet(i,image,data,a,b))
        pcm.append(data)
    played=[]
    win=SimpleNamespace(audio=SimpleNamespace(volume=lambda: .6,isMuted=lambda: False,device=lambda:None),
                        video=SimpleNamespace(set_proxy=lambda img,i,**kw:played.append(i),isVisible=lambda:False),
                        display_playhead=lambda i:None)
    out=ui_live_playback.LiveOutput(SimpleNamespace(window=win,_push_scope_image=lambda img:None),s)
    for _ in range(2600):
        if out.tick():
            break
        now[0]+=.005
    else:
        pytest.fail('Clock did not drain the final buffer')
    out.close()
    assert len(devices)==1 and devices[0].reset_done and devices[0].v==.6
    assert played==list(range(358))
    assert bytes(devices[0].sent)==b''.join(pcm)
    assert out.stats.samples==s.samples and not out.stats.starvations
