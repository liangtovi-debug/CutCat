"""The GPU owner and the single temporal analysis lane must agree on each sample."""
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import live_stream
from test_live_portrait import scene
from test_live_uhd import graph
from test_gpu_picture import _solid


def transport(monkeypatch):
    p,clip = scene(1280,720)
    g = graph(p)
    s = live_stream.Stream(p,3,g.gpu,quality='native')
    s.reader = 'qtav'
    s.audio = object()
    packets = []
    s._send = packets.append
    audio = SimpleNamespace(advance=lambda at: None,read=lambda count: b'')
    src = [_solid(i+30) for i in range(10)]
    reader = SimpleNamespace(backend='test',decoded_frames=0,reused_frames=0,
                             peak_bytes=0,prepare=lambda *args: None,
                             read=lambda at,layers: (src[at//2],))
    monkeypatch.setenv('CUTCAT_PORTRAIT_PIPELINE','1')
    monkeypatch.setenv('CUTCAT_PORTRAIT_PACK','0')
    return g,s,clip,reader,audio,packets


@pytest.mark.parametrize('pipeline',[True,False])
def test_native_timeline_repeats_and_boundary(monkeypatch,pipeline):
    g,s,c,reader,audio,packets = transport(monkeypatch)
    if not pipeline:
        monkeypatch.setenv('CUTCAT_PORTRAIT_PIPELINE','0')
    calls = []
    main = get_ident()
    render = g.gpu.device.render
    def check_gl(*a,**kw):
        assert get_ident()==main
        return render(*a,**kw)
    def apply(clip,at,rgba,cancel):
        calls.append((at,get_ident()))
        out = rgba.copy()
        out[...,0] += at
        return out
    g.gpu.device.render = check_gl
    g.portrait.apply = apply
    try:
        s._native_frames(reader,g,audio,[(3,6,(c,)),(6,9,(c,))])
        assert [p.frame for p in packets]==list(range(3,9))
        assert [p.stop for p in packets]==[i*1600 for i in range(1,7)]
        assert [t for t,_ in calls]==[3,4,6,8]
        assert all((owner!=main)==pipeline for _,owner in calls)
        assert len({owner for _,owner in calls})==1
        fields = [batch[0][-1] for batch,_,opts in g.gpu.device.calls if not opts.get('analysis')]
        np.testing.assert_allclose([field[0,0,0]*255 for field in fields],[3,4,4,6,6,8])
        assert not g._fields
    finally:
        g.close()
    assert g._field_pool is None


def test_analysis_exception_reaches_transport_and_all_futures_are_released(monkeypatch):
    g,s,c,reader,audio,packets = transport(monkeypatch)
    def fail(*args):
        raise ValueError('invalid matte')
    g.portrait.apply = fail
    try:
        with pytest.raises(ValueError,match='invalid matte'):
            s._native_frames(reader,g,audio,[(3,9,(c,))])
        assert not packets
    finally:
        g.close()
    assert not g._fields and not g._analysis_cache and g._field_pool is None


def test_audio_deadline_and_jump_never_leave_late_analysis_across_a_cut(monkeypatch):
    g,s,c,reader,audio,packets = transport(monkeypatch)
    g.portrait.apply = lambda clip,at,rgba,cancel: rgba
    s.expired = lambda frame,stop: frame==4
    s._catch_up = lambda frame,right,audio,lead: right if frame==6 else frame
    try:
        s._native_frames(reader,g,audio,[(3,7,(c,)),(7,9,(c,))])
        assert [x.frame for x in packets]==[3,5,7,8]
        assert not g._fields
    finally:
        g.close()


def test_cancel_does_not_present_buffered_frame(monkeypatch):
    g,s,c,reader,audio,packets = transport(monkeypatch)
    g.portrait.apply = lambda clip,at,rgba,cancel: rgba
    schedule = g.prepare_corrections
    def prepare(*args):
        schedule(*args)
        s.cancel.set()
    g.prepare_corrections = prepare
    try:
        s._native_frames(reader,g,audio,[(3,8,(c,))])
    finally:
        g.close()
    assert not packets and not g._fields and not g._analysis_cache
