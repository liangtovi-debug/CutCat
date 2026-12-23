"""Cache warming is optional and does not supply decoder data."""
import os
from threading import Event
from types import SimpleNamespace

import pytest

from lumen import uhd_cache_hint as cache
from lumen.color_picker_source import _source_identity


def test_read_ahead_bounded_sequential_repeated_seek_and_lane_replacement(monkeypatch):
    requests = []
    def record(identity,left,right,stop):
        requests.append((identity,left,right))
    monkeypatch.setattr(cache, '_hint', record)
    window = cache.ReadAhead()
    size = 5*cache._STEP
    a = ('a',1,2,size,4,5)
    b = ('b',1,3,size,4,5)
    lane = SimpleNamespace(identity=a)
    # Drain a worker barrier between phases, without depending on wall time.
    try:
        for target in [-1,200,0,1,1,40,41,60]:
            window.request(lane,target,200)
        window._pool.submit(lambda: None).result(timeout=5)
        window.request(lane,190,200)
        window.request(lane,5,200)
        lane.identity = b
        window.request(lane,6,200)
        window._pool.submit(lambda: None).result(timeout=5)
        assert [r[0] for r in requests] == [a,a,a,a,b]
        assert requests[0][1] == 0 and requests[1][1] == requests[0][2]
        assert requests[2][2]==size and requests[3][1]==size*5//200
        assert all(0 <= left < right <= size and right-left <= cache._MAX
                   for _,left,right in requests)
    finally:
        window.close()
    window.request(lane,130,200)
    assert len(requests)==5


def test_backpressure_never_blocks_a_decoder(monkeypatch):
    entered, release = Event(), Event()
    def hold(identity,left,right,stop):
        entered.set()
        release.wait(5)
    monkeypatch.setattr(cache,'_hint',hold)
    window = cache.ReadAhead()
    lanes = [SimpleNamespace(identity=(str(i),1,i,100*1024**2,0,0)) for i in range(12)]
    try:
        for lane in lanes:
            window.request(lane,0,100)
        assert entered.wait(3)
        assert sum(hasattr(lane,'_ahead') for lane in lanes)==3
    finally:
        release.set()
        window.close()


@pytest.mark.skipif(os.name!='nt', reason='Windows file mapping')
def test_local_view_is_released_on_declined_hint_or_source_change(tmp_path,monkeypatch):
    source = tmp_path/'synthetic.mp4'
    payload = bytes(range(256))*1024
    source.write_bytes(payload)
    proof = _source_identity(source)
    calls = []
    def hint(process,n,region,flags):
        calls.append(region._obj.size)
        return 0
    monkeypatch.setattr(cache,'_windows',lambda: SimpleNamespace(GetDriveTypeW=lambda d:3,
                        GetCurrentProcess=lambda:None, PrefetchVirtualMemory=hint))
    stop = Event()
    cache._hint(proof,65544,98000,stop)
    assert calls==[98000-65544] and source.read_bytes()==payload
    source.write_bytes(payload[:-1])
    cache._hint(proof,0,65536,stop)
    stop.set()
    cache._hint(_source_identity(source),0,65536,stop)
    assert len(calls)==1
    source.unlink()
