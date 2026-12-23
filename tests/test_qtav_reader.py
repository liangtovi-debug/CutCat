"""Native bridge tests. No downloads, no user media, no private ABI offsets."""
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import gc
import subprocess
import sys

import numpy as np
import pytest

from lumen import qtav_reader as reader
from lumen.media import ffmpeg_binary,probe
from lumen.model import Clip,Project
from lumen.uhd_reader import OriginalChanged
from scripts import build_qtav as builder


def test_prebuilt_bridge_requires_verified_archive_and_explicit_platform(tmp_path):
    assert builder.bundle_args(tmp_path,'win32',{})==[]
    with pytest.raises(ValueError):
        builder.bundle_args(tmp_path,'win32',{'CUTCAT_QTAV_HEADERS':'bad'})
    with pytest.raises(ValueError):
        builder.bundle_args(tmp_path,'linux',{'CUTCAT_QTAV_HEADERS':'a','CUTCAT_QTAV_ZIG':'b'})
    if sys.platform=='win32':
        archive=tmp_path/builder.ARCHIVE
        archive.write_bytes(b'test')
        with pytest.raises(ValueError,match='archive'):
            builder.build(Path('no-compiler'),archive,tmp_path)


def test_source_runtime_does_not_pick_up_arbitrary_libraries(monkeypatch):
    monkeypatch.delenv('CUTCAT_USE_QTAV',raising=False)
    assert reader._folder() is None
    monkeypatch.setenv('CUTCAT_USE_QTAV','1')
    monkeypatch.setenv('CUTCAT_DISABLE_QTAV','1')
    assert reader._folder() is None


def test_reject_incomplete_or_replaced_bridge_before_loading(tmp_path,monkeypatch):
    (tmp_path/'qtav.json').write_text('{"format":3,"dll":"wrong"}',encoding='ascii')
    (tmp_path/builder.DLL).write_bytes(b'wrong')
    monkeypatch.setattr(reader.ct,'CDLL',lambda *_:pytest.fail('native loader was called'))
    with pytest.raises(ValueError, match='bridge'):
        reader._load(tmp_path)


@pytest.mark.parametrize('layout',range(5))
def test_native_views_keep_frame_alive_and_free_once(layout):
    # Padded non-contiguous planes must survive both decoder close and
    # numpy slicing, and cannot publish an invalid stride.
    h,w=6,8
    pic=reader._Picture(w=w,h=h,format=layout)
    slabs=[]
    for i in range(3):
        slab=(reader.ct.c_uint8*256)()
        slabs.append(slab)
        pic.planes[i]=reader.ct.addressof(slab)
        pic.strides[i]=32
        slab[32]=24
    freed=[]
    owner=reader._Owner(SimpleNamespace(cc_release=freed.append),99)
    planes=reader._planes(pic,owner)
    view=planes[-1][1:]
    del owner,planes
    gc.collect()
    assert not freed and view[0,0]==24 and not view.flags.writeable
    del view
    gc.collect()
    assert freed==[99]
    pic.strides[0]=1
    with pytest.raises(ValueError):
        reader._planes(pic,None)


@pytest.fixture
def bridge_project(tmp_path,monkeypatch):
    if sys.platform!='win32' or not (builder.ROOT/'build/qtav'/builder.DLL).is_file():
        pytest.skip('Requires a locally compiled Windows x64 QtAV bridge')
    monkeypatch.setenv('CUTCAT_USE_QTAV','1')
    monkeypatch.delenv('CUTCAT_DISABLE_QTAV',raising=False)
    path=tmp_path/'画面.mp4'
    subprocess.run([ffmpeg_binary(),'-nostdin','-v','error','-f','lavfi','-i',
                    'testsrc2=size=1920x1080:rate=30000/1001:duration=0.6','-pix_fmt','yuv420p',
                    '-c:v','libx264','-preset','veryfast','-bf','2','-g','8','-movie_timescale','30000','-colorspace','bt709',
                    '-color_primaries','bt709','-color_trc','bt709',str(path)],check=True,timeout=30)
    item=probe(path)
    return Project(width=1920,height=1080,fps_num=60000,fps_den=1001,media=[item],
                   clips=[Clip('v',item.id,0,0,0,36)])


@pytest.mark.parametrize('rate',[(60,1),(60000,1001),(50,1),(24,1)])
def test_next_sample_prediction_does_not_drift_across_fractional_timeline(rate):
    from fractions import Fraction
    from lumen.uhd_reader import sample_clock,repeats_next
    item=SimpleNamespace(fps_num=30000,fps_den=1001)
    clip=Clip('s','m',0,14,7,30000)
    fps=Fraction(*rate)
    clock=sample_clock(clip,item,fps)
    def source(frame):
        return int((clip.timing.source_in+(frame-clip.start)*clip.speed)*Fraction(30000,1001)/fps)
    for frame in [14,15,16,999,1000,1001,1002,1003,23695,24024,24025,25888,25919]:
        assert repeats_next(clock,frame)==(source(frame)==source(frame+1))


def test_bridge_pts_seek_reuse_and_plane_values(bridge_project):
    p=bridge_project
    raw=subprocess.check_output([ffmpeg_binary(),'-nostdin','-v','error','-i',p.media[0].path,
                '-an','-pix_fmt','yuv420p','-f','rawvideo','pipe:1'],timeout=25)
    size=1920*1080*3//2
    stream=reader.UHDReader(p,Event(),backend='software')
    try:
        stream.prepare(0,p.clips)
        held=None
        for n in (0,1,2,35,14,15,12,11,34):
            image,=stream.read(n,p.clips)
            assert image.format=='yuv420p'
            if n==0:
                held=image
            if n==1:
                assert held is image
            assert b''.join(x.tobytes() for x in image.pixels)==raw[n//2*size:(n//2+1)*size]
        assert stream.backend=='qtav-software'
        assert stream.reused_frames==2
    finally:
        stream.close()
    gc.collect()
    assert b''.join(x.tobytes() for x in held.pixels)==raw[:size]


def test_prefetched_seek_reuses_the_validated_codec(bridge_project,monkeypatch):
    from lumen.uhd_prefetch import Prefetch
    from lumen import uhd_prefetch
    p=bridge_project
    stop=Event()
    # Two frames plus one lookahead. Force the target out of the FIFO.
    monkeypatch.setattr(uhd_prefetch,'MAX_BYTES',14*1024**2)
    raw=reader.UHDReader(p,stop,'software')
    q=Prefetch(raw,p,[(0,36,p.clips)],stop)
    try:
        first,=q.read(0,p.clips)
        tail,=q.read(34,p.clips)
        again,=q.read(0,p.clips)
        assert raw.opens==1
        assert not np.array_equal(first.pixels[0],tail.pixels[0])
        for a,b in zip(first.pixels,again.pixels):
            np.testing.assert_array_equal(a,b)
    finally:
        q.close()
    assert raw.closed and not q._worker.is_alive()


def test_bridge_clock_mismatch_never_publishes_a_frame(bridge_project):
    p=bridge_project
    p.media[0]=replace(p.media[0],fps_num=24000)
    stream=reader.UHDReader(p,Event(),'software')
    try:
        for frame in (0,1):
            with pytest.raises(ValueError,match='constant-rate'):
                stream.read(frame,p.clips)
            assert all(not lane._ctx for lane in stream._lanes.values())
    finally:
        stream.close()


def test_bridge_revalidates_repeat_and_reaps_cancelled_work(bridge_project,monkeypatch):
    from lumen import uhd_reader
    p=bridge_project
    stop=Event()
    stream=reader.UHDReader(p,stop,'software')
    try:
        stream.read(0,p.clips)
        monkeypatch.setattr(uhd_reader,'_source_identity',lambda path:('changed',))
        with pytest.raises(OriginalChanged):
            stream.read(1,p.clips)
        stop.set()
        with pytest.raises(InterruptedError):
            stream.read(2,p.clips)
    finally:
        stream.close()
    assert not stream._lanes


def test_preopen_retires_the_previous_decoder_before_warming_another_on_the_same_lane(monkeypatch):
    from threading import current_thread
    trace=[]
    class Fake(reader._BridgeLane):
        def _open(self):
            self.check()
            trace.append(('open',current_thread()))
            self._ctx=reader._P(11)
        def _dispose(self):
            if self._ctx:
                trace.append(('close',current_thread()))
                self._ctx=reader._P()
        def _read(self,target):
            assert self._ctx.value==11
            trace.append(('read',current_thread()))
            return target
    owner=SimpleNamespace(requested='software', _slot=0,closed=False,cancel=Event(),
                          _check=lambda:None,lib=SimpleNamespace(cc_cancel=lambda *_:None))
    lane=Fake(owner,None,SimpleNamespace(fps_num=30,fps_den=1))
    try:
        lane.preopen()
        pending=lane._retiring
        lane.preopen()
        assert lane._retiring is pending
        lane._retiring.result(timeout=2)
        assert [k for k,_ in trace]==['open']
        lane.request(1)
        assert lane.take(1)==(1,True)
        lane.retire_idle()
        assert lane.cached is None
        lane.preopen()
        lane.request(3)
        assert lane.take(3)==(3,True)
    finally:
        lane.close()
    assert [k for k,_ in trace]==['open','read','close','open','read','close']
    assert len({tid for _,tid in trace})==1 and trace[0][1] is not current_thread()


@pytest.mark.parametrize('action',['cancel','bad-header'])
def test_failed_speculative_headers_do_not_publish_a_partially_open_decoder(action):
    entered=Event()
    released=Event()
    class Fake(reader._BridgeLane):
        def _open(self):
            self._ctx=reader._P(17)
            entered.set()
            if action=='cancel':
                assert self.stop.wait(2)
                self.check()
            raise ValueError('bad stream')
        def _dispose(self):
            if self._ctx:
                self._ctx=reader._P()
                released.set()
        def _read(self,target):
            pytest.fail('Failed headers must block any frame read')
    owner=SimpleNamespace(requested='software', _slot=0,closed=False,cancel=Event(),
                          _check=lambda:None,lib=SimpleNamespace(cc_cancel=lambda *_:None))
    lane=Fake(owner,None,SimpleNamespace(fps_num=30,fps_den=1))
    try:
        lane.preopen()
        assert entered.wait(2)
        if action=='bad-header':
            lane.request(1)
            with pytest.raises(ValueError,match='bad stream'):
                lane.take(1)
    finally:
        lane.close()
    assert not lane._ctx and released.is_set()


def test_hardware_download_reuse_never_overwrites_an_outstanding_plane(bridge_project):
    """Force more live frames than cached slots, then seek and close the reader."""
    p = bridge_project
    stream = reader.UHDReader(p,Event(),backend='auto')
    borrowed = []
    try:
        for i in range(9):
            image, = stream.read(2*i,p.clips)
            if stream.backend != 'qtav-d3d11va':
                pytest.skip('Direct3D video decoding unavailable on this host')
            assert image.format == 'nv12'
            # A non-owning slice of only one chroma plane keeps the whole
            # download alive even after its parent picture has been dropped.
            sample = image.pixels[1][7::9,5::13]
            borrowed.append((sample,sample.copy()))
        assert len({v.ctypes.data for v,_ in borrowed})==9
        # Keep alternate leases. Returned addresses may be recycled only
        # for frames whose last Python consumer already let go.
        first_slots = {v.ctypes.data for v,_ in borrowed[:6:2]}
        borrowed = borrowed[1::2]
        reused = set()
        for i in (9,10,11,12,13,14,15,16,17,1,0,15,6):
            image, = stream.read(2*i,p.clips)
            reused.add(image.pixels[1][7::9,5::13].ctypes.data)
        assert reused.intersection(first_slots)
    finally:
        stream.close()
    gc.collect()
    for view,reference in borrowed:
        np.testing.assert_array_equal(view,reference)
        assert not view.flags.writeable
