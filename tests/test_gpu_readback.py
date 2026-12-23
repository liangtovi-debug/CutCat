from concurrent.futures import ThreadPoolExecutor
import hashlib
from threading import get_ident

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from lumen.gpu_layers import MonitorGPU
from lumen.gpu_readback import Pack, Pending
from test_gpu_picture import _layer, _solid


def test_transfer_cannot_be_taken_out_of_order():
    pack=object.__new__(Pack)
    pack.device=type('D',(),{'owner':get_ident()})()
    pack.pending=[object()]
    with pytest.raises(RuntimeError,match='order'):
        pack.take(object())


def _roundtrip(gpu):
    if not gpu.ensure_device() or gpu.device.pack is None:
        return False
    device=gpu.device
    shape=(2160,3840)
    def image(n,async_):
        return device.render([_layer(_solid(n,'nv12',72,48))],canvas=shape,
                             owned_image=True,deferred=async_)
    def digest(array):
        return hashlib.sha256(array).digest()
    checks=[digest(image(n,False)) for n in (38,79,159)]
    tickets=[image(n,True) for n in (38,79,159)]
    if not isinstance(tickets[0],Pending):
        assert device.pack.disabled
        return False
    with pytest.raises(RuntimeError,match='order'):
        device.pack.take(tickets[-1])
    images=[device.pack.take(t) for t in tickets]
    assert [digest(frame) for frame in images]==checks
    assert [hashlib.sha256(frame.qimage.constBits()).digest() for frame in images]==checks
    assert device.pack.count==3
    from PySide6.QtGui import QImage
    guard=QImage(images[0].qimage)
    pixels=np.asarray(images[1])[:,:]
    del images[:2]
    # Shallow Qt copies and NumPy slices must pin the backing frame even
    # after the packets themselves are destroyed and slots are recycled.
    for n in (85,92,116,123,161,179,208,218):
        t=image(n,True)
        assert isinstance(t,Pending)
        device.pack.take(t)
    image(85,True)
    device.pack.close()
    assert not device.pack.pending and not device.pack.slots
    assert hashlib.sha256(guard.constBits()).digest()==checks[0]
    assert digest(pixels)==checks[1] and digest(images[0])==checks[2]
    return True


def test_ordered_transfers_or_platform_fallback(monkeypatch):
    app=QApplication.instance() or QApplication([])
    monkeypatch.setenv('CUTCAT_PIN_PACK','1')
    gpu=MonitorGPU()
    if not gpu.prepare_surface():
        assert gpu.disabled
        return
    with ThreadPoolExecutor(1) as pool:
        try:
            if not pool.submit(_roundtrip,gpu).result():
                pytest.skip('No compatible pinned-memory surface')
        finally:
            pool.submit(gpu.close).result()
    app.processEvents()


def test_reserve_uses_distinct_buffers_before_releasing_transient_leases():
    import gc
    import weakref
    pack=object.__new__(Pack)
    leases=[]
    def allocate(w,h):
        assert all(ref() is not None for ref in leases)
        frame=np.empty((h,w,4),np.uint8)
        leases.append(weakref.ref(frame))
        return len(leases),frame
    pack._reserve=allocate
    pack._prime(12,14)
    gc.collect()
    assert len(leases)==8 and all(ref() is None for ref in leases)


def test_primer_stops_at_budget_and_never_reuses_a_displayed_image():
    from types import SimpleNamespace
    import gc
    pack=object.__new__(Pack)
    pack._opaque=True
    pack.slots=[]
    pack.device=SimpleNamespace(gl=SimpleNamespace(glGetError=lambda:0))
    pack.create=lambda n,p:setattr(p._obj,'value',len(pack.slots)+1)
    pack.bind=lambda *_:None
    pack.data=lambda *_:None
    pack._prime(64,36)
    assert len(pack.slots)==8
    first=pack._reserve(64,36)[1]
    first[:] = [111,14,99,255]
    held=first.qimage
    pointer=first.ctypes.data
    del first
    gc.collect()
    next_frame=pack._reserve(64,36)[1]
    assert pointer!=next_frame.ctypes.data
    assert held.pixelColor(2,3).getRgb()==(111,14,99,255)
    assert pack._reserve(64,30) is None


def test_partial_warmup_can_continue_without_preallocating_more():
    pack=object.__new__(Pack)
    attempts=[]
    def allocate(w,h):
        attempts.append((w,h))
        if len(attempts)>2:
            raise MemoryError('low memory')
        return object()
    pack._reserve=allocate
    pack._prime(12,14)
    assert len(attempts)==3
