"""Ordered GL readback into Qt-owned images on capable Windows adapters.

Only the GL owner thread submits, waits or releases a transfer. A ticket
holds the backing image and pixel-pack buffer until the GL fence signals.
Ordinary render calls and unsupported devices retain synchronous readback.
"""
from __future__ import annotations

import ctypes as ct
import os
import weakref

import numpy as np

from .gpu_picture import ImageFrame
from threading import get_ident
from time import monotonic

_AMD_EXTERNAL=0x9160
_PIXEL_PACK=0x88EB
_STREAM_READ=0x88E1
_GPU_COMPLETE=0x9117
_FLUSH=1
_SIGNALED=(0x911A,0x911C)
_TIMEOUT=0x911B
_RGBA=0x1908
_U8=0x1401
_MAX_SLOTS=8
_MAX_PACK_BYTES=256*1024**2
_ALIGN=4096


class Pending:
    def __init__(self, target, name, sync):
        self._target=target
        self.name=name
        self.sync=sync
        self.shape=target.shape


class Pack:
    """AMD_pinned_memory, desktop GL, at most three outstanding frames."""

    def __init__(self, device):
        self.device=device
        self.pending=[]
        self.slots=[]
        self.disabled=False
        self.count=0
        self._warm=os.getenv("CUTCAT_WARM_READBACK")!="0"
        self._opaque=os.getenv("CUTCAT_PACK_RGBA")!="1"
        def bind(name, restype, *signature):
            address=int(device.context.getProcAddress(name))
            if address<65536:
                raise ValueError('Unavailable OpenGL transfer function')
            return ct.WINFUNCTYPE(restype,*signature)(address)
        u,i,p=ct.c_uint,ct.c_int,ct.c_void_p
        self.create=bind(b'glGenBuffers',None,i,ct.POINTER(u))
        self.bind=bind(b'glBindBuffer',None,u,u)
        self.data=bind(b'glBufferData',None,u,ct.c_ssize_t,p,u)
        self.delete=bind(b'glDeleteBuffers',None,i,ct.POINTER(u))
        self.read=bind(b'glReadPixels',None,i,i,i,i,u,u,p)
        self.fence=bind(b'glFenceSync',p,u,u)
        self.wait=bind(b'glClientWaitSync',u,p,u,ct.c_ulonglong)
        self.free=bind(b'glDeleteSync',None,p)
        self.finish=bind(b'glFinish',None)
        self.flush=bind(b'glFlush',None)

    def _reserve(self,width,height):
        from PySide6.QtGui import QImage
        size=width*height*4
        if not (2<=width<=4096 and 2<=height<=4096 and size<=4096*2160*4):
            return None
        # Every exported NumPy view and each implicitly shared Qt copy
        # retains the same unique buffer exporter. Never overwrite a live
        # monitor, secondary display, sampler or pending transfer.
        slot=next((s for s in self.slots if s[1].size==size and
                   (s[2] is None or s[2]() is None)),None)
        if slot is None:
            reserved=sum(s[1].size+_ALIGN-1 for s in self.slots)
            if len(self.slots)>=_MAX_SLOTS or size+_ALIGN-1+reserved>_MAX_PACK_BYTES:
                return None
            raw=np.empty(size+_ALIGN-1,dtype=np.uint8)
            offset=(-raw.ctypes.data)%_ALIGN
            buf=raw[offset:offset+size]
            name=ct.c_uint()
            self.create(1,ct.byref(name))
            if not name.value:
                raise RuntimeError('GPU transfer allocation failed')
            self.bind(_AMD_EXTERNAL,name)
            try:
                self.data(_AMD_EXTERNAL,size,buf.ctypes.data,_STREAM_READ)
            finally:
                self.bind(_AMD_EXTERNAL,0)
            if self.device.gl.glGetError():
                self.delete(1,ct.byref(name))
                self.disabled=True
                return None
            slot=[name,buf,None]
            self.slots.append(slot)
        lease=(ct.c_uint8*size).from_buffer(slot[1])
        slot[2]=weakref.ref(lease)
        root=np.ndarray((height,width,4),dtype=np.uint8,buffer=lease)
        image=root.view(ImageFrame)
        # This target is the completed monitor, cleared to opaque black.
        # Source-over blending preserves alpha=1 even on masked layers.
        # RGBX avoids the raster UI converting already opaque RGBA pixels.
        fmt = QImage.Format.Format_RGBX8888 if self._opaque else QImage.Format.Format_RGBA8888
        image.qimage=QImage(root.data,width,height,width*4,fmt)
        if (image.qimage.isNull() or
                np.frombuffer(image.qimage.constBits(),np.uint8).ctypes.data!=root.ctypes.data):
            self.disabled=True
            return None
        return slot[0],image

    def _prime(self,w,h):
        # Register the existing pool before playback clock starts. Keeping
        # the temporary leases prevents _reserve from reusing the same slot.
        leases=[]
        for _ in range(_MAX_SLOTS):
            try:
                slot = self._reserve(w,h)
            except MemoryError:
                break
            if slot is None:
                break
            leases.append(slot)

    def submit(self,w,h):
        if self.disabled:
            return None
        if self.device.owner!=get_ident() or len(self.pending)>=3:
            raise RuntimeError('Invalid GPU readback queue')
        self.device._check()
        if self._warm and not self.slots and w*h>=3840*2160:
            self._prime(w,h)
            if self.disabled:
                return None
        slot=self._reserve(w,h)
        if slot is None:
            return None
        name,image=slot
        submitted=False
        sync=None
        try:
            self.bind(_PIXEL_PACK,name)
            try:
                self.device._check()
                self.read(0,0,w,h,_RGBA,_U8,None)
                self.device._check()
                sync=self.fence(_GPU_COMPLETE,0)
                if not sync:
                    raise RuntimeError('GPU transfer fence unavailable')
                self.flush()
            finally:
                self.bind(_PIXEL_PACK,0)
            item=Pending(image,name,sync)
            self.pending.append(item)
            submitted=True
            self.count+=1
            return item
        finally:
            if not submitted:
                self.finish()
                if sync:
                    self.free(sync)
                self.disabled=True

    def _release(self,item):
        self.free(item.sync)
        item.sync=None

    def take(self,item):
        if self.device.owner!=get_ident() or not self.pending or self.pending[0] is not item:
            raise RuntimeError('Out of order GPU readback')
        device=self.device
        if not device.context.makeCurrent(device.surface):
            raise RuntimeError('Monitor context lost')
        try:
            until=monotonic()+5
            while True:
                state=self.wait(item.sync,_FLUSH,5_000_000)
                if state in _SIGNALED:
                    break
                if state!=_TIMEOUT or monotonic()>=until:
                    raise RuntimeError('GPU transfer stalled')
            self._release(item)
            self.pending.pop(0)
            target,item._target=item._target,None
            device._check()
            return target
        finally:
            device.context.doneCurrent()

    def close(self):
        if not self.slots:
            return
        d=self.device
        if d.owner!=get_ident() or not d.context.makeCurrent(d.surface):
            raise RuntimeError('Cannot drain GPU readback')
        try:
            self.finish()
            for item in self.pending:
                self._release(item)
                item._target=None
            self.pending.clear()
            for name,_,_ in self.slots:
                self.delete(1,ct.byref(name))
            self.slots.clear()
        finally:
            d.context.doneCurrent()
