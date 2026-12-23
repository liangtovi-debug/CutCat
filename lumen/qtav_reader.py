"""In-process Windows UHD decoding via Qt's existing FFmpeg DLLs.

Only the optional bridge built from native/qtav_reader.c sees FFmpeg structs.
Python retains an AVFrame reference for as long as any exported plane lives.
The same CFR scheduler, file-identity checks and fallback clocks are shared
with the other readers. This path is never used by final rendering.
"""
from __future__ import annotations

import ctypes as ct
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from threading import Lock
import weakref

import numpy as np

from . import uhd_pipe
from .gpu_picture import NativePicture
from .timing import round_half_up
from .uhd_reader import _Lane, _original, _description, _CLOCK_ERROR

_I = ct.c_int32
_L = ct.c_int64
_P = ct.c_void_p
_FORMATS=('yuv420p','yuvj420p','nv12','yuv420p10le','p010le')
_NAME='cutcat_qtav.dll'


class _Info(ct.Structure):
    _fields_=[('frames',_L),('duration',_L)] + [(key,_I) for key in
              ('tn','td','an','ad','rn','rd','rotation')]


class _Picture(ct.Structure):
    _fields_=[('owner',_P),('planes',_P*3),('pts',_L),('strides',_I*3)] + [
              (key,_I) for key in ('w','h','format','transfer','primaries','matrix','range')]


def _folder():
    if sys.platform!='win32' or ct.sizeof(_P)!=8 or os.getenv('CUTCAT_DISABLE_QTAV')=='1':
        return None
    if getattr(sys,'frozen',False):
        return Path(sys._MEIPASS)/'lumen'/'qtav'
    if os.environ.get('CUTCAT_USE_QTAV')=='1':
        return Path(__file__).resolve().parents[1]/'build'/'qtav'
    return None


def supports(project):
    folder=_folder()
    return folder is not None and (folder/_NAME).is_file() and uhd_pipe.supports(project)


@lru_cache(maxsize=1)
def _load(folder):
    import PySide6
    library=folder/_NAME
    info=json.loads((folder/'qtav.json').read_bytes())
    if (not isinstance(info,dict) or info.get('format')!=3 or ct.sizeof(_Info)!=48 or ct.sizeof(_Picture)!=80 or
            (not getattr(sys,'frozen',False) and hashlib.sha256(
             (Path(__file__).resolve().parents[1]/'native/qtav_reader.c').read_bytes()).hexdigest()!=info.get('source')) or
            library.is_symlink() or hashlib.sha256(library.read_bytes()).hexdigest()!=info.get('dll')):
        raise ValueError('Unexpected monitor bridge')
    # Resolve the actual Qt runtime next to PySide6. Prevent accidental
    # cross-loading of the DLLs from a separate FFmpeg installation.
    root=Path(PySide6.__file__).resolve().parent
    dependencies=[]
    with os.add_dll_directory(str(root)):
        for name in ('avutil-59.dll','avcodec-61.dll','avformat-61.dll'):
            dependencies.append(ct.CDLL(str(root/name)))
        lib=ct.CDLL(str(library))
    lib._qt_deps=dependencies
    lib.cc_versions.argtypes=[]
    lib.cc_versions.restype=_I
    if not lib.cc_versions():
        raise ValueError('Unexpected monitor ABI')
    lib.cc_cancel.argtypes=[ct.POINTER(_I)]
    lib.cc_cancel.restype=None
    lib.cc_device.argtypes=[]
    lib.cc_device.restype=_P
    lib.cc_unshare.argtypes=[_P]
    lib.cc_unshare.restype=None
    lib.cc_open.argtypes=[ct.c_char_p,_P,_I,ct.POINTER(_I),ct.POINTER(_P),ct.POINTER(_Info)]
    lib.cc_open.restype=_I
    lib.cc_close.argtypes=[_P]
    lib.cc_close.restype=None
    lib.cc_read.argtypes=[_P,_L,ct.POINTER(_Picture)]
    lib.cc_read.restype=_I
    lib.cc_seek.argtypes=[_P,_L]
    lib.cc_seek.restype=_I
    lib.cc_release.argtypes=[_P]
    lib.cc_release.restype=None
    return lib


class _Owner:
    """All plane buffers from one picture share exactly one native reference."""
    def __init__(self,lib,address):
        self.release=weakref.finalize(self,lib.cc_release,address)


def _planes(pic,owner):
    if (not 0<=pic.format<len(_FORMATS) or not 2<=pic.w<=8192 or not 2<=pic.h<=8192
            or (pic.w|pic.h)&1 or pic.w*pic.h>16_777_216):
        raise ValueError('Invalid original picture')
    semi=pic.format in (2,4)
    dtype=np.dtype('<u2' if pic.format in (3,4) else 'u1')
    result=[]
    for i in range(2 if semi else 3):
        h=pic.h//2 if i else pic.h
        w=pic.w//2 if i and not semi else pic.w
        stride=pic.strides[i]
        if not pic.planes[i] or not w*dtype.itemsize<=stride<=1048576:
            raise ValueError('Invalid source plane')
        size=(h-1)*stride+w*dtype.itemsize
        buffer=(ct.c_uint8*size).from_address(pic.planes[i])
        buffer.frame=owner
        buffer.buffer_size=size
        plane=np.ndarray((h,w),dtype=dtype,buffer=buffer,strides=(stride,dtype.itemsize))
        plane.setflags(write=False)
        result.append(plane)
    return tuple(result)


class _DeviceFailure(RuntimeError):
    pass


class _BridgeLane(_Lane):
    def __init__(self,*args):
        super().__init__(*args)
        self._ctx=_P()
        self._slot=self.owner._slot
        self.owner._slot=1-self.owner._slot
        self._stop=_I()
        self._info=_Info()
        self._opening=False

    def _stop_requests(self):
        self.owner.lib.cc_cancel(ct.byref(self._stop))
        super()._stop_requests()

    def _dispose(self):
        if self._ctx:
            self.owner.lib.cc_close(self._ctx)
            self._ctx=_P()
        self.position=self.description=None
        self.reported=False

    def _check_result(self,status):
        self.check()
        if status==-2:
            raise _DeviceFailure('Hardware decoder not available')
        if status:
            raise ValueError(_CLOCK_ERROR)

    def _open(self):
        self.check()
        _original(self.media.path,self.identity,phase='before decoder startup')
        metadata=self._info
        status=self.owner.lib.cc_open(os.fsdecode(self.identity[0]).encode('utf8'),
                      self.owner.device(self._slot) if self.hardware else None,4,
                      ct.byref(self._stop),ct.byref(self._ctx),ct.byref(metadata))
        self._check_result(status)
        if (min(metadata.tn,metadata.td,metadata.an,metadata.ad,metadata.rn,metadata.rd)<=0
                or Fraction(metadata.an,metadata.ad)!=self.rate or Fraction(metadata.rn,metadata.rd)!=self.rate):
            raise ValueError(_CLOCK_ERROR)
        self.tick=Fraction(metadata.tn,metadata.td)
        if (self.tick>1/self.rate or
                abs(metadata.duration*self.tick-metadata.frames/self.rate)>self.tick):
            raise ValueError(_CLOCK_ERROR)

    def preopen(self):
        """Open headers on the decoder worker without allocating an output frame.

        The same single-worker queue owns retire, open, decode and close.
        Reuse the existing dependency future so a failed preopen cannot
        leave a partially validated context for a later read.
        """
        if self._opening or self.cached is not None or self.pending is not None:
            return
        self._retiring = self.pool.submit(self._preopen_after, self._retiring)
        self._opening = True
        self._retirement_observed = False

    def _preopen_after(self, previous):
        if previous is not None:
            previous.result()
        if self._ctx:
            return
        try:
            self._decode(None)
        except InterruptedError:
            # A speculative open cancelled by lane retirement is not a
            # failed release. The owner's close still joins the worker.
            if not (self.stop.is_set() or self.owner.closed or self.owner.cancel.is_set()):
                raise

    def retire_idle(self):
        """Release the old GOP and demuxer promptly, retaining the D3D device."""
        if self.cached is not None and self.pending is None and self._retiring is None:
            self.cached = None
            self._opening = False
            self._retiring = self.pool.submit(self._dispose)
            self._retirement_observed = False

    def _read(self,target):
        if not self._ctx:
            self._open()
        if not 0<=target<self._info.frames:
            raise ValueError(_CLOCK_ERROR)
        hints = getattr(self.owner, '_hints', None)
        if hints is not None:
            hints.request(self, target, self._info.frames)
        stamp=target/self.rate/self.tick
        if ((self.position is None and target>0) or
                (self.position is not None and not self.position<target<=self.position+8)):
            self._check_result(self.owner.lib.cc_seek(self._ctx,int(stamp)))
            self.position=None
        while True:
            self.check()
            pic=_Picture()
            status=self.owner.lib.cc_read(self._ctx,int(stamp),ct.byref(pic))
            holder=_Owner(self.owner.lib,pic.owner) if pic.owner else None
            self._check_result(status)
            number=round_half_up(pic.pts*self.tick*self.rate)
            if (number>target or abs(pic.pts*self.tick-number/self.rate)>self.tick/2 or
                    (self.position is not None and number!=self.position+1)):
                raise ValueError(_CLOCK_ERROR)
            self.position=number
            self.owner._decoded()
            if number!=target:
                continue
            if holder is None or not 0<=pic.format<len(_FORMATS):
                raise ValueError(_CLOCK_ERROR)
            frame=SimpleNamespace(width=pic.w,height=pic.h,rotation=self._info.rotation,
                                  format=SimpleNamespace(name=_FORMATS[pic.format]),interlaced_frame=False,
                                  color_trc=pic.transfer,color_primaries=pic.primaries,
                                  colorspace=pic.matrix,color_range=pic.range)
            description=_description(frame,self.media)
            if self.description is not None and self.description!=description:
                raise ValueError('Native picture format changed during playback')
            self.description=description
            if not self.reported:
                self.owner._opened('qtav-d3d11va' if self.hardware else 'qtav-software')
                self.reported=True
            return NativePicture(pic.w,pic.h,_planes(pic,holder),*description)

    def _decode(self,target):
        # None warms only the verified stream headers, not a frame.
        try:
            try:
                return self._open() if target is None else self._read(target)
            except _DeviceFailure:
                self.check()
                if not self.hardware or self.owner.requested!='auto':
                    raise
                self._dispose()
                self.hardware=False
                self.owner._fallback('D3D11VA')
                return self._open() if target is None else self._read(target)
        except BaseException:
            # A superseded future can fail before take(). It must not
            # leave a partially opened or unvalidated decoder on this lane.
            self._dispose()
            raise


class UHDReader(uhd_pipe.UHDReader):
    _lane_type=_BridgeLane
    seek_in_place=True

    def __init__(self,project,cancel,backend='auto'):
        if not supports(project):
            raise ValueError('Monitor bridge missing')
        try:
            self.lib=_load(_folder())
        except AttributeError as error:
            raise ValueError('Missing monitor bridge entry point') from error
        self._devices=[None,None]
        self._device_locks=[Lock(),Lock()]
        self._slot=0
        self.staged_warmup = os.getenv('CUTCAT_DISABLE_QTAV_SCHEDULER') != '1'
        super().__init__(project,cancel,backend)
        self._hints = None
        if os.name == 'nt' and os.getenv('CUTCAT_READ_AHEAD') != '0':
            from .uhd_cache_hint import ReadAhead
            self._hints = ReadAhead()

    def prepare_headers(self, frame, layers):
        """Warm one forthcoming source without borrowing the active decoder."""
        unique, _, _ = self._requests(frame,layers,preparing=True)
        reserved = self._active | {key for key, _, _ in unique.values()}
        for key, item, _ in unique.values():
            if key not in self._active:
                self._lane(key,item,reserved).preopen()

    def read(self,frame,layers):
        previous = self._active
        images = super().read(frame,layers)
        if self.staged_warmup and previous != self._active:
            for key in previous-self._active:
                lane = self._lanes.get(key)
                if lane is not None:
                    lane.retire_idle()
        return images

    def device(self,slot):
        # Decoder instances own independent AVBufferRefs. Reuse the
        # device rather than rebuilding a D3D context at every hard cut.
        with self._device_locks[slot]:
            if self._devices[slot] is None:
                self._devices[slot]=self.lib.cc_device() or 0
            if not self._devices[slot]:
                raise _DeviceFailure('D3D11VA is unavailable')
            return self._devices[slot]

    def close(self):
        try:
            super().close()
        finally:
            if getattr(self, '_hints', None) is not None:
                self._hints.close()
                self._hints = None
            for i,device in enumerate(self._devices):
                if device:
                    self.lib.cc_unshare(device)
                    self._devices[i]=None
