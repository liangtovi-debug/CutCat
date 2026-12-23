"""Bounded Windows file cache hints for the next part of a local camera file.

The byte range is a bitrate estimate, never a decoder seek. The OS can
decline the hint. No picture, clock, source proof or stream position is
supplied by this module.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import mmap
import os
from threading import BoundedSemaphore, Event

import numpy as np

_STEP = 5 * 1024**2
_MAX = 2 * _STEP


class _Range(ct.Structure):
    _fields_ = [('start', ct.c_void_p), ('size', ct.c_size_t)]


@lru_cache(maxsize=1)
def _windows():
    lib = ct.WinDLL('kernel32')
    lib.GetCurrentProcess.argtypes = []
    lib.GetCurrentProcess.restype = ct.c_void_p
    lib.GetDriveTypeW.argtypes = [ct.c_wchar_p]
    lib.GetDriveTypeW.restype = ct.c_uint
    lib.PrefetchVirtualMemory.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(_Range), ct.c_ulong]
    lib.PrefetchVirtualMemory.restype = ct.c_int
    return lib


def _hint(identity, left, right, stop):
    if stop.is_set() or not 0 <= left < right <= identity[3] or right-left > _MAX:
        return
    try:
        lib = _windows()
        drive = os.path.splitdrive(identity[0])[0]
        if len(drive) != 2 or lib.GetDriveTypeW(drive + os.sep) not in (2, 3):
            return
        with open(identity[0], 'rb', buffering=0) as src:
            stat = os.fstat(src.fileno())
            if (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns) != identity[1:]:
                return
            start = left - left % mmap.ALLOCATIONGRANULARITY
            with mmap.mmap(src.fileno(),right-start,access=mmap.ACCESS_READ,offset=start) as buf:
                if stop.is_set():
                    return
                view = np.frombuffer(buf, np.uint8)
                try:
                    region = _Range(view.ctypes.data + left-start, right-left)
                    lib.PrefetchVirtualMemory(lib.GetCurrentProcess(),1,ct.byref(region),0)
                finally:
                    del view
    except (OSError, AttributeError, OverflowError, MemoryError, ValueError, BufferError):
        # The decoder independently validates each source and reports errors.
        return


class ReadAhead:
    """One read-only view at a time, at most two waiting hints per transport."""
    def __init__(self):
        self._stop = Event()
        self._capacity = BoundedSemaphore(3)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-disk')

    def request(self, lane, target, frames):
        identity = lane.identity
        size = identity[3]
        if self._stop.is_set() or size < 16*1024**2 or not 0 <= target < frames:
            return
        pos = size * target // frames
        src, lower, upper = getattr(lane, '_ahead', (None, 0, 0))
        if src != identity or not lower <= pos < upper:
            lower = upper = pos
        if min(size, pos+_STEP) <= upper or not self._capacity.acquire(blocking=False):
            return
        right = min(size, pos+_MAX)
        try:
            job = self._pool.submit(_hint, identity, upper, right, self._stop)
        except RuntimeError:
            self._capacity.release()
            return
        job.add_done_callback(lambda _: self._capacity.release())
        lane._ahead = (identity, max(lower, pos-_STEP), right)

    def close(self):
        self._stop.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
