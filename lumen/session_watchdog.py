"""4-8 Hour Long-Session Memory & Leak Watchdog (zero external dependencies).

Measures real OS process RSS / private memory via Windows ``psapi.dll``
(``GetProcessMemoryInfo``) or POSIX ``resource.getrusage``, tracks rolling
session telemetry, and runs periodic bounded hygiene (GC + decoder pool trim +
preview cache eviction) so multi-hour 4K editing sessions stay flat-line in RAM.
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import os
import sys
import threading
import time
from typing import Any, Callable


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ('cb', ctypes.c_uint32),
        ('PageFaultCount', ctypes.c_uint32),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
        ('PrivateUsage', ctypes.c_size_t),
    ]


class _MACH_TASK_BASIC_INFO_64(ctypes.Structure):
    """The current resident and peak sizes returned by macOS ``task_info``."""

    _fields_ = [
        ('virtual_size', ctypes.c_uint64),
        ('resident_size', ctypes.c_uint64),
        ('resident_size_max', ctypes.c_uint64),
        ('user_time_seconds', ctypes.c_int32),
        ('user_time_microseconds', ctypes.c_int32),
        ('system_time_seconds', ctypes.c_int32),
        ('system_time_microseconds', ctypes.c_int32),
        ('policy', ctypes.c_int32),
        ('suspend_count', ctypes.c_int32),
    ]


def _sample_macos_memory() -> tuple[float, float, float] | None:
    """Read current and peak process memory from the macOS Mach task API."""
    try:
        libsystem = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
        mach_task_self = libsystem.mach_task_self
        mach_task_self.argtypes = []
        mach_task_self.restype = ctypes.c_uint32
        task_info = libsystem.task_info
        task_info.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(_MACH_TASK_BASIC_INFO_64),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        task_info.restype = ctypes.c_int32
        info = _MACH_TASK_BASIC_INFO_64()
        count = ctypes.c_uint32(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_int32))
        # TASK_BASIC_INFO_64 is the stable flavor exposed by mach/task_info.h.
        if task_info(mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count)) != 0:
            return None
        mib = 1024.0 * 1024.0
        rss_mb = info.resident_size / mib
        peak_mb = info.resident_size_max / mib
        return rss_mb, peak_mb, rss_mb
    except Exception:
        return None


def sample_process_memory() -> dict[str, float]:
    """Return current process RSS, peak RSS, and private working memory in MiB."""
    rss_mb = 0.0
    peak_mb = 0.0
    private_mb = 0.0
    if sys.platform == 'win32':
        try:
            k32 = ctypes.WinDLL('kernel32', use_last_error=True)
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), ctypes.c_uint32,
            ]
            k32.K32GetProcessMemoryInfo.restype = ctypes.c_int32
            hproc = k32.GetCurrentProcess()
            counters = _PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            if k32.K32GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                rss_mb = counters.WorkingSetSize / (1024.0 * 1024.0)
                peak_mb = counters.PeakWorkingSetSize / (1024.0 * 1024.0)
                private_mb = counters.PrivateUsage / (1024.0 * 1024.0)
        except Exception:
            pass
    else:
        try:
            if sys.platform == 'darwin':
                mach_memory = _sample_macos_memory()
                if mach_memory is not None:
                    rss_mb, peak_mb, private_mb = mach_memory
                else:
                    import resource
                    ru = resource.getrusage(resource.RUSAGE_SELF)
                    rss_mb = ru.ru_maxrss / (1024.0 * 1024.0)
                    peak_mb = rss_mb
                    private_mb = rss_mb
            else:
                import resource
                ru = resource.getrusage(resource.RUSAGE_SELF)
                rss_mb = ru.ru_maxrss / 1024.0
                peak_mb = rss_mb
                private_mb = rss_mb
        except Exception:
            pass
    return {
        'rss_mb': round(rss_mb, 2),
        'peak_rss_mb': round(peak_mb, 2),
        'private_mb': round(private_mb, 2),
    }


@dataclass(frozen=True)
class WatchdogSnapshot:
    utc: str
    uptime_sec: float
    rss_mb: float
    peak_rss_mb: float
    private_mb: float
    gc_objects: int
    hygiene_runs: int
    warning: str = ''


class LongSessionWatchdog:
    """Tracks RSS/GC health across 4-8 hour sessions and triggers safe cache trims."""

    def __init__(
        self,
        *,
        soft_rss_limit_mb: float = 2048.0,
        hard_rss_limit_mb: float = 3584.0,
    ):
        self._lock = threading.RLock()
        self._started = time.monotonic()
        self.soft_rss_limit_mb = float(soft_rss_limit_mb)
        self.hard_rss_limit_mb = float(hard_rss_limit_mb)
        self._samples: deque[WatchdogSnapshot] = deque(maxlen=480)
        self._trim_callbacks: list[tuple[str, Callable[[bool], None]]] = []
        self._hygiene_runs: int = 0
        self._baseline_rss_mb: float = sample_process_memory()['rss_mb']

    def register_trim_callback(self, name: str, callback: Callable[[bool], None]) -> None:
        """Register a subsystem cache trimmer receiving ``aggressive: bool``."""
        with self._lock:
            self._trim_callbacks = [(n, fn) for n, fn in self._trim_callbacks if n != name]
            self._trim_callbacks.append((name, callback))

    def sample_and_maintain(self, *, force_hygiene: bool = False) -> WatchdogSnapshot:
        """Record a memory sample and run bounded hygiene when over soft/hard budget."""
        mem = sample_process_memory()
        rss = mem['rss_mb']
        aggressive = rss >= self.hard_rss_limit_mb
        need_trim = bool(force_hygiene or rss >= self.soft_rss_limit_mb)
        if need_trim:
            self.run_hygiene(aggressive=aggressive)
            mem = sample_process_memory()
            rss = mem['rss_mb']

        warning = ''
        if rss >= self.hard_rss_limit_mb:
            warning = f'High memory pressure ({rss:.0f} MiB >= {self.hard_rss_limit_mb:.0f} MiB); aggressive cache trim active.'
        elif rss >= self.soft_rss_limit_mb:
            warning = f'Elevated memory usage ({rss:.0f} MiB >= {self.soft_rss_limit_mb:.0f} MiB); soft cache trim triggered.'

        snap = WatchdogSnapshot(
            utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
            uptime_sec=round(time.monotonic() - self._started, 1),
            rss_mb=mem['rss_mb'],
            peak_rss_mb=mem['peak_rss_mb'],
            private_mb=mem['private_mb'],
            gc_objects=len(gc.get_objects()),
            hygiene_runs=self._hygiene_runs,
            warning=warning,
        )
        with self._lock:
            self._samples.append(snap)
        return snap

    def run_hygiene(self, *, aggressive: bool = False) -> dict[str, Any]:
        """Reclaim stale decoder pools, preview caches, and cyclic Python garbage."""
        trimmed: list[str] = []
        with self._lock:
            callbacks = list(self._trim_callbacks)
            self._hygiene_runs += 1
        for name, fn in callbacks:
            try:
                fn(bool(aggressive))
                trimmed.append(name)
            except Exception:
                pass
        # Trim native resident media graph pool if active
        try:
            from .native_media_graph import trim_global_native_graph
            trim_global_native_graph(aggressive=aggressive)
            trimmed.append('native_media_graph')
        except Exception:
            pass
        collected = gc.collect(2 if aggressive else 1)
        return {
            'aggressive': bool(aggressive),
            'trimmed_subsystems': trimmed,
            'gc_collected': int(collected),
            'memory_after': sample_process_memory(),
        }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            latest = self._samples[-1] if self._samples else self.sample_and_maintain()
            delta = round(latest.rss_mb - self._baseline_rss_mb, 2)
            return {
                'uptime_sec': latest.uptime_sec,
                'baseline_rss_mb': round(self._baseline_rss_mb, 2),
                'current_rss_mb': latest.rss_mb,
                'peak_rss_mb': latest.peak_rss_mb,
                'rss_delta_mb': delta,
                'private_mb': latest.private_mb,
                'gc_objects': latest.gc_objects,
                'hygiene_runs': latest.hygiene_runs,
                'samples_recorded': len(self._samples),
                'warning': latest.warning,
            }


_GLOBAL_WATCHDOG: LongSessionWatchdog | None = None


def get_session_watchdog() -> LongSessionWatchdog:
    global _GLOBAL_WATCHDOG
    if _GLOBAL_WATCHDOG is None:
        _GLOBAL_WATCHDOG = LongSessionWatchdog()
    return _GLOBAL_WATCHDOG
