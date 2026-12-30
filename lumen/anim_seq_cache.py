"""Thread-safe bounded LRU & async lookahead frame cache pool for animated stickers / sequences."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import threading
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class AnimSeqCacheStats:
    capacity: int
    max_memory_bytes: int
    async_preload_count: int
    clear_on_switch: bool
    cached_frames: int
    used_bytes: int
    hits: int
    misses: int
    evictions: int
    active_sequence: str

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


def _frame_bytes(frame: Any) -> int:
    if isinstance(frame, np.ndarray):
        return int(frame.nbytes)
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return len(frame)
    return 1024


class AnimSeqCachePool:
    """Bounded LRU frame pool with configurable async lookahead and switch-eviction."""

    def __init__(
        self,
        *,
        capacity: int = 64,
        max_memory_bytes: int = 128 * 1024 * 1024,
        async_preload_count: int = 4,
        clear_on_switch: bool = False,
        max_workers: int = 2,
    ):
        self._capacity = max(1, int(capacity))
        self._max_bytes = max(4096, int(max_memory_bytes))
        self._async_preload_count = max(0, int(async_preload_count))
        self._clear_on_switch = bool(clear_on_switch)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int], tuple[Any, int]] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._active_seq = ''
        self._inflight: dict[tuple[str, int], Future[Any]] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix='cutcat-animseq')
        self._closed = False

    @property
    def capacity(self) -> int:
        return self._capacity

    def set_capacity(self, value: int) -> None:
        with self._lock:
            self._capacity = max(1, int(value))
            self._evict_locked()

    @property
    def async_preload_count(self) -> int:
        return self._async_preload_count

    def set_async_preload_count(self, count: int) -> None:
        with self._lock:
            self._async_preload_count = max(0, int(count))

    @property
    def clear_on_switch(self) -> bool:
        return self._clear_on_switch

    def set_clear_on_switch(self, enabled: bool) -> None:
        with self._lock:
            self._clear_on_switch = bool(enabled)

    def _evict_locked(self) -> None:
        while len(self._entries) > self._capacity or (self._used_bytes > self._max_bytes and len(self._entries) > 1):
            _, (_, nbytes) = self._entries.popitem(last=False)
            self._used_bytes = max(0, self._used_bytes - nbytes)
            self._evictions += 1

    def _store_locked(self, key: tuple[str, int], frame: Any) -> None:
        nbytes = _frame_bytes(frame)
        if key in self._entries:
            _, old_bytes = self._entries.pop(key)
            self._used_bytes = max(0, self._used_bytes - old_bytes)
        self._entries[key] = (frame, nbytes)
        self._entries.move_to_end(key)
        self._used_bytes += nbytes
        self._evict_locked()

    def get_frame(
        self,
        seq_id: str,
        frame_index: int,
        loader_fn: Callable[[int], Any],
        *,
        total_frames: int | None = None,
    ) -> Any:
        sid = str(seq_id)
        fidx = int(frame_index)
        key = (sid, fidx)
        pending_future: Future[Any] | None = None

        with self._lock:
            if self._clear_on_switch and self._active_seq and self._active_seq != sid:
                self._entries.clear()
                self._used_bytes = 0
                self._evictions += 1
            self._active_seq = sid

            if key in self._entries:
                frame, _ = self._entries[key]
                self._entries.move_to_end(key)
                self._hits += 1
                hit = True
            else:
                self._misses += 1
                hit = False
                pending_future = self._inflight.get(key)

        if not hit:
            if pending_future is not None:
                frame = pending_future.result()
            else:
                frame = loader_fn(fidx)
            with self._lock:
                self._store_locked(key, frame)

        if self._async_preload_count > 0 and not self._closed:
            self.preload_ahead(sid, fidx + 1, total_frames, loader_fn)
        return frame

    def preload_ahead(
        self,
        seq_id: str,
        start_frame: int,
        total_frames: int | None,
        loader_fn: Callable[[int], Any],
    ) -> int:
        """Schedule asynchronous background decoding for upcoming sequence frames."""
        sid = str(seq_id)
        scheduled = 0
        count = self._async_preload_count
        if count <= 0 or self._closed:
            return 0
        for offset in range(count):
            fidx = int(start_frame) + offset
            if total_frames is not None and total_frames > 0:
                if fidx >= total_frames:
                    break
            key = (sid, fidx)
            with self._lock:
                if self._closed or key in self._entries or key in self._inflight:
                    continue
                if self._clear_on_switch and self._active_seq and self._active_seq != sid:
                    continue

                def _job(_k: tuple[str, int] = key, _idx: int = fidx) -> Any:
                    try:
                        frame = loader_fn(_idx)
                        with self._lock:
                            if not self._closed and (not self._clear_on_switch or self._active_seq == _k[0]):
                                self._store_locked(_k, frame)
                        return frame
                    finally:
                        with self._lock:
                            self._inflight.pop(_k, None)

                self._inflight[key] = self._pool.submit(_job)
                scheduled += 1
        return scheduled

    def wait_preload(self, timeout: float = 2.0) -> None:
        with self._lock:
            futs = list(self._inflight.values())
        for fut in futs:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass

    def invalidate(self, seq_id: str | None = None) -> int:
        with self._lock:
            if seq_id is None:
                removed = len(self._entries)
                self._entries.clear()
                self._used_bytes = 0
                return removed
            sid = str(seq_id)
            keys = [k for k in self._entries if k[0] == sid]
            for k in keys:
                _, nbytes = self._entries.pop(k)
                self._used_bytes = max(0, self._used_bytes - nbytes)
            return len(keys)

    def stats(self) -> AnimSeqCacheStats:
        with self._lock:
            return AnimSeqCacheStats(
                capacity=self._capacity,
                max_memory_bytes=self._max_bytes,
                async_preload_count=self._async_preload_count,
                clear_on_switch=self._clear_on_switch,
                cached_frames=len(self._entries),
                used_bytes=self._used_bytes,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                active_sequence=self._active_seq,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._entries.clear()
            self._used_bytes = 0
            futs = list(self._inflight.values())
            self._inflight.clear()
        for fut in futs:
            fut.cancel()
        self._pool.shutdown(wait=False)
