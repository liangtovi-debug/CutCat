"""7-Metric Real-Time Playback Telemetry Tracker.

Tracks the seven core playback smoothness indicators with bounded ring-buffer
sampling and zero hot-path allocations:
  1. first_frame_ms      - startup latency from Play to first rendered frame
  2. frame_render_ms     - per-frame composite/render cost (avg, p95, max)
  3. decode_ms           - per-frame video decode cost (avg, max)
  4. dropped_frames      - cumulative skipped/dropped frames
  5. prefetch_latency_ms - queue wait / lookahead stall duration (avg, max)
  6. live_fps            - real presented frames per second
  7. seek_done_ms        - scrub/seek-to-visible-frame completion latency (last, avg, max)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[idx])


@dataclass(frozen=True)
class PlaybackTelemetrySnapshot:
    first_frame_ms: float
    avg_frame_render_ms: float
    p95_frame_render_ms: float
    worst_frame_render_ms: float
    avg_decode_ms: float
    worst_decode_ms: float
    dropped_frames: int
    rendered_frames: int
    avg_prefetch_latency_ms: float
    worst_prefetch_latency_ms: float
    live_fps: float
    last_seek_done_ms: float
    avg_seek_done_ms: float
    worst_seek_done_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            'first_frame_ms': round(self.first_frame_ms, 2),
            'avg_frame_render_ms': round(self.avg_frame_render_ms, 2),
            'p95_frame_render_ms': round(self.p95_frame_render_ms, 2),
            'worst_frame_render_ms': round(self.worst_frame_render_ms, 2),
            'avg_decode_ms': round(self.avg_decode_ms, 2),
            'worst_decode_ms': round(self.worst_decode_ms, 2),
            'dropped_frames': int(self.dropped_frames),
            'rendered_frames': int(self.rendered_frames),
            'avg_prefetch_latency_ms': round(self.avg_prefetch_latency_ms, 2),
            'worst_prefetch_latency_ms': round(self.worst_prefetch_latency_ms, 2),
            'live_fps': round(self.live_fps, 2),
            'last_seek_done_ms': round(self.last_seek_done_ms, 2),
            'avg_seek_done_ms': round(self.avg_seek_done_ms, 2),
            'worst_seek_done_ms': round(self.worst_seek_done_ms, 2),
        }


class PlaybackTelemetry:
    """Thread-safe 7-metric real-time playback experience telemetry collector."""

    def __init__(self, *, window_samples: int = 240):
        cap = max(16, int(window_samples))
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._first_frame_at: float | None = None
        self._last_frame_at: float | None = None
        self._first_frame_ms: float = 0.0
        self._rendered_frames: int = 0
        self._dropped_frames: int = 0
        self._render_ms: deque[float] = deque(maxlen=cap)
        self._decode_ms: deque[float] = deque(maxlen=cap)
        self._prefetch_ms: deque[float] = deque(maxlen=cap)
        self._seek_ms: deque[float] = deque(maxlen=cap)
        self._frame_timestamps: deque[float] = deque(maxlen=cap)
        self._seek_start_at: float | None = None
        self._listeners: list[Callable[[PlaybackTelemetrySnapshot], None]] = []

    def add_listener(self, callback: Callable[[PlaybackTelemetrySnapshot], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def mark_play_start(self, *, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._started_at = t
            self._first_frame_at = None
            self._first_frame_ms = 0.0
            self._frame_timestamps.clear()

    def record_frame(
        self,
        *,
        render_ms: float | None = None,
        decode_ms: float | None = None,
        prefetch_latency_ms: float | None = None,
        skipped: int = 0,
        now: float | None = None,
    ) -> None:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._started_at is None:
                self._started_at = t
            if self._first_frame_at is None:
                self._first_frame_at = t
                self._first_frame_ms = max(0.0, (t - self._started_at) * 1000.0)
            self._last_frame_at = t
            self._rendered_frames += 1
            if skipped > 0:
                self._dropped_frames += int(skipped)
            if render_ms is not None:
                self._render_ms.append(max(0.0, float(render_ms)))
            if decode_ms is not None:
                self._decode_ms.append(max(0.0, float(decode_ms)))
            if prefetch_latency_ms is not None:
                self._prefetch_ms.append(max(0.0, float(prefetch_latency_ms)))
            self._frame_timestamps.append(t)

    def record_dropped(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self._dropped_frames += int(count)

    def mark_seek_start(self, *, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._seek_start_at = t

    def mark_seek_done(self, *, duration_ms: float | None = None, now: float | None = None) -> float:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if duration_ms is not None:
                ms = max(0.0, float(duration_ms))
            elif self._seek_start_at is not None:
                ms = max(0.0, (t - self._seek_start_at) * 1000.0)
            else:
                ms = 0.0
            self._seek_start_at = None
            self._seek_ms.append(ms)
            return ms

    def snapshot(self) -> PlaybackTelemetrySnapshot:
        with self._lock:
            r_vals = list(self._render_ms)
            d_vals = list(self._decode_ms)
            p_vals = list(self._prefetch_ms)
            s_vals = list(self._seek_ms)
            ts = list(self._frame_timestamps)
            if len(ts) >= 2 and (ts[-1] - ts[0]) > 1e-6:
                live_fps = (len(ts) - 1) / (ts[-1] - ts[0])
            else:
                live_fps = 0.0
            return PlaybackTelemetrySnapshot(
                first_frame_ms=self._first_frame_ms,
                avg_frame_render_ms=(sum(r_vals) / len(r_vals)) if r_vals else 0.0,
                p95_frame_render_ms=_percentile(r_vals, 95.0),
                worst_frame_render_ms=max(r_vals) if r_vals else 0.0,
                avg_decode_ms=(sum(d_vals) / len(d_vals)) if d_vals else 0.0,
                worst_decode_ms=max(d_vals) if d_vals else 0.0,
                dropped_frames=self._dropped_frames,
                rendered_frames=self._rendered_frames,
                avg_prefetch_latency_ms=(sum(p_vals) / len(p_vals)) if p_vals else 0.0,
                worst_prefetch_latency_ms=max(p_vals) if p_vals else 0.0,
                live_fps=live_fps,
                last_seek_done_ms=s_vals[-1] if s_vals else 0.0,
                avg_seek_done_ms=(sum(s_vals) / len(s_vals)) if s_vals else 0.0,
                worst_seek_done_ms=max(s_vals) if s_vals else 0.0,
            )

    def notify_listeners(self) -> PlaybackTelemetrySnapshot:
        snap = self.snapshot()
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(snap)
            except Exception:
                pass
        return snap
