"""Bounded background thumbnail extraction for media bin and timeline filmstrips.

All FFmpeg decoding runs on a single background worker thread and never touches
project state, undo history, or render caches. Missing or synthetic paths fail
silently without blocking the UI thread.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from . import media_process as subprocess

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QImage, QPixmap

from .media import ffmpeg_binary
from .preview_file_input import preview_input

_MAX_CACHE = 512
_MAX_PENDING = 96


def _run_extract(target: Path, seconds: float, width: int, height: int) -> bytes | None:
    expected = width * height * 3
    vf = (f'scale=iw*sar:ih,scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd,'
          f'crop={width}:{height},unsharp=3:3:0.35:3:3:0.0,setsar=1')
    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-ss', f'{max(0.0, float(seconds)):.3f}', '-i', str(target),
        '-map', '0:V:0', '-an', '-frames:v', '1',
        '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ]
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        with preview_input(cmd) as (command, stream):
            proc = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=5, creationflags=creationflags,
                **({'stdin': stream} if stream is not None else {}),
            )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or len(proc.stdout) != expected:
        return None
    return proc.stdout


def _mean_brightness(raw: bytes) -> float:
    if not raw:
        return 0.0
    step = max(1, len(raw) // 384)
    sample = raw[::step]
    return sum(sample) / len(sample)


def _extract_rgb(path: str, seconds: float, width: int, height: int) -> bytes | None:
    target = Path(path)
    # On Windows preview_input rejects network paths before any filesystem
    # check and opens a seekable handle with delete sharing.
    if os.name != 'nt' and not target.is_file():
        return None
    raw = _run_extract(target, seconds, width, height)
    if raw is None:
        return None
    # Rescue dark opening fade-ins or shadowed opening frames with one bounded forward probe.
    if _mean_brightness(raw) < 48.0:
        jump = 18.0 if float(seconds) >= 8.0 else 1.8
        alt = _run_extract(target, float(seconds) + jump, width, height)
        if alt is not None and _mean_brightness(alt) > _mean_brightness(raw):
            return alt
    return raw


class ThumbnailController(QObject):
    """Non-blocking, bounded LRU thumbnail cache for Qt widgets."""

    def __init__(self, parent, on_ready):
        super().__init__(parent)
        self._on_ready = on_ready
        workers = min(4, max(2, (os.cpu_count() or 4) // 2))
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='cutcat-thumb')
        self._cache: OrderedDict[tuple, QPixmap | None] = OrderedDict()
        self._inflight: dict[tuple, object] = {}
        self._closed = False
        self._playing = False
        self._deferred = False
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._poll)

    def get(self, path: str, seconds: float, width: int, height: int) -> QPixmap | None:
        if self._closed or not path or str(path).startswith('compound://'):
            return None
        bucket = round(max(0.0, float(seconds)) * 4) / 4.0
        # Do not stat user media on the Qt owner thread. The worker owns all
        # filesystem probing and FFmpeg decoding. A changed source path gets a
        # new cache key, while stale decorative pixels never affect editing.
        key = (path, bucket, width, height)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if self._playing:
            self._deferred = True
            return None
        if key not in self._inflight and len(self._inflight) < _MAX_PENDING:
            future = self._pool.submit(_extract_rgb, path, bucket, width, height)
            self._inflight[key] = future
            if not self._timer.isActive():
                self._timer.start()
        return None

    def _poll(self):
        if self._closed:
            self._timer.stop()
            return
        done = [key for key, future in self._inflight.items() if future.done()]
        updated = False
        for key in done:
            future = self._inflight.pop(key)
            _, _, width, height = key
            pixmap = None
            try:
                data = future.result()
                if data is not None:
                    image = QImage(data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
                    pixmap = QPixmap.fromImage(image)
            except Exception:
                pixmap = None
            self._cache[key] = pixmap
            self._cache.move_to_end(key)
            while len(self._cache) > _MAX_CACHE:
                self._cache.popitem(last=False)
            if pixmap is not None:
                updated = True
        if not self._inflight:
            self._timer.stop()
        if updated:
            if self._playing:
                self._deferred = True
            else:
                self._on_ready()

    def set_transport_running(self, playing):
        """Keep cached thumbnails. Let playback own the decoder budget."""
        if self._closed or self._playing == playing:
            return
        self._playing = playing
        if playing:
            for key, future in list(self._inflight.items()):
                if future.cancel():
                    self._inflight.pop(key)
                    self._deferred = True
        elif self._deferred:
            QTimer.singleShot(0, self, self._resume_after_playback)

    def _resume_after_playback(self):
        if self._deferred and not self._playing and not self._closed:
            self._deferred = False
            self._on_ready()

    def suspend(self):
        self._timer.stop()

    def resume(self):
        if not self._closed and self._inflight:
            self._timer.start()

    def close(self):
        self._closed = True
        self._timer.stop()
        for future in self._inflight.values():
            future.cancel()
        self._inflight.clear()
        self._pool.shutdown(wait=False)
