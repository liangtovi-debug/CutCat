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

_ZSCALE_PRIMARIES = {
    'bt709': '709', 'bt2020': '2020', 'smpte432': 'smpte432',
    'smpte431': 'smpte431', 'bt470bg': '470bg', 'smpte170m': '170m',
}
_ZSCALE_TRANSFERS = {
    'bt709': '709', 'arib-std-b67': 'arib-std-b67', 'smpte2084': 'smpte2084',
    'bt2020-10': '2020_10', 'bt2020-12': '2020_12', 'iec61966-2-1': 'iec61966-2-1',
    'smpte170m': '709', 'linear': 'linear',
}
_ZSCALE_MATRICES = {
    'bt709': '709', 'bt2020nc': '2020_ncl', 'bt2020c': '2020_cl',
    'bt470bg': '470bg', 'smpte170m': '170m', 'fcc': 'fcc',
}


def thumbnail_color_info(media) -> tuple[str, str, str, str, str] | None:
    """Extract lightweight color metadata from a Media object without probing disk."""
    if media is None:
        return None
    cs = str(getattr(media, 'color_space', 'unknown') or 'unknown')
    ct = str(getattr(media, 'color_transfer', 'unknown') or 'unknown')
    cp = str(getattr(media, 'color_primaries', 'unknown') or 'unknown')
    cr = str(getattr(media, 'color_range', 'unknown') or 'unknown')
    enc = str(getattr(media, 'input_encoding', 'rec709') or 'rec709')
    if cs == 'unknown' and ct == 'unknown' and cp == 'unknown' and enc == 'rec709':
        return None
    return (cs, ct, cp, cr, enc)


def _hdr_or_gamut_filter(color_info: tuple[str, str, str, str, str] | None) -> str:
    """Build a fast post-resize Rec.709 tone-mapping / gamut filter for HDR & wide-gamut thumbnails."""
    if not color_info:
        return ''
    cs, ct, cp, cr, enc = color_info
    if enc == 'apple_log_bt2020':
        # Apple Log uses our dedicated Log-to-Rec.709 transform after decode.
        return ''
    r_in = 'full' if cr == 'pc' else 'limited'
    p_in = _ZSCALE_PRIMARIES.get(cp, '2020' if cs.startswith('bt2020') else '709')
    m_in = _ZSCALE_MATRICES.get(cs, '2020_ncl' if p_in == '2020' else '709')
    if ct in ('arib-std-b67', 'smpte2084'):
        t_in = _ZSCALE_TRANSFERS[ct]
        return (
            f'zscale=t=linear:npl=203:pin={p_in}:tin={t_in}:min={m_in}:rin={r_in}:p={p_in}:m=gbr:r=full,'
            'format=gbrpf32le,tonemap=tonemap=mobius:desat=0.0,'
            f'zscale=pin={p_in}:tin=linear:min=gbr:rin=full:p=709:t=709:m=gbr:r=full,format=rgb24'
        )
    if p_in in ('2020', 'smpte432', 'smpte431'):
        t_in = _ZSCALE_TRANSFERS.get(ct, '709')
        return f'zscale=pin={p_in}:tin={t_in}:min={m_in}:rin={r_in}:p=709:t=709:m=gbr:r=full,format=rgb24'
    return ''


def _apply_apple_log_preview(raw: bytes, width: int, height: int) -> bytes:
    try:
        import numpy as np
        from .apple_log import apple_log_to_rec709
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).astype(np.float32) / 255.0
        sdr = np.clip(apple_log_to_rec709(arr), 0.0, 1.0)
        return np.rint(sdr * 255.0).astype(np.uint8).tobytes()
    except Exception:
        return raw


def _run_extract(
    target: Path,
    seconds: float,
    width: int,
    height: int,
    *,
    color_info: tuple[str, str, str, str, str] | None = None,
) -> bytes | None:
    expected = width * height * 3
    base_scale = (
        f'scale=iw*sar:ih,scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd,'
        f'crop={width}:{height}'
    )
    color_vf = _hdr_or_gamut_filter(color_info)
    candidates = []
    if color_vf:
        candidates.append(f'{base_scale},{color_vf},unsharp=3:3:0.45:3:3:0.0,setsar=1')
    candidates.append(f'{base_scale},unsharp=3:3:0.45:3:3:0.0,setsar=1')
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    for vf in candidates:
        cmd = [
            ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
            '-ss', f'{max(0.0, float(seconds)):.3f}', '-i', str(target),
            '-map', '0:V:0', '-an', '-frames:v', '1',
            '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
        ]
        try:
            with preview_input(cmd) as (command, stream):
                proc = subprocess.run(
                    command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    timeout=5, creationflags=creationflags,
                    **({'stdin': stream} if stream is not None else {}),
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and len(proc.stdout) == expected:
            out = proc.stdout
            if color_info and color_info[4] == 'apple_log_bt2020':
                out = _apply_apple_log_preview(out, width, height)
            return out
    return None


def _frame_stats(raw: bytes) -> tuple[float, float]:
    """Return (mean_brightness, stddev_contrast) from a bounded uniform sample."""
    if not raw:
        return 0.0, 0.0
    step = max(1, len(raw) // 512)
    sample = raw[::step]
    n = len(sample)
    mean = sum(sample) / n
    var = sum((v - mean) ** 2 for v in sample) / n
    return mean, var ** 0.5


def _mean_brightness(raw: bytes) -> float:
    return _frame_stats(raw)[0]


def _extract_rgb(
    path: str,
    seconds: float,
    width: int,
    height: int,
    color_info: tuple[str, str, str, str, str] | None = None,
) -> bytes | None:
    target = Path(path)
    # On Windows preview_input rejects network paths before any filesystem
    # check and opens a seekable handle with delete sharing.
    if os.name != 'nt' and not target.is_file():
        return None
    raw = _run_extract(target, seconds, width, height, color_info=color_info)
    if raw is None:
        return None
    # Rescue dark opening fade-ins or blank/low-contrast opening frames with one bounded forward probe.
    mean, spread = _frame_stats(raw)
    if mean < 48.0 or spread < 12.0:
        jump = 18.0 if float(seconds) >= 8.0 else 1.8
        alt = _run_extract(target, float(seconds) + jump, width, height, color_info=color_info)
        if alt is not None:
            alt_mean, alt_spread = _frame_stats(alt)
            if (alt_mean + alt_spread * 0.6) > (mean + spread * 0.6) + 4.0:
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

    def get(
        self,
        path: str,
        seconds: float,
        width: int,
        height: int,
        *,
        color_info: tuple[str, str, str, str, str] | None = None,
    ) -> QPixmap | None:
        if self._closed or not path or str(path).startswith('compound://'):
            return None
        bucket = round(max(0.0, float(seconds)) * 4) / 4.0
        # Do not stat user media on the Qt owner thread. The worker owns all
        # filesystem probing and FFmpeg decoding. A changed source path gets a
        # new cache key, while stale decorative pixels never affect editing.
        key = (path, bucket, width, height, color_info)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if self._playing:
            self._deferred = True
            return None
        if key not in self._inflight and len(self._inflight) < _MAX_PENDING:
            if color_info is None:
                future = self._pool.submit(_extract_rgb, path, bucket, width, height)
            else:
                future = self._pool.submit(_extract_rgb, path, bucket, width, height, color_info)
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
            width, height = key[2], key[3]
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
