"""Media Bin Hover Scrubbing (Filmstrip Thumbnail Preview on Mouse Hover).

Lazily extracts an 8-frame filmstrip for any video asset in a background thread
with LRU caching and displays a floating live scrub popup with red playhead
hairline & live timecode whenever the user glides the cursor over a Media Bin card.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Callable

import cv2
import numpy as np

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget


def scrub_frame_index(x_frac: float, frame_count: int) -> int:
    """Map normalized cursor X in [0, 1] onto a valid filmstrip frame index."""
    if frame_count <= 1:
        return 0
    u = max(0.0, min(1.0, float(x_frac)))
    return min(frame_count - 1, int(u * frame_count))


def format_scrub_time(seconds: float) -> str:
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - mins * 60
    return f'{mins:02d}:{rem:04.1f}'


def extract_hover_filmstrip(
    video_path: str | Path,
    *,
    num_frames: int = 8,
    size: tuple[int, int] = (200, 112),
) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    """Extract evenly spaced RGB thumbnails + duration_sec + (w, h) cleanly via OpenCV."""
    p = Path(video_path)
    if not p.is_file():
        return [], 0.0, (0, 0)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return [], 0.0, (0, 0)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        dur = (total / fps) if (total > 0 and fps > 0) else 0.0
        tw, th = max(32, int(size[0])), max(24, int(size[1]))
        count = max(1, min(16, int(num_frames)))
        if total <= 1:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                return [], dur, (vw, vh)
            rgb = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            return [np.ascontiguousarray(rgb)], dur, (vw, vh)
        indices = np.linspace(0, max(0, total - 1), count, dtype=int)
        frames: list[np.ndarray] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            # Aspect-preserving letterbox into (tw, th)
            ih, iw = bgr.shape[:2]
            scale = min(tw / max(1, iw), th / max(1, ih))
            nw, nh = max(2, int(round(iw * scale))), max(2, int(round(ih * scale)))
            resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((th, tw, 3), dtype=np.uint8)
            oy, ox = (th - nh) // 2, (tw - nw) // 2
            canvas[oy:oy + nh, ox:ox + nw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frames.append(np.ascontiguousarray(canvas))
        return frames, dur, (vw, vh)
    finally:
        cap.release()


class _HoverScrubPopup(QWidget):
    """Lightweight frameless tooltip-style popup painting the scrubbed frame + red playhead bar."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(216, 144)
        self._pixmap: QPixmap | None = None
        self._frac: float = 0.0
        self._title: str = ''
        self._time_text: str = '00:00.0'
        self._res_text: str = ''

    def set_scrub_state(self, pixmap: QPixmap | None, frac: float, title: str, time_text: str, res_text: str):
        self._pixmap = pixmap
        self._frac = max(0.0, min(1.0, float(frac)))
        self._title = title
        self._time_text = time_text
        self._res_text = res_text
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect()
        p.fillRect(r, QColor('#10121B'))
        p.setPen(QPen(QColor('#7C5CFF'), 1.5))
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 7, 7)

        img_r = QRect(8, 8, 200, 112)
        p.fillRect(img_r, QColor('#07080D'))
        if self._pixmap is not None and not self._pixmap.isNull():
            p.drawPixmap(img_r, self._pixmap)

        # Red vertical scrub hairline + progress bar
        hx = img_r.left() + int(round(self._frac * img_r.width()))
        p.setPen(QPen(QColor('#EF4444'), 1.8))
        p.drawLine(hx, img_r.top(), hx, img_r.bottom())
        bar_y = img_r.bottom() - 3
        p.fillRect(QRect(img_r.left(), bar_y, img_r.width(), 3), QColor(255, 255, 255, 45))
        p.fillRect(QRect(img_r.left(), bar_y, max(2, int(round(self._frac * img_r.width()))), 3), QColor('#A78BFA'))

        # Timecode + resolution footer
        p.setPen(QColor('#E8E6F8'))
        foot = QRect(8, 122, 134, 18)
        p.drawText(foot, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._time_text)
        p.setPen(QColor('#9DA7C4'))
        res_r = QRect(142, 122, 66, 18)
        p.drawText(res_r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self._res_text)


class MediaBinHoverScrubber(QObject):
    """Installs smooth LRU-cached hover filmstrip scrubbing onto a Media Bin QListWidget."""
    _strip_ready = Signal(str)

    def __init__(self, list_widget, resolve_media_cb: Callable[[str], object | None], *, max_cache: int = 48):
        super().__init__(list_widget)
        self._list = list_widget
        self._resolve = resolve_media_cb
        self._max_cache = max(8, int(max_cache))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[list[QPixmap], float, str]] = OrderedDict()
        self._inflight: set[str] = set()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat_hover')
        self._popup = _HoverScrubPopup(list_widget)
        self._active_key: str = ''
        self._active_frac: float = 0.0
        self._active_pos: QPoint = QPoint()
        self._active_title: str = ''

        self._strip_ready.connect(self._on_strip_ready)
        self._list.setMouseTracking(True)
        self._list.viewport().setMouseTracking(True)
        self._list.viewport().installEventFilter(self)

    def shutdown(self) -> None:
        self._popup.hide()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _request_strip(self, path: str) -> None:
        with self._lock:
            if path in self._cache or path in self._inflight:
                return
            self._inflight.add(path)

        def _job():
            try:
                frames, dur, (vw, vh) = extract_hover_filmstrip(path, num_frames=8, size=(200, 112))
                res_txt = f'{vw}×{vh}' if vw and vh else ''
                qimgs = [
                    QImage(f.data, f.shape[1], f.shape[0], f.shape[1] * 3, QImage.Format.Format_RGB888).copy()
                    for f in frames
                ]
                with self._lock:
                    self._inflight.discard(path)
                    # Store raw QImages temporarily under cache, convert to QPixmap on GUI thread
                    self._cache[path] = (qimgs, dur, res_txt)  # type: ignore[assignment]
                    while len(self._cache) > self._max_cache:
                        self._cache.popitem(last=False)
                self._strip_ready.emit(path)
            except Exception:
                with self._lock:
                    self._inflight.discard(path)

        self._pool.submit(_job)

    def _on_strip_ready(self, path: str) -> None:
        if path == self._active_key and self._popup.isVisible():
            self._refresh_popup()

    def _get_pixmaps(self, path: str) -> tuple[list[QPixmap], float, str] | None:
        with self._lock:
            entry = self._cache.get(path)
            if entry is None:
                return None
            self._cache.move_to_end(path)
            items, dur, res_txt = entry
            if items and isinstance(items[0], QImage):
                pix = [QPixmap.fromImage(im) for im in items]
                self._cache[path] = (pix, dur, res_txt)
                return pix, dur, res_txt
            return items, dur, res_txt

    def _refresh_popup(self) -> None:
        entry = self._get_pixmaps(self._active_key)
        if entry is None:
            return
        pixmaps, dur, res_txt = entry
        if not pixmaps:
            self._popup.hide()
            return
        idx = scrub_frame_index(self._active_frac, len(pixmaps))
        t_cur = self._active_frac * dur
        time_txt = f'{format_scrub_time(t_cur)} / {format_scrub_time(dur)}' if dur > 0 else f'#{idx + 1}/{len(pixmaps)}'
        self._popup.set_scrub_state(pixmaps[idx], self._active_frac, self._active_title, time_txt, res_txt)
        if not self._popup.isVisible():
            self._popup.show()

    def eventFilter(self, obj, event):
        if obj is not self._list.viewport():
            return False
        et = event.type()
        if et in (QEvent.Type.Leave, QEvent.Type.MouseButtonPress, QEvent.Type.Wheel, QEvent.Type.Hide):
            self._active_key = ''
            self._popup.hide()
            return False
        if et == QEvent.Type.MouseMove:
            if event.buttons() != Qt.MouseButton.NoButton:
                self._popup.hide()
                return False
            pt = event.position().toPoint() if hasattr(event, 'position') else event.pos()
            item = self._list.itemAt(pt)
            if item is None:
                self._active_key = ''
                self._popup.hide()
                return False
            mid = item.data(Qt.ItemDataRole.UserRole)
            media = self._resolve(str(mid or ''))
            if media is None or not getattr(media, 'has_video', False):
                self._active_key = ''
                self._popup.hide()
                return False
            vpath = str(getattr(media, 'path', '') or '')
            if not vpath or not Path(vpath).is_file():
                self._popup.hide()
                return False
            rect = self._list.visualItemRect(item)
            frac = max(0.0, min(1.0, (pt.x() - rect.left()) / max(1.0, float(rect.width()))))
            self._active_key = vpath
            self._active_frac = frac
            self._active_title = str(getattr(media, 'name', ''))
            gpos = self._list.viewport().mapToGlobal(QPoint(rect.right() + 10, max(0, rect.top())))
            self._popup.move(gpos)
            entry = self._get_pixmaps(vpath)
            if entry is not None:
                self._refresh_popup()
            else:
                self._request_strip(vpath)
        return False
