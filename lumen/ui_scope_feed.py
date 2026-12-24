"""One GUI-thread clock for the accepted preview and both scope views.

Only the viewer owns the current image. The timer holds no frame, mapped buffer
or queued result. A flush always checks the current source again. Only visible
proxy scopes incur analysis, and we keep the decoded preview API for hidden
consumers such as color-reference tools.
"""
from __future__ import annotations

from time import monotonic

from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QMediaPlayer

from .color_scopes import analyze_qimage


class ScopeFeed(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self.flush)
        self._last = 0.
        self._measured = None
        self._decoded = self._proxy = None

    def _context(self):
        w = self.owner
        return w.editor.session_id, id(w.project), w.revision, w.preview_mode

    def changed(self, _image):
        """Record the context only at issue time, never on a later show."""
        w = self.owner
        v = w.video
        if v.proxy_frame is None:
            self._proxy = None
        elif not v.proxy_image.isNull():
            key = (v.proxy_frame, v.proxy_image.cacheKey())
            if self._proxy is None or key != self._proxy[:2]:
                self._proxy = (*key, self._context(), w.quick_monitor.context)
        if v.frame_provenance is None:
            self._decoded = None
        elif not v.image.isNull():
            key = (v.frame_provenance, v.image.cacheKey())
            if self._decoded is None or key != self._decoded[:2]:
                self._decoded = (*key, self._context(), v.frame_provenance.generation)
        self.refresh()

    def _picture(self):
        w = self.owner
        v, quick = w.video, w.quick_monitor
        if w.closing or not w._preview_tab_is_current():
            return None
        context = self._context()
        if v.proxy_frame is not None:
            frame, image = v.proxy_frame, v.proxy_image
            if image.isNull() or not self._proxy or self._proxy[:3] != (frame, image.cacheKey(), context):
                return None
            if self._proxy[3] is None or w.project.duration_frames == 0:
                # A raw display injection may be mirrored, never promoted
                # to a current measurement by a subsequent context change.
                return 'mirror', frame, image, False, self._proxy
            if (self._proxy[3] != context or quick.context != context
                    or not 0 <= frame < w.project.duration_frames
                    or not quick.active and frame != w.timeline.playhead):
                return None
            return 'proxy', frame, image, quick.active, self._proxy
        if (not self._decoded or self._decoded != (v.frame_provenance, v.image.cacheKey(), context, w._preview_generation)
                or not w.reference_capture_available()):
            return None
        playing = w.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        return 'preview', v.frame_provenance.timeline_frame, v.image, playing, self._decoded

    def shown(self):
        # An independent set_image() caller can also populate the widget.
        # Only synchronize if the viewer has issued a picture.
        if self._proxy or self._decoded or self._measured:
            self.flush()

    def flush(self):
        self.refresh(force=True)

    def clear(self):
        self._timer.stop()
        self._measured = None
        w = self.owner
        if w.scopes.data is not None or w.scopes.stale:
            w.scopes.clear()
        if w.secondary_monitor is not None and w.secondary_monitor.isVisible():
            w.secondary_monitor.sync_image(QImage())

    def refresh(self, *, force=False):
        w = self.owner
        if not hasattr(w, 'quick_monitor'):
            return
        current = self._picture()
        if current is None:
            self.clear()
            return
        kind, frame, image, playing, identity = current
        monitor = w.secondary_monitor
        if monitor is not None and not monitor.isVisible():
            monitor = None
        deck = monitor is not None and monitor.quad_scopes.isVisible()
        if kind == 'mirror' or kind == 'proxy' and not (w.scopes.isVisible() or deck):
            self.clear()
            if monitor is not None:
                monitor.sync_image(image, kind=kind, frame=frame)
            return
        main = w.scopes
        previous = self._measured
        same_source = previous is not None and previous[0] == kind and previous[1][2:] == identity[2:]
        if same_source and not main.stale and identity == previous[1] and main.data is previous[2]:
            self._timer.stop()
            main.set_waiting(False)
        else:
            # Coalesce fast frames. Keep only measurements, clearly marked,
            # until the trailing update. Never defer the last frame or a seek.
            delay = self._last + .065 - monotonic()
            if (playing and not force and not main.stale and same_source and main.data is previous[2]
                    and frame < w.project.duration_frames - 1 and delay > 0):
                if not self._timer.isActive():
                    self._timer.start(int(delay * 1000) + 1)
                main.set_waiting(True)
            else:
                self._timer.stop()
                try:
                    data = analyze_qimage(image)
                except (ValueError, MemoryError):
                    self.clear()
                    return
                self._last = monotonic()
                self._measured = (kind, identity, data)
                main.set_measurement(data, proxy=kind == 'proxy')
        if monitor is not None:
            monitor.sync_image(image, kind=kind, frame=frame, data=main.data, pending=main.waiting)
