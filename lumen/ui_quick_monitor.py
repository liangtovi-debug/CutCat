"""Main-monitor transport for quick proxies and bounded composited playback.

One worker, one look-ahead proxy, or one replayable rendered range. The full
preview's player, frame provenance, scopes, cache and Undo remain separate.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
import logging
from threading import Event
from time import monotonic, sleep
from typing import NamedTuple

from PySide6.QtCore import QObject, Qt, QTimer, QUrl
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QApplication

from . import range_preview as rendered, source_playback as backend
from .i18n import tr, tr_error
from .preview_color import preview_frame_image


_LOCAL_PLAY_SECONDS = 4
_CAPTURE_KINDS = ('first', 'ahead', 'local', 'proxy_first', 'music_next')


class _Work(NamedTuple):
    kind: str
    argument: object
    generation: int
    cancel: Event
    future: object


def _decode(project, kind, argument, cancel):
    if kind == 'still':
        return backend.capture_quick_frame(project, argument, cancel=cancel)
    if kind == 'scrub':
        if isinstance(argument, tuple):
            frame, bypass = argument
            return backend.capture_scrub_frame(project, frame, cancel=cancel, bypass_adjustments=bool(bypass))
        return backend.capture_scrub_frame(project, argument, cancel=cancel)
    if kind == 'crisp_still':
        if isinstance(argument, tuple):
            frame, bypass = argument
            return backend.capture_crisp_still_frame(project, frame, cancel=cancel, bypass_adjustments=bool(bypass))
        return backend.capture_crisp_still_frame(project, argument, cancel=cancel)
    if kind == 'proxy_first':
        return backend.capture_music_proxy_playback(project, *argument, cancel=cancel)
    if kind == 'music_next':
        previous, bounds = argument
        changed = 'A quick preview source changed.'
        if (backend.music_proxy_handoff_bounds(project, previous) != bounds
                or not backend.verify_source_playback(previous, project, cancel=cancel)):
            raise rendered.RangePreviewError(changed)
        next_proxy = backend.capture_music_proxy_playback(project, *bounds, cancel=cancel)
        try:
            if (not set(next_proxy.identity.dependencies).issubset(previous.identity.dependencies)
                    or not backend.verify_source_playback(previous, project, cancel=cancel)
                    or not backend.verify_source_playback(next_proxy, project, cancel=cancel)):
                raise rendered.RangePreviewError(changed)
            return next_proxy
        except BaseException:
            next_proxy.close()
            raise
    if kind in ('first', 'ahead'):
        return backend.capture_source_playback(project, *argument, cancel=cancel)
    if kind == 'local':
        return rendered.capture_range_preview(project, *argument, cancel=cancel)
    if kind.startswith('local_'):
        return rendered.verify_range_preview(argument, project, cancel=cancel)
    return backend.verify_source_playback(argument, project, cancel=cancel)


def _release(snapshot):
    """On a worker, allow a native decoder time to release the MP4 on Windows."""
    deadline = monotonic() + 3
    while True:
        try:
            snapshot.close()
            return
        except OSError:
            if monotonic() >= deadline:
                logging.exception('Could not release owned CutCat quick proxy')
                return
            sleep(.05)


def _discard_work(work):
    try:
        result = work.future.result()
    except Exception:
        return
    if work.kind in _CAPTURE_KINDS:
        _release(result)


class QuickMonitor(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-quick')
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.closed = False
        self.active = self.paused = False
        self.generation = 0
        self.context = None
        self.anchor = None
        self.detached = None
        self.pending = self.work = None
        self.pending_crisp = None
        self.player = self.sink = None
        self._video_widget = None
        self._settle_frame = None
        self._held_native_frame = None
        self.current = self.ahead = self.handoff = None
        self.warmed = None
        self.next_bounds = None
        self.local_cache = None
        self.local = False
        self.next_cue = None
        self.last_frame = None
        self.check_at = 0.
        window.sound_audition.changed.connect(self._audition_changed)

    def _context(self):
        w = self.window
        return (w.editor.session_id, id(w.project), w.revision, w.preview_mode)

    def _proxy_project(self):
        """Use valid Media Bin proxies only for quick preview workers.

        The saved project and final RenderEngine always retain original media.
        """
        project = deepcopy(self.window.project)
        try:
            from .proxy_media import ProxyMediaStore
            root = self.window.workspace_settings.value('proxy/root', '') or None
            if root is None:
                from pathlib import Path
                root = Path.home() / 'CutCat' / 'proxies'
            store = ProxyMediaStore(root)
            for media in project.media:
                proxy = store.resolve(media.path)
                if proxy is not None:
                    media.path = str(proxy)
        except (OSError, ValueError):
            pass
        return project

    def enabled(self):
        w = self.window
        full = (w.preview_revision == w.revision and w.loaded_preview_mode == w.preview_mode)
        return not (self.closed or w.closing or full or w.jobs)

    def _cue(self, frame):
        if self.next_cue is not None and self.next_cue[:2] == (self._context(), frame):
            return self.next_cue[2]
        return frame

    def play_plan(self, frame):
        if not self.enabled():
            return None
        w = self.window
        frame = self._cue(frame)
        project = w.project
        bounds = backend.quick_bounds(project, frame)
        if bounds != (0, 0):
            return 'first', bounds
        proxy_bounds = backend.music_proxy_bounds(project, frame)
        if proxy_bounds != (0, 0) and w.preview_mode == 'graded':
            return 'proxy_first', proxy_bounds
        if w.preview_mode != 'graded' or not project.clips or not 0 <= frame < project.duration_frames:
            return None
        bounds = self._local_bounds(frame)
        return ('local', bounds) if bounds else None

    def _local_bounds(self, frame: int):
        """Return the next bounded final-proxy window from a timeline frame."""
        project = self.window.project
        count = min(rendered.MAX_FRAMES, max(1, int(_LOCAL_PLAY_SECONDS * project.fps)))
        bounds = (int(frame), min(project.duration_frames, int(frame) + count))
        if bounds[0] >= bounds[1]:
            return None
        try:
            rendered.validate_range(project, *bounds)
        except rendered.RangePreviewError:
            return None
        return bounds

    def _audit(self):
        return self.enabled() and self.context == self._context()

    def sync(self):
        if self.context is not None and not self._audit():
            self.stop()

    def _audition_changed(self, sound_id):
        if sound_id and (self.active or self.paused):
            self.stop(keep_picture=True)
            self.window.preview_label.setText(tr(self.window._unrendered_preview_hint()))
            self.window.update_preview_play_button()

    @staticmethod
    def _release_player(player, sink=None):
        player.stop()
        player.setVideoSink(None)
        player.setAudioOutput(None)
        player.setSource(QUrl())
        player.deleteLater()
        if sink is not None:
            sink.deleteLater()

    def _use_gpu_video_widget(self) -> bool:
        app = QApplication.instance()
        if app is None or app.platformName().lower() in ('offscreen', 'minimal'):
            return False
        if getattr(self.window.video, 'is_zoomed', lambda: False)():
            return False
        return self.window.video.comparison_mode == 'off'

    def _ensure_video_widget(self):
        if self._video_widget is None:
            vw = QVideoWidget(self.window.video)
            vw.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
            vw.setStyleSheet('background: #0b0b12;')
            vw.setGeometry(self.window.video.rect())
            vw.hide()
            self._video_widget = vw
            self.window.video._gpu_overlay = vw
        else:
            self._video_widget.setGeometry(self.window.video.rect())
        return self._video_widget

    def _push_scope_image(self, image: QImage):
        w = self.window
        if (image is not None and not image.isNull()
                and hasattr(w, 'scopes') and w.scopes.isVisible()
                and w.video.frame_provenance is None):
            w.scopes.set_live_proxy(image)

    def _retire_player(self, *, keep_picture=False):
        old, sink, widget = self.player, self.sink, self._video_widget
        frame = self._held_native_frame if keep_picture else None
        # Invalidate queued callbacks before touching native objects.
        self.player = self.sink = self._video_widget = self._settle_frame = None
        self._held_native_frame = None
        if frame is not None:
            video_frame, at = frame
            try:
                image = preview_frame_image(video_frame, max_preview_width=None)
            except (ValueError, MemoryError):
                # Qt can drop color metadata or return a GPU texture that the
                # custom SDR converter cannot map. Freeze the same Qt picture
                # that was actually being shown; this remains a proxy, not a
                # color-verified reference still.
                image = video_frame.toImage()
            if image.isNull():
                self.window.video.clear_proxy()
            else:
                self.window.video.set_proxy(image, at, rendered=self.local)
                self._push_scope_image(image)
        if widget is not None:
            if self.window.video._gpu_overlay is widget:
                self.window.video._gpu_overlay = None
            widget.hide()
        if old is not None:
            self._release_player(old, sink)
        if widget is not None:
            widget.deleteLater()

    def _retire_warmed(self):
        if self.warmed is not None:
            _, player = self.warmed
            self.warmed = None
            self._release_player(player)

    def _retire_current(self, *, keep_picture=False):
        self._retire_player(keep_picture=keep_picture)
        if self.current is not None and self.current is not self.local_cache:
            self.pool.submit(_release, self.current)
        self.current = None

    def _retire_local_cache(self):
        if self.local_cache is not None:
            self.pool.submit(_release, self.local_cache)
            self.local_cache = None

    def stop(self, *, keep_picture=False, keep_local=False):
        if self.closed:
            return
        was_active = self.active
        self.generation += 1
        self.active = self.paused = False
        self.pending = None
        self.pending_crisp = None
        self.next_bounds = None
        if self.work is not None:
            self.work.cancel.set()
        self._retire_current(keep_picture=keep_picture)
        if not keep_local:
            self._retire_local_cache()
        self.local = False
        self.next_cue = None
        self._retire_warmed()
        for snapshot in (self.ahead, self.handoff):
            if snapshot is not None:
                self.pool.submit(_release, snapshot)
        self.ahead = self.handoff = None
        if keep_picture:
            self.anchor = (self._context(), self.window.timeline.playhead)
        else:
            self.window.video.clear_proxy()
            self.context = self.detached = self.anchor = None
        if was_active:
            self.window.play_button.setText(tr('Play'))

    def close(self):
        if self.closed:
            return
        self.stop()
        self.closed = True
        self.timer.stop()
        if self.work is not None:
            self.pool.submit(_discard_work, self.work)
            self.work = None
        self.pool.shutdown(wait=False)

    def seek(self, frame, *, moved, prefer_scrub=False):
        self.sync()
        if not self.enabled():
            return
        anchor = (self._context(), frame)
        if not moved and not prefer_scrub and (self.active or self.paused or self.anchor == anchor):
            return
        was_playing, was_local = self.active or self.paused, self.local
        self.stop(keep_picture=bool(prefer_scrub), keep_local=True)
        if was_playing and was_local:
            self.window.preview_label.setText(tr('Press Play to preview from the new position.'))
        elif was_playing:
            self.window.preview_label.setText(tr('Seeking · quick proxy only'))
        self.context, self.anchor = anchor[0], anchor
        bypass = self.window.preview_mode == 'bypass'
        if backend.scrub_frame_available(self.window.project, frame):
            if backend.crisp_still_cached(self.window.project, frame) and not moved:
                if self.refresh_live_frame(frame, prefer_crisp=True):
                    return
            if backend.scrub_frame_cached(self.window.project, frame):
                self.refresh_live_frame(frame)
            elif not prefer_scrub and backend.quick_frame_available(self.window.project, frame):
                self._queue('still', frame, delay=.02)
            else:
                self._queue('scrub', (frame, bypass), delay=.02)
            # Once scrubbing settles (paused / idle), always upgrade to full native resolution.
            self._schedule_crisp_still(frame, bypass=bypass, delay=.12)
        elif not prefer_scrub and backend.quick_frame_available(self.window.project, frame):
            self._queue('still', frame, delay=.025)

    def _schedule_crisp_still(self, frame: int, *, bypass: bool | None = None, delay: float = .12):
        if self.closed or not self.enabled():
            return
        if not backend.scrub_frame_available(self.window.project, frame):
            return
        use_bypass = (self.window.preview_mode == 'bypass') if bypass is None else bool(bypass)
        self.context = self._context()
        self.pending_crisp = ((int(frame), use_bypass), monotonic() + max(0.0, float(delay)))
        if not self.timer.isActive():
            self.timer.start()

    def request_crisp_still(self, frame: int | None = None, *, delay: float = .08):
        """Explicitly schedule a full-resolution paused still refresh (e.g. after slider release)."""
        if self.active:
            return
        target = self.window.timeline.playhead if frame is None else int(frame)
        self._schedule_crisp_still(target, delay=delay)

    def refresh_live_frame(
        self,
        frame: int | None = None,
        *,
        beauty_override=None,
        beauty_clip_id=None,
        force_bypass: bool = False,
        prefer_crisp: bool = False,
    ) -> bool:
        """Synchronously push a RAM-cached live-graded & beautified frame to monitor & scopes."""
        w = self.window
        if beauty_override is not None or force_bypass:
            if self.closed or w.closing or w.jobs:
                return False
        elif not self.enabled():
            return False
        target = w.timeline.playhead if frame is None else int(frame)
        use_crisp = (
            (prefer_crisp or (force_bypass and beauty_override is None))
            and backend.crisp_still_cached(w.project, target)
        )
        if not use_crisp and not backend.scrub_frame_cached(w.project, target):
            return False
        try:
            if use_crisp:
                width, height, pixels = backend.capture_crisp_still_frame(
                    w.project,
                    target,
                    beauty_override=beauty_override,
                    beauty_clip_id=beauty_clip_id,
                    bypass_adjustments=bool(force_bypass or w.preview_mode == 'bypass'),
                )
            else:
                width, height, pixels = backend.capture_scrub_frame(
                    w.project,
                    target,
                    beauty_override=beauty_override,
                    beauty_clip_id=beauty_clip_id,
                    bypass_adjustments=bool(force_bypass or w.preview_mode == 'bypass'),
                )
            img = QImage(pixels, width, height, width * 3, QImage.Format.Format_RGB888).copy()
            w.video.set_proxy(img, target, crisp=use_crisp)
            self._push_scope_image(img)
            return True
        except Exception:
            return False

    def toggle(self):
        self.sync()
        if self.active:
            if self.player is None:
                local = self.local
                self.stop(keep_picture=True, keep_local=True)
                label = 'Range preview canceled.' if local else 'Quick preview paused · proxy only'
            else:
                self.player.pause()
                if self._settle_frame is not None:
                    self._settle_frame()
                # Hide the lower-res GPU proxy widget while paused so the crisp full-res still
                # and interactive canvas overlays (zoom/pan, stickers, subtitles) stay sharp.
                if self._video_widget is not None:
                    if self._held_native_frame is not None:
                        vf, at = self._held_native_frame
                        try:
                            snap = preview_frame_image(vf, max_preview_width=None)
                        except (ValueError, MemoryError):
                            snap = vf.toImage()
                        if not snap.isNull():
                            self.window.video.set_proxy(snap, at, rendered=self.local)
                            self._push_scope_image(snap)
                    self._video_widget.hide()
                self.active, self.paused = False, True
                self.window.play_button.setText(tr('Play'))
                label = 'Range playback paused.' if self.local else 'Quick preview paused · full-res still'
                if not self.local:
                    self._schedule_crisp_still(self.window.timeline.playhead, delay=.02)
            self.window.preview_label.setText(tr(label))
            return
        if not self.enabled():
            return
        if self.paused and self.current is not None and self._audit():
            self.pending_crisp = None
            self.active, self.paused = True, False
            self.window.play_button.setText(tr('Pause'))
            if self._video_widget is not None and self._use_gpu_video_widget():
                self._video_widget.show()
                self._video_widget.raise_()
            self._queue('local_resume' if self.local else 'resume', self.current)
            return
        plan = self.play_plan(self.window.timeline.playhead)
        if plan is None:
            return
        kind, bounds = plan
        self.stop(keep_picture=True, keep_local=True)
        self.context = self._context()
        self.active = True
        self.local = kind == 'local'
        self.last_frame = bounds[0] - 1
        self.window.play_button.setText(tr('Pause'))
        cache = self.local_cache
        if self.local and cache is not None and bounds == (cache.identity.start_frame, cache.identity.end_frame):
            self.window.preview_label.setText(tr('Checking range preview…'))
            self._queue('local_replay', cache)
        else:
            self.window.preview_label.setText(tr('Rendering the bounded final range…' if self.local else
                                               'Preparing quick preview…'))
            if self.local:
                self._retire_local_cache()
            self._queue(kind, bounds)

    def _queue(self, kind, argument, *, delay=0.):
        self.pending = (kind, argument, monotonic() + delay)
        if not self.timer.isActive():
            self.timer.start()

    def _tick(self):
        self.sync()
        if self.work is not None and self.work.future.done():
            work, self.work = self.work, None
            if work.generation != self.generation or not self._audit():
                self.pool.submit(_discard_work, work)
            else:
                try:
                    result = work.future.result()
                    self._accept(work, result)
                except Exception as error:
                    if work.kind == 'ahead' and self.current is not None:
                        self.next_bounds = None  # finish the already verified proxy
                    elif work.kind not in ('still', 'scrub', 'crisp_still'):
                        self._fail(error, keep_picture=work.kind == 'music_next')
        if self.work is None and self.pending is not None and self._audit():
            kind, argument, due = self.pending
            if monotonic() >= due:
                self.pending = None
                if self.detached is None:
                    self.detached = self._proxy_project()
                cancel = Event()
                future = self.pool.submit(_decode, self.detached, kind, argument, cancel)
                self.work = _Work(kind, argument, self.generation, cancel, future)
        elif (self.work is None and not self.active and self.pending_crisp is not None and self._audit()):
            argument, due = self.pending_crisp
            if monotonic() >= due:
                self.pending_crisp = None
                if self.detached is None:
                    self.detached = self._proxy_project()
                cancel = Event()
                future = self.pool.submit(_decode, self.detached, 'crisp_still', argument, cancel)
                self.work = _Work('crisp_still', argument, self.generation, cancel, future)
        elif (self.active and self.current is not None and self.work is None
              and monotonic() >= self.check_at):
            self._queue('local_check' if self.local else 'check', self.current)
        if not self.active and self.work is None and self.pending is None and self.pending_crisp is None:
            self.timer.stop()

    def _accept(self, work, result):
        if work.kind in ('still', 'scrub', 'crisp_still'):
            width, height, pixels = result
            frame_idx = work.argument[0] if isinstance(work.argument, tuple) else work.argument
            image = QImage(pixels, width, height, width * 3, QImage.Format.Format_RGB888).copy()
            is_crisp = (work.kind == 'crisp_still')
            self.window.video.set_proxy(image, frame_idx, crisp=is_crisp)
            self._push_scope_image(image)
        elif work.kind == 'ahead':
            if self.current is not None:
                self.ahead = result
                # Load only the native decoder. Never send audio or pixels to
                # any output before the old player ends and sources reverify.
                player = QMediaPlayer(self)
                self.warmed = (result, player)
                player.setSource(QUrl.fromLocalFile(str(result.path)))
            else:
                self._verify_handoff(result)
        elif work.kind in ('first', 'proxy_first', 'music_next'):
            self._play(result)
        elif work.kind == 'local':
            self.local_cache = result
            self._play(result)
        elif work.kind == 'local_replay':
            if result:
                self._play(work.argument)
            else:
                # A changed source must never replay old bytes. Rebuild the
                # exact cue from freshly verified source dependencies instead.
                identity = work.argument.identity
                self._retire_local_cache()
                self.window.preview_label.setText(tr('Rendering the bounded final range…'))
                self._queue('local', (identity.start_frame, identity.end_frame))
        elif work.kind == 'handoff':
            if not result:
                self._fail(tr('A quick preview source changed.'))
            else:
                snapshot, self.handoff = self.handoff, None
                self._play(snapshot)
        elif self.current is work.argument:
            if not result:
                self._fail(tr('A source or dependency changed. Build the range again before playback.')
                           if self.local else tr('A quick preview source changed.'))
                return
            self.check_at = monotonic() + 1
            if work.kind in ('resume', 'local_resume') and self.active:
                if self.player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia:
                    self._ended()
                else:
                    self.player.play()
                    self._show_playing()
                    self._ensure_lookahead()

    def _verify_handoff(self, snapshot):
        self.handoff = snapshot
        self._queue('handoff', snapshot)

    def _show_playing(self):
        self.window.preview_label.setText(tr('Playing rendered range · SDR · final audio mix' if self.local
                                           else 'Playing quick preview · proxy only'))

    def _play(self, snapshot):
        self.current = snapshot
        self.check_at = monotonic() + 1
        start, end = snapshot.identity.start_frame, snapshot.identity.end_frame
        preloaded = (self.warmed is not None and self.warmed[0] is snapshot and
                     self.warmed[1].mediaStatus() != QMediaPlayer.MediaStatus.InvalidMedia)
        if preloaded:
            _, player = self.warmed
            self.warmed = None
        else:
            self._retire_warmed()
            player = QMediaPlayer(self)
        self.player = player
        audio = QAudioOutput(player)
        audio.setVolume(self.window.audio.volume())
        audio.setMuted(self.window.audio.isMuted())
        player.setAudioOutput(audio)
        generation = self.generation
        use_gpu = self._use_gpu_video_widget()
        if use_gpu:
            self.sink = None
            vw = self._ensure_video_widget()
            player.setVideoOutput(vw)
            sink = vw.videoSink()
            self.window.video.clear_proxy()
            vw.show()
            vw.raise_()
        else:
            sink = self.sink = QVideoSink(self)
            player.setVideoSink(sink)

        def valid():
            return player is self.player and generation == self.generation and self.active and self._audit()

        last_playhead_paint = [0.0]
        last_scope_paint = [0.0]

        def pixels(frame, *, force=False):
            if not valid():
                return
            if frame.isValid() and frame.startTime() >= 0:
                local = round(Fraction(frame.startTime(), 1_000_000) * self.detached.fps)
                at = start + local
                if start <= at < end and (at > self.last_frame or force):
                    now_s = monotonic()
                    if use_gpu:
                        # Keep only a reference to the newest decoded frame. Do not
                        # read back the GPU texture during ordinary playback; refresh
                        # scopes cleanly when settling on pause/end.
                        self._held_native_frame = frame, at
                        if force:
                            try:
                                snap = preview_frame_image(frame, max_preview_width=None)
                            except (ValueError, MemoryError):
                                snap = frame.toImage()
                            self._push_scope_image(snap)
                    else:
                        try:
                            image = preview_frame_image(frame, max_preview_width=max(640, self.window.video.width()))
                        except (ValueError, MemoryError) as error:
                            QTimer.singleShot(0, lambda message=str(error): self._fail(message) if valid() else None)
                            return
                        if image.isNull():
                            return
                        self.window.video.set_proxy(image, at, rendered=self.local)
                        if force or now_s - last_scope_paint[0] >= 0.25:
                            last_scope_paint[0] = now_s
                            self._push_scope_image(image)
                    self.last_frame = at
            now = monotonic()
            if start <= self.last_frame < end and (force or now - last_playhead_paint[0] >= 0.05
                                                   or self.last_frame >= end - 1):
                last_playhead_paint[0] = now
                self.window.display_playhead(self.last_frame)

        def settle_frame():
            # The latest sink frame can precede a queued UI callback.
            pixels(sink.videoFrame(), force=True)

        self._settle_frame = settle_frame

        def status(value):
            if value == QMediaPlayer.MediaStatus.EndOfMedia and valid():
                # Do not release native locks from within a status callback.
                QTimer.singleShot(0, lambda: self._ended() if valid() else None)

        def failure(*_):
            if valid():
                message = player.errorString()
                QTimer.singleShot(0, lambda: self._fail(message) if valid() else None)

        queued = Qt.ConnectionType.QueuedConnection
        sink.videoFrameChanged.connect(pixels, queued)
        player.mediaStatusChanged.connect(status, queued)
        player.errorOccurred.connect(failure, queued)
        self._show_playing()
        if not preloaded:
            player.setSource(QUrl.fromLocalFile(str(snapshot.path)))
        player.play()
        bounds = (0, 0) if self.local else backend.quick_bounds(self.detached, end)
        self.next_bounds = bounds if bounds != (0, 0) else None
        self._ensure_lookahead()

    def _ensure_lookahead(self):
        if self.next_bounds is None or self.ahead is not None:
            return
        if self.pending is not None and self.pending[0] == 'ahead':
            return
        if (self.work is not None and self.work.kind == 'ahead'
                and self.work.generation == self.generation):
            return
        self._queue('ahead', self.next_bounds)

    def _ended(self):
        if self._settle_frame is not None:
            self._settle_frame()
        start, end = self.current.identity.start_frame, self.current.identity.end_frame
        timeline_end = end == self.detached.duration_frames
        if self.local:
            next_bounds = None if timeline_end else self._local_bounds(end)
            self._retire_current(keep_picture=True)
            self._retire_local_cache()
            self.next_cue = (*self.anchor, start if timeline_end else end)
            if next_bounds is not None:
                # Keep the transport active and compile the next short window
                # before the user has to press Play again. This is the bounded
                # real-time proxy path for effects that cannot use raw quick
                # playback.
                self.local = True
                self.active = True
                self.paused = False
                self.last_frame = next_bounds[0] - 1
                self.window.play_button.setText(tr('Pause'))
                self.window.preview_label.setText(tr('Rendering the bounded final range…'))
                self._queue('local', next_bounds)
                return
            self.stop(keep_picture=True, keep_local=True)
            if timeline_end:
                label = 'Range playback finished.'
            elif self.play_plan(self.window.timeline.playhead):
                label = 'Range finished · press Play to continue.'
            else:
                label = 'Range finished · use Build and play for the remaining edits.'
            self.window.preview_label.setText(tr(label))
            self.window.update_preview_play_button()
            self._schedule_crisp_still(self.window.timeline.playhead, delay=.04)
            return
        previous = self.current
        self._retire_current(keep_picture=True)
        if self.ahead is None and self.next_bounds is None and not timeline_end:
            bounds = backend.music_proxy_handoff_bounds(self.detached, previous)
            if bounds != (0, 0):
                self.window.preview_label.setText(tr('Preparing next quick preview segment…'))
                self._queue('music_next', (previous, bounds))
                return
        if self.ahead is not None:
            snapshot, self.ahead = self.ahead, None
            self._verify_handoff(snapshot)
        elif self.next_bounds is not None:
            # Resume verification can replace a pending prefetch. If the native
            # player already reached EOF while paused, explicitly restore it.
            self._ensure_lookahead()
            self.window.preview_label.setText(tr('Preparing next quick preview segment…'))
        else:
            self.stop(keep_picture=True, keep_local=True)
            self.next_cue = (*self.anchor, 0 if timeline_end else end)
            if timeline_end:
                label = 'Quick preview finished'
            elif self.play_plan(self.window.timeline.playhead):
                label = 'Range finished · press Play to continue.'
            else:
                label = 'Quick preview ended · build preview for remaining edits'
            self.window.preview_label.setText(tr(label))
            self.window.update_preview_play_button()
            self._schedule_crisp_still(self.window.timeline.playhead, delay=.04)

    def _fail(self, error, *, keep_picture=False):
        label = ('Range preview unavailable · {error} Use Build full timeline preview.' if self.local else
                 'Quick preview unavailable · {error}')
        self.stop(keep_picture=keep_picture)
        self.window.preview_label.setText(tr(label, error=tr_error(error)))
        self.window.update_preview_play_button()
