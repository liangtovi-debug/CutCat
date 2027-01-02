"""Main-monitor transport for quick proxies and bounded composited playback.

One worker, one look-ahead proxy, or one replayable rendered range. The full
preview's player, frame provenance, scopes, cache and Undo remain separate.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
import logging
import math
from threading import Event
from time import monotonic, sleep
from typing import NamedTuple

from PySide6.QtCore import QObject, Qt, QTimer, QUrl
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QApplication

from . import range_preview as rendered, source_playback as backend
from .gpu_layers import MonitorGPU, eligible_layers
from . import gpu_playback, live_stream
from .ui_live_playback import LiveOutput, live_quality, decoder_preference, matte_preference
from .i18n import tr, tr_error
from .log_stabilization import active_log
from .preview_color import preview_frame_image
from .render_work import in_workspace
from .ui_work_cache import selected_workspace, workspace_error, WorkCacheError


_LOCAL_PLAY_SECONDS = 4
_CAPTURE_KINDS = ('first', 'ahead', 'local', 'local_ahead', 'local_cpu', 'proxy_first', 'music_next')


def _native_log_still(project, frame):
    # Even the small scrub would analyze the entire Log source and warp at
    # native resolution. Queue just the final still once the seek settles.
    span = backend._scrub_video_span(project, frame)
    return span is not None and active_log(span.clip)


class _Work(NamedTuple):
    kind: str
    argument: object
    generation: int
    cancel: Event
    future: object
    picture_at_request: tuple | None = None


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
            if len(argument) == 4:
                frame, bypass, override, clip_id = argument
                return backend.capture_crisp_still_frame(
                    project, frame, cancel=cancel, bypass_adjustments=bool(bypass),
                    beauty_override=override, beauty_clip_id=clip_id)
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
    if kind in ('local', 'local_cpu'):
        return rendered.capture_range_preview(project, *argument, cancel=cancel)
    if getattr(argument, 'stage', '') == gpu_playback.STAGE:
        return gpu_playback.verify(argument, project, cancel)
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


def _proxy_root(settings):
    from .proxy_media import proxy_root
    if str(settings.value('proxy/enabled', True)).lower() in ('false', '0', 'off'):
        return None
    return proxy_root(settings)


def _resolve_proxies(project, root, active_ids=None):
    """Only rewrite a detached project. Missing proxies retain the original."""
    if root is None:
        return project
    try:
        from .proxy_media import ProxyMediaStore
        store = ProxyMediaStore(root)
        for media in project.media:
            if active_ids is not None and media.id not in active_ids:
                continue
            # A limited RGB source needs per-channel range expansion before
            # conversion. An ordinary eight-bit YUV proxy cannot substitute it.
            if (not media.has_video or media.compound_id or media.input_encoding != 'rec709'
                    or (media.color_range == 'tv' and media.color_space in ('rgb', 'gbr'))):
                continue
            proxy = store.resolve(media.path)
            if proxy is not None:
                media.path = str(proxy)
    except (OSError, ValueError):
        pass
    return project


def _scrub_on_worker(gpu, project, argument, cancel, proxy_root=None):
    """Try a bounded GL picture first, otherwise run the ordinary CPU graph."""
    frame, bypass = argument
    if proxy_root is not None and not cancel.is_set():
        _resolve_proxies(project, proxy_root, {c.media_id for c in eligible_layers(project, frame)})
    pixels = gpu.capture(project, frame, bool(bypass), cancel)
    if pixels is not None:
        return pixels
    if cancel.is_set():
        raise rendered.RangePreviewCancelled('Range preview canceled.')
    return _decode(project, 'scrub', argument, cancel)


def _layer_play_on_worker(gpu, project, bounds, cancel, ahead):
    """Never expose a short or failed GL proxy to the decoder."""
    made = gpu_playback.capture(gpu, project, *bounds, cancel)
    if made is not None or ahead:
        return made
    if cancel.is_set():
        raise rendered.RangePreviewCancelled('Range preview canceled.')
    return _decode(project, 'local', bounds, cancel)


def _discard_work(work):
    try:
        result = work.future.result()
    except Exception:
        return
    if work.kind in _CAPTURE_KINDS and result is not None:
        _release(result)


class QuickMonitor(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-quick')
        self.scrub_gpu = MonitorGPU()
        self.live = self.live_stats = None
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
        self._log_still_hint = None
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
        self._native_gpu_engine = None
        self._native_audio_bridge = None
        self._native_gpu_play_active = False
        self._native_gpu_play_t0 = 0.0
        self._native_gpu_play_f0 = 0
        self._native_gpu_play_last_f = -1
        window.sound_audition.changed.connect(self._audition_changed)

    def _ensure_native_audio_bridge(self):
        if self._native_audio_bridge is None:
            from .realtime_audio_player import RealtimeAudioPlaybackBridge
            bridge = RealtimeAudioPlaybackBridge(self)
            bridge.meter_updated.connect(self._on_native_audio_meter)
            self._native_audio_bridge = bridge
        return self._native_audio_bridge

    def _on_native_audio_meter(self, reading) -> None:
        w = self.window
        meter = getattr(w, 'audio_meter', None)
        if meter is None:
            return
        try:
            if hasattr(meter, 'set_levels'):
                meter.set_levels(float(reading.peak_l), float(reading.peak_r), lufs_m=float(reading.lufs_m))
            elif hasattr(meter, 'update_levels'):
                meter.update_levels(float(reading.peak_l), float(reading.peak_r))
        except Exception:
            pass

    def _ensure_native_gpu_engine(self):
        if self._native_gpu_engine is None:
            from .realtime_gpu_player import RealtimeNativeGpuEngine
            self._native_gpu_engine = RealtimeNativeGpuEngine()
        return self._native_gpu_engine

    def _can_use_native_gpu_live(self) -> bool:
        w = self.window
        if self.closed or w.closing:
            return False
        if live_quality(w) == 'off':
            return False
        if not w.video._can_use_gpu_surface():
            return False
        return bool(w.project.clips)

    def _render_gpu_canvas_overlay(self, frame: int, width: int, height: int):
        """Render active vector captions & stickers into a premultiplied RGBA8888 overlay for GPU Stage 6."""
        w = self.window
        proj = getattr(w, 'project', None)
        if proj is None or width < 8 or height < 8:
            return None
        has_cap = any(c.start <= frame < c.end for c in getattr(proj, 'captions', ()))
        has_ov = any(o.enabled and o.start <= frame < o.end for o in getattr(proj, 'overlays', ()))
        if not (has_cap or has_ov):
            return None
        ctrl = getattr(getattr(w, 'video', None), '_canvas_items_controller', None)
        if ctrl is None:
            return None
        import numpy as np
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainter
        img = QImage(int(width), int(height), QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        try:
            ctrl.paint(painter, QRectF(0.0, 0.0, float(width), float(height)), draw_content=True)
        finally:
            painter.end()
        bpl = img.bytesPerLine()
        raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=int(height) * bpl).reshape(int(height), bpl)
        return np.ascontiguousarray(raw[:, :int(width) * 4].reshape(int(height), int(width), 4)).copy()

    def _try_native_gpu_present(self, frame: int, *, bypass: bool = False) -> bool:
        """Present frame immediately through Native-C + Rust + 7-stage Full-GPU zero-readback pipeline."""
        if not self._can_use_native_gpu_live():
            return False
        w = self.window
        if w.project.duration_frames <= 0:
            return False
        try:
            eng = self._ensure_native_gpu_engine()
            q = live_quality(w)
            max_dim = 3840 if q == 'native' else 1920
            graph = eng.build_frame_graph(
                w.project, int(frame),
                max_preview_dim=max_dim,
                bypass_adjustments=bool(bypass or w.preview_mode == 'bypass'),
            )
            if not graph.layers and graph.canvas_bg is None:
                return False
            overlay_rgba = self._render_gpu_canvas_overlay(int(frame), int(graph.width), int(graph.height))
            if overlay_rgba is not None:
                graph.overlay_rgba_u8 = overlay_rgba
                graph.overlay_premultiplied = True
                graph.overlay_flip_y = False
            ok = bool(w.video.submit_gpu_frame_graph(graph, int(frame)))
            sec = getattr(w, 'secondary_monitor', None)
            if ok and sec is not None and sec.isVisible():
                gpu = getattr(w.video, '_gpu_surface', None)
                if gpu is not None and gpu.isVisible():
                    try:
                        img = gpu.grabFramebuffer()
                        if not img.isNull():
                            from .color_scopes import analyze_qimage
                            sdata = analyze_qimage(img)
                            sec.sync_image(img, kind='final', frame=int(frame), data=sdata, pending=False)
                    except Exception:
                        pass
            return ok
        except Exception:
            return False

    def _start_native_gpu_playback(self, start_frame: int) -> bool:
        if not self._can_use_native_gpu_live():
            return False
        w = self.window
        if not 0 <= start_frame < w.project.duration_frames:
            return False
        self.stop(keep_picture=True, keep_local=True)
        self.context = self._context()
        self.active = True
        self.local = True
        self._native_gpu_play_active = True
        self._native_gpu_play_t0 = monotonic()
        self._native_gpu_play_f0 = int(start_frame)
        self._native_gpu_play_last_f = -1
        self.last_frame = int(start_frame)
        try:
            audio_bridge = self._ensure_native_audio_bridge()
            vol = float(getattr(w, 'audio_output_volume', lambda: 1.0)()) if callable(getattr(w, 'audio_output_volume', None)) else 1.0
            muted = bool(getattr(w, 'audio_output_muted', lambda: False)()) if callable(getattr(w, 'audio_output_muted', None)) else False
            audio_bridge.start(w.project, int(start_frame), volume=vol, muted=muted)
        except Exception:
            pass
        w.play_button.setText(tr('Pause'))
        w.preview_label.setText(tr('Zero-copy GPU + Rust A/V synchronized playback'))
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(8)
        self.timer.start()
        self._native_gpu_play_tick()
        return True

    def _native_gpu_play_tick(self) -> None:
        w = self.window
        fps = max(1.0, float(w.project.fps))
        bridge = self._native_audio_bridge
        if bridge is not None and bridge.is_active:
            target = int(math.floor(bridge.current_playhead_sec() * fps))
        else:
            elapsed = max(0.0, monotonic() - self._native_gpu_play_t0)
            target = self._native_gpu_play_f0 + int(math.floor(elapsed * fps))
        if target >= w.project.duration_frames:
            self.stop(keep_picture=True)
            w.preview_label.setText(tr('Playback finished.'))
            w.update_preview_play_button()
            return
        if target != self._native_gpu_play_last_f:
            self._native_gpu_play_last_f = target
            self.last_frame = target
            w.display_playhead(target)
            self._try_native_gpu_present(target, bypass=(w.preview_mode == 'bypass'))
            if self._native_gpu_engine is not None and hasattr(self._native_gpu_engine, 'prefetch_upcoming'):
                self._native_gpu_engine.prefetch_upcoming(w.project, target + 1, count=4)

    def _context(self):
        w = self.window
        return (w.editor.session_id, id(w.project), w.revision, w.preview_mode)

    def _proxy_project(self):
        """Use valid Media Bin proxies only for quick preview workers.

        The saved project and final RenderEngine always retain original media.
        """
        return _resolve_proxies(deepcopy(self.window.project), _proxy_root(self.window.workspace_settings))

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
        # A plain opening shot must not put a later overlay, title or
        # effect on the cut-only transport and stop playback at its edge.
        if (w.preview_mode == 'graded' and QApplication.platformName() == 'windows'
                and not self.scrub_gpu.disabled and live_quality(w)!='off'
                and (live_quality(w)=='native' or project.captions or project.effect_clips or project.overlays or project.video_transitions
                     or any(c.start>frame for c in project.clips))
                and live_stream.supports(project,frame)):
            return 'local',(frame,min(project.duration_frames,frame+max(1,int(_LOCAL_PLAY_SECONDS*project.fps))))
        bounds = backend.quick_bounds(project, frame)
        if bounds != (0, 0):
            return 'first', bounds
        proxy_bounds = backend.music_proxy_bounds(project, frame)
        if proxy_bounds != (0, 0) and w.preview_mode == 'graded':
            return 'proxy_first', proxy_bounds
        if w.preview_mode != 'graded' or not project.clips or not 0 <= frame < project.duration_frames:
            return None
        bounds = self._local_bounds(frame)
        if (not bounds and live_quality(self.window)!='off' and QApplication.platformName() == 'windows'
                and live_stream.supports(project,frame) and self.scrub_gpu.prepare_surface()):
            bounds = (frame, min(project.duration_frames, frame + max(1,int(_LOCAL_PLAY_SECONDS*project.fps))))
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
        if self._needs_scope_pixels():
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

    def _needs_scope_pixels(self):
        w = self.window
        return (w.scopes.isVisible() or
                (w.secondary_monitor is not None and w.secondary_monitor.isVisible()))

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
        self._native_gpu_play_active = False
        if self._native_audio_bridge is not None:
            self._native_audio_bridge.stop()
        if self.live is not None:
            live, self.live = self.live, None
            live.close()
            self.timer.setInterval(16)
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
        if keep_picture:
            self.window.scope_feed.flush()

    def close(self):
        if self.closed:
            return
        self.stop()
        self.closed = True
        self.timer.stop()
        try:
            self.timer.timeout.disconnect(self._tick)
        except (RuntimeError, TypeError):
            pass
        if self.work is not None:
            self.pool.submit(_discard_work, self.work)
            self.work = None
        if self.scrub_gpu.surface is not None:
            self.pool.submit(self.scrub_gpu.close)
        if self._native_gpu_engine is not None:
            try:
                self._native_gpu_engine.close()
            except Exception:
                pass
            self._native_gpu_engine = None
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
        self.window.scope_feed.flush()
        bypass = self.window.preview_mode == 'bypass'
        if self._try_native_gpu_present(frame, bypass=bypass):
            return
        if backend.scrub_frame_available(self.window.project, frame):
            if backend.needs_composite_still(self.window.project, frame):
                # Show a bounded picture first for higher-resolution projects.
                # Keep only the latest seek, then upgrade to the native frame.
                if _native_log_still(self.window.project, frame):
                    self.window.video.clear_proxy()
                elif (max(self.window.project.width, self.window.project.height) > 640
                      or eligible_layers(self.window.project, frame)):
                    self._queue('scrub', (frame, bypass), delay=.025)
                self._schedule_crisp_still(frame, bypass=bypass, delay=.06)
                return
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
        due = monotonic() + max(0.0, float(delay))
        self.pending_crisp = ((int(frame), use_bypass), due, self._picture_stamp())
        if not self.timer.isActive():
            self.timer.start()

    def _picture_stamp(self):
        # A drag can paint another image at the same frame without a revision.
        w = self.window
        return (w._autoplay_context(), w.video.proxy_frame,
                w.video.proxy_image.cacheKey(), w.video.image.cacheKey())

    def _failed_current_log_still(self, work, error):
        w = self.window
        if (work.picture_at_request is None or self.active or self.pending is not None
                or self.pending_crisp is not None or work.argument[0] != w.timeline.playhead
                or not w._preview_tab_is_current() or work.picture_at_request != self._picture_stamp()
                or work.future.cancelled() or work.future.exception() is not error):
            return False
        span = backend._scrub_video_span(w.project, work.argument[0])
        return span is not None and backend._uses_apple_log(span)

    def _show_still(self, frame, width, height, pixels, *, crisp):
        w = self.window
        image = QImage(pixels, width, height, width * 3, QImage.Format.Format_RGB888).copy()
        w.video.set_proxy(image, frame, crisp=crisp)
        if self._log_still_hint is not None and not image.isNull():
            if w.preview_label.text() == self._log_still_hint:
                w.preview_label.setText(tr(w._unrendered_preview_hint()))
            self._log_still_hint = None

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
        if beauty_override is None and self._try_native_gpu_present(target, bypass=bool(force_bypass or w.preview_mode == 'bypass')):
            return True
        if backend.needs_composite_still(w.project, target):
            if not self.enabled() or self.active or not backend.scrub_frame_available(w.project, target):
                return False
            native_log = _native_log_still(w.project, target)
            self.stop(keep_picture=not native_log, keep_local=True)
            self.detached = None
            self.context = self._context()
            bypass = bool(force_bypass or w.preview_mode == 'bypass')
            if not native_log and beauty_override is None and (
                    max(w.project.width, w.project.height) > 640 or eligible_layers(w.project, target)):
                self._queue('scrub', (target, bypass), delay=.025)
                self._schedule_crisp_still(target, bypass=bypass, delay=.12)
            else:
                self._queue('crisp_still', (target, bypass, deepcopy(beauty_override), beauty_clip_id), delay=.06)
            return True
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
            self._show_still(target, width, height, pixels, crisp=use_crisp)
            # A history edit or a committed adjustment can be satisfied by a
            # cached scrub image and skip seek(). It still needs a settled,
            # full-resolution source frame after the last change.
            if (not use_crisp and not force_bypass and beauty_override is None
                    and not self.active and w._preview_tab_is_current()):
                self._schedule_crisp_still(target)
            return True
        except Exception:
            return False

    def toggle(self):
        self.sync()
        if self.active:
            if self.live is not None:
                at = max(self.live.audible_frame(),self.last_frame)
                self.stop(keep_picture=True)
                self.window.display_playhead(at)
                self.paused = True
                self.window.scope_feed.flush()
                self.window.preview_label.setText(tr('Range playback paused.'))
                self._schedule_crisp_still(at, delay=.02)
                return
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
                    self._video_widget.hide()
                self.active, self.paused = False, True
                self.window.play_button.setText(tr('Play'))
                label = 'Range playback paused.' if self.local else 'Quick preview paused · full-res still'
                if not self.local or getattr(self.current, 'stage', '') == gpu_playback.STAGE:
                    self._schedule_crisp_still(self.window.timeline.playhead, delay=.02)
            self.window.scope_feed.flush()
            self.window.preview_label.setText(tr(label))
            return
        if not self.enabled():
            return
        if self.paused and self.current is not None and self._audit():
            self.pending_crisp = None
            if self.work is not None and self.work.kind == 'crisp_still':
                self.work.cancel.set()
            self.active, self.paused = True, False
            self.window.play_button.setText(tr('Pause'))
            # Resume the output already bound to this player. The new
            # session selection policy may have changed while paused.
            if self._video_widget is not None:
                self._video_widget.show()
                self.window.video.clear_proxy()
                self._video_widget.raise_()
            self._queue('local_resume' if self.local else 'resume', self.current)
            return
        plan = self.play_plan(self.window.timeline.playhead)
        if plan is None:
            if self._start_native_gpu_playback(self.window.timeline.playhead):
                return
            return
        kind, bounds = plan
        # Prefer zero-copy Native C + Rust + Full-GPU playback whenever project uses features
        # that legacy live_stream rejects (VFR, curve speed, canvas bg, clip animations, chroma key).
        if (kind == 'local' and self._can_use_native_gpu_live()
                and not live_stream.supports(self.window.project, bounds[0])):
            if self._start_native_gpu_playback(bounds[0]):
                return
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

    def _begin_stream(self, start):
        self.live_stats = None
        try:
            self._start_stream(start)
        except MemoryError:
            self._preview_memory_error()
        except Exception as exc:
            # A watcher or timer may already be live when submission fails.
            if self.live is not None:
                self.live.stats.error = str(exc) or type(exc).__name__
            self._fail(exc)

    def _preview_memory_error(self):
        if self.live_stats is not None:
            self.live_stats.error = 'MemoryError'
        self.stop()
        self.timer.stop()
        self.window.preview_label.setText(tr('Not enough memory for preview. Close other projects or reduce preview quality.'))
        self.window.update_preview_play_button()

    def _start_stream(self, start):
        self.detached = deepcopy(self.window.project)
        quality=live_quality(self.window)
        view=self.window.video
        viewport=None
        if quality=='native':
            try:
                live_stream._geometry(self.detached,quality)
            except ValueError:
                self._queue('local_cpu',self._local_bounds(start) or
                            (start,min(self.detached.duration_frames,start+int(_LOCAL_PLAY_SECONDS*self.detached.fps))))
                return
        if quality=='native' and not view.is_zoomed():
            ratio=view.devicePixelRatioF()
            viewport=backend._proxy_geometry(self.detached,max(2,round(view.width()*ratio)),
                                              max(2,round(view.height()*ratio)))[:2]
        stream = live_stream.Stream(self.detached, start, self.scrub_gpu,
                                    _proxy_root(self.window.workspace_settings), quality=quality,
                                    viewport=viewport)
        stream.decoder_policy=decoder_preference(self.window)
        stream.matte_edge=int(matte_preference(self.window))
        self.live = LiveOutput(self, stream)
        self.live_stats = self.live.stats
        stream.enable_source_watch()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(3 if stream.fps>40 else 5)
        self.window.preview_label.setText(tr('Preparing continuous preview…'))
        self.pool.submit(stream.run)

    def _stream_tick(self):
        live = self.live
        try:
            preparing = live.sink is None or live.buffering
            ended = live.tick()
            if live is not self.live:
                return
            if not ended:
                if live.buffering and not preparing:
                    self.window.preview_label.setText(tr('Buffering continuous preview…'))
                elif preparing and live.sink is not None and not live.buffering:
                    self.window.preview_label.setText(tr('Live preview · GPU layers'))
                return
        except Exception as exc:
            if live is not self.live:
                return
            if isinstance(exc, MemoryError):
                self._preview_memory_error()
                return
            live.stats.error = str(exc)
            if live.stream.invalidated.is_set():
                self.stop()
                self.window.preview_label.setText(tr('Source or proxy changed. Check the media and press Play again.'))
                self.window.update_preview_play_button()
                return
            # If a decoder is late, avoid replaying sound already heard.
            cue = max(self.last_frame+1,live.audible_frame())
            self.stop(keep_picture=True)
            bounds = self._local_bounds(cue)
            if bounds:
                self.local = self.active = True
                self.context = self._context()
                self.last_frame = cue - 1
                # The local_cpu dispatch below takes its own fresh snapshot.
                self.detached = None
                self.window.play_button.setText(tr('Pause'))
                self.window.preview_label.setText(tr('Rendering the bounded final range…'))
                self._queue('local_cpu', bounds)
            else:
                self.window.preview_label.setText(tr('Range finished · use Build and play for the remaining edits.'))
            return
        self.stop(keep_picture=True)
        self.next_cue = (*self.anchor, live.stream.start)
        self.window.preview_label.setText(tr('Range playback finished.'))
        self.window.update_preview_play_button()
        self._schedule_crisp_still(self.window.timeline.playhead, delay=.04)

    def _submit_capture(self, function, *args):
        root = selected_workspace(self.window)
        if root is None:
            return self.pool.submit(function, *args)
        return self.pool.submit(in_workspace, root, function, *args)

    def _tick(self):
        try:
            self._tick_once()
        except WorkCacheError as exc:
            self.stop()
            self.window.preview_label.setText(workspace_error(exc))
        except MemoryError:
            # Includes CPU fallback setup and snapshots before submission.
            self._preview_memory_error()

    def _tick_once(self):
        self.sync()
        if self._native_gpu_play_active:
            self._native_gpu_play_tick()
            return
        if self.live is not None:
            self._stream_tick()
            return
        if self.work is not None and self.work.future.done():
            work, self.work = self.work, None
            if work.generation != self.generation or work.cancel.is_set() or not self._audit():
                self.pool.submit(_discard_work, work)
            else:
                try:
                    result = work.future.result()
                    self._accept(work, result)
                except Exception as error:
                    if work.kind == 'local_ahead':
                        self.next_bounds = None
                        if self.current is None:
                            self._queue('local_cpu', work.argument)
                    elif work.kind == 'ahead' and self.current is not None:
                        self.next_bounds = None  # finish the already verified proxy
                    elif (work.kind == 'crisp_still' and isinstance(work.argument, tuple)
                          and backend.needs_composite_still(self.window.project, work.argument[0])):
                        self.window.video.clear_proxy()
                        self.window.preview_label.setText(tr(
                            'Final frame unavailable · {error} Use Build full timeline preview.',
                            error=tr_error(error)))
                    elif work.kind == 'crisp_still' and self._failed_current_log_still(work, error):
                        # Probe and filesystem errors can contain private source paths.
                        self.window.video.clear_proxy()
                        self._log_still_hint = tr(
                            'Frame unavailable · {error}', error=tr('Apple Log 1 / BT.2020 (experimental)'))
                        self.window.preview_label.setText(self._log_still_hint)
                    elif work.kind not in ('still', 'scrub', 'crisp_still'):
                        self._fail(error, keep_picture=work.kind == 'music_next')
        if self.work is None and self.pending is not None and self._audit():
            kind, argument, due = self.pending
            if monotonic() >= due:
                self.pending = None
                cancel = Event()
                if (kind == 'local' and live_quality(self.window)!='off'
                        and live_stream.supports(self.window.project, argument[0])
                        and self.scrub_gpu.prepare_surface()):
                    self._begin_stream(argument[0])
                    return
                if (kind in ('local', 'local_ahead') and live_quality(self.window)!='off'
                        and gpu_playback.window_layers(self.window.project, *argument)
                        and self.scrub_gpu.prepare(self.window.project, argument[0])):
                    # Use originals for the mix. A video proxy may have no
                    # audio, a different offset, or lossy compressed audio.
                    self.detached = deepcopy(self.window.project)
                    future = self._submit_capture(_layer_play_on_worker, self.scrub_gpu,
                        self.detached, argument, cancel, kind == 'local_ahead')
                elif kind == 'local_ahead':
                    self.next_bounds = None
                    if self.current is None:
                        self._queue('local_cpu', argument)
                    return
                elif (kind == 'scrub' and isinstance(argument, tuple)
                        and self.scrub_gpu.prepare(self.window.project, argument[0])):
                    # No GL driver, decoder, or proxy-registry work in Qt's
                    # event loop. Only capture user settings and project state.
                    future = self._submit_capture(_scrub_on_worker, self.scrub_gpu,
                        deepcopy(self.window.project), argument, cancel, _proxy_root(self.window.workspace_settings))
                else:
                    if kind in ('first','proxy_first','local','local_cpu','local_replay'):
                        # A still may have left a picture-only proxy snapshot.
                        # Transport always starts from the actual audio files.
                        self.detached = deepcopy(self.window.project)
                        if kind in ('first','proxy_first'):
                            self.detached._monitor_proxy_root = _proxy_root(self.window.workspace_settings)
                    elif self.detached is None and kind != 'crisp_still':
                        self.detached = self._proxy_project() if kind in ('still','scrub') else deepcopy(self.window.project)
                    source = deepcopy(self.window.project) if kind == 'crisp_still' else self.detached
                    if kind in _CAPTURE_KINDS or kind in ('still', 'scrub', 'crisp_still'):
                        future = self._submit_capture(_decode, source, kind, argument, cancel)
                    else:
                        future = self.pool.submit(_decode, source, kind, argument, cancel)
                self.work = _Work(kind, argument, self.generation, cancel, future)
        elif (self.work is None and not self.active and self.pending_crisp is not None and self._audit()):
            argument, due, picture = self.pending_crisp
            if monotonic() >= due:
                self.pending_crisp = None
                # A UHD still must decode the original even after a proxy scrub.
                source = deepcopy(self.window.project)
                cancel = Event()
                future = self._submit_capture(_decode, source, 'crisp_still', argument, cancel)
                self.work = _Work('crisp_still', argument, self.generation, cancel, future, picture)
        elif (self.active and self.current is not None and self.work is None
              and monotonic() >= self.check_at):
            self._queue('local_check' if self.local else 'check', self.current)
        if not self.active and self.work is None and self.pending is None and self.pending_crisp is None:
            self.timer.stop()

    def _accept(self, work, result):
        if work.kind in ('still', 'scrub', 'crisp_still'):
            frame_idx = work.argument[0] if isinstance(work.argument, tuple) else work.argument
            self._show_still(frame_idx, *result, crisp=work.kind == 'crisp_still')
        elif work.kind == 'local_ahead' and result is None:
            self.next_bounds = None
            if self.current is None:
                self._queue('local_cpu', work.argument)
        elif work.kind in ('ahead', 'local_ahead'):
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
        elif work.kind in ('local', 'local_cpu'):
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
                if self.local:
                    self.local_cache = snapshot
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
        full = self.local and getattr(self.current, 'stage', '') != gpu_playback.STAGE
        self.window.preview_label.setText(tr('Playing rendered range · SDR · final audio mix' if full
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
        if hasattr(self.window, 'audio_meter'):
            self.window.audio_meter.attach_player(player)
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

        def pixels(frame, *, force=False):
            if not valid():
                return
            if frame.isValid() and frame.startTime() >= 0:
                local = round(Fraction(frame.startTime(), 1_000_000) * self.detached.fps)
                at = start + local
                if start <= at < end and (at > self.last_frame or force):
                    if use_gpu:
                        # Keep only a reference to the newest decoded frame. Do not
                        # read back the GPU texture during ordinary playback; refresh
                        # scopes cleanly when settling on pause/end.
                        self._held_native_frame = frame, at
                        # A scope/second monitor may open after playback
                        # starts. Only read back during playback if requested.
                        if self._needs_scope_pixels() and not force:
                            try:
                                snap = preview_frame_image(frame, max_preview_width=None)
                            except (ValueError, MemoryError):
                                snap = frame.toImage()
                            if snap.isNull():
                                self.window.video.clear_proxy()
                            else:
                                self.window.video.set_proxy(snap, at, rendered=self.local)
                        elif not force:
                            # A previously requested readback is no longer
                            # current. Never replay it on a later scope show.
                            self.window.video.clear_proxy()
                    else:
                        try:
                            image = preview_frame_image(frame, max_preview_width=max(640, self.window.video.width()))
                        except (ValueError, MemoryError) as error:
                            QTimer.singleShot(0, lambda message=str(error): self._fail(message) if valid() else None)
                            return
                        if image.isNull():
                            return
                        self.window.video.set_proxy(image, at, rendered=self.local)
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

        def retry_or_fail(message):
            if not valid():
                return
            # A platform decoder may reject a file even after FFmpeg decoded
            # every frame. Retry the unplayed interval on the old renderer.
            cue = max(start, self.last_frame + 1)
            if self.local and getattr(snapshot, 'stage', '') == gpu_playback.STAGE and cue < end:
                self.stop(keep_picture=True)
                self.local = self.active = True
                self.detached = deepcopy(self.window.project)
                self.last_frame = cue - 1
                self.window.play_button.setText(tr('Pause'))
                self.window.preview_label.setText(tr('Rendering the bounded final range…'))
                self._queue('local_cpu', (cue, end))
            else:
                self._fail(message)

        def failure(*_):
            if valid():
                message = player.errorString()
                QTimer.singleShot(0, lambda: retry_or_fail(message))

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
        if self.local and getattr(snapshot, 'stage', '') == gpu_playback.STAGE:
            upcoming = self._local_bounds(end)
            if upcoming and gpu_playback.window_layers(self.detached, *upcoming):
                self.next_bounds = upcoming
        self._ensure_lookahead()

    def _ensure_lookahead(self):
        if self.next_bounds is None or self.ahead is not None:
            return
        kind = 'local_ahead' if self.local else 'ahead'
        if self.pending is not None and self.pending[0] == kind:
            return
        if (self.work is not None and self.work.kind == kind
                and self.work.generation == self.generation):
            return
        self._queue(kind, self.next_bounds)

    def _ended(self):
        if self._settle_frame is not None:
            self._settle_frame()
        start, end = self.current.identity.start_frame, self.current.identity.end_frame
        timeline_end = end == self.detached.duration_frames
        if self.local:
            next_bounds = None if timeline_end else self._local_bounds(end)
            gpu_ready = (getattr(self.current, 'stage', '') == gpu_playback.STAGE
                         and next_bounds and next_bounds == self.next_bounds)
            self._retire_current(keep_picture=True)
            self._retire_local_cache()
            self.next_cue = (*self.anchor, start if timeline_end else end)
            if gpu_ready:
                self.last_frame = end-1
                if self.ahead is not None:
                    snapshot, self.ahead = self.ahead, None
                    self._verify_handoff(snapshot)
                else:
                    self._ensure_lookahead()
                return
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
