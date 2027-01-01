"""Docked Dual Source / Program Monitor with smooth real-time playback and 3-Point Editing (F9/F10)."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QSlider, QVBoxLayout, QWidget,
)

from .i18n import tr
from .timeline_edit_tools import three_point_insert, three_point_overwrite


def _format_tc(frame: int, fps: float) -> str:
    fps = max(1.0, float(fps or 30.0))
    sec = max(0.0, float(frame) / fps)
    m, s = divmod(int(sec), 60)
    cs = int(round((sec - int(sec)) * 100)) % 100
    return f'{m:02d}:{s:02d}.{cs:02d}'


class DockedSourceMonitor(QWidget):
    """FCP/NLE-style Source Monitor docked beside the Program Monitor.

    Double-clicking any clip in the Media Bin opens and plays it here with
    smooth real-time audio+video playback, crisp HiDPI framing, scrub bar,
    I/O range marking, and explicit Insert (F9) / Overwrite (F10) / Add actions.
    """

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._window = window
        self._media_id: str = ''
        self._media_path: str = ''
        self._total_frames: int = 1
        self._current_frame: int = 0
        self._mark_in: int = 0
        self._mark_out: int = 1
        self._duration_ms: int = 0
        self._cap = None
        self._playing = False
        self._last_image: QImage | None = None
        self._syncing_slider = False
        self._use_qt_media = (os.environ.get('QT_QPA_PLATFORM', '').lower() != 'offscreen')

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(42)
        self._play_timer.timeout.connect(self._step_play)

        self._player: QMediaPlayer | None = None
        self._audio_out: QAudioOutput | None = None
        self._video_sink: QVideoSink | None = None
        if self._use_qt_media:
            try:
                self._player = QMediaPlayer(self)
                self._audio_out = QAudioOutput(self)
                self._audio_out.setVolume(0.85)
                self._video_sink = QVideoSink(self)
                self._player.setAudioOutput(self._audio_out)
                self._player.setVideoSink(self._video_sink)
                self._video_sink.videoFrameChanged.connect(self._on_qt_video_frame)
                self._player.positionChanged.connect(self._on_qt_position)
                self._player.playbackStateChanged.connect(self._on_qt_state)
                self._player.errorOccurred.connect(self._on_qt_error)
            except Exception:
                self._player = None
                self._audio_out = None
                self._video_sink = None

        self.setObjectName('dockedSourceMonitor')
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(
            'QWidget#dockedSourceMonitor { background: #0B0D13; border: 1px solid #262C42; border-radius: 8px; }'
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.title_badge = QLabel(tr('SOURCE'))
        self.title_badge.setStyleSheet(
            'background: #1E2538; color: #7DD3FC; font-size: 7.5pt; font-weight: 700;'
            ' padding: 2px 6px; border-radius: 4px;'
        )
        self.media_combo = QComboBox()
        self.media_combo.setMinimumWidth(0)
        self.media_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.media_combo.currentIndexChanged.connect(self._on_media_selected)
        self.tc_label = QLabel('00:00.00 / 00:00.00')
        self.tc_label.setStyleSheet('color: #9BA3BE; font-size: 8pt; font-family: Consolas, monospace;')
        self.close_btn = QPushButton('✕')
        self.close_btn.setObjectName('timelineChip')
        self.close_btn.setFixedWidth(24)
        self.close_btn.setToolTip(tr('Close Source Preview (Esc)'))
        self.close_btn.clicked.connect(self.dismiss_preview)
        header.addWidget(self.title_badge)
        header.addWidget(self.media_combo, 1)
        header.addWidget(self.tc_label)
        header.addWidget(self.close_btn)
        layout.addLayout(header)

        self.canvas = QLabel(tr('Select a media clip to preview & mark In/Out'))
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setMinimumSize(200, 130)
        self.canvas.setStyleSheet('background: #06070B; color: #757D96; border-radius: 6px; font-size: 8.5pt;')
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas, 1)

        self.scrub_slider = QSlider(Qt.Orientation.Horizontal)
        self.scrub_slider.setRange(0, 1)
        self.scrub_slider.valueChanged.connect(self._on_scrub)
        layout.addWidget(self.scrub_slider)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(4)
        self.play_btn = QPushButton('▶')
        self.play_btn.setObjectName('timelineChip')
        self.play_btn.setFixedWidth(30)
        self.play_btn.setToolTip(tr('Play / Pause Source (Space)'))
        self.play_btn.clicked.connect(self.toggle_play)

        self.in_btn = QPushButton('I')
        self.in_btn.setObjectName('timelineChip')
        self.in_btn.setToolTip(tr('Mark Source In at current frame'))
        self.in_btn.clicked.connect(self.mark_in)

        self.out_btn = QPushButton('O')
        self.out_btn.setObjectName('timelineChip')
        self.out_btn.setToolTip(tr('Mark Source Out at current frame'))
        self.out_btn.clicked.connect(self.mark_out)

        self.range_label = QLabel('I:0  O:0')
        self.range_label.setStyleSheet('color: #9BA3BE; font-size: 8pt;')

        self.insert_btn = QPushButton(tr('Insert (F9)'))
        self.insert_btn.setObjectName('timelineChip')
        self.insert_btn.setMinimumWidth(0)
        self.insert_btn.setToolTip(tr('3-Point Insert (F9): ripple-insert marked source range at playhead'))
        self.insert_btn.clicked.connect(self.commit_insert)

        self.overwrite_btn = QPushButton(tr('Overwrite (F10)'))
        self.overwrite_btn.setObjectName('timelineChip')
        self.overwrite_btn.setMinimumWidth(0)
        self.overwrite_btn.setToolTip(tr('3-Point Overwrite (F10): place marked source range at playhead'))
        self.overwrite_btn.clicked.connect(self.commit_overwrite)

        for w in (self.play_btn, self.in_btn, self.out_btn, self.range_label):
            ctrl.addWidget(w)
        ctrl.addStretch(1)
        ctrl.addWidget(self.insert_btn)
        ctrl.addWidget(self.overwrite_btn)
        layout.addLayout(ctrl)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.toggle_play()
            event.accept()
            return
        if key == Qt.Key.Key_I and not event.modifiers():
            self.mark_in()
            event.accept()
            return
        if key == Qt.Key.Key_O and not event.modifiers():
            self.mark_out()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.dismiss_preview()
            event.accept()
            return
        super().keyPressEvent(event)

    def dismiss_preview(self):
        self.stop()
        self.hide()
        vid = getattr(self._window, 'video', None)
        if vid is not None and vid.isHidden():
            vid.show()

    def preview_media(self, media_id: str, *, autoplay: bool = True):
        """Show Source Monitor and preview the given media without squeezing the inspector.

        In dual-screen layout, Source and Program sit side-by-side. In single-monitor
        layouts (Standard / Portrait / Timeline / Color), Source Preview cleanly takes
        the center monitor canvas (FCP style) and Esc / clicking the timeline returns
        instantly to Program Monitor.
        """
        is_dual = (getattr(self._window, '_layout_mode', 'standard') == 'dual_screen')
        vid = getattr(self._window, 'video', None)
        if not is_dual and vid is not None:
            vid.hide()
        elif vid is not None and vid.isHidden():
            vid.show()
        was_hidden = self.isHidden()
        self.show()
        split = getattr(self._window, 'monitor_split', None)
        if is_dual and was_hidden and split is not None:
            total = max(480, split.width())
            split.setSizes([total // 2, total - total // 2])
        self.load_media(media_id)
        if autoplay and self._media_id == media_id:
            self.start_playback()

    def refresh_media_list(self):
        prev_id = self._media_id
        self.media_combo.blockSignals(True)
        self.media_combo.clear()
        for m in self._window.project.media:
            if not getattr(m, 'compound_id', ''):
                self.media_combo.addItem(m.name, m.id)
        idx = self.media_combo.findData(prev_id)
        if idx >= 0:
            self.media_combo.setCurrentIndex(idx)
        elif self.media_combo.count() > 0:
            self.media_combo.setCurrentIndex(0)
        self.media_combo.blockSignals(False)
        self._on_media_selected()

    def load_media(self, media_id: str):
        self.refresh_media_list()
        idx = self.media_combo.findData(media_id)
        if idx >= 0 and self.media_combo.currentIndex() != idx:
            self.media_combo.setCurrentIndex(idx)
        elif idx >= 0 and self._media_id != media_id:
            self._on_media_selected()

    def _release_cap(self):
        self._play_timer.stop()
        self._playing = False
        self.play_btn.setText('▶')
        if self._player is not None:
            try:
                self._player.stop()
                self._player.setSource(QUrl())
            except Exception:
                pass
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def stop(self):
        self._play_timer.stop()
        self._playing = False
        self.play_btn.setText('▶')
        if self._player is not None:
            try:
                self._player.pause()
            except Exception:
                pass

    def current_media_id(self) -> str:
        return self._media_id

    def source_range(self) -> tuple[int, int]:
        return int(self._mark_in), int(self._mark_out)

    def _paint_image_hidpi(self, img: QImage):
        if img.isNull():
            return
        self._last_image = img
        try:
            dpr = max(1.0, float(self.canvas.devicePixelRatioF()))
        except Exception:
            dpr = 1.0
        cw = max(120, self.canvas.width())
        ch = max(90, self.canvas.height())
        pix = QPixmap.fromImage(img).scaled(
            int(round(cw * dpr)), int(round(ch * dpr)),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        )
        pix.setDevicePixelRatio(dpr)
        self.canvas.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._last_image is not None and not self._last_image.isNull():
            self._paint_image_hidpi(self._last_image)

    def _on_qt_video_frame(self, frame):
        if not frame.isValid():
            return
        try:
            img = frame.toImage()
            if not img.isNull():
                self._paint_image_hidpi(img)
        except Exception:
            pass

    def _on_qt_position(self, pos_ms: int):
        if not self._media_id:
            return
        fps = max(1.0, float(self._window.project.fps))
        frame = max(0, min(self._total_frames - 1, int(round((pos_ms / 1000.0) * fps))))
        self._current_frame = frame
        self._syncing_slider = True
        try:
            self.scrub_slider.setValue(frame)
        finally:
            self._syncing_slider = False
        self._update_tc()
        if self._playing and frame >= max(1, self._mark_out - 1) and self._mark_out < self._total_frames:
            if self._player is not None:
                in_ms = int(round((self._mark_in / fps) * 1000.0))
                self._player.setPosition(in_ms)

    def _on_qt_state(self, state):
        is_play = (state == QMediaPlayer.PlaybackState.PlayingState)
        self._playing = is_play
        self.play_btn.setText('⏸' if is_play else '▶')

    def _on_qt_error(self, *_):
        # Fall back cleanly to OpenCV frame stepping if native Qt codec cannot decode a rare container.
        if self._playing and self._cap is not None and not self._play_timer.isActive():
            self._play_timer.start()

    def _update_tc(self):
        fps = max(1.0, float(self._window.project.fps))
        self.tc_label.setText(f'{_format_tc(self._current_frame, fps)} / {_format_tc(self._total_frames, fps)}')

    def _on_media_selected(self, *_):
        self._release_cap()
        self._last_image = None
        mid = self.media_combo.currentData() or ''
        self._media_id = mid
        media = next((m for m in self._window.project.media if m.id == mid), None)
        if media is None:
            self._media_path = ''
            self._total_frames = 1
            self._mark_in, self._mark_out = 0, 1
            self.scrub_slider.setRange(0, 0)
            self.canvas.setPixmap(QPixmap())
            self.canvas.setText(tr('Select a media clip to preview & mark In/Out'))
            self._sync_range_label()
            self._update_tc()
            return
        self._media_path = str(media.path)
        self._total_frames = max(1, int(self._window.project.media_frames(media)))
        self._duration_ms = max(1, int(round(float(media.duration or 0.0) * 1000.0)))
        self._current_frame = 0
        self._mark_in = 0
        self._mark_out = self._total_frames
        self._syncing_slider = True
        try:
            self.scrub_slider.setRange(0, max(0, self._total_frames - 1))
            self.scrub_slider.setValue(0)
        finally:
            self._syncing_slider = False
        self._sync_range_label()
        self._update_tc()
        if Path(media.path).is_file():
            if self._player is not None:
                try:
                    self._player.setSource(QUrl.fromLocalFile(str(Path(media.path).resolve())))
                except Exception:
                    pass
            if media.has_video:
                try:
                    import cv2
                    cap = cv2.VideoCapture(str(media.path))
                    if cap.isOpened():
                        self._cap = cap
                except Exception:
                    self._cap = None
        self._render_frame(0)

    def _render_frame(self, project_frame: int):
        media = next((m for m in self._window.project.media if m.id == self._media_id), None)
        if self._cap is None:
            if media is not None and not media.has_video:
                self.canvas.setPixmap(QPixmap())
                fps = max(1.0, float(self._window.project.fps))
                self.canvas.setText(f'♫  {media.name}\n{_format_tc(project_frame, fps)} / {_format_tc(self._total_frames, fps)}')
            return
        try:
            import cv2
            fps_proj = max(1.0, float(self._window.project.fps))
            src_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or fps_proj)
            src_idx = max(0, int(round(project_frame / fps_proj * src_fps)))
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self._paint_image_hidpi(img)
        except Exception:
            pass

    def _on_scrub(self, val: int):
        if self._syncing_slider:
            return
        self._current_frame = int(val)
        self._update_tc()
        fps = max(1.0, float(self._window.project.fps))
        if self._player is not None and self._media_path and Path(self._media_path).is_file():
            try:
                self._player.setPosition(int(round((self._current_frame / fps) * 1000.0)))
            except Exception:
                pass
        if not self._playing or self._player is None:
            self._render_frame(self._current_frame)

    def start_playback(self):
        if not self._media_id:
            return
        if self._player is not None and self._media_path and Path(self._media_path).is_file():
            try:
                fps = max(1.0, float(self._window.project.fps))
                if self._current_frame < self._mark_in or self._current_frame >= self._mark_out:
                    self._current_frame = self._mark_in
                self._player.setPosition(int(round((self._current_frame / fps) * 1000.0)))
                self._player.play()
                self._playing = True
                self.play_btn.setText('⏸')
                return
            except Exception:
                pass
        self._playing = True
        self.play_btn.setText('⏸')
        self._play_timer.start()

    def toggle_play(self):
        if self._playing:
            self.stop()
        else:
            self.start_playback()

    def _step_play(self):
        nxt = self._current_frame + 1
        if nxt >= self._mark_out or nxt >= self._total_frames:
            nxt = self._mark_in
        self.scrub_slider.setValue(nxt)

    def mark_in(self):
        self._mark_in = max(0, min(self._current_frame, self._total_frames - 1))
        if self._mark_out <= self._mark_in:
            self._mark_out = min(self._total_frames, self._mark_in + 1)
        self._sync_range_label()

    def mark_out(self):
        self._mark_out = max(self._mark_in + 1, min(self._current_frame + 1, self._total_frames))
        self._sync_range_label()

    def _sync_range_label(self):
        dur = max(0, self._mark_out - self._mark_in)
        self.range_label.setText(f'I:{self._mark_in}  O:{self._mark_out}  ({dur}f)')

    def _target_track(self) -> int:
        media = next((m for m in self._window.project.media if m.id == self._media_id), None)
        if media is not None and not media.has_video:
            return self._window.project.audio_tracks[0]
        sel = self._window.selected_clip()
        if sel is not None and self._window.project.is_video_track(sel.track):
            return sel.track
        return self._window.project.video_tracks[0]

    def commit_insert(self):
        if not self._media_id or self._mark_out <= self._mark_in:
            return
        track = self._target_track()
        ph = int(self._window.timeline.playhead)
        clip = self._window.edit(
            lambda: three_point_insert(self._window.editor, self._media_id, track, ph, self._mark_in, self._mark_out)
        )
        if clip is not None:
            self._window.select_clip(clip.id)
            self._window.seek_frame(clip.end)
            self._window.statusBar().showMessage(
                tr('3-Point Insert (F9): inserted {frames} frames at f{frame}.', frames=clip.duration, frame=ph), 4000
            )

    def commit_overwrite(self):
        if not self._media_id or self._mark_out <= self._mark_in:
            return
        track = self._target_track()
        ph = int(self._window.timeline.playhead)
        clip = self._window.edit(
            lambda: three_point_overwrite(self._window.editor, self._media_id, track, ph, self._mark_in, self._mark_out)
        )
        if clip is not None:
            self._window.select_clip(clip.id)
            self._window.seek_frame(clip.end)
            self._window.statusBar().showMessage(
                tr('3-Point Overwrite (F10): placed {frames} frames at f{frame}.', frames=clip.duration, frame=ph), 4000
            )

    def closeEvent(self, event):
        self._release_cap()
        super().closeEvent(event)
