"""Docked Dual Source / Program Monitor with 3-Point Edit (F9 Insert / F10 Overwrite)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy,
    QSlider, QVBoxLayout, QWidget,
)

from .i18n import tr
from .timeline_edit_tools import three_point_insert, three_point_overwrite


class DockedSourceMonitor(QWidget):
    """Side-by-side Source Monitor docked next to the Program Monitor for 3-point editing."""

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._window = window
        self._media_id: str = ''
        self._total_frames: int = 1
        self._current_frame: int = 0
        self._mark_in: int = 0
        self._mark_out: int = 1
        self._cap = None
        self._playing = False
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(42)
        self._play_timer.timeout.connect(self._step_play)

        self.setObjectName('dockedSourceMonitor')
        self.setStyleSheet(
            'QWidget#dockedSourceMonitor { background: #0B0D13; border: 1px solid #1F2433; border-radius: 8px; }'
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
        header.addWidget(self.title_badge)
        header.addWidget(self.media_combo, 1)
        layout.addLayout(header)

        self.canvas = QLabel(tr('Select a media clip to preview & mark In/Out'))
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setMinimumSize(180, 120)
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
        self.play_btn.setFixedWidth(28)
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
        self.insert_btn.setToolTip(tr('3-Point Insert (F9): ripple-insert marked source range at playhead'))
        self.insert_btn.clicked.connect(self.commit_insert)

        self.overwrite_btn = QPushButton(tr('Overwrite (F10)'))
        self.overwrite_btn.setObjectName('timelineChip')
        self.overwrite_btn.setToolTip(tr('3-Point Overwrite (F10): place marked source range at playhead'))
        self.overwrite_btn.clicked.connect(self.commit_overwrite)

        for w in (self.play_btn, self.in_btn, self.out_btn, self.range_label):
            ctrl.addWidget(w)
        ctrl.addStretch(1)
        ctrl.addWidget(self.insert_btn)
        ctrl.addWidget(self.overwrite_btn)
        layout.addLayout(ctrl)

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
        if idx >= 0:
            self.media_combo.setCurrentIndex(idx)

    def _release_cap(self):
        self._play_timer.stop()
        self._playing = False
        self.play_btn.setText('▶')
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def stop(self):
        self._release_cap()

    def current_media_id(self) -> str:
        return self._media_id

    def source_range(self) -> tuple[int, int]:
        return int(self._mark_in), int(self._mark_out)

    def _on_media_selected(self, *_):
        self._release_cap()
        mid = self.media_combo.currentData() or ''
        self._media_id = mid
        media = next((m for m in self._window.project.media if m.id == mid), None)
        if media is None:
            self._total_frames = 1
            self._mark_in, self._mark_out = 0, 1
            self.scrub_slider.setRange(0, 0)
            self.canvas.setPixmap(QPixmap())
            self.canvas.setText(tr('Select a media clip to preview & mark In/Out'))
            self._sync_range_label()
            return
        self._total_frames = max(1, int(self._window.project.media_frames(media)))
        self._current_frame = 0
        self._mark_in = 0
        self._mark_out = self._total_frames
        self.scrub_slider.blockSignals(True)
        self.scrub_slider.setRange(0, max(0, self._total_frames - 1))
        self.scrub_slider.setValue(0)
        self.scrub_slider.blockSignals(False)
        self._sync_range_label()
        if media.has_video and Path(media.path).is_file():
            try:
                import cv2
                cap = cv2.VideoCapture(str(media.path))
                if cap.isOpened():
                    self._cap = cap
            except Exception:
                self._cap = None
        self._render_frame(0)

    def _render_frame(self, project_frame: int):
        if self._cap is None:
            media = next((m for m in self._window.project.media if m.id == self._media_id), None)
            if media is not None and not media.has_video:
                self.canvas.setPixmap(QPixmap())
                self.canvas.setText(f'♫ {media.name} · f{project_frame}')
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
            pix = QPixmap.fromImage(img).scaled(
                max(120, self.canvas.width()), max(90, self.canvas.height()),
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            )
            self.canvas.setPixmap(pix)
        except Exception:
            pass

    def _on_scrub(self, val: int):
        self._current_frame = int(val)
        self._render_frame(self._current_frame)

    def toggle_play(self):
        if self._playing:
            self._play_timer.stop()
            self._playing = False
            self.play_btn.setText('▶')
        else:
            if not self._media_id:
                return
            self._playing = True
            self.play_btn.setText('⏸')
            self._play_timer.start()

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
