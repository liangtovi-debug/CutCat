"""PySide6 AI 3D Mascot Widget (CutCat_AI_3D_DevDoc_Alang.md §5.2 & §6).

Features:
  - Fixed logical 160x160 proportional DPI-aware scaling (zero stretching on Windows/macOS)
  - Smooth 24 fps frame playback driven by independent QTimer (never blocks main render loop)
  - 250 ms double-buffered alpha crossfade transitions between states (zero hard cuts)
  - Alpha-aware kitten hitbox so clicks outside the kitten silhouette do not hijack interaction
  - Never steals keyboard focus (Qt.FocusPolicy.NoFocus)
  - Full Reduced-Motion (static PNG stills) & Animation-Off support
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from .asset_loader import LoadedSequence, MascotAssetLoader


class MascotWidget(QWidget):
    """Transparent 3D kitten character widget implementing §5.2 public interface."""

    clicked = Signal()
    enter_animation_finished = Signal(str)

    def __init__(self, loader: MascotAssetLoader | None = None, *, logical_size: int = 160, parent=None):
        super().__init__(parent)
        self._loader = loader if loader is not None else MascotAssetLoader()
        self._logical_size = max(112, min(220, int(logical_size)))
        self._state: str = 'idle'
        self._phase: str = 'loop'
        self._reduced_motion: bool = False
        self._animation_enabled: bool = True
        self._visible_mascot: bool = True

        self._cur_seq: LoadedSequence | None = None
        self._cur_idx: int = 0
        self._cur_image: QImage | None = None
        self._seq_start: float = time.monotonic()

        # Double-buffered 300 ms cubic-eased crossfade state
        self._prev_image: QImage | None = None
        self._fade_start: float = 0.0
        self._fade_dur_sec: float = max(0.08, self._loader.transition_ms / 1000.0)
        self._fading: bool = False

        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumSize(QSize(128, 128))
        self.setMaximumSize(QSize(192, 192))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)  # 60Hz paced clock-locked 30fps presentation
        self._timer.timeout.connect(self._on_tick)

        self._load_state_media('idle', crossfade=False)
        if self._loader.valid:
            self._loader.preload_async(('idle', 'working.analyzing', 'working.rough_cut', 'success', 'error'))

    def sizeHint(self) -> QSize:
        return QSize(self._logical_size, self._logical_size)

    @property
    def current_state(self) -> str:
        return self._state

    @property
    def is_reduced_motion(self) -> bool:
        return self._reduced_motion

    @property
    def is_animation_enabled(self) -> bool:
        return self._animation_enabled

    def set_state(self, state: str) -> None:
        if state == 'hidden':
            self.set_visible_mascot(False)
            return
        if not self._visible_mascot:
            self._visible_mascot = True
            self.setVisible(True)
        if state == self._state and self._cur_image is not None:
            return
        self._load_state_media(state, crossfade=True)

    def set_reduced_motion(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self._reduced_motion:
            return
        self._reduced_motion = flag
        self._load_state_media(self._state, crossfade=False)

    def set_animation_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self._animation_enabled:
            return
        self._animation_enabled = flag
        self._load_state_media(self._state, crossfade=False)

    def set_visible_mascot(self, visible: bool) -> None:
        flag = bool(visible)
        self._visible_mascot = flag
        if not flag:
            self._timer.stop()
            self.hide()
        else:
            self.show()
            self._load_state_media(self._state, crossfade=False)

    def _load_state_media(self, state: str, *, crossfade: bool) -> None:
        old_img = self._cur_image
        self._state = state
        self._cur_idx = 0

        if not self._loader.valid or not self._visible_mascot:
            self._cur_seq = None
            self._cur_image = None
            self._timer.stop()
            if not self._loader.valid:
                self.hide()
            self.update()
            return

        if self._reduced_motion or not self._animation_enabled:
            still = self._loader.get_still(state)
            self._cur_seq = None
            self._cur_image = still
            self._timer.stop()
            if still is None:
                self.hide()
                return
            self.show()
            if crossfade and old_img is not None and not old_img.isNull():
                self._prev_image = old_img
                self._fade_start = time.monotonic()
                self._fading = True
                self._timer.setInterval(20)
                self._timer.start()
            self.update()
            return

        spec = self._loader.specs.get(state)
        if spec is None:
            still = self._loader.get_still('idle')
            self._cur_seq = None
            self._cur_image = still
            self._timer.stop()
            if still is None:
                self.hide()
            self.update()
            return

        if spec.enter_path is not None:
            self._phase = 'enter'
            seq = self._loader.get_sequence(state, 'enter')
        else:
            self._phase = 'loop'
            seq = self._loader.get_sequence(state, 'loop')

        if seq is None or not seq.frames:
            still = self._loader.get_still(state)
            if still is None:
                self._cur_seq = None
                self._cur_image = None
                self._timer.stop()
                self.hide()
                return
            self._cur_seq = None
            self._cur_image = still
            self._timer.stop()
        else:
            self._cur_seq = seq
            self._cur_image = seq.frames[0]
            self._seq_start = time.monotonic()
            self._timer.setInterval(16)
            self._timer.start()

        if crossfade and old_img is not None and not old_img.isNull():
            self._prev_image = old_img
            self._fade_start = time.monotonic()
            self._fading = True
        else:
            self._prev_image = None
            self._fading = False
        self.show()
        self.update()

    def _on_tick(self) -> None:
        now = time.monotonic()
        if self._fading:
            if (now - self._fade_start) >= self._fade_dur_sec:
                self._fading = False
                self._prev_image = None
                if self._reduced_motion or not self._animation_enabled or self._cur_seq is None:
                    self._timer.stop()
                    self.update()
                    return

        if self._cur_seq is not None and len(self._cur_seq.frames) > 1 and not self._reduced_motion and self._animation_enabled:
            n_frames = len(self._cur_seq.frames)
            elapsed = max(0.0, now - self._seq_start)
            raw_idx = int(math.floor(elapsed * max(1, self._cur_seq.fps)))
            if raw_idx >= n_frames:
                if self._phase == 'enter':
                    spec = self._loader.specs.get(self._state)
                    if spec is not None and spec.loop_path is not None:
                        self._phase = 'loop'
                        loop_seq = self._loader.get_sequence(self._state, 'loop')
                        if loop_seq is not None and loop_seq.frames:
                            self._cur_seq = loop_seq
                            self._cur_idx = 0
                            self._seq_start = now
                            self._cur_image = loop_seq.frames[0]
                        else:
                            self._cur_idx = n_frames - 1
                            self._timer.stop()
                    else:
                        self._cur_idx = n_frames - 1
                        finished = self._state
                        self.enter_animation_finished.emit(finished)
                        if spec is not None and spec.then_state:
                            self._load_state_media(spec.then_state, crossfade=True)
                            return
                        self._timer.stop()
                else:
                    new_idx = raw_idx % n_frames
                    if new_idx != self._cur_idx or self._fading:
                        self._cur_idx = new_idx
                        self._cur_image = self._cur_seq.frames[self._cur_idx]
                        self.update()
                    return
            else:
                if raw_idx != self._cur_idx or self._fading:
                    self._cur_idx = raw_idx
                    self._cur_image = self._cur_seq.frames[self._cur_idx]
                    self.update()
                return
        self.update()

    def _draw_rect(self) -> QRectF:
        side = float(min(self.width(), self.height()))
        x0 = (self.width() - side) * 0.5
        y0 = (self.height() - side) * 0.5
        return QRectF(x0, y0, side, side)

    def _hit_kitten_alpha(self, pos: QPointF) -> bool:
        img = self._cur_image
        if img is None or img.isNull():
            return False
        r = self._draw_rect()
        if not r.contains(pos):
            return False
        nx = (pos.x() - r.left()) / max(1.0, r.width())
        ny = (pos.y() - r.top()) / max(1.0, r.height())
        px = max(0, min(img.width() - 1, int(nx * img.width())))
        py = max(0, min(img.height() - 1, int(ny * img.height())))
        return img.pixelColor(px, py).alpha() > 28

    def mouseMoveEvent(self, event) -> None:
        if self._hit_kitten_alpha(event.position()):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._hit_kitten_alpha(event.position()):
            self.clicked.emit()
            event.accept()
            return
        event.ignore()

    def paintEvent(self, _event) -> None:
        if self._cur_image is None or self._cur_image.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        target = self._draw_rect()

        if self._fading and self._prev_image is not None and not self._prev_image.isNull():
            t = max(0.0, min(1.0, (time.monotonic() - self._fade_start) / self._fade_dur_sec))
            # Smoothstep crossfade (zero harsh flash)
            alpha = t * t * (3.0 - 2.0 * t)
            painter.setOpacity(1.0 - alpha)
            painter.drawImage(target, self._prev_image)
            painter.setOpacity(alpha)
            painter.drawImage(target, self._cur_image)
        else:
            painter.setOpacity(1.0)
            painter.drawImage(target, self._cur_image)
