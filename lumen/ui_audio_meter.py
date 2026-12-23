"""Stereo decoded sample peaks for full, quick and range previews."""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QRectF, QTimer, Qt, Slot
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtMultimedia import QAudioBuffer, QAudioBufferOutput, QAudioFormat, QMediaPlayer
from PySide6.QtWidgets import QSizePolicy

from .i18n import tr
from .i18n_widgets import QWidget


def sample_peaks(buffer: QAudioBuffer) -> tuple[float, float]:
    """Return absolute L/R sample peaks before the device volume control."""
    if not buffer.isValid() or not buffer.frameCount():
        return 0., 0.
    fmt = buffer.format()
    layout = {
        QAudioFormat.SampleFormat.Float: (np.float32, 1.),
        QAudioFormat.SampleFormat.Int16: (np.int16, 32768.),
        QAudioFormat.SampleFormat.Int32: (np.int32, 2147483648.),
        QAudioFormat.SampleFormat.UInt8: (np.uint8, 128.),
    }.get(fmt.sampleFormat())
    channels = fmt.channelCount()
    if not layout or channels < 1:
        return 0., 0.
    dtype, scale = layout
    # QAudioBufferOutput requests a 48 kHz stereo downmix. Also accept
    # native decoder layouts when a backend keeps the source format.
    frames = np.frombuffer(buffer.constData(), dtype=dtype, count=buffer.frameCount() * channels)
    stereo = frames.reshape(-1, channels)[:, :2].astype(np.float32, copy=False)
    if dtype is np.uint8:
        stereo = stereo - 128.
    peaks = np.max(np.abs(stereo), axis=0) / scale
    if not np.all(np.isfinite(peaks)):
        return 0., 0.
    return float(peaks[0]), float(peaks[-1])


def peak_scale(peak: float) -> float:
    """Map −60 through 0 dBFS to the meter's vertical axis."""
    return min(1., max(0., 1. + math.log10(peak) / 3.)) if peak > 0 else 0.


class AudioLevelMeter(QWidget):
    """Qt decoded sample meter. Remains silent if no backend tap is available."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('audioLevelMeter')
        self.setMinimumWidth(78)
        self.setMaximumWidth(92)
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(tr('Audio level meter'))
        self.setToolTip(tr('Decoded preview sample peaks · dBFS · before device volume'))
        self._target = [0., 0.]
        self._levels = [0., 0.]
        self._peaks = [0., 0.]
        self._peak_hold = [0, 0]
        self._last_buffer = 0.
        self._source = None
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def attach_player(self, player):
        """Each decoder owns its tap so retiring it cannot affect its successor."""
        if not isinstance(player, QMediaPlayer) or player.audioBufferOutput() is not None:
            return
        fmt = QAudioFormat()
        fmt.setSampleRate(48000)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
        tap = QAudioBufferOutput(fmt, player)
        tap.audioBufferReceived.connect(self._receive, Qt.ConnectionType.QueuedConnection)
        player.playbackStateChanged.connect(self._state)
        player.setAudioBufferOutput(tap)

    @Slot(QMediaPlayer.PlaybackState)
    def _state(self, state):
        if state != QMediaPlayer.PlaybackState.PlayingState and self.sender() is self._source:
            self._clear()

    @Slot(QAudioBuffer)
    def _receive(self, buffer):
        tap = self.sender()
        player = tap.parent() if tap is not None else None
        if (not isinstance(player, QMediaPlayer) or player.audioBufferOutput() is not tap
                or player.playbackState() != QMediaPlayer.PlaybackState.PlayingState):
            return
        self._push_peaks(player, sample_peaks(buffer))

    def accept_pcm(self, source, pcm):
        """Interleaved stereo signed 16-bit preview mix before device gain."""
        if not pcm or len(pcm) % 4:
            return
        samples = np.frombuffer(pcm, dtype='<i2').reshape(-1, 2).astype(np.float32)
        self._push_peaks(source, np.max(np.abs(samples), axis=0) / 32768.)

    def release_pcm(self, source):
        if self._source is source:
            self._clear()

    def _push_peaks(self, player, levels):
        if self._source is not player:
            self._clear()
            self._source = player
        self._last_buffer = time.monotonic()
        for i, peak in enumerate(levels):
            scaled = peak_scale(peak)
            self._target[i] = scaled
            # Instant attack even if several packets arrive within one redraw.
            self._levels[i] = max(self._levels[i], scaled)
            if scaled >= self._peaks[i]:
                self._peaks[i] = scaled
                self._peak_hold[i] = 30
        if not self._timer.isActive():
            self._timer.start()

    def _clear(self):
        self._source = None
        self._timer.stop()
        self._levels[:] = self._peaks[:] = self._target[:] = [0., 0.]
        self._peak_hold[:] = [0, 0]
        self.update()

    def set_project(self, project, frame: int = 0, playing: bool = False):
        # Legacy timeline callbacks may also run while a different range or
        # quick player is active. Never turn project metadata into readings.
        if not project.clips:
            self._clear()

    def _tick(self):
        if time.monotonic() - self._last_buffer > .25:
            self._target[:] = [0., 0.]
        for i in range(2):
            self._levels[i] = max(self._target[i], self._levels[i] - .025)
            if self._peak_hold[i]:
                self._peak_hold[i] -= 1
            else:
                self._peaks[i] = max(self._levels[i], self._peaks[i] - .015)
        if not any(self._peaks):
            self._timer.stop()
        self.update()

    def _bar_color(self, ratio: float) -> QColor:
        if ratio >= 1.:
            return QColor('#ff6b78')
        if ratio >= .9:
            return QColor('#f4c95d')
        return QColor('#63d9a0')

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(7, 7, -7, -7)
        painter.fillRect(rect, QColor('#10121a'))
        painter.setPen(QPen(QColor('#2d3042'), 1))
        painter.drawRoundedRect(QRectF(rect), 8, 8)
        painter.setPen(QColor('#c8c4dc'))
        painter.drawText(rect.adjusted(9, 8, -9, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter, 'dBFS')
        top = rect.top() + 31
        bottom = rect.bottom() - 22
        meter_height = max(1, bottom - top)
        left_x = rect.left() + rect.width() * 0.21
        right_x = rect.left() + rect.width() * 0.48
        for db in (0, -6, -12, -24, -36, -48, -60):
            if meter_height < 150 and db in (-6, -36, -48):
                continue
            y = top - meter_height * db / 60.
            label = str(db)
            painter.setPen(QPen(QColor('#2d3042'), 1))
            painter.drawLine(int(rect.left() + 12), int(y), int(rect.right() - 12), int(y))
            painter.setPen(QColor('#77758c'))
            painter.drawText(QRectF(rect.left(), y - 8, rect.width() - 3, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
        for x, level, peak, channel in ((left_x, self._levels[0], self._peaks[0], 'L'),
                                        (right_x, self._levels[1], self._peaks[1], 'R')):
            bar = QRectF(x - 6, bottom - meter_height * level, 12, meter_height * level)
            painter.fillRect(QRectF(x - 6, top, 12, meter_height), QColor('#1b2030'))
            painter.fillRect(bar, self._bar_color(level))
            peak_y = bottom - meter_height * peak
            if peak > 0:
                painter.fillRect(QRectF(x - 7, peak_y - 1, 14, 2), self._bar_color(peak))
            painter.setPen(QColor('#9e9bb5'))
            painter.drawText(QRectF(x - 10, bottom + 6, 20, 14), Qt.AlignmentFlag.AlignCenter, channel)

