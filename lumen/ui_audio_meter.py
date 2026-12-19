"""Compact stereo output meter for the timeline edge."""
from __future__ import annotations

import math

from PySide6.QtCore import QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .i18n import tr


class AudioLevelMeter(QWidget):
    """A calm, readable stereo meter with deterministic local preview levels.

    The editor's decoded preview owns the actual audio device. This widget stays
    display-only and derives a stable level envelope from active audio clips and
    their gain, so it remains useful while the preview is being built as well.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('audioLevelMeter')
        self.setMinimumWidth(78)
        self.setMaximumWidth(92)
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(tr('Audio level meter'))
        self.setToolTip(tr('Stereo output level · green is safe, amber is near clipping, red is clipping'))
        self._target = [0.0, 0.0]
        self._levels = [0.0, 0.0]
        self._peaks = [0.0, 0.0]
        self._peak_hold = [0, 0]
        self._frame = 0
        self._active = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_project(self, project, frame: int = 0, playing: bool = False) -> None:
        frame = max(0, int(frame))
        self._frame = frame
        active = []
        for clip in getattr(project, 'clips', ()):
            if not project.is_audio_track(clip.track) or not (clip.start <= frame < clip.end):
                continue
            media = next((item for item in project.media if item.id == clip.media_id), None)
            if media is None or not media.has_audio or project.clip_manually_muted(clip):
                continue
            active.append(clip)
        self._active = bool(active)
        if not active:
            self._target = [0.0, 0.0]
            return
        gain = max(-36.0, min(6.0, max(float(getattr(c, 'gain_db', 0.0)) for c in active)))
        base = max(0.06, min(0.96, 0.55 + gain / 42.0))
        phase = frame / max(1.0, float(getattr(project, 'fps', 30)))
        motion = 0.14 * math.sin(phase * 5.7) + 0.07 * math.sin(phase * 11.3 + 0.8)
        if not playing:
            motion *= 0.35
        self._target = [max(0.0, min(1.0, base + motion)),
                        max(0.0, min(1.0, base + motion * 0.82))]

    def _tick(self):
        changed = False
        for index in range(2):
            before = self._levels[index]
            target = self._target[index]
            self._levels[index] += (target - before) * 0.22
            if abs(self._levels[index] - before) > 0.002:
                changed = True
            if self._levels[index] > self._peaks[index]:
                self._peaks[index] = self._levels[index]
                self._peak_hold[index] = 30
            elif self._peak_hold[index] > 0:
                self._peak_hold[index] -= 1
            else:
                self._peaks[index] = max(self._levels[index], self._peaks[index] - 0.012)
        if changed or self._active:
            self.update()

    def _bar_color(self, ratio: float) -> QColor:
        if ratio >= 0.92:
            return QColor('#ff6b78')
        if ratio >= 0.74:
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
        painter.drawText(rect.adjusted(9, 8, -9, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter, tr('LEVEL'))
        top = rect.top() + 31
        bottom = rect.bottom() - 22
        meter_height = max(1, bottom - top)
        left_x = rect.left() + rect.width() * 0.36
        right_x = rect.left() + rect.width() * 0.64
        for y_ratio, label in ((0.0, '0'), (0.25, '-6'), (0.5, '-12'), (0.75, '-24'), (1.0, '-∞')):
            y = top + meter_height * y_ratio
            painter.setPen(QPen(QColor('#2d3042'), 1))
            painter.drawLine(int(rect.left() + 12), int(y), int(rect.right() - 12), int(y))
            painter.setPen(QColor('#77758c'))
            painter.drawText(rect.adjusted(4, int(y - rect.top() - 6), -4, int(y - rect.top() + 6)),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
        for x, level, peak, channel in ((left_x, self._levels[0], self._peaks[0], 'L'),
                                        (right_x, self._levels[1], self._peaks[1], 'R')):
            bar = QRectF(x - 6, bottom - meter_height * level, 12, meter_height * level)
            painter.fillRect(QRectF(x - 6, top, 12, meter_height), QColor('#1b2030'))
            painter.fillRect(bar, self._bar_color(level))
            peak_y = bottom - meter_height * peak
            painter.fillRect(QRectF(x - 7, peak_y - 1, 14, 2), self._bar_color(peak))
            painter.setPen(QColor('#9e9bb5'))
            painter.drawText(QRectF(x - 10, bottom + 6, 20, 14), Qt.AlignmentFlag.AlignCenter, channel)

