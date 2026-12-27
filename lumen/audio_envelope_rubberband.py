"""Interactive Waveform Rubber-Band Volume Envelope Widget & Clip AudioGainKeyframe Bridge."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .audio_gain import AudioGainKeyframe, MAX_AUDIO_GAIN_DB, MIN_AUDIO_GAIN_DB


@dataclass(frozen=True)
class EnvelopePoint:
    t_norm: float   # 0.0 .. 1.0 along clip duration
    gain_db: float  # -24.0 .. +12.0 dB


def keyframes_to_envelope_points(keyframes: Sequence[AudioGainKeyframe], total_samples: int) -> list[EnvelopePoint]:
    """Convert Clip.audio_gain_keyframes into sorted normalized [0..1] EnvelopePoints."""
    denom = max(1, int(total_samples))
    pts = [
        EnvelopePoint(
            t_norm=max(0.0, min(1.0, float(k.sample) / float(denom))),
            gain_db=max(-24.0, min(12.0, float(k.offset_db))),
        )
        for k in keyframes
    ]
    pts.sort(key=lambda p: p.t_norm)
    return pts


def envelope_points_to_keyframes(points: Sequence[EnvelopePoint], total_samples: int) -> list[AudioGainKeyframe]:
    """Convert normalized EnvelopePoints back into valid, strictly-increasing AudioGainKeyframes."""
    denom = max(1, int(total_samples))
    ordered = sorted(points, key=lambda p: p.t_norm)
    lo = max(-24.0, float(MIN_AUDIO_GAIN_DB))
    hi = min(12.0, float(MAX_AUDIO_GAIN_DB))
    out: list[AudioGainKeyframe] = []
    last_sample = -1
    for p in ordered:
        sample = max(0, min(denom - 1, int(round(p.t_norm * denom))))
        if sample <= last_sample:
            sample = min(denom - 1, last_sample + 1)
        if sample <= last_sample:
            continue
        db = round(max(lo, min(hi, float(p.gain_db))), 2)
        out.append(AudioGainKeyframe(sample=sample, offset_db=db))
        last_sample = sample
    return out


class WaveformEnvelopeEditor(QWidget):
    """Direct mouse rubber-band volume envelope editor painted over clip audio waveform.

    - Left-drag node: adjust time & dB live with visual dB badge.
    - Double-click line/waveform: add a new volume keyframe point.
    - Right-click node: delete keyframe point.
    """

    envelopeChanged = Signal(list)   # list[EnvelopePoint]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._peaks: np.ndarray = np.abs(np.sin(np.linspace(0, 28, 180))) * 0.65 + 0.12
        self._points: list[EnvelopePoint] = [EnvelopePoint(0.0, 0.0), EnvelopePoint(1.0, 0.0)]
        self._drag_idx: int | None = None
        self._hover_idx: int | None = None
        self.setMinimumHeight(148)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_waveform_peaks(self, peaks: Sequence[float]) -> None:
        arr = np.asarray(list(peaks), dtype=np.float32)
        if arr.size >= 4:
            mx = float(np.max(np.abs(arr)))
            self._peaks = np.clip(np.abs(arr) / max(1e-4, mx), 0.0, 1.0)
            self.update()

    def set_points(self, points: Sequence[EnvelopePoint]) -> None:
        pts = sorted(points, key=lambda p: p.t_norm)
        if len(pts) < 2:
            pts = [EnvelopePoint(0.0, 0.0), EnvelopePoint(1.0, 0.0)]
        self._points = pts
        self._drag_idx = None
        self.update()

    def points(self) -> list[EnvelopePoint]:
        return list(self._points)

    def _plot_rect(self) -> QRectF:
        return QRectF(42.0, 14.0, max(40.0, self.width() - 56.0), max(40.0, self.height() - 28.0))

    def _pt_to_pos(self, pt: EnvelopePoint) -> QPointF:
        r = self._plot_rect()
        x = r.left() + pt.t_norm * r.width()
        # +12 dB at top, -24 dB at bottom
        norm_y = (12.0 - pt.gain_db) / 36.0
        y = r.top() + max(0.0, min(1.0, norm_y)) * r.height()
        return QPointF(x, y)

    def _pos_to_pt(self, pos: QPointF) -> EnvelopePoint:
        r = self._plot_rect()
        t = max(0.0, min(1.0, (pos.x() - r.left()) / max(1.0, r.width())))
        norm_y = max(0.0, min(1.0, (pos.y() - r.top()) / max(1.0, r.height())))
        db = round(12.0 - norm_y * 36.0, 1)
        if abs(db) < 0.4:
            db = 0.0  # subtle magnetic snap to 0.0 dB unity line
        return EnvelopePoint(t_norm=round(t, 4), gain_db=db)

    def _hit_node(self, pos: QPointF) -> int | None:
        best_i, best_d = None, 11.0
        for i, pt in enumerate(self._points):
            p = self._pt_to_pos(pt)
            d = math.hypot(pos.x() - p.x(), pos.y() - p.y())
            if d <= best_d:
                best_d, best_i = d, i
        return best_i

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor('#0D1018'))
        r = self._plot_rect()
        painter.setPen(QPen(QColor('#262C3C'), 1))
        painter.setBrush(QColor('#121622'))
        painter.drawRoundedRect(r, 6, 6)

        # dB reference gridlines (+12, 0, -12, -24 dB)
        f_sm = QFont('Segoe UI', 8)
        painter.setFont(f_sm)
        for db in (12.0, 0.0, -12.0, -24.0):
            y = self._pt_to_pos(EnvelopePoint(0.0, db)).y()
            pen = QPen(QColor('#4B556E') if db == 0.0 else QColor('#222838'), 1.0, Qt.PenStyle.DashLine if db != 0.0 else Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            painter.setPen(QColor('#94A3B8'))
            painter.drawText(QRectF(2, y - 7, 36, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f'{db:+.0f}')

        # Paint mirrored audio waveform inside plot rect
        n = len(self._peaks)
        mid_y = r.center().y()
        half_h = r.height() * 0.44
        painter.setPen(QPen(QColor(56, 189, 248, 95), max(1.2, r.width() / max(1, n) * 0.72)))
        for i, amp in enumerate(self._peaks):
            x = r.left() + (i + 0.5) / max(1, n) * r.width()
            dh = float(amp) * half_h
            painter.drawLine(QPointF(x, mid_y - dh), QPointF(x, mid_y + dh))

        # Paint glowing rubber-band volume polyline
        if self._points:
            path = QPainterPath(self._pt_to_pos(self._points[0]))
            for pt in self._points[1:]:
                path.lineTo(self._pt_to_pos(pt))
            painter.setPen(QPen(QColor('#34D399'), 2.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        # Paint interactive keyframe diamonds/circles
        for i, pt in enumerate(self._points):
            p = self._pt_to_pos(pt)
            hot = (i == self._drag_idx or i == self._hover_idx)
            painter.setPen(QPen(QColor('#FFFFFF'), 1.8))
            painter.setBrush(QColor('#FBBF24') if hot else QColor('#10B981'))
            rad = 6.5 if hot else 5.0
            painter.drawEllipse(p, rad, rad)
            if hot:
                painter.setPen(QColor('#F8FAFC'))
                painter.drawText(QPointF(min(r.right() - 48, p.x() + 8), max(r.top() + 12, p.y() - 8)), f'{pt.gain_db:+.1f} dB')

    def mousePressEvent(self, event):
        idx = self._hit_node(event.position())
        if event.button() == Qt.MouseButton.RightButton and idx is not None and len(self._points) > 2:
            self._points.pop(idx)
            self._hover_idx = None
            self.envelopeChanged.emit(self.points())
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and idx is not None:
            self._drag_idx = idx
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pt = self._pos_to_pt(event.position())
            self._points.append(pt)
            self._points.sort(key=lambda p: p.t_norm)
            self.envelopeChanged.emit(self.points())
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_idx is not None:
            pt = self._pos_to_pt(event.position())
            self._points[self._drag_idx] = pt
            self._points.sort(key=lambda p: p.t_norm)
            self._drag_idx = self._points.index(pt)
            self.update()
            event.accept()
            return
        hi = self._hit_node(event.position())
        if hi != self._hover_idx:
            self._hover_idx = hi
            self.setCursor(Qt.CursorShape.SizeAllCursor if hi is not None else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_idx is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag_idx = None
            self.envelopeChanged.emit(self.points())
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)
