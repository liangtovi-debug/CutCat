"""CapCut-style ruler-pinned timeline markers (no separate bottom marker track).

Markers live directly on the top time ruler (y = 0..33) with subtle vertical
cue lines across the clip lanes. Clicking a marker selects it without seeking;
clicking empty ruler space seeks normally; out-of-extent markers stay in the
marker list without widening the timeline or its scroll range.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF

from .i18n import tr
from .ui_timeline_markers import validated_marker_in_bounds

MARKER_BAND_TOP = 0
MARKER_BAND_HEIGHT = 33
MARKER_BAND_BOTTOM = MARKER_BAND_TOP + MARKER_BAND_HEIGHT


def marker_band_top(_timeline=None) -> int:
    return MARKER_BAND_TOP


MARKER_COLORS = {
    'red': '#f08c8c', 'orange': '#f4b17a', 'yellow': '#e6d479',
    'green': '#8fd69c', 'cyan': '#83d4d9', 'blue': '#8bb7ed',
    'purple': '#b9a2e6', 'pink': '#e6a0cb',
}


def marker_band_rect(timeline):
    return QRectF(0, MARKER_BAND_TOP, timeline.width(), MARKER_BAND_HEIGHT)


def marker_rect(timeline, marker, *, extent=None):
    """Exact start with bounded display on the top ruler, never a clamped target."""
    if extent is None:
        extent = timeline.project.duration_frames
    if not 0 <= marker.start_frame < extent:
        return QRectF()
    x = 88 + marker.start_frame * timeline.scale
    right = 88 + extent * timeline.scale
    if marker.end_frame is None:
        width = min(116, max(16, timeline.fontMetrics().horizontalAdvance(marker.name) + 18))
        return QRectF(x, 18, min(width, max(3, right - x)), 14)
    width = max(3, (min(marker.end_frame, extent) - marker.start_frame) * timeline.scale)
    return QRectF(x, 19, min(width, max(3, right - x)), 13)


def marker_at(timeline, position):
    if not marker_band_rect(timeline).contains(position):
        return None
    extent = timeline.project.duration_frames
    for marker in reversed(sorted(timeline.project.timeline_markers, key=lambda m: (m.start_frame, m.id))):
        if marker_rect(timeline, marker, extent=extent).contains(position):
            return marker
    return None


def marker_tooltip(timeline, marker):
    kind = tr('Point marker') if marker.end_frame is None else tr('Range marker')
    where = str(marker.start_frame) if marker.end_frame is None else f'[{marker.start_frame}, {marker.end_frame})'
    status = tr('Within project duration') if validated_marker_in_bounds(marker, timeline.project.duration_frames) else tr('Outside project duration · navigation unavailable')
    text = f'{marker.name}\n{kind} · {where}\n{tr(marker.color.title())}\n{status}'
    if marker.comment:
        text += '\n' + marker.comment
    # QToolTip auto-detects rich text; escape user-authored names/comments.
    return '<qt>' + escape(text).replace('\n', '<br/>') + '</qt>'


def paint_marker_band(timeline, painter):
    markers = timeline.project.timeline_markers
    if not markers:
        return
    painter.save()
    # Compact marker counter badge in the left ruler header (0 extra vertical px)
    badge = QRectF(8, 7, 72, 19)
    painter.setPen(QPen(QColor('#3c385a'), 1))
    painter.setBrush(QColor('#1c1b2e'))
    painter.drawRoundedRect(badge, 5, 5)
    small = painter.font()
    small.setPixelSize(max(10, small.pixelSize() - 1 if small.pixelSize() > 0 else 10))
    painter.setFont(small)
    painter.setPen(QColor('#d8c8ff'))
    painter.drawText(
        badge.adjusted(5, 0, -4, 0),
        Qt.AlignmentFlag.AlignVCenter,
        painter.fontMetrics().elidedText(f'◆ {tr("Markers")} {len(markers)}', Qt.TextElideMode.ElideRight, 63),
    )

    extent = timeline.project.duration_frames
    content_bottom = timeline.timeline_content_bottom() if hasattr(timeline, 'timeline_content_bottom') else timeline.height()

    # Subtle vertical cue lines down the timeline lanes (clipped to track region)
    painter.save()
    painter.setClipRect(QRectF(88, 34, max(0, timeline.width() - 88), max(0, content_bottom - 34)))
    for marker in sorted(markers, key=lambda m: (m.start_frame, m.id)):
        rect = marker_rect(timeline, marker, extent=extent)
        if rect.isEmpty():
            continue
        guide = QColor(MARKER_COLORS[marker.color])
        guide.setAlpha(95 if marker.id == timeline.marker_selection else 52)
        painter.setPen(QPen(guide, 1.2 if marker.id == timeline.marker_selection else 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(rect.left() + 0.5, 34), QPointF(rect.left() + 0.5, content_bottom))
    painter.restore()

    # Marker pins & range bars directly on the ruler
    painter.setClipRect(QRectF(88, MARKER_BAND_TOP, max(0, timeline.width() - 88), MARKER_BAND_HEIGHT))
    for marker in sorted(markers, key=lambda m: (m.start_frame, m.id)):
        rect = marker_rect(timeline, marker, extent=extent)
        if rect.isEmpty():
            continue
        valid = validated_marker_in_bounds(marker, extent)
        color = QColor(MARKER_COLORS[marker.color])
        selected = marker.id == timeline.marker_selection
        fill = QColor(color)
        fill.setAlpha(85 if selected else 44)
        painter.setBrush(fill)
        painter.setPen(QPen(color, 1.8 if selected else 1.1,
                            Qt.PenStyle.SolidLine if valid else Qt.PenStyle.DashLine))
        painter.drawRoundedRect(rect, 3, 3)

        if marker.end_frame is None:
            # Crisp CapCut diamond pin anchored to marker start
            cx = rect.left() + 5.5
            cy = rect.center().y()
            d = 3.8
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPolygon(QPolygonF([
                QPointF(cx, cy - d), QPointF(cx + d, cy),
                QPointF(cx, cy + d), QPointF(cx - d, cy),
            ]))
            if rect.width() >= 22:
                painter.save()
                painter.setClipRect(rect.adjusted(11, 0, -2, 0))
                painter.setPen(QColor('#f6f3ff'))
                label = ('! ' if not valid else '') + marker.name
                painter.drawText(
                    rect.adjusted(11, 0, -2, 0),
                    Qt.AlignmentFlag.AlignVCenter,
                    painter.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, max(0, int(rect.width() - 13))),
                )
                painter.restore()
        else:
            painter.save()
            painter.setClipRect(rect.adjusted(3, 0, -2, 0))
            painter.setPen(QColor('#f6f3ff'))
            label = ('! ' if not valid else '') + marker.name
            painter.drawText(
                rect.adjusted(4, 0, -2, 0),
                Qt.AlignmentFlag.AlignVCenter,
                painter.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, max(0, int(rect.width() - 6))),
            )
            painter.restore()
    painter.restore()
