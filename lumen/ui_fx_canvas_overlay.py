"""Route A: Direct On-Canvas Interactive Control Overlay for Spatial Live FX & Motion Path Splines.

Paints & hit-tests draggable control handles directly over the VideoViewer preview rect:
- Magnifier Loupe / Spotlight / Arrow Callout: drag target crosshair (x, y) & outer radius handle.
- Cinema Depth Bokeh / Tilt-Shift: drag focus center (focus_x, focus_y) & focus_radius handle.
- Spatial Motion Path Spline: draws keyframed position spline with numbered dots & motion arrows.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen

from .live_fx_stack import LiveFxNode, LiveFxStack


_HANDLE_HIT_R = 13.0


@dataclass(frozen=True)
class FxCanvasHandle:
    node_id: str
    node_kind: str
    role: str        # 'center' | 'radius'
    pos: QPointF
    radius_px: float = 0.0
    label: str = ''


def collect_fx_canvas_handles(stack: LiveFxStack | None, target_rect: QRectF) -> list[FxCanvasHandle]:
    """Project all spatial LiveFxNode control points into VideoViewer widget coordinates."""
    if stack is None or not stack.has_active_nodes() or target_rect.width() <= 4 or target_rect.height() <= 4:
        return []
    handles: list[FxCanvasHandle] = []
    rx, ry, rw, rh = target_rect.x(), target_rect.y(), target_rect.width(), target_rect.height()
    for n in stack.nodes:
        if not n.enabled or n.opacity <= 1e-3:
            continue
        p = n.params
        if n.kind == 'callout_loupe':
            cx = rx + float(p.get('target_x', 0.55)) * rw
            cy = ry + float(p.get('target_y', 0.45)) * rh
            rad_px = max(14.0, float(p.get('radius', 0.14)) * rh)
            handles.append(FxCanvasHandle(n.id, n.kind, 'center', QPointF(cx, cy), rad_px, str(p.get('label_text', 'Loupe'))))
            handles.append(FxCanvasHandle(n.id, n.kind, 'radius', QPointF(cx + rad_px, cy), rad_px, ''))
        elif n.kind == 'bokeh_tilt_shift':
            cx = rx + float(p.get('focus_x', 0.5)) * rw
            cy = ry + float(p.get('focus_y', 0.5)) * rh
            rad_px = max(16.0, float(p.get('focus_radius', 0.28)) * min(rw, rh) * 0.65)
            handles.append(FxCanvasHandle(n.id, n.kind, 'center', QPointF(cx, cy), rad_px, 'Bokeh Focus'))
            handles.append(FxCanvasHandle(n.id, n.kind, 'radius', QPointF(cx + rad_px, cy), rad_px, ''))
    return handles


def hit_test_fx_canvas_handle(pos: QPointF, stack: LiveFxStack | None, target_rect: QRectF) -> FxCanvasHandle | None:
    """Return the closest interactive spatial FX handle under ``pos`` (or None)."""
    handles = collect_fx_canvas_handles(stack, target_rect)
    best: FxCanvasHandle | None = None
    best_d = _HANDLE_HIT_R
    for h in handles:
        d = math.hypot(pos.x() - h.pos.x(), pos.y() - h.pos.y())
        if d <= best_d:
            best_d = d
            best = h
    return best


def apply_fx_handle_drag(
    stack: LiveFxStack,
    handle: FxCanvasHandle,
    cursor_pos: QPointF,
    target_rect: QRectF,
) -> LiveFxStack:
    """Return an updated LiveFxStack after dragging a spatial center or radius handle."""
    if target_rect.width() <= 4 or target_rect.height() <= 4:
        return stack
    nx = max(0.05, min(0.95, (cursor_pos.x() - target_rect.x()) / target_rect.width()))
    ny = max(0.05, min(0.95, (cursor_pos.y() - target_rect.y()) / target_rect.height()))
    node = next((n for n in stack.nodes if n.id == handle.node_id), None)
    if node is None:
        return stack

    if handle.node_kind == 'callout_loupe':
        if handle.role == 'center':
            return stack.with_updated(node.id, params={'target_x': round(nx, 4), 'target_y': round(ny, 4)})
        cx = target_rect.x() + float(node.params.get('target_x', 0.55)) * target_rect.width()
        cy = target_rect.y() + float(node.params.get('target_y', 0.45)) * target_rect.height()
        dist = math.hypot(cursor_pos.x() - cx, cursor_pos.y() - cy)
        rad = max(0.05, min(0.32, dist / max(1.0, target_rect.height())))
        return stack.with_updated(node.id, params={'radius': round(rad, 4)})

    if handle.node_kind == 'bokeh_tilt_shift':
        if handle.role == 'center':
            return stack.with_updated(node.id, params={'focus_x': round(nx, 4), 'focus_y': round(ny, 4)})
        cx = target_rect.x() + float(node.params.get('focus_x', 0.5)) * target_rect.width()
        cy = target_rect.y() + float(node.params.get('focus_y', 0.5)) * target_rect.height()
        dist = math.hypot(cursor_pos.x() - cx, cursor_pos.y() - cy)
        rad = max(0.06, min(0.75, dist / max(1.0, min(target_rect.width(), target_rect.height()) * 0.65)))
        return stack.with_updated(node.id, params={'focus_radius': round(rad, 4)})

    return stack


def paint_fx_canvas_overlay(
    painter: QPainter,
    stack: LiveFxStack | None,
    target_rect: QRectF,
    *,
    motion_keyframes: list[Any] | None = None,
    project_size: tuple[int, int] = (1920, 1080),
    active_handle: FxCanvasHandle | None = None,
) -> None:
    """Paint spatial Live FX control rings/crosshairs + Motion Keyframe spatial spline path."""
    if target_rect.width() <= 4 or target_rect.height() <= 4:
        return
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 1. Spatial Motion Path Spline (when clip has >= 2 motion keyframes)
    if motion_keyframes and len(motion_keyframes) >= 2:
        pw, ph = max(1.0, float(project_size[0])), max(1.0, float(project_size[1]))
        cx0 = target_rect.x() + target_rect.width() * 0.5
        cy0 = target_rect.y() + target_rect.height() * 0.5
        sx, sy = target_rect.width() / pw, target_rect.height() / ph
        pts = [QPointF(cx0 + float(getattr(k, 'x', 0.0)) * sx, cy0 + float(getattr(k, 'y', 0.0)) * sy) for k in motion_keyframes]
        path = QPainterPath(pts[0])
        for i in range(1, len(pts)):
            prev_p, cur_p = pts[i - 1], pts[i]
            mid = QPointF((prev_p.x() + cur_p.x()) * 0.5, (prev_p.y() + cur_p.y()) * 0.5)
            path.quadTo(prev_p, mid)
            path.lineTo(cur_p)
        pen_path = QPen(QColor(56, 189, 248, 210), 2.0, Qt.PenStyle.DashLine)
        painter.setPen(pen_path)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        font_kf = QFont('Segoe UI', 8, QFont.Weight.Bold)
        painter.setFont(font_kf)
        for idx, pt in enumerate(pts, 1):
            painter.setPen(QPen(QColor(15, 23, 42), 1.5))
            painter.setBrush(QColor(56, 189, 248))
            painter.drawEllipse(pt, 5.5, 5.5)
            painter.setPen(QColor(240, 249, 255))
            painter.drawText(QPointF(pt.x() + 8, pt.y() - 6), f'K{idx}')

    # 2. Spatial Live FX Node Handles (Loupe / Spotlight / Bokeh)
    handles = collect_fx_canvas_handles(stack, target_rect)
    for h in handles:
        is_hot = active_handle is not None and active_handle.node_id == h.node_id and active_handle.role == h.role
        color = QColor(124, 92, 255) if h.node_kind == 'callout_loupe' else QColor(52, 211, 153)
        if h.role == 'center':
            # Dashed influence ring
            ring_pen = QPen(color, 1.8 if not is_hot else 2.5, Qt.PenStyle.DashLine)
            painter.setPen(ring_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(h.pos, h.radius_px, h.radius_px)
            # Center crosshair dot
            painter.setPen(QPen(QColor(255, 255, 255), 2.0))
            painter.setBrush(color)
            painter.drawEllipse(h.pos, 7.0 if is_hot else 5.5, 7.0 if is_hot else 5.5)
            if h.label:
                painter.setPen(QColor(245, 247, 255))
                painter.drawText(QPointF(h.pos.x() + 10, h.pos.y() - 10), h.label)
        else:
            painter.setPen(QPen(QColor(255, 255, 255), 1.8))
            painter.setBrush(QColor(250, 204, 21) if is_hot else color)
            painter.drawRect(QRectF(h.pos.x() - 5.0, h.pos.y() - 5.0, 10.0, 10.0))

    painter.restore()
