"""Direct On-Canvas Draggable Mask Gizmo (Move / 4-Corner Scale / Rotate / Feather Halo).

Paints and hit-tests an interactive amber-gold mask overlay directly over
VideoViewer when the selected video clip has an active rectangle or ellipse
ClipMask, allowing zero-dialog spatial mask editing with 1 atomic Undo.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF

from .model import ClipMask


_HIT_RADIUS_PX = 12.0
_ROTATE_STEM_PX = 26.0


@dataclass(frozen=True)
class MaskCanvasHandle:
    role: str        # 'move' | 'scale_tl' | 'scale_tr' | 'scale_bl' | 'scale_br' | 'rotate' | 'feather'
    pos: QPointF


def mask_is_canvas_editable(mask: ClipMask | None) -> bool:
    return mask is not None and getattr(mask, 'shape', 'none') in ('rectangle', 'ellipse')


def _mask_geometry(mask: ClipMask, target_rect: QRectF) -> tuple[float, float, float, float, float, float]:
    """Return (cx, cy, half_w, half_h, angle_rad, feather_px) in widget coordinates."""
    rx, ry, rw, rh = target_rect.x(), target_rect.y(), target_rect.width(), target_rect.height()
    cx = rx + float(mask.center_x) * rw
    cy = ry + float(mask.center_y) * rh
    half_w = max(8.0, float(mask.width) * rw * 0.5)
    half_h = max(8.0, float(mask.height) * rh * 0.5)
    angle_rad = math.radians(float(mask.rotation))
    feather_px = max(0.0, float(mask.feather) * min(rw, rh) * 0.5)
    return cx, cy, half_w, half_h, angle_rad, feather_px


def _local_to_canvas(cx: float, cy: float, angle_rad: float, lx: float, ly: float) -> QPointF:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    return QPointF(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)


def _canvas_to_local(cx: float, cy: float, angle_rad: float, pt: QPointF) -> tuple[float, float]:
    dx, dy = pt.x() - cx, pt.y() - cy
    ca, sa = math.cos(-angle_rad), math.sin(-angle_rad)
    return dx * ca - dy * sa, dx * sa + dy * ca


def collect_mask_canvas_handles(mask: ClipMask | None, target_rect: QRectF) -> list[MaskCanvasHandle]:
    """Return all interactive mask handles in VideoViewer coordinates."""
    if not mask_is_canvas_editable(mask) or target_rect.width() <= 8 or target_rect.height() <= 8:
        return []
    assert mask is not None
    cx, cy, hw, hh, ang, fpx = _mask_geometry(mask, target_rect)
    return [
        MaskCanvasHandle('rotate', _local_to_canvas(cx, cy, ang, 0.0, -(hh + _ROTATE_STEM_PX))),
        MaskCanvasHandle('feather', _local_to_canvas(cx, cy, ang, hw + max(10.0, fpx), 0.0)),
        MaskCanvasHandle('scale_tl', _local_to_canvas(cx, cy, ang, -hw, -hh)),
        MaskCanvasHandle('scale_tr', _local_to_canvas(cx, cy, ang, hw, -hh)),
        MaskCanvasHandle('scale_bl', _local_to_canvas(cx, cy, ang, -hw, hh)),
        MaskCanvasHandle('scale_br', _local_to_canvas(cx, cy, ang, hw, hh)),
        MaskCanvasHandle('move', QPointF(cx, cy)),
    ]


def hit_test_mask_handle(pos: QPointF, mask: ClipMask | None, target_rect: QRectF) -> MaskCanvasHandle | None:
    """Hit-test corner, rotation, feather, center, or interior body of an active ClipMask."""
    if not mask_is_canvas_editable(mask) or target_rect.width() <= 8 or target_rect.height() <= 8:
        return None
    assert mask is not None
    handles = collect_mask_canvas_handles(mask, target_rect)
    for h in handles:
        if math.hypot(pos.x() - h.pos.x(), pos.y() - h.pos.y()) <= _HIT_RADIUS_PX:
            return h
    # Inside mask boundary allows dragging to move
    cx, cy, hw, hh, ang, _ = _mask_geometry(mask, target_rect)
    lx, ly = _canvas_to_local(cx, cy, ang, pos)
    if mask.shape == 'ellipse':
        if (lx / max(1.0, hw)) ** 2 + (ly / max(1.0, hh)) ** 2 <= 1.0:
            return MaskCanvasHandle('move', QPointF(cx, cy))
    else:
        if abs(lx) <= hw and abs(ly) <= hh:
            return MaskCanvasHandle('move', QPointF(cx, cy))
    return None


def apply_mask_handle_drag(
    mask: ClipMask,
    role: str,
    cursor_pos: QPointF,
    target_rect: QRectF,
    *,
    drag_offset: QPointF | None = None,
) -> ClipMask:
    """Return updated ClipMask after dragging a canvas mask handle."""
    if not mask_is_canvas_editable(mask) or target_rect.width() <= 8 or target_rect.height() <= 8:
        return mask
    rx, ry, rw, rh = target_rect.x(), target_rect.y(), target_rect.width(), target_rect.height()
    cx, cy, hw, hh, ang, _ = _mask_geometry(mask, target_rect)

    if role == 'move':
        pt = cursor_pos - drag_offset if drag_offset is not None else cursor_pos
        nx = max(0.02, min(0.98, (pt.x() - rx) / rw))
        ny = max(0.02, min(0.98, (pt.y() - ry) / rh))
        return replace(mask, center_x=round(nx, 4), center_y=round(ny, 4))

    if role.startswith('scale_'):
        lx, ly = _canvas_to_local(cx, cy, ang, cursor_pos)
        new_w = max(0.04, min(1.0, (abs(lx) * 2.0) / rw))
        new_h = max(0.04, min(1.0, (abs(ly) * 2.0) / rh))
        return replace(mask, width=round(new_w, 4), height=round(new_h, 4))

    if role == 'rotate':
        dx, dy = cursor_pos.x() - cx, cursor_pos.y() - cy
        deg = math.degrees(math.atan2(dy, dx)) + 90.0
        while deg > 180.0:
            deg -= 360.0
        while deg < -180.0:
            deg += 360.0
        for snap in (-180.0, -90.0, -45.0, 0.0, 45.0, 90.0, 180.0):
            if abs(deg - snap) <= 3.0:
                deg = snap
                break
        return replace(mask, rotation=round(deg, 1))

    if role == 'feather':
        lx, _ly = _canvas_to_local(cx, cy, ang, cursor_pos)
        extra_px = max(0.0, abs(lx) - hw)
        fval = max(0.0, min(0.40, (extra_px * 2.0) / max(1.0, min(rw, rh))))
        return replace(mask, feather=round(fval, 4))

    return mask


def paint_mask_canvas_overlay(
    painter: QPainter,
    mask: ClipMask | None,
    target_rect: QRectF,
    *,
    active_role: str | None = None,
) -> None:
    """Paint amber-gold interactive mask outline, outer dashed feather halo, rotation lollipop & handles."""
    if not mask_is_canvas_editable(mask) or target_rect.width() <= 8 or target_rect.height() <= 8:
        return
    assert mask is not None
    cx, cy, hw, hh, ang, fpx = _mask_geometry(mask, target_rect)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # Rotated coordinate space centered on mask center
    painter.save()
    painter.translate(cx, cy)
    painter.rotate(float(mask.rotation))

    # Outer Feather Halo Ring (dashed)
    if fpx > 1.0 or active_role == 'feather':
        f_pad = max(6.0, fpx)
        halo_pen = QPen(QColor(251, 191, 36, 155), 1.3, Qt.PenStyle.DashLine)
        painter.setPen(halo_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        halo_r = QRectF(-(hw + f_pad), -(hh + f_pad), (hw + f_pad) * 2.0, (hh + f_pad) * 2.0)
        if mask.shape == 'ellipse':
            painter.drawEllipse(halo_r)
        else:
            painter.drawRect(halo_r)

    # Primary mask outline
    main_col = QColor('#F59E0B') if not mask.invert else QColor('#FB7185')
    painter.setPen(QPen(main_col, 2.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    main_r = QRectF(-hw, -hh, hw * 2.0, hh * 2.0)
    if mask.shape == 'ellipse':
        painter.drawEllipse(main_r)
    else:
        painter.drawRect(main_r)

    # Rotation stem + lollipop handle
    painter.setPen(QPen(main_col, 1.4))
    painter.drawLine(QPointF(0.0, -hh), QPointF(0.0, -(hh + _ROTATE_STEM_PX)))
    rot_hot = active_role == 'rotate'
    painter.setPen(QPen(QColor('#FFFFFF'), 1.6))
    painter.setBrush(QColor('#FDE047') if rot_hot else main_col)
    painter.drawEllipse(QPointF(0.0, -(hh + _ROTATE_STEM_PX)), 5.8 if rot_hot else 4.8, 5.8 if rot_hot else 4.8)

    # Feather diamond handle on right edge of halo
    fx = hw + max(10.0, fpx)
    f_hot = active_role == 'feather'
    painter.setPen(QPen(QColor('#FDE68A'), 1.1, Qt.PenStyle.DotLine))
    painter.drawLine(QPointF(hw, 0.0), QPointF(fx, 0.0))
    diamond = QPolygonF([
        QPointF(fx, -5.5), QPointF(fx + 5.5, 0.0), QPointF(fx, 5.5), QPointF(fx - 5.5, 0.0),
    ])
    painter.setPen(QPen(QColor('#0B0D14'), 1.2))
    painter.setBrush(QColor('#38BDF8') if f_hot else QColor('#FCD34D'))
    painter.drawPolygon(diamond)

    # 4 corner scale squares
    for rname, sx, sy in (
        ('scale_tl', -hw, -hh), ('scale_tr', hw, -hh),
        ('scale_bl', -hw, hh), ('scale_br', hw, hh),
    ):
        hot = active_role == rname
        painter.setPen(QPen(QColor('#FFFFFF'), 1.5))
        painter.setBrush(QColor('#FDE047') if hot else main_col)
        sz = 5.5 if hot else 4.5
        painter.drawRect(QRectF(sx - sz, sy - sz, sz * 2.0, sz * 2.0))

    # Center crosshair
    c_hot = active_role == 'move'
    painter.setPen(QPen(QColor('#FFFFFF'), 1.6))
    painter.setBrush(QColor('#FDE047') if c_hot else main_col)
    painter.drawEllipse(QPointF(0.0, 0.0), 5.0 if c_hot else 4.0, 5.0 if c_hot else 4.0)
    painter.restore()

    # Live readout badge during drag
    if active_role:
        if active_role == 'rotate':
            badge = f'{mask.rotation:+.1f}°'
        elif active_role == 'feather':
            badge = f'Feather {int(round(mask.feather * 100))}%'
        elif active_role.startswith('scale_'):
            badge = f'{int(round(mask.width * 100))}% × {int(round(mask.height * 100))}%'
        else:
            badge = f'({int(round(mask.center_x * 100))}%, {int(round(mask.center_y * 100))}%)'
        font = QFont('Consolas', 8, QFont.Weight.Bold)
        painter.setFont(font)
        bw = painter.fontMetrics().horizontalAdvance(badge) + 14
        br = QRectF(cx - bw * 0.5, cy - hh - 52.0, bw, 20.0)
        painter.setBrush(QColor(18, 20, 30, 225))
        painter.setPen(QPen(main_col, 1.2))
        painter.drawRoundedRect(br, 4, 4)
        painter.setPen(QColor('#FEF3C7'))
        painter.drawText(br, Qt.AlignmentFlag.AlignCenter, badge)

    painter.restore()
