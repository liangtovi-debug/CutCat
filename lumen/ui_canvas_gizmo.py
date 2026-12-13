"""Direct on-canvas transform gizmo math, snapping, hit-testing, and Qt overlay painting.

Operates directly in VideoViewer widget coordinates mapped to exact project
pixels matching ``lumen.clip_transform.ClipTransform`` (mirror -> uniform scale
-> clockwise rotation about canvas center -> project-pixel translation).
Zero project schema changes; every mouse drag commits one atomic Undo step.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF, QTransform

from .clip_transform import ClipTransform


CORNER_HANDLES = ('scale_tl', 'scale_tr', 'scale_br', 'scale_bl')
_ROTATE_STEM_PX = 22.0
_CORNER_HIT_RADIUS = 10.5
_ROTATE_HIT_RADIUS = 11.5
_CENTER_SNAP_PROJECT_PX = 10.0
_SCALE_SNAP_EPS = 0.025
_ROTATE_SNAP_DEG = 3.5
_ROTATE_SNAP_TARGETS = (-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0)


@dataclass(frozen=True)
class GizmoGeometry:
    """Projected widget-space coordinates for a clip's transform bounding box."""
    target_rect: QRectF
    project_width: int
    project_height: int
    center: QPointF
    corners: tuple[QPointF, QPointF, QPointF, QPointF]  # tl, tr, br, bl
    top_mid: QPointF
    rotate_handle: QPointF
    scale_x: float  # widget px per project px
    scale_y: float


@dataclass(frozen=True)
class GizmoDragResult:
    transform: ClipTransform
    snap_guides: tuple[str, ...] = ()  # subset of ('v_center', 'h_center', 'scale_100', 'rot_snap')


def _rotate_point(dx: float, dy: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return dx * c - dy * s, dx * s + dy * c


def compute_gizmo_geometry(
    transform: ClipTransform,
    target_rect: QRectF,
    project_width: int,
    project_height: int,
) -> GizmoGeometry:
    """Project a ClipTransform onto VideoViewer widget coordinates."""
    pw = max(1, int(project_width))
    ph = max(1, int(project_height))
    tw = max(1.0, float(target_rect.width()))
    th = max(1.0, float(target_rect.height()))
    sx = tw / pw
    sy = th / ph

    cx = target_rect.left() + (pw * 0.5 + float(transform.x)) * sx
    cy = target_rect.top() + (ph * 0.5 + float(transform.y)) * sy
    center = QPointF(cx, cy)

    hw = tw * float(transform.scale) * 0.5
    hh = th * float(transform.scale) * 0.5
    rot = float(transform.rotation)

    local_corners = ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))
    corners = tuple(
        QPointF(cx + rx, cy + ry)
        for rx, ry in (_rotate_point(lx, ly, rot) for lx, ly in local_corners)
    )
    tmx, tmy = _rotate_point(0.0, -hh, rot)
    top_mid = QPointF(cx + tmx, cy + tmy)
    rhx, rhy = _rotate_point(0.0, -(hh + _ROTATE_STEM_PX), rot)
    rotate_handle = QPointF(cx + rhx, cy + rhy)

    return GizmoGeometry(
        target_rect=QRectF(target_rect),
        project_width=pw,
        project_height=ph,
        center=center,
        corners=corners,
        top_mid=top_mid,
        rotate_handle=rotate_handle,
        scale_x=sx,
        scale_y=sy,
    )


def _dist(a: QPointF, b: QPointF) -> float:
    return math.hypot(a.x() - b.x(), a.y() - b.y())


def _point_in_quad(pt: QPointF, corners: tuple[QPointF, QPointF, QPointF, QPointF]) -> bool:
    poly = QPolygonF(list(corners))
    return poly.containsPoint(pt, Qt.FillRule.OddEvenFill)


def hit_test_gizmo(
    pos: QPointF,
    geom: GizmoGeometry,
    *,
    allow_move_scale: bool = True,
    allow_rotate: bool = True,
) -> str | None:
    """Return 'rotate', 'scale_tl'..'scale_bl', 'move', or None."""
    if allow_rotate and _dist(pos, geom.rotate_handle) <= _ROTATE_HIT_RADIUS:
        return 'rotate'
    if allow_move_scale:
        for name, corner in zip(CORNER_HANDLES, geom.corners):
            if _dist(pos, corner) <= _CORNER_HIT_RADIUS:
                return name
        if _point_in_quad(pos, geom.corners):
            return 'move'
    return None


def _wrap_angle(deg: float) -> float:
    val = (deg + 180.0) % 360.0 - 180.0
    if val == -180.0 and deg > 0:
        return 180.0
    return val


def compute_drag_transform(
    mode: str,
    start_transform: ClipTransform,
    start_pos: QPointF,
    current_pos: QPointF,
    start_geom: GizmoGeometry,
    *,
    snap_enabled: bool = True,
    step_lock: bool = False,
) -> GizmoDragResult:
    """Compute a validated ClipTransform + active snap guides for a pointer drag."""
    guides: list[str] = []

    if mode == 'move':
        dx_proj = (current_pos.x() - start_pos.x()) / max(1e-6, start_geom.scale_x)
        dy_proj = (current_pos.y() - start_pos.y()) / max(1e-6, start_geom.scale_y)
        nx = float(start_transform.x) + dx_proj
        ny = float(start_transform.y) + dy_proj
        if step_lock:
            if abs(dx_proj) >= abs(dy_proj):
                ny = float(start_transform.y)
            else:
                nx = float(start_transform.x)
        if snap_enabled:
            if abs(nx) <= _CENTER_SNAP_PROJECT_PX:
                nx = 0.0
                guides.append('v_center')
            if abs(ny) <= _CENTER_SNAP_PROJECT_PX:
                ny = 0.0
                guides.append('h_center')
        nx = round(max(-16384.0, min(16384.0, nx)), 2)
        ny = round(max(-16384.0, min(16384.0, ny)), 2)
        return GizmoDragResult(
            ClipTransform(
                x=nx, y=ny, scale=start_transform.scale, rotation=start_transform.rotation,
                mirror_x=start_transform.mirror_x, mirror_y=start_transform.mirror_y,
            ),
            tuple(guides),
        )

    if mode in CORNER_HANDLES:
        start_r = max(6.0, _dist(start_pos, start_geom.center))
        curr_r = max(1.0, _dist(current_pos, start_geom.center))
        raw_scale = float(start_transform.scale) * (curr_r / start_r)
        if snap_enabled and abs(raw_scale - 1.0) <= _SCALE_SNAP_EPS:
            raw_scale = 1.0
            guides.append('scale_100')
        clamped = round(max(0.1, min(4.0, raw_scale)), 4)
        return GizmoDragResult(
            ClipTransform(
                x=start_transform.x, y=start_transform.y, scale=clamped, rotation=start_transform.rotation,
                mirror_x=start_transform.mirror_x, mirror_y=start_transform.mirror_y,
            ),
            tuple(guides),
        )

    if mode == 'rotate':
        a0 = math.degrees(math.atan2(start_pos.y() - start_geom.center.y(),
                                     start_pos.x() - start_geom.center.x()))
        a1 = math.degrees(math.atan2(current_pos.y() - start_geom.center.y(),
                                     current_pos.x() - start_geom.center.x()))
        raw_rot = _wrap_angle(float(start_transform.rotation) + (a1 - a0))
        if step_lock:
            raw_rot = _wrap_angle(round(raw_rot / 15.0) * 15.0)
            guides.append('rot_snap')
        elif snap_enabled:
            for target in _ROTATE_SNAP_TARGETS:
                if abs(raw_rot - target) <= _ROTATE_SNAP_DEG:
                    raw_rot = target
                    guides.append('rot_snap')
                    break
        clamped_rot = round(max(-180.0, min(180.0, raw_rot)), 2)
        return GizmoDragResult(
            ClipTransform(
                x=start_transform.x, y=start_transform.y, scale=start_transform.scale, rotation=clamped_rot,
                mirror_x=start_transform.mirror_x, mirror_y=start_transform.mirror_y,
            ),
            tuple(guides),
        )

    return GizmoDragResult(start_transform, ())


def paint_live_transformed_frame(
    painter: QPainter,
    image,
    target_rect: QRectF,
    start_transform: ClipTransform,
    live_transform: ClipTransform,
    project_width: int,
    project_height: int,
) -> None:
    """Paint a 60fps real-time delta preview of the active drag inside target_rect.

    The currently displayed image already reflects ``start_transform``, so we
    apply the exact relative transform (start -> live) directly via QPainter.
    """
    if image.isNull() or target_rect.width() <= 0 or target_rect.height() <= 0:
        return
    pw = max(1, int(project_width))
    ph = max(1, int(project_height))
    sx = target_rect.width() / pw
    sy = target_rect.height() / ph

    cx0 = target_rect.left() + (pw * 0.5 + float(start_transform.x)) * sx
    cy0 = target_rect.top() + (ph * 0.5 + float(start_transform.y)) * sy
    cx1 = target_rect.left() + (pw * 0.5 + float(live_transform.x)) * sx
    cy1 = target_rect.top() + (ph * 0.5 + float(live_transform.y)) * sy

    rel_scale = float(live_transform.scale) / max(1e-4, float(start_transform.scale))
    rel_rot = float(live_transform.rotation) - float(start_transform.rotation)

    painter.save()
    painter.setClipRect(target_rect)
    painter.fillRect(target_rect, QColor('#0b0b12'))
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    xf = QTransform()
    xf.translate(cx1, cy1)
    xf.rotate(rel_rot)
    xf.scale(rel_scale, rel_scale)
    xf.translate(-cx0, -cy0)
    painter.setWorldTransform(xf, True)
    painter.drawImage(target_rect, image)
    painter.restore()


def paint_transform_gizmo(
    painter: QPainter,
    geom: GizmoGeometry,
    transform: ClipTransform,
    *,
    active_handle: str | None = None,
    hover_handle: str | None = None,
    snap_guides: tuple[str, ...] = (),
    allow_move_scale: bool = True,
    read_only: bool = False,
) -> None:
    """Draw the obsidian-lavender transform bounding box, handles, snap guides, and HUD."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 1. Center-axis alignment snap guides (glowing amber lines across canvas)
    tr_rect = geom.target_rect
    if 'v_center' in snap_guides:
        mx = tr_rect.center().x()
        painter.setPen(QPen(QColor(255, 178, 102, 70), 4.0))
        painter.drawLine(QPointF(mx, tr_rect.top()), QPointF(mx, tr_rect.bottom()))
        painter.setPen(QPen(QColor('#ffb266'), 1.2, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(mx, tr_rect.top()), QPointF(mx, tr_rect.bottom()))
    if 'h_center' in snap_guides:
        my = tr_rect.center().y()
        painter.setPen(QPen(QColor(255, 178, 102, 70), 4.0))
        painter.drawLine(QPointF(tr_rect.left(), my), QPointF(tr_rect.right(), my))
        painter.setPen(QPen(QColor('#ffb266'), 1.2, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(tr_rect.left(), my), QPointF(tr_rect.right(), my))

    # 2. Bounding quad with subtle outer glow
    poly = QPolygonF(list(geom.corners))
    primary_color = QColor('#7b7694' if read_only else ('#c9b8ff' if active_handle else '#a88cff'))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(155, 123, 247, 55), 4.0))
    painter.drawPolygon(poly)
    painter.setPen(QPen(primary_color, 1.6))
    painter.drawPolygon(poly)

    # 3. Center pivot crosshair
    c = geom.center
    painter.setPen(QPen(QColor(220, 212, 255, 180), 1.2))
    painter.drawLine(QPointF(c.x() - 6, c.y()), QPointF(c.x() + 6, c.y()))
    painter.drawLine(QPointF(c.x(), c.y() - 6), QPointF(c.x(), c.y() + 6))
    painter.setBrush(QColor('#161426'))
    painter.setPen(QPen(primary_color, 1.4))
    painter.drawEllipse(c, 3.2, 3.2)

    if not read_only:
        # 4. Rotation stem + circular knob
        rot_active = active_handle == 'rotate' or hover_handle == 'rotate'
        painter.setPen(QPen(QColor('#ffb266' if 'rot_snap' in snap_guides else '#a88cff'), 1.5))
        painter.drawLine(geom.top_mid, geom.rotate_handle)
        painter.setBrush(QColor('#ffb266' if 'rot_snap' in snap_guides else ('#ffffff' if rot_active else '#18162a')))
        painter.setPen(QPen(QColor('#a88cff' if not rot_active else '#ffffff'), 1.8))
        painter.drawEllipse(geom.rotate_handle, 5.2 if rot_active else 4.5, 5.2 if rot_active else 4.5)

        # 5. Four corner scale handles (dimmed when motion keyframes own scale/pos)
        if allow_move_scale:
            for name, pt in zip(CORNER_HANDLES, geom.corners):
                hot = active_handle == name or hover_handle == name
                half = 4.8 if hot else 4.0
                box = QRectF(pt.x() - half, pt.y() - half, half * 2, half * 2)
                painter.setBrush(QColor('#ffb266' if 'scale_100' in snap_guides else ('#ffffff' if hot else '#ece6ff')))
                painter.setPen(QPen(QColor('#7957eb'), 1.6))
                painter.drawRoundedRect(box, 2.0, 2.0)

    # 6. Sleek floating HUD pill (bottom-center of target rect)
    hud_text = (
        f'X {transform.x:+.0f}  Y {transform.y:+.0f}  ·  '
        f'{transform.scale * 100:.0f}%  ·  {transform.rotation:+.1f}°'
    )
    font = QFont(painter.font())
    font.setFamily('Consolas')
    font.setPointSize(8)
    font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    fm = painter.fontMetrics()
    pad_x = 10
    w = fm.horizontalAdvance(hud_text) + pad_x * 2
    h = fm.height() + 8
    hud_rect = QRectF(
        tr_rect.center().x() - w * 0.5,
        max(tr_rect.top() + 6, tr_rect.bottom() - h - 8),
        w,
        h,
    )
    painter.setBrush(QColor(14, 14, 24, 224))
    painter.setPen(QPen(QColor('#ffb266' if snap_guides else '#4f428a'), 1.2))
    painter.drawRoundedRect(hud_rect, 7.0, 7.0)
    painter.setPen(QColor('#f4f2ff'))
    painter.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter, hud_text)
    painter.restore()
