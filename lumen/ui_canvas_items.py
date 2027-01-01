"""Direct on-canvas interactive positioning & scaling for Stickers and Subtitles on VideoViewer.

Renders live crisp sticker PNGs and vector subtitles over paused/proxy frames,
enables direct drag-to-move and corner-drag scaling (for stickers) at any
monitor zoom/pan level, snaps magnetically to canvas centerlines (Alt bypasses,
Shift constrains axis), and commits one atomic Undo step per drag.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import json
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen

from .i18n import tr
from .model import OverlayKeyframe
from .overlay_render import evaluate_overlay


_CORNER_HANDLES = ('scale_tl', 'scale_tr', 'scale_br', 'scale_bl')
_CORNER_HIT_RADIUS = 10.0
_SNAP_THRESHOLD_NORM = 0.015
_MAX_STICKER_CACHE = 32


class _StickerPreviewCache:
    """Lightweight bounded GUI-thread cache for previewing sticker PNGs/manifests on canvas."""

    def __init__(self, max_items: int = _MAX_STICKER_CACHE):
        self._max = max_items
        self._items: OrderedDict[tuple, QImage] = OrderedDict()

    def _resolve_frame_path(self, asset_path: str, local_frame: int) -> Path | None:
        p = Path(asset_path)
        if not p.is_file():
            return None
        if p.suffix.lower() == '.png':
            return p
        if p.suffix.lower() == '.json':
            try:
                manifest = json.loads(p.read_text(encoding='utf-8'))
                frames = manifest.get('frames') or []
                if not frames:
                    return None
                fd = max(1, int(manifest.get('frame_duration', 1) or 1))
                loop = bool(manifest.get('loop', True))
                idx = local_frame // fd
                idx = idx % len(frames) if loop else min(idx, len(frames) - 1)
                candidate = p.parent / str(frames[idx])
                return candidate if candidate.is_file() else None
            except Exception:
                return None
        return None

    def get(self, asset_path: str, local_frame: int = 0) -> QImage:
        resolved = self._resolve_frame_path(asset_path, local_frame)
        if resolved is None:
            return QImage()
        try:
            st = resolved.stat()
            key = (str(resolved), st.st_size, st.st_mtime_ns)
        except OSError:
            return QImage()
        cached = self._items.get(key)
        if cached is not None:
            self._items.move_to_end(key)
            return cached
        img = QImage(str(resolved))
        if img.isNull():
            return QImage()
        self._items[key] = img
        self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)
        return img


def _dist(a: QPointF, b: QPointF) -> float:
    return math.hypot(a.x() - b.x(), a.y() - b.y())


def _corner_points(rect: QRectF) -> tuple[QPointF, QPointF, QPointF, QPointF]:
    return rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()


def _upsert_overlay_keyframe(keyframes: list[OverlayKeyframe], local_frame: int, *,
                             x: float, y: float, scale: float, opacity: float) -> list[OverlayKeyframe]:
    """Update frame 0 for single-key stickers, or update/insert keyframe at local_frame."""
    keys = copy.deepcopy(keyframes)
    if not keys:
        return [OverlayKeyframe(frame=0, x=x, y=y, scale=scale, opacity=opacity)]
    if len(keys) == 1:
        keys[0].x = round(max(-16384.0, min(16384.0, float(x))), 2)
        keys[0].y = round(max(-16384.0, min(16384.0, float(y))), 2)
        keys[0].scale = round(max(0.05, min(16.0, float(scale))), 4)
        keys[0].opacity = round(max(0.0, min(1.0, float(opacity))), 4)
        return keys
    target_f = max(0, int(local_frame))
    existing = next((k for k in keys if k.frame == target_f), None)
    if existing is not None:
        existing.x = round(max(-16384.0, min(16384.0, float(x))), 2)
        existing.y = round(max(-16384.0, min(16384.0, float(y))), 2)
        existing.scale = round(max(0.05, min(16.0, float(scale))), 4)
        existing.opacity = round(max(0.0, min(1.0, float(opacity))), 4)
        return keys
    keys.append(OverlayKeyframe(
        frame=target_f,
        x=round(max(-16384.0, min(16384.0, float(x))), 2),
        y=round(max(-16384.0, min(16384.0, float(y))), 2),
        scale=round(max(0.05, min(16.0, float(scale))), 4),
        opacity=round(max(0.0, min(1.0, float(opacity))), 4),
    ))
    keys.sort(key=lambda k: k.frame)
    return keys


class CanvasItemsController:
    """Manages painting and mouse manipulation of active Stickers & Subtitles on VideoViewer."""

    def __init__(self, window):
        self.window = window
        self._cache = _StickerPreviewCache()
        self._drag_kind: str | None = None  # 'overlay' | 'caption'
        self._drag_id: str = ''
        self._drag_handle: str = ''  # 'move' | 'scale_tl'..
        self._drag_start_pos = QPointF()
        self._drag_start_rect = QRectF()
        self._drag_start_state: dict = {}
        self._drag_live_state: dict = {}
        self._snap_guides: tuple[str, ...] = ()
        self._hover_kind: str | None = None
        self._hover_id: str = ''
        self._hover_handle: str | None = None
        self._inline_editor = None
        self._inline_caption_id: str = ''

    def is_dragging(self) -> bool:
        return self._drag_kind is not None

    def cancel_drag(self) -> None:
        self._drag_kind = None
        self._drag_id = ''
        self._drag_handle = ''
        self._drag_start_state = {}
        self._drag_live_state = {}
        self._snap_guides = ()
        self._close_inline_caption_editor()
        if hasattr(self.window, 'video'):
            self.window.video.unsetCursor()

    def handle_double_click(self, event, target_rect: QRectF) -> bool:
        """Open a direct in-place caption editor when double-clicking a subtitle on the monitor canvas."""
        hit = self._hit_test(event.position(), target_rect)
        if hit is None or hit[0] != 'caption':
            return False
        _kind, cap_id, _handle, rect, cap = hit
        self._open_inline_caption_editor(cap, rect)
        return True

    def _open_inline_caption_editor(self, cap, rect: QRectF) -> None:
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QLineEdit
        self._close_inline_caption_editor()
        video = getattr(self.window, 'video', None)
        if video is None:
            return
        editor = QLineEdit(str(cap.text), video)
        editor.setObjectName('canvasInlineCaptionEditor')
        editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box_w = max(180, min(video.width() - 16, int(round(rect.width())) + 48))
        box_h = max(32, min(80, int(round(rect.height())) + 12))
        x0 = max(8, min(video.width() - box_w - 8, int(round(rect.center().x() - box_w * 0.5))))
        y0 = max(8, min(video.height() - box_h - 8, int(round(rect.center().y() - box_h * 0.5))))
        editor.setGeometry(x0, y0, box_w, box_h)
        editor.setStyleSheet(
            'QLineEdit#canvasInlineCaptionEditor {'
            ' background: rgba(14, 14, 26, 232); color: #F8F7FF;'
            ' border: 2px solid #8B6DFF; border-radius: 7px;'
            ' padding: 3px 10px; font-size: 11pt; font-weight: 600;'
            '}'
        )
        self._inline_editor = editor
        self._inline_caption_id = cap.id
        editor.returnPressed.connect(self._commit_inline_caption_editor)
        orig_key = editor.keyPressEvent
        def _on_key(ev):
            if ev.key() == Qt.Key.Key_Escape:
                self._close_inline_caption_editor()
                ev.accept()
                return
            orig_key(ev)
        editor.keyPressEvent = _on_key
        editor.editingFinished.connect(self._commit_inline_caption_editor)
        editor.show()
        editor.raise_()
        editor.setFocus(Qt.FocusReason.MouseFocusReason)
        editor.selectAll()

    def _commit_inline_caption_editor(self) -> None:
        ed = self._inline_editor
        cap_id = self._inline_caption_id
        if ed is None or not cap_id:
            return
        new_text = ed.text().strip()
        self._close_inline_caption_editor()
        if not new_text:
            return
        cur = next((c for c in self.window.project.captions if c.id == cap_id), None)
        if cur is None or cur.text == new_text:
            return
        self.window.edit(lambda: self.window.editor.update_caption(cap_id, text=new_text))
        if hasattr(self.window, 'statusBar'):
            self.window.statusBar().showMessage(tr('Updated subtitle text directly on canvas (1 Undo).'), 3500)

    def _close_inline_caption_editor(self) -> None:
        ed = self._inline_editor
        self._inline_editor = None
        self._inline_caption_id = ''
        if ed is not None:
            try:
                ed.blockSignals(True)
                ed.hide()
                ed.deleteLater()
            except RuntimeError:
                pass

    def _playhead(self) -> int:
        tl = getattr(self.window, 'timeline', None)
        return int(getattr(tl, 'playhead', 0) or 0)

    def _active_overlays(self):
        proj = self.window.project
        frame = self._playhead()
        items = []
        for ov in sorted(proj.overlays, key=lambda o: o.z_order):
            pose = evaluate_overlay(ov, frame)
            if pose is None or pose.opacity <= 0:
                continue
            img = self._cache.get(ov.asset_path, pose.local_frame)
            aw = max(32, img.width()) if not img.isNull() else 160
            ah = max(32, img.height()) if not img.isNull() else 160
            items.append((ov, pose, img, aw, ah))
        return items

    def _active_captions(self):
        proj = self.window.project
        frame = self._playhead()
        return [c for c in sorted(proj.captions, key=lambda item: (item.layer, item.start, item.id))
                if c.start <= frame < c.end]

    def _overlay_widget_rect(self, pose_x: float, pose_y: float, pose_scale: float,
                             asset_w: int, asset_h: int, target_rect: QRectF) -> QRectF:
        proj = self.window.project
        sx = target_rect.width() / max(1.0, float(proj.width))
        sy = target_rect.height() / max(1.0, float(proj.height))
        x = target_rect.left() + pose_x * sx
        y = target_rect.top() + pose_y * sy
        w = max(12.0, asset_w * pose_scale * sx)
        h = max(12.0, asset_h * pose_scale * sy)
        return QRectF(x, y, w, h)

    def _caption_layout_info(self, caption, target_rect: QRectF, *,
                             override_pos: tuple[float | None, float | None] | None = None):
        proj = self.window.project
        style = proj.caption_style
        pw = max(1.0, float(proj.width))
        ph = max(1.0, float(proj.height))
        sx = target_rect.width() / pw
        sy = target_rect.height() / ph

        font = QFont(style.font_family or 'Microsoft YaHei')
        px_size = max(8.0, float(style.font_size) * sy)
        font.setPixelSize(max(8, int(round(px_size))))
        fm = QFontMetricsF(font)
        safe_px = max(float(style.outline_width + 1), pw * float(style.safe_margin_percent) / 100.0)
        max_w_widget = max(40.0, (pw - 2.0 * safe_px) * sx)

        raw_lines = caption.text.split('\n')
        wrapped: list[str] = []
        for para in raw_lines:
            if not para:
                wrapped.append('')
                continue
            cur = ''
            for ch in para:
                cand = cur + ch
                if cur and fm.horizontalAdvance(cand) > max_w_widget:
                    wrapped.append(cur)
                    cur = ch
                else:
                    cur = cand
            if cur:
                wrapped.append(cur)
        if style.max_lines > 0 and len(wrapped) > style.max_lines:
            wrapped = wrapped[:style.max_lines]

        line_h = max(10.0, fm.height())
        outline_w = max(0.0, float(style.outline_width) * sy)
        box_w = max((fm.horizontalAdvance(ln) for ln in wrapped), default=24.0) + 2.0 * outline_w + 10.0
        box_h = max(1, len(wrapped)) * line_h + 2.0 * outline_w + 6.0

        if override_pos is None and caption.tracking_keyframes:
            from .tracking_motion import position
            override_pos = position(caption.tracking_keyframes, self._playhead() - caption.start)
        pos_x = caption.pos_x if override_pos is None else override_pos[0]
        pos_y = caption.pos_y if override_pos is None else override_pos[1]
        if pos_x is not None:
            cx_proj = float(pos_x) * pw
        else:
            cx_proj = pw * 0.5 + float(getattr(style, 'offset_x', 0) or 0)
        cx_w = target_rect.left() + cx_proj * sx
        min_x = target_rect.left() + safe_px * sx + box_w * 0.5
        max_x = target_rect.right() - safe_px * sx - box_w * 0.5
        if min_x <= max_x:
            cx_w = max(min_x, min(max_x, cx_w))

        v_pad_w = max(2.0, (style.outline_width + 1) * sy)
        if pos_y is not None:
            cy_w = target_rect.top() + float(pos_y) * target_rect.height()
        else:
            bottom_margin_w = max(float(style.margin_bottom), float(style.outline_width + 1)) * sy
            cy_w = target_rect.bottom() - bottom_margin_w - box_h * 0.5
        min_y = target_rect.top() + v_pad_w + box_h * 0.5
        max_y = target_rect.bottom() - v_pad_w - box_h * 0.5
        if min_y <= max_y:
            cy_w = max(min_y, min(max_y, cy_w))

        rect = QRectF(cx_w - box_w * 0.5, cy_w - box_h * 0.5, box_w, box_h)
        return rect, wrapped, font, line_h, outline_w

    def _hit_test(self, pos: QPointF, target_rect: QRectF):
        """Return (kind, item_id, handle, item_rect, extra) for topmost active item under cursor."""
        if target_rect.width() < 8 or target_rect.height() < 8:
            return None
        # Check active captions first (drawn on top of stickers in export graph!)
        for cap in reversed(self._active_captions()):
            override = (self._drag_live_state.get('pos_x'), self._drag_live_state.get('pos_y')) if (
                self._drag_kind == 'caption' and self._drag_id == cap.id) else None
            rect, *_ = self._caption_layout_info(cap, target_rect, override_pos=override)
            if rect.adjusted(-6, -6, 6, 6).contains(pos):
                return ('caption', cap.id, 'move', rect, cap)

        # Then check active stickers in reverse z_order (topmost first)
        selected_ov = getattr(self.window, 'overlay_selection', '')
        for ov, pose, img, aw, ah in reversed(self._active_overlays()):
            px, py, pscale = pose.x, pose.y, pose.scale
            if self._drag_kind == 'overlay' and self._drag_id == ov.id:
                px = self._drag_live_state.get('x', px)
                py = self._drag_live_state.get('y', py)
                pscale = self._drag_live_state.get('scale', pscale)
            rect = self._overlay_widget_rect(px, py, pscale, aw, ah, target_rect)
            # Corner scale handles are active when selected or hovered
            if ov.id in (selected_ov, self._hover_id, self._drag_id):
                for hname, corner in zip(_CORNER_HANDLES, _corner_points(rect)):
                    if _dist(pos, corner) <= _CORNER_HIT_RADIUS:
                        return ('overlay', ov.id, hname, rect, (ov, pose, aw, ah))
            if rect.adjusted(-4, -4, 4, 4).contains(pos):
                return ('overlay', ov.id, 'move', rect, (ov, pose, aw, ah))
        return None

    def handle_press(self, event, target_rect: QRectF) -> bool:
        if event.button() == Qt.MouseButton.RightButton and self.is_dragging():
            self.cancel_drag()
            return True
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        hit = self._hit_test(event.position(), target_rect)
        if hit is None:
            return False
        kind, item_id, handle, rect, extra = hit
        self._drag_kind = kind
        self._drag_id = item_id
        self._drag_handle = handle
        self._drag_start_pos = event.position()
        self._drag_start_rect = QRectF(rect)
        self._snap_guides = ()
        if kind == 'overlay':
            ov, pose, aw, ah = extra
            self._drag_start_state = {
                'x': float(pose.x),
                'y': float(pose.y),
                'scale': float(pose.scale),
                'opacity': float(pose.opacity),
                'local_frame': int(pose.local_frame),
                'aw': int(aw),
                'ah': int(ah),
            }
            self._drag_live_state = dict(self._drag_start_state)
            if (hasattr(self.window, 'select_overlay') and
                    (getattr(self.window, 'overlay_selection', '') != item_id
                     or getattr(self.window, 'active_selection_type', None) != 'overlay')):
                self.window.select_overlay(item_id)
        else:
            cap = extra
            proj = self.window.project
            cx_norm = (rect.center().x() - target_rect.left()) / max(1.0, target_rect.width())
            cy_norm = (rect.center().y() - target_rect.top()) / max(1.0, target_rect.height())
            self._drag_start_state = {
                'pos_x': max(0.0, min(1.0, float(cap.pos_x if cap.pos_x is not None else cx_norm))),
                'pos_y': max(0.0, min(1.0, float(cap.pos_y if cap.pos_y is not None else cy_norm))),
                'pw': proj.width,
                'ph': proj.height,
            }
            self._drag_live_state = dict(self._drag_start_state)
            if hasattr(self.window, 'select_caption'):
                sel = self.window.selected_caption()
                if sel is None or sel.id != item_id or getattr(self.window, 'active_selection_type', None) != 'caption':
                    self.window.select_caption(item_id)
        self._apply_cursor(handle, dragging=True)
        return True

    def handle_move(self, event, target_rect: QRectF) -> bool:
        if self.is_dragging():
            mods = event.modifiers()
            snap_enabled = not bool(mods & Qt.KeyboardModifier.AltModifier)
            step_lock = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            proj = self.window.project
            sx = target_rect.width() / max(1.0, float(proj.width))
            sy = target_rect.height() / max(1.0, float(proj.height))
            guides: list[str] = []

            if self._drag_kind == 'overlay':
                st = self._drag_start_state
                if self._drag_handle == 'move':
                    dx_p = (event.position().x() - self._drag_start_pos.x()) / max(1e-6, sx)
                    dy_p = (event.position().y() - self._drag_start_pos.y()) / max(1e-6, sy)
                    if step_lock:
                        if abs(dx_p) >= abs(dy_p):
                            dy_p = 0.0
                        else:
                            dx_p = 0.0
                    nx = st['x'] + dx_p
                    ny = st['y'] + dy_p
                    if snap_enabled:
                        w_p = st['aw'] * st['scale']
                        h_p = st['ah'] * st['scale']
                        cx_n = (nx + w_p * 0.5) / max(1.0, float(proj.width))
                        cy_n = (ny + h_p * 0.5) / max(1.0, float(proj.height))
                        if abs(cx_n - 0.5) <= _SNAP_THRESHOLD_NORM:
                            nx = proj.width * 0.5 - w_p * 0.5
                            guides.append('v_center')
                        if abs(cy_n - 0.5) <= _SNAP_THRESHOLD_NORM:
                            ny = proj.height * 0.5 - h_p * 0.5
                            guides.append('h_center')
                    self._drag_live_state['x'] = round(max(-16384.0, min(16384.0, nx)), 2)
                    self._drag_live_state['y'] = round(max(-16384.0, min(16384.0, ny)), 2)
                elif self._drag_handle in _CORNER_HANDLES:
                    center_w = self._drag_start_rect.center()
                    r0 = max(6.0, _dist(self._drag_start_pos, center_w))
                    r1 = max(2.0, _dist(event.position(), center_w))
                    new_scale = max(0.05, min(16.0, st['scale'] * (r1 / r0)))
                    old_w = st['aw'] * st['scale']
                    old_h = st['ah'] * st['scale']
                    new_w = st['aw'] * new_scale
                    new_h = st['ah'] * new_scale
                    self._drag_live_state['scale'] = round(new_scale, 4)
                    self._drag_live_state['x'] = round(st['x'] + (old_w - new_w) * 0.5, 2)
                    self._drag_live_state['y'] = round(st['y'] + (old_h - new_h) * 0.5, 2)
            elif self._drag_kind == 'caption':
                st = self._drag_start_state
                dx_n = (event.position().x() - self._drag_start_pos.x()) / max(1.0, target_rect.width())
                dy_n = (event.position().y() - self._drag_start_pos.y()) / max(1.0, target_rect.height())
                if step_lock:
                    if abs(dx_n) >= abs(dy_n):
                        dy_n = 0.0
                    else:
                        dx_n = 0.0
                nx = max(0.02, min(0.98, st['pos_x'] + dx_n))
                ny = max(0.04, min(0.96, st['pos_y'] + dy_n))
                if snap_enabled:
                    if abs(nx - 0.5) <= _SNAP_THRESHOLD_NORM:
                        nx = 0.5
                        guides.append('v_center')
                    if abs(ny - 0.5) <= _SNAP_THRESHOLD_NORM:
                        ny = 0.5
                        guides.append('h_center')
                self._drag_live_state['pos_x'] = round(nx, 4)
                self._drag_live_state['pos_y'] = round(ny, 4)
            self._snap_guides = tuple(guides)
            return True

        hit = self._hit_test(event.position(), target_rect)
        new_hover = (hit[0], hit[1], hit[2]) if hit is not None else (None, '', None)
        old_hover = (self._hover_kind, self._hover_id, self._hover_handle)
        if new_hover != old_hover:
            self._hover_kind, self._hover_id, self._hover_handle = new_hover
            self._apply_cursor(self._hover_handle, dragging=False)
            return True
        return False

    def handle_release(self, event, _target_rect: QRectF) -> bool:
        if not self.is_dragging() or event.button() != Qt.MouseButton.LeftButton:
            return False
        kind = self._drag_kind
        item_id = self._drag_id
        start_st = dict(self._drag_start_state)
        live_st = dict(self._drag_live_state)
        self.cancel_drag()

        if kind == 'overlay':
            changed = (
                abs(live_st.get('x', 0.0) - start_st.get('x', 0.0)) > 0.01
                or abs(live_st.get('y', 0.0) - start_st.get('y', 0.0)) > 0.01
                or abs(live_st.get('scale', 1.0) - start_st.get('scale', 1.0)) > 1e-4
            )
            if changed:
                ov = next((o for o in self.window.project.overlays if o.id == item_id), None)
                if ov is not None:
                    new_keys = _upsert_overlay_keyframe(
                        ov.keyframes,
                        start_st.get('local_frame', 0),
                        x=live_st['x'],
                        y=live_st['y'],
                        scale=live_st['scale'],
                        opacity=live_st['opacity'],
                    )
                    self.window.edit(lambda oid=ov.id, ks=new_keys: self.window.editor.update_overlay(oid, keyframes=ks))
                    if hasattr(self.window, 'load_overlay'):
                        self.window.load_overlay(activate=False)
        elif kind == 'caption':
            changed = (
                abs(live_st.get('pos_x', 0.5) - start_st.get('pos_x', 0.5)) > 1e-4
                or abs(live_st.get('pos_y', 0.9) - start_st.get('pos_y', 0.9)) > 1e-4
            )
            if changed:
                cap = next((c for c in self.window.project.captions if c.id == item_id), None)
                if cap is not None:
                    nx, ny = float(live_st['pos_x']), float(live_st['pos_y'])
                    if cap.tracking_keyframes:
                        from .tracking_motion import position
                        px, py = position(cap.tracking_keyframes, self._playhead() - cap.start)
                        keys = [dict(k, x=max(0., min(1., k['x']+nx-px)), y=max(0.,min(1.,k['y']+ny-py)))
                                for k in cap.tracking_keyframes]
                        self.window.edit(lambda: self.window.editor.update_caption(cap.id, tracking_keyframes=keys))
                    else:
                        self.window.edit(lambda: self.window.editor.update_caption(cap.id, pos_x=nx, pos_y=ny))
        return True

    def _apply_cursor(self, handle: str | None, *, dragging: bool):
        viewer = getattr(self.window, 'video', None)
        if viewer is None:
            return
        if handle == 'move':
            viewer.setCursor(Qt.CursorShape.ClosedHandCursor if dragging else Qt.CursorShape.SizeAllCursor)
        elif handle in ('scale_tl', 'scale_br'):
            viewer.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif handle in ('scale_tr', 'scale_bl'):
            viewer.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif viewer.is_zoomed():
            viewer.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            viewer.unsetCursor()

    def paint(self, painter: QPainter, target_rect: QRectF, *, draw_content: bool = True) -> None:
        if target_rect.width() < 8 or target_rect.height() < 8:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 1. Center snap guides during active drag
        if self.is_dragging() and self._snap_guides:
            if 'v_center' in self._snap_guides:
                mx = target_rect.center().x()
                painter.setPen(QPen(QColor(255, 184, 92, 80), 4.0))
                painter.drawLine(QPointF(mx, target_rect.top()), QPointF(mx, target_rect.bottom()))
                painter.setPen(QPen(QColor('#ffb85c'), 1.2, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(mx, target_rect.top()), QPointF(mx, target_rect.bottom()))
            if 'h_center' in self._snap_guides:
                my = target_rect.center().y()
                painter.setPen(QPen(QColor(255, 184, 92, 80), 4.0))
                painter.drawLine(QPointF(target_rect.left(), my), QPointF(target_rect.right(), my))
                painter.setPen(QPen(QColor('#ffb85c'), 1.2, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(target_rect.left(), my), QPointF(target_rect.right(), my))

        # 2. Stickers (in z_order)
        selected_ov = getattr(self.window, 'overlay_selection', '') if getattr(self.window, 'active_selection_type', '') == 'overlay' else ''
        for ov, pose, img, aw, ah in self._active_overlays():
            dragging_this = (self._drag_kind == 'overlay' and self._drag_id == ov.id)
            px = self._drag_live_state['x'] if dragging_this else pose.x
            py = self._drag_live_state['y'] if dragging_this else pose.y
            pscale = self._drag_live_state['scale'] if dragging_this else pose.scale
            rect = self._overlay_widget_rect(px, py, pscale, aw, ah, target_rect)
            if (draw_content or dragging_this) and not img.isNull():
                painter.save()
                painter.setOpacity(max(0.0, min(1.0, float(pose.opacity))))
                painter.drawImage(rect, img)
                painter.restore()
            is_sel = (ov.id == selected_ov) or dragging_this
            is_hov = (self._hover_kind == 'overlay' and self._hover_id == ov.id)
            if is_sel or is_hov:
                col = QColor('#67e8f9') if is_sel else QColor(103, 232, 249, 150)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(col, 1.8 if is_sel else 1.2,
                                    Qt.PenStyle.SolidLine if is_sel else Qt.PenStyle.DashLine))
                painter.drawRect(rect)
                if is_sel:
                    for hname, corner in zip(_CORNER_HANDLES, _corner_points(rect)):
                        hot = (self._drag_handle == hname and dragging_this) or (self._hover_handle == hname and is_hov)
                        r = 4.6 if hot else 3.8
                        painter.setBrush(QColor('#ffffff' if hot else '#cffafe'))
                        painter.setPen(QPen(QColor('#0891b2'), 1.5))
                        painter.drawRoundedRect(QRectF(corner.x() - r, corner.y() - r, r * 2, r * 2), 2.0, 2.0)
                if dragging_this:
                    self._paint_hud(painter, rect, f'X {px:.0f}  Y {py:.0f}  ·  {pscale * 100:.0f}%')

        # 3. Subtitles
        sel_cap = self.window.selected_caption() if hasattr(self.window, 'selected_caption') else None
        sel_cap_id = sel_cap.id if (sel_cap is not None and getattr(self.window, 'active_selection_type', '') == 'caption') else ''
        style = self.window.project.caption_style
        for cap in self._active_captions():
            dragging_this = (self._drag_kind == 'caption' and self._drag_id == cap.id)
            override = (self._drag_live_state.get('pos_x'), self._drag_live_state.get('pos_y')) if dragging_this else None
            rect, lines, font, line_h, outline_w = self._caption_layout_info(cap, target_rect, override_pos=override)
            if draw_content or dragging_this:
                self._paint_caption_text(painter, rect, lines, font, line_h, outline_w,
                                         style.color, style.outline_color)
            is_sel = (cap.id == sel_cap_id) or dragging_this
            is_hov = (self._hover_kind == 'caption' and self._hover_id == cap.id)
            if is_sel or is_hov:
                col = QColor('#c084fc') if is_sel else QColor(192, 132, 252, 155)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(col, 1.7 if is_sel else 1.2, Qt.PenStyle.DashLine))
                painter.drawRoundedRect(rect.adjusted(-3, -2, 3, 2), 5.0, 5.0)
                if dragging_this:
                    nx = float(self._drag_live_state.get('pos_x', 0.5)) * 100.0
                    ny = float(self._drag_live_state.get('pos_y', 0.85)) * 100.0
                    self._paint_hud(painter, rect, f'{tr("Captions")}  X {nx:.0f}%  Y {ny:.0f}%')

        painter.restore()

    @staticmethod
    def _paint_caption_text(painter: QPainter, rect: QRectF, lines: list[str], font: QFont,
                            line_h: float, outline_w: float, color_hex: str, outline_hex: str) -> None:
        painter.save()
        painter.setFont(font)
        fm = QFontMetricsF(font)
        total_h = len(lines) * line_h
        y = rect.center().y() - total_h * 0.5 + fm.ascent()
        fill_col = QColor(color_hex or '#FFFFFF')
        stroke_col = QColor(outline_hex or '#000000')
        for ln in lines:
            if ln:
                lw = fm.horizontalAdvance(ln)
                x = rect.center().x() - lw * 0.5
                path = QPainterPath()
                path.addText(QPointF(x, y), font, ln)
                if outline_w > 0.2:
                    pen = QPen(stroke_col, max(1.0, outline_w * 2.0), Qt.PenStyle.SolidLine,
                               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawPath(path)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill_col)
                painter.drawPath(path)
            y += line_h
        painter.restore()

    @staticmethod
    def _paint_hud(painter: QPainter, anchor_rect: QRectF, text: str) -> None:
        font = QFont(painter.font())
        font.setFamily('Consolas')
        font.setPointSize(8)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(text) + 16
        h = fm.height() + 6
        hud = QRectF(anchor_rect.center().x() - w * 0.5, max(4.0, anchor_rect.top() - h - 6.0), w, h)
        painter.setBrush(QColor(14, 14, 24, 230))
        painter.setPen(QPen(QColor('#7c5cff'), 1.2))
        painter.drawRoundedRect(hud, 6.0, 6.0)
        painter.setPen(QColor('#f4f2ff'))
        painter.drawText(hud, Qt.AlignmentFlag.AlignCenter, text)
