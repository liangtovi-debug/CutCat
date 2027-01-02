"""Session-only, display-referred stills. Never part of the project/render graph.

The only stored pixels are one bounded immutable copy of the decoder's 8-bit
RGBA preview. No source frame is re-rendered, no still is written to disk, and
comparison drawing never feeds scopes, project serialization, undo or export.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import math

from PySide6.QtCore import Q_ARG, QCoreApplication, QEvent, QMetaObject, QObject, QPointF, QRect, QRectF, QSize, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtMultimedia import QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QSizePolicy, QStyle, QStyleOptionComboBox

from .preview_color import PreviewColorError, preview_frame_image
from .i18n import locale_events, tr
from .i18n_widgets import QWidget, QLabel, QPushButton, QComboBox, QSlider

MAX_REFERENCE_PIXELS = 4096 * 4096
MAX_REFERENCE_SIDE = 8192
REFERENCE_LIMITS = (
    'One session-only still from the displayed decoded 8-bit compressed Rec.709 preview. '
    'Not source pixels, a 10-bit/HDR comparison, or a calibrated monitor. '
    'Replace overwrites only this in-memory still; opening or creating a project clears it. '
    'Comparison never changes the project, undo history or export. Scopes measure only the current preview. '
    'Supported YUV frames use explicit matrix/range conversion; already-RGB backend frames are passed through, not color-verified. '
    'The exact displayed pixels are preserved, not a colorimetric guarantee.'
)


@dataclass(frozen=True)
class SourceIdentity:
    clip_id: str
    media_id: str
    name: str
    path: str
    track: int
    source_position: Fraction


@dataclass(frozen=True)
class FrameProvenance:
    start_us: int
    end_us: int
    timeline_frame: int
    revision: int
    preview_path: str
    preview_mode: str
    generation: int
    active_sources: tuple[SourceIdentity, ...]
    active_overlay_ids: tuple[str, ...] = ()
    active_caption_ids: tuple[str, ...] = ()

    @property
    def active_source(self) -> SourceIdentity | None:
        """Topmost video clip, in the same ordering as the render graph."""
        return self.active_sources[-1] if self.active_sources else None


@dataclass(frozen=True)
class ReferenceStill:
    width: int
    height: int
    pixels: bytes
    provenance: FrameProvenance

    @classmethod
    def capture(cls, image: QImage, provenance: FrameProvenance) -> 'ReferenceStill':
        if image.isNull():
            raise ValueError('No displayed preview frame is available.')
        width, height = image.width(), image.height()
        if max(width, height) > MAX_REFERENCE_SIDE or width * height > MAX_REFERENCE_PIXELS:
            raise ValueError('The preview frame is too large for a reference still.')
        rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
        # RGBA8888 has exactly width*4 bytes per scanline. bytes() owns a deep,
        # immutable copy, independent of decoder buffers and future QImages.
        pixels = bytes(rgba.constBits()[:height * rgba.bytesPerLine()])
        return cls(width, height, pixels, provenance)

    @property
    def image(self) -> QImage:
        """A caller may mutate this image without mutating the saved still."""
        return self._paint_image().copy()

    def _paint_image(self) -> QImage:
        # Read-only internal painting view; callers only receive .image copies.
        return QImage(self.pixels, self.width, self.height, self.width * 4,
                      QImage.Format.Format_RGBA8888)


def frame_provenance(frame, project, revision: int, preview_path: str,
                     preview_mode: str, generation: int) -> FrameProvenance | None:
    """Identify the actually decoded frame, never the inspected clip/playhead.

    Preview PTS are CFR and begin at zero. Reject unknown, malformed and
    out-of-timeline timestamps instead of inventing provenance from a seek.
    Microsecond rounding at fractional frame rates is allowed, not frame drift.
    """
    try:
        start, end = int(frame.startTime()), int(frame.endTime())
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    fps = project.fps
    if start < 0 or end <= start or project.duration_frames <= 0:
        return None
    index = round(Fraction(start, 1_000_000) * fps)
    if not 0 <= index < project.duration_frames:
        return None
    expected_start = Fraction(index * 1_000_000, 1) / fps
    expected_end = Fraction((index + 1) * 1_000_000, 1) / fps
    if abs(start - expected_start) > 2 or abs(end - expected_end) > 2:
        return None
    media = {item.id: item for item in project.media}
    sources = tuple(SourceIdentity(clip.id, clip.media_id, media[clip.media_id].name,
                                   media[clip.media_id].path, clip.track,
                                   clip.source_in + (index - clip.start) * clip.speed)
                    for clip in sorted(project.clips, key=lambda c: (c.track, c.start, c.id))
                    if project.is_video_track(clip.track) and clip.start <= index < clip.end
                    and clip.media_id in media and media[clip.media_id].has_video)
    overlays = tuple(item.id for item in sorted(project.overlays, key=lambda o: o.z_order)
                     if item.enabled and item.start <= index < item.end)
    captions = tuple(item.id for item in project.captions if item.start <= index < item.end)
    return FrameProvenance(start, end, index, revision, str(preview_path), preview_mode,
                           generation, sources, overlays, captions)


def fitted_rect(width: int, height: int, bounds: QRectF) -> QRectF:
    """Fit without cropping/stretching; both comparisons share normalized bounds."""
    if width <= 0 or height <= 0 or bounds.width() <= 0 or bounds.height() <= 0:
        return QRectF()
    scale = min(bounds.width() / width, bounds.height() / height)
    w, h = width * scale, height * scale
    return QRectF(bounds.x() + (bounds.width() - w) / 2,
                  bounds.y() + (bounds.height() - h) / 2, w, h)


class PreviewStatusLabel(QLabel):
    """A readable one-line status with complete text in the tooltip/accessibility.

    Long render/stale messages must not squeeze a small viewer and scopes into
    overlapping rectangles. Keep the full .text() for normal UI consumers.
    """
    def __init__(self, text='', parent=None):
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setToolTip(text)
        self.setAccessibleDescription(text)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)
        self.setAccessibleDescription(text)
        self.updateGeometry()

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()), self.fontMetrics().height())

    def minimumSizeHint(self):
        return QSize(0, self.fontMetrics().height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        single_line = ' · '.join(part.strip() for part in self.text().splitlines() if part.strip())
        text = self.fontMetrics().elidedText(single_line, Qt.TextElideMode.ElideRight, self.width())
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class ReferenceModeCombo(QComboBox):
    """Keep the tiny, fixed set of translated comparison modes readable."""

    def sizeHint(self):
        hint = super().sizeHint()
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        metrics = option.fontMetrics
        width = max((max(metrics.horizontalAdvance(label),
                         metrics.boundingRect(label).width())
                     for label in (self.itemText(i) for i in range(self.count()))),
                    default=0)
        # Measure the styled edit field independently of the current geometry:
        # the arrow, padding and border do not leave the whole widget for text.
        option.rect = QRect(0, 0, max(256, width + 128), hint.height())
        field = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                            QStyle.SubControl.SC_ComboBoxEditField, self)
        return QSize(width + max(0, option.rect.width() - field.width()) + 4,
                     hint.height())

    def minimumSizeHint(self):
        return self.sizeHint()

    def _refresh_items(self):
        super()._refresh_items()
        # The i18n wrapper blocks model signals during an in-place translation.
        self.updateGeometry()


class ResponsiveMonitorBar(QWidget):
    """Keep transport, zoom and comparison reachable in the splitter viewport."""

    def __init__(self, transport, playback, extras, zoom, reference, parent=None):
        super().__init__(parent)
        self._groups = (transport, playback, extras, zoom, reference)
        self._lines = []
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 1, 0, 1)
        self._grid.setHorizontalSpacing(4)
        self._grid.setVerticalSpacing(2)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.sync_responsive_layout()

    def sync_responsive_layout(self):
        # Each group keeps its natural width (including the styled comparison
        # text). A single fixed transport row can otherwise grow through the
        # splitter handle, even while all its own children report full visibility.
        available = self.contentsRect().width()
        gap = self._grid.horizontalSpacing()
        lines = [[]]
        used = 0
        for group in self._groups:
            width = group.sizeHint().expandedTo(group.minimumSizeHint()).width()
            if lines[-1] and used + gap + width > available:
                lines.append([])
                used = 0
            used += width + (gap if lines[-1] else 0)
            lines[-1].append(group)
        # Preserve the familiar zoom + reference row if neither needs to
        # stand alone. Keep a wide monitor on the original single row.
        _, playback, _, zoom, reference = self._groups
        if (len(lines) > 1 and lines[-1] == [reference] and len(lines[-2]) > 1
                and zoom.sizeHint().width() + gap + reference.sizeHint().width() <= available):
            lines[-1].insert(0, lines[-2].pop())
        if lines == self._lines:
            return
        self._lines = lines
        # Independent rows keep their column widths independent too. Reuse
        # the widgets in place so focus, tab order and hidden states survive.
        while self._grid.count():
            row = self._grid.takeAt(0)
            while row.count():
                row.takeAt(0)
        for i, line in enumerate(lines):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(gap)
            for j, group in enumerate(line):
                if (group is reference or (j and group is playback)
                        or (group is zoom and playback in line)):
                    row.addStretch()
                row.addWidget(group)
            if reference not in line:
                row.addStretch()
            self._grid.addLayout(row, i, 0)
        # A longer timecode can regroup controls without a resize. Invalidate
        # the cached grid geometry even if the total height did not change.
        self._grid.invalidate()
        self._grid.activate()
        self.updateGeometry()

    def minimumSizeHint(self):
        # Propagate only the widest indivisible group as the width floor.
        # Height, however, must reserve every currently occupied line.
        margins = self._grid.contentsMargins()
        w = max(group.sizeHint().expandedTo(group.minimumSizeHint()).width() for group in self._groups)
        h = sum(max(group.minimumSizeHint().height() for group in line) for line in self._lines)
        h += (len(self._lines) - 1) * self._grid.verticalSpacing()
        return QSize(w + margins.left() + margins.right(), h + margins.top() + margins.bottom())

    def sizeHint(self):
        return self.minimumSizeHint()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.sync_responsive_layout()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_responsive_layout()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest:
            self.sync_responsive_layout()
        return result


class VideoViewer(QWidget):
    """GUI-thread CPU painting, with a frozen reference separate from current."""
    frameChanged = Signal(object)
    zoomChanged = Signal(str, float)

    _ZOOM_STEPS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = QImage()
        self.proxy_image = QImage()
        self.proxy_frame = None
        self.proxy_is_rendered = False
        self.proxy_is_live = False
        self.proxy_is_crisp = False
        self.color_error = None
        self.frame_provenance: FrameProvenance | None = None
        self.reference: ReferenceStill | None = None
        self.comparison_mode = 'off'
        self.wipe_position = .5
        self._sink = QVideoSink(self)
        self._gpu_overlay = None
        self._color_pick_callback = None
        self._color_pick_hid_gpu = False
        self._painted_pick_source = None
        self._view_zoom_mode = 'fit'
        self._view_zoom = 1.0
        self._view_pan = QPointF(0.0, 0.0)
        self._pan_dragging = False
        self._pan_start_pos = QPointF()
        self._pan_start_offset = QPointF()
        self._zoom_hid_gpu = False
        self._gizmo_enabled = False
        self._gizmo_transform = None
        self._gizmo_project_size = (1280, 720)
        self._gizmo_allow_move_scale = True
        self._gizmo_read_only = False
        self._gizmo_on_preview = None
        self._gizmo_on_commit = None
        self._gizmo_on_reset = None
        self._gizmo_drag_mode = None
        self._gizmo_drag_start_pos = None
        self._gizmo_drag_start_transform = None
        self._gizmo_drag_start_geom = None
        self._gizmo_live_transform = None
        self._gizmo_snap_guides = ()
        self._gizmo_hover_handle = None
        self._gizmo_hid_gpu = False
        self._fx_overlay_stack = None
        self._fx_overlay_live_stack = None
        self._fx_overlay_motion_keys = ()
        self._fx_overlay_project_size = (1280, 720)
        self._fx_overlay_drag_handle = None
        self._fx_overlay_on_preview = None
        self._fx_overlay_on_commit = None
        self._mask_overlay_mask = None
        self._mask_overlay_live = None
        self._mask_overlay_drag_role = None
        self._mask_overlay_drag_offset = None
        self._mask_overlay_on_commit = None
        self._beauty_face_boxes: tuple = ()
        self._beauty_face_click_cb = None
        self._canvas_items_controller = None
        self._portrait_safe_zone = False
        self._framing_guide_mode = 'off'
        self._exposure_assist_mode = 'off'
        self._assist_hid_gpu = False
        self._gpu_surface = None
        self._gpu_surface_enabled = False
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        locale_events.changed.connect(self.update)

    def set_canvas_items_controller(self, controller) -> None:
        self._canvas_items_controller = controller
        self.update()

    def enable_gpu_surface(self, enabled: bool = True) -> bool:
        """Enable or disable the zero-copy OpenGL 3.3 QOpenGLWidget monitor presentation surface."""
        self._gpu_surface_enabled = bool(enabled)
        if not self._gpu_surface_enabled:
            if self._gpu_surface is not None:
                self._gpu_surface.hide()
            self.update()
            return False
        if self._gpu_surface is None:
            try:
                from .gpu_monitor_widget import GpuMonitorSurface
                surf = GpuMonitorSurface(self)
                surf.setGeometry(self.rect())
                surf.lower()
                self._gpu_surface = surf
            except Exception:
                self._gpu_surface_enabled = False
                return False
        self._gpu_surface.setGeometry(self.rect())
        self._gpu_surface.lower()
        self._sync_gpu_surface()
        return True

    def _can_use_gpu_surface(self) -> bool:
        has_canvas_sel = False
        if self._canvas_items_controller is not None:
            has_sel_fn = getattr(self._canvas_items_controller, 'has_active_selection', None)
            if callable(has_sel_fn):
                has_canvas_sel = bool(has_sel_fn())
        return (
            self._gpu_surface_enabled
            and self._gpu_surface is not None
            and self.comparison_mode == 'off'
            and self._exposure_assist_mode == 'off'
            and self._color_pick_callback is None
            and self._gpu_overlay is None
            and not self._gizmo_visible()
            and not self._beauty_face_boxes
            and not has_canvas_sel
        )

    def submit_gpu_frame_graph(self, graph, frame: int) -> bool:
        """Present a 7-stage Full-GPU GpuFrameGraph directly on GpuMonitorSurface with ZERO readback."""
        if not self._can_use_gpu_surface() or graph is None or self.width() < 2 or self.height() < 2:
            return False
        gw = max(2, int(getattr(graph, 'width', 1280)))
        gh = max(2, int(getattr(graph, 'height', 720)))
        target = self._zoomed_target_rect(gw, gh, QRectF(self.rect()))
        w, h = float(max(1, self.width())), float(max(1, self.height()))
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pixel_ratio = (target.width() * dpr) / max(1.0, float(gw))
        self._gpu_surface.set_viewport_rect_norm(
            target.left() / w, target.top() / h, target.width() / w, target.height() / h,
            nearest=(pixel_ratio > 2.5),
        )
        self._gpu_surface.submit_frame_graph(graph)
        self._gpu_surface.setGeometry(self.rect())
        self._gpu_surface.lower()
        self._gpu_surface.show()
        self.proxy_frame = int(frame)
        self.proxy_is_live = True
        self.live_canvas = (gw, gh)
        return True

    def _sync_gpu_surface(self) -> None:
        if self._gpu_surface is None:
            return
        if not self._can_use_gpu_surface() or self.width() < 2 or self.height() < 2:
            self._gpu_surface.hide()
            return
        if self._gpu_surface.has_live_graph:
            gw, gh = getattr(self, 'live_canvas', None) or (1280, 720)
            target = self._zoomed_target_rect(gw, gh, QRectF(self.rect()))
            w, h = float(max(1, self.width())), float(max(1, self.height()))
            dpr = max(1.0, float(self.devicePixelRatioF()))
            pixel_ratio = (target.width() * dpr) / max(1.0, float(gw))
            self._gpu_surface.set_viewport_rect_norm(
                target.left() / w, target.top() / h, target.width() / w, target.height() / h,
                nearest=(pixel_ratio > 2.5),
            )
            self._gpu_surface.setGeometry(self.rect())
            self._gpu_surface.lower()
            self._gpu_surface.show()
            self._gpu_surface.update()
            return
        img = self.proxy_image if self.proxy_frame is not None else self.image
        if img.isNull():
            self._gpu_surface.hide()
            return
        target = self._zoomed_target_rect(img.width(), img.height(), QRectF(self.rect()))
        w, h = float(max(1, self.width())), float(max(1, self.height()))
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pixel_ratio = (target.width() * dpr) / max(1.0, float(img.width()))
        self._gpu_surface.set_viewport_rect_norm(
            target.left() / w, target.top() / h, target.width() / w, target.height() / h,
            nearest=(pixel_ratio > 2.5),
        )
        self._gpu_surface.submit_qimage(img)
        self._gpu_surface.setGeometry(self.rect())
        self._gpu_surface.lower()
        self._gpu_surface.show()

    def configure_fx_canvas_overlay(
        self,
        *,
        stack=None,
        motion_keyframes=(),
        project_size: tuple[int, int] = (1280, 720),
        on_preview=None,
        on_commit=None,
    ) -> None:
        """Bind active clip's spatial LiveFxStack handles and motion-path spline for direct canvas dragging."""
        self._fx_overlay_stack = stack
        self._fx_overlay_live_stack = None
        self._fx_overlay_drag_handle = None
        self._fx_overlay_motion_keys = tuple(motion_keyframes or ())
        self._fx_overlay_project_size = (max(1, int(project_size[0])), max(1, int(project_size[1])))
        self._fx_overlay_on_preview = on_preview
        self._fx_overlay_on_commit = on_commit
        self.update()

    def configure_mask_canvas_overlay(self, *, mask=None, on_commit=None) -> None:
        """Bind selected clip's active rectangle/ellipse ClipMask for direct canvas move/scale/rotate/feather."""
        self._mask_overlay_mask = mask
        self._mask_overlay_live = None
        self._mask_overlay_drag_role = None
        self._mask_overlay_drag_offset = None
        self._mask_overlay_on_commit = on_commit
        self.update()

    def set_portrait_safe_zone(self, enabled: bool) -> None:
        flag = bool(enabled)
        if self._portrait_safe_zone != flag:
            self._portrait_safe_zone = flag
            self.update()

    def set_framing_guide_mode(self, mode: str) -> None:
        mode = mode if mode in ('off', 'safe_margins', 'thirds', 'golden', 'cinema_239', 'social_916') else 'off'
        if self._framing_guide_mode != mode:
            self._framing_guide_mode = mode
            self.update()

    def exposure_assist_mode(self) -> str:
        return getattr(self, '_exposure_assist_mode', 'off')

    def set_exposure_assist_mode(self, mode: str) -> None:
        mode = mode if mode in ('off', 'false_color', 'zebra_70', 'zebra_95') else 'off'
        if self._exposure_assist_mode == mode:
            return
        self._exposure_assist_mode = mode
        if mode != 'off':
            if self._gpu_overlay is not None and self._gpu_overlay.isVisible():
                self._gpu_overlay.hide()
                self._assist_hid_gpu = True
        elif self._assist_hid_gpu and self._gpu_overlay is not None:
            if not self.is_zoomed() and not self.is_color_picking() and not self._gizmo_hid_gpu:
                self._gpu_overlay.show()
            self._assist_hid_gpu = False
        self.update()

    def _apply_exposure_assist(self, image: QImage) -> QImage:
        mode = getattr(self, '_exposure_assist_mode', 'off')
        if mode == 'off' or image.isNull():
            return image
        import numpy as np
        from .color_advanced import compute_false_color_rgb, compute_zebra_overlay_rgb
        rgb_img = image.convertToFormat(QImage.Format.Format_RGB888)
        h, w = rgb_img.height(), rgb_img.width()
        bpl = rgb_img.bytesPerLine()
        raw = np.frombuffer(rgb_img.constBits(), dtype=np.uint8, count=h * bpl).reshape(h, bpl)
        rgb = np.ascontiguousarray(raw[:, :w * 3].reshape(h, w, 3))
        if mode == 'false_color':
            out = compute_false_color_rgb(rgb)
        elif mode == 'zebra_70':
            out = compute_zebra_overlay_rgb(rgb, threshold_ire=0.70)
        else:
            out = compute_zebra_overlay_rgb(rgb, threshold_ire=0.95)
        out = np.ascontiguousarray(out)
        return QImage(out.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    def _paint_exposure_assist_badge(self, painter: QPainter, bounds: QRectF) -> None:
        mode = getattr(self, '_exposure_assist_mode', 'off')
        if mode == 'off' or bounds.width() < 120:
            return
        if mode == 'false_color':
            text = tr('False Color IRE · Purple <2 · Green 45 · Pink 58 Skin · Red >95')
        elif mode == 'zebra_70':
            text = tr('Exposure Zebra · ≥70% IRE (Skin Highlight)')
        else:
            text = tr('Exposure Zebra · ≥95% IRE (Highlight Clip)')
        pad = 8
        w = min(bounds.width() - 12, painter.fontMetrics().horizontalAdvance(text) + 2 * pad + 4)
        h = painter.fontMetrics().height() + 6
        rect = QRectF(bounds.left() + 6, bounds.bottom() - h - 6, w, h)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(14, 16, 24, 224))
        painter.setPen(QPen(QColor('#F59E0B' if mode != 'false_color' else '#A78BFA'), 1))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor('#F1F5F9'))
        painter.drawText(rect.adjusted(pad, 0, -pad, 0), Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()

    def _paint_framing_guides(self, painter: QPainter, r: QRectF) -> None:
        mode = getattr(self, '_framing_guide_mode', 'off')
        if mode == 'off' or r.width() < 24 or r.height() < 24:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if mode == 'safe_margins':
            # Broadcast Action Safe (90%) + Title Safe (80%) + Center Crosshair
            for inset, col in ((0.05, QColor(125, 211, 252, 165)), (0.10, QColor(251, 191, 36, 175))):
                dx, dy = r.width() * inset, r.height() * inset
                painter.setPen(QPen(col, 1.0, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(r.adjusted(dx, dy, -dx, -dy))
            cx, cy = r.center().x(), r.center().y()
            painter.setPen(QPen(QColor(255, 255, 255, 140), 1.0))
            painter.drawLine(QPointF(cx - 10, cy), QPointF(cx + 10, cy))
            painter.drawLine(QPointF(cx, cy - 10), QPointF(cx, cy + 10))
        elif mode == 'thirds':
            painter.setPen(QPen(QColor(255, 255, 255, 130), 1.0))
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                painter.drawLine(QPointF(r.left() + r.width() * frac, r.top()), QPointF(r.left() + r.width() * frac, r.bottom()))
                painter.drawLine(QPointF(r.left(), r.top() + r.height() * frac), QPointF(r.right(), r.top() + r.height() * frac))
        elif mode == 'golden':
            painter.setPen(QPen(QColor(246, 200, 110, 150), 1.0))
            for frac in (0.382, 0.618):
                painter.drawLine(QPointF(r.left() + r.width() * frac, r.top()), QPointF(r.left() + r.width() * frac, r.bottom()))
                painter.drawLine(QPointF(r.left(), r.top() + r.height() * frac), QPointF(r.right(), r.top() + r.height() * frac))
        elif mode == 'cinema_239':
            # 2.39:1 Anamorphic cinema letterbox guide matte
            target_h = r.width() / 2.39
            if target_h < r.height():
                bar = (r.height() - target_h) * 0.5
                painter.fillRect(QRectF(r.left(), r.top(), r.width(), bar), QColor(0, 0, 0, 145))
                painter.fillRect(QRectF(r.left(), r.bottom() - bar, r.width(), bar), QColor(0, 0, 0, 145))
                painter.setPen(QPen(QColor(185, 158, 255, 175), 1.0))
                painter.drawLine(QPointF(r.left(), r.top() + bar), QPointF(r.right(), r.top() + bar))
                painter.drawLine(QPointF(r.left(), r.bottom() - bar), QPointF(r.right(), r.bottom() - bar))
        elif mode == 'social_916':
            # 9:16 vertical short-form UI safe zone (top header, right icons, bottom caption zone)
            painter.fillRect(QRectF(r.left(), r.top(), r.width(), r.height() * 0.12), QColor(239, 68, 68, 55))
            painter.fillRect(QRectF(r.right() - r.width() * 0.16, r.top() + r.height() * 0.45, r.width() * 0.16, r.height() * 0.35), QColor(239, 68, 68, 55))
            painter.fillRect(QRectF(r.left(), r.bottom() - r.height() * 0.22, r.width(), r.height() * 0.22), QColor(239, 68, 68, 65))
            painter.setPen(QPen(QColor(52, 211, 153, 190), 1.2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(r.left() + r.width() * 0.05, r.top() + r.height() * 0.12, r.width() * 0.79, r.height() * 0.66))
        painter.restore()

    def is_zoomed(self) -> bool:
        return self._view_zoom_mode != 'fit'

    def view_zoom(self) -> float:
        return 1.0 if self._view_zoom_mode == 'fit' else float(self._view_zoom)

    def _displayed_source_size(self) -> tuple[int, int]:
        if self.proxy_frame is not None and not self.proxy_image.isNull():
            return max(1, self.proxy_image.width()), max(1, self.proxy_image.height())
        if not self.image.isNull():
            return max(1, self.image.width()), max(1, self.image.height())
        pw, ph = self._gizmo_project_size
        return max(1, pw), max(1, ph)

    def _clamp_pan(self, pan: QPointF, base: QRectF, zoom: float, bounds: QRectF) -> QPointF:
        if base.isEmpty() or bounds.isEmpty():
            return QPointF(0.0, 0.0)
        w, h = base.width() * zoom, base.height() * zoom
        max_dx = max(0.0, (w - bounds.width()) * 0.5 + min(48.0, w * 0.25))
        max_dy = max(0.0, (h - bounds.height()) * 0.5 + min(48.0, h * 0.25))
        if w <= bounds.width():
            max_dx = min(max_dx, bounds.width() * 0.35)
        if h <= bounds.height():
            max_dy = min(max_dy, bounds.height() * 0.35)
        return QPointF(
            max(-max_dx, min(max_dx, float(pan.x()))),
            max(-max_dy, min(max_dy, float(pan.y()))),
        )

    def _zoomed_target_rect(self, img_w: int, img_h: int, bounds: QRectF) -> QRectF:
        base = fitted_rect(img_w, img_h, bounds)
        if base.isEmpty():
            return base
        if self._view_zoom_mode == 'fit':
            return base
        z = max(0.25, min(8.0, float(self._view_zoom)))
        pan = self._clamp_pan(self._view_pan, base, z, bounds)
        w, h = base.width() * z, base.height() * z
        cx = bounds.center().x() + pan.x()
        cy = bounds.center().y() + pan.y()
        return QRectF(cx - w * 0.5, cy - h * 0.5, w, h)

    def _sync_zoom_gpu_visibility(self):
        if self._view_zoom_mode != 'fit':
            if self._gpu_overlay is not None and self._gpu_overlay.isVisible():
                self._gpu_overlay.hide()
                self._zoom_hid_gpu = True
        else:
            if (self._zoom_hid_gpu and self._gpu_overlay is not None
                    and not self.is_color_picking() and not self._gizmo_visible()):
                self._gpu_overlay.show()
            self._zoom_hid_gpu = False

    def reset_view_zoom(self):
        changed = (self._view_zoom_mode != 'fit' or self._view_zoom != 1.0 or not self._view_pan.isNull())
        self._view_zoom_mode = 'fit'
        self._view_zoom = 1.0
        self._view_pan = QPointF(0.0, 0.0)
        self._pan_dragging = False
        self._sync_zoom_gpu_visibility()
        if changed:
            self.zoomChanged.emit('fit', 1.0)
        self.update()

    def set_view_zoom(self, value: float | str, anchor: QPointF | None = None):
        if value == 'fit':
            self.reset_view_zoom()
            return
        bounds = QRectF(self.rect())
        img_w, img_h = self._displayed_source_size()
        base = fitted_rect(img_w, img_h, bounds)
        if value == '1:1':
            if base.width() > 1.0:
                dpr = max(1.0, float(self.devicePixelRatioF()))
                factor = (float(img_w) / dpr) / base.width()
            else:
                factor = 1.0
        else:
            factor = float(value)
        factor = max(0.25, min(8.0, factor))
        if anchor is not None and not base.isEmpty():
            old_rect = self._zoomed_target_rect(img_w, img_h, bounds)
            if old_rect.width() > 1.0 and old_rect.height() > 1.0:
                nx = (anchor.x() - old_rect.left()) / old_rect.width()
                ny = (anchor.y() - old_rect.top()) / old_rect.height()
                new_w, new_h = base.width() * factor, base.height() * factor
                new_cx = anchor.x() - (nx - 0.5) * new_w
                new_cy = anchor.y() - (ny - 0.5) * new_h
                self._view_pan = self._clamp_pan(
                    QPointF(new_cx - bounds.center().x(), new_cy - bounds.center().y()),
                    base, factor, bounds,
                )
        else:
            self._view_pan = self._clamp_pan(self._view_pan, base, factor, bounds)
        self._view_zoom_mode = 'manual'
        self._view_zoom = round(factor, 4)
        self._sync_zoom_gpu_visibility()
        self.zoomChanged.emit('manual', self._view_zoom)
        self.update()

    def step_view_zoom(self, direction: int, anchor: QPointF | None = None):
        cur = self.view_zoom()
        if direction > 0:
            nxt = next((s for s in self._ZOOM_STEPS if s > cur + 0.02), self._ZOOM_STEPS[-1])
            self.set_view_zoom(nxt, anchor=anchor)
        elif direction < 0:
            prevs = [s for s in self._ZOOM_STEPS if s < cur - 0.02]
            nxt = prevs[-1] if prevs else self._ZOOM_STEPS[0]
            if abs(nxt - 1.0) < 0.01 and self._view_zoom_mode == 'manual' and cur > 1.0:
                self.reset_view_zoom()
            else:
                self.set_view_zoom(nxt, anchor=anchor)

    def set_beauty_face_boxes(self, boxes, on_click=None) -> None:
        """Display studio corner-bracket face detection boxes over the viewer (overlay only)."""
        self._beauty_face_boxes = tuple(boxes or ())
        self._beauty_face_click_cb = on_click
        self.update()

    def clear_beauty_face_boxes(self) -> None:
        if self._beauty_face_boxes or self._beauty_face_click_cb is not None:
            self._beauty_face_boxes = ()
            self._beauty_face_click_cb = None
            self.update()

    def _paint_beauty_face_boxes(self, painter: QPainter, image_rect: QRectF) -> None:
        if not self._beauty_face_boxes or image_rect.width() < 16 or image_rect.height() < 16:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        multi = len(self._beauty_face_boxes) > 1
        for face_idx, nx, ny, nw, nh, selected in self._beauty_face_boxes:
            x = image_rect.left() + nx * image_rect.width()
            y = image_rect.top() + ny * image_rect.height()
            w = max(14.0, nw * image_rect.width())
            h = max(14.0, nh * image_rect.height())
            arm = max(8.0, min(22.0, min(w, h) * 0.24))
            color = QColor('#a98bff') if selected else QColor(148, 134, 194, 175)
            pen = QPen(color, 2.2 if selected else 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # Four crisp studio corner brackets [ ]
            # Top-left
            painter.drawLine(QPointF(x, y + arm), QPointF(x, y))
            painter.drawLine(QPointF(x, y), QPointF(x + arm, y))
            # Top-right
            painter.drawLine(QPointF(x + w - arm, y), QPointF(x + w, y))
            painter.drawLine(QPointF(x + w, y), QPointF(x + w, y + arm))
            # Bottom-left
            painter.drawLine(QPointF(x, y + h - arm), QPointF(x, y + h))
            painter.drawLine(QPointF(x, y + h), QPointF(x + arm, y + h))
            # Bottom-right
            painter.drawLine(QPointF(x + w - arm, y + h), QPointF(x + w, y + h))
            painter.drawLine(QPointF(x + w, y + h - arm), QPointF(x + w, y + h))
            if multi:
                badge = QRectF(x, max(image_rect.top() + 2, y - 18), 22, 16)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(22, 18, 38, 215))
                painter.drawRoundedRect(badge, 4, 4)
                painter.setPen(color)
                fnt = painter.font()
                fnt.setPixelSize(10)
                fnt.setBold(True)
                painter.setFont(fnt)
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, f'#{face_idx + 1}')
        painter.restore()

    def _active_gizmo_rect(self) -> QRectF:
        bounds = QRectF(self.rect())
        if self.proxy_frame is not None and not self.proxy_image.isNull():
            return self._zoomed_target_rect(self.proxy_image.width(), self.proxy_image.height(), bounds)
        if not self.image.isNull():
            _, current_bounds = self.comparison_rects()
            return self._zoomed_target_rect(self.image.width(), self.image.height(), current_bounds)
        pw, ph = self._gizmo_project_size
        return self._zoomed_target_rect(max(1, pw), max(1, ph), bounds)

    def _gizmo_visible(self) -> bool:
        comparing = self.reference is not None and self.comparison_mode != 'off'
        return (self._gizmo_enabled and self._gizmo_transform is not None
                and not self.is_color_picking() and not comparing)

    def _gizmo_geometry(self):
        if not self._gizmo_visible():
            return None
        from .ui_canvas_gizmo import compute_gizmo_geometry
        tr_val = self._gizmo_live_transform or self._gizmo_transform
        target = self._active_gizmo_rect()
        if target.width() <= 4 or target.height() <= 4:
            return None
        return compute_gizmo_geometry(tr_val, target, *self._gizmo_project_size)

    def configure_transform_gizmo(
        self,
        *,
        enabled: bool,
        transform=None,
        project_size: tuple[int, int] = (1280, 720),
        allow_move_scale: bool = True,
        read_only: bool = False,
        on_preview=None,
        on_commit=None,
        on_reset=None,
    ):
        """Enable or update the interactive on-canvas clip transform overlay."""
        self.cancel_gizmo_drag(notify=False)
        self._gizmo_enabled = bool(enabled)
        self._gizmo_transform = transform
        self._gizmo_project_size = (max(1, int(project_size[0])), max(1, int(project_size[1])))
        self._gizmo_allow_move_scale = bool(allow_move_scale)
        self._gizmo_read_only = bool(read_only)
        self._gizmo_on_preview = on_preview
        self._gizmo_on_commit = on_commit
        self._gizmo_on_reset = on_reset
        self._gizmo_hover_handle = None
        if self._gizmo_visible():
            if self._gpu_overlay is not None and self._gpu_overlay.isVisible():
                self._gpu_overlay.hide()
                self._gizmo_hid_gpu = True
        else:
            if self._gizmo_hid_gpu and self._gpu_overlay is not None and not self.is_color_picking():
                self._gpu_overlay.show()
            self._gizmo_hid_gpu = False
            if not self.is_color_picking():
                self.unsetCursor()
        self.update()

    def cancel_gizmo_drag(self, *, notify: bool = True):
        if self._gizmo_drag_mode is None:
            return
        prior = self._gizmo_drag_start_transform
        on_preview = self._gizmo_on_preview
        self._gizmo_drag_mode = None
        self._gizmo_drag_start_pos = None
        self._gizmo_drag_start_transform = None
        self._gizmo_drag_start_geom = None
        self._gizmo_live_transform = None
        self._gizmo_snap_guides = ()
        if not self.is_color_picking():
            self.unsetCursor()
        if notify and prior is not None and callable(on_preview):
            on_preview(prior)
        self.update()

    @staticmethod
    def _cursor_for_gizmo_handle(handle: str | None, *, dragging: bool = False):
        if handle == 'move':
            return Qt.CursorShape.ClosedHandCursor if dragging else Qt.CursorShape.SizeAllCursor
        if handle in ('scale_tl', 'scale_br'):
            return Qt.CursorShape.SizeFDiagCursor
        if handle in ('scale_tr', 'scale_bl'):
            return Qt.CursorShape.SizeBDiagCursor
        if handle == 'rotate':
            return Qt.CursorShape.ClosedHandCursor if dragging else Qt.CursorShape.OpenHandCursor
        return None

    def _record_painted_pick_source(self, image, bounds, reference_edge=None):
        if self.is_color_picking():
            self._painted_pick_source = (QImage(image), bounds, self.size(), reference_edge)

    def is_color_picking(self) -> bool:
        return self._color_pick_callback is not None

    def start_color_pick(self, callback):
        """Enter one-shot eyedropper mode to sample an exact RGB hex color from the displayed frame."""
        self.cancel_color_pick()
        self._color_pick_callback = callback
        if self._gpu_overlay is not None and self._gpu_overlay.isVisible():
            self._gpu_overlay.hide()
            self._color_pick_hid_gpu = True
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        # Paint the CPU frame after hiding the GPU overlay, before accepting
        # a click. Subsequent decoded frames only queue an update.
        self.repaint()

    def cancel_color_pick(self):
        if self._color_pick_callback is None:
            return
        self._color_pick_callback = None
        self._painted_pick_source = None
        self.unsetCursor()
        if self._color_pick_hid_gpu and self._gpu_overlay is not None:
            self._gpu_overlay.show()
        self._color_pick_hid_gpu = False
        self.update()

    def sample_color_at(self, pos) -> str | None:
        # A queued frame can arrive between painting and an input event.
        # Sample what was actually painted, not the latest decoded buffer.
        if self._painted_pick_source is None:
            return None
        image, bounds, size, reference_edge = self._painted_pick_source
        if size != self.size() or image.isNull():
            return None
        # The wipe's left side is a reference, not the current clip. Reject
        # that area without rescaling the current picture's coordinates.
        if reference_edge is not None and pos.x() <= reference_edge:
            return None
        target = self._zoomed_target_rect(image.width(), image.height(), bounds)
        if not target.contains(pos.x(), pos.y()) or target.width() <= 0 or target.height() <= 0:
            return None
        px = min(image.width() - 1, max(0, int((pos.x() - target.left()) * image.width() / target.width())))
        py = min(image.height() - 1, max(0, int((pos.y() - target.top()) * image.height() / target.height())))
        color = image.pixelColor(px, py)
        return color.name().lower() if color.isValid() else None

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        cur = self.view_zoom()
        factor = cur * (1.2 if delta > 0 else (1.0 / 1.2))
        if delta < 0 and self._view_zoom_mode == 'manual' and cur > 1.0 and factor <= 1.03:
            self.reset_view_zoom()
        else:
            self.set_view_zoom(factor, anchor=event.position())
        event.accept()

    def mousePressEvent(self, event):
        if self._color_pick_callback is not None:
            if event.button() == Qt.MouseButton.RightButton:
                self.cancel_color_pick()
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                sampled = self.sample_color_at(event.position())
                callback = self._color_pick_callback
                self.cancel_color_pick()
                if sampled is not None:
                    callback(sampled)
                event.accept()
                return
        if event.button() == Qt.MouseButton.MiddleButton and self.is_zoomed():
            self._pan_dragging = True
            self._pan_start_pos = event.position()
            self._pan_start_offset = QPointF(self._view_pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self._gizmo_visible() and not self._gizmo_read_only:
            if event.button() == Qt.MouseButton.RightButton and self._gizmo_drag_mode is not None:
                self.cancel_gizmo_drag(notify=True)
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                geom = self._gizmo_geometry()
                if geom is not None:
                    from .ui_canvas_gizmo import hit_test_gizmo
                    handle = hit_test_gizmo(
                        event.position(), geom,
                        allow_move_scale=self._gizmo_allow_move_scale,
                        allow_rotate=True,
                    )
                    if handle is not None:
                        self._gizmo_drag_mode = handle
                        self._gizmo_drag_start_pos = event.position()
                        self._gizmo_drag_start_transform = self._gizmo_transform
                        self._gizmo_drag_start_geom = geom
                        self._gizmo_live_transform = self._gizmo_transform
                        self._gizmo_snap_guides = ()
                        cur = self._cursor_for_gizmo_handle(handle, dragging=True)
                        if cur is not None:
                            self.setCursor(cur)
                        self.setFocus(Qt.FocusReason.MouseFocusReason)
                        self.update()
                        event.accept()
                        return
        comparing = self.reference is not None and self.comparison_mode != 'off'
        if (event.button() == Qt.MouseButton.LeftButton and not comparing
                and self._fx_overlay_stack is not None and self._fx_overlay_stack.has_active_nodes()):
            img_rect = self._active_gizmo_rect()
            from .ui_fx_canvas_overlay import hit_test_fx_canvas_handle
            fx_h = hit_test_fx_canvas_handle(event.position(), self._fx_overlay_stack, img_rect)
            if fx_h is not None:
                self._fx_overlay_drag_handle = fx_h
                self._fx_overlay_live_stack = self._fx_overlay_stack
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                self.update()
                event.accept()
                return
        if (event.button() == Qt.MouseButton.LeftButton and not comparing
                and self._mask_overlay_mask is not None):
            from .ui_mask_canvas_overlay import hit_test_mask_handle, mask_is_canvas_editable
            if mask_is_canvas_editable(self._mask_overlay_mask):
                img_rect = self._active_gizmo_rect()
                mh = hit_test_mask_handle(event.position(), self._mask_overlay_mask, img_rect)
                if mh is not None:
                    self._mask_overlay_drag_role = mh.role
                    self._mask_overlay_live = self._mask_overlay_mask
                    self._mask_overlay_drag_offset = (
                        QPointF(event.position().x() - mh.pos.x(), event.position().y() - mh.pos.y())
                        if mh.role == 'move' else QPointF(0.0, 0.0)
                    )
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
                    self.setFocus(Qt.FocusReason.MouseFocusReason)
                    self.update()
                    event.accept()
                    return
        if self._canvas_items_controller is not None and not comparing:
            img_rect = self._active_gizmo_rect()
            if self._canvas_items_controller.handle_press(event, img_rect):
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                self.update()
                event.accept()
                return
        if (event.button() == Qt.MouseButton.LeftButton and self._beauty_face_boxes
                and callable(self._beauty_face_click_cb) and not self.is_color_picking()):
            img_rect = self._active_gizmo_rect()
            if img_rect.width() > 8 and img_rect.height() > 8:
                pos = event.position()
                for face_idx, nx, ny, nw, nh, _sel in self._beauty_face_boxes:
                    box = QRectF(
                        img_rect.left() + nx * img_rect.width(),
                        img_rect.top() + ny * img_rect.height(),
                        nw * img_rect.width(),
                        nh * img_rect.height(),
                    ).adjusted(-6, -6, 6, 6)
                    if box.contains(pos):
                        self._beauty_face_click_cb(int(face_idx))
                        event.accept()
                        return
        if event.button() == Qt.MouseButton.LeftButton and self.is_zoomed():
            self._pan_dragging = True
            self._pan_start_pos = event.position()
            self._pan_start_offset = QPointF(self._view_pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan_dragging:
            bounds = QRectF(self.rect())
            img_w, img_h = self._displayed_source_size()
            base = fitted_rect(img_w, img_h, bounds)
            delta = event.position() - self._pan_start_pos
            self._view_pan = self._clamp_pan(self._pan_start_offset + delta, base, self._view_zoom, bounds)
            self.update()
            event.accept()
            return
        if self._gizmo_drag_mode is not None and self._gizmo_drag_start_geom is not None:
            from .ui_canvas_gizmo import compute_drag_transform
            mods = event.modifiers()
            res = compute_drag_transform(
                self._gizmo_drag_mode,
                self._gizmo_drag_start_transform,
                self._gizmo_drag_start_pos,
                event.position(),
                self._gizmo_drag_start_geom,
                snap_enabled=not bool(mods & Qt.KeyboardModifier.AltModifier),
                step_lock=bool(mods & Qt.KeyboardModifier.ShiftModifier),
            )
            self._gizmo_live_transform = res.transform
            self._gizmo_snap_guides = res.snap_guides
            if callable(self._gizmo_on_preview):
                self._gizmo_on_preview(res.transform)
            self.update()
            event.accept()
            return
        comparing = self.reference is not None and self.comparison_mode != 'off'
        if self._fx_overlay_drag_handle is not None and self._fx_overlay_stack is not None:
            from .ui_fx_canvas_overlay import apply_fx_handle_drag
            img_rect = self._active_gizmo_rect()
            updated = apply_fx_handle_drag(self._fx_overlay_live_stack or self._fx_overlay_stack, self._fx_overlay_drag_handle, event.position(), img_rect)
            self._fx_overlay_live_stack = updated
            if callable(self._fx_overlay_on_preview):
                self._fx_overlay_on_preview(updated)
            self.update()
            event.accept()
            return
        if self._mask_overlay_drag_role is not None and self._mask_overlay_mask is not None:
            from .ui_mask_canvas_overlay import apply_mask_handle_drag
            img_rect = self._active_gizmo_rect()
            updated = apply_mask_handle_drag(
                self._mask_overlay_live or self._mask_overlay_mask,
                self._mask_overlay_drag_role,
                event.position(),
                img_rect,
                drag_offset=self._mask_overlay_drag_offset,
            )
            self._mask_overlay_live = updated
            self.update()
            event.accept()
            return
        if self._canvas_items_controller is not None and not comparing and not self.is_color_picking():
            img_rect = self._active_gizmo_rect()
            if self._canvas_items_controller.handle_move(event, img_rect):
                self.update()
                event.accept()
                return
        if self._gizmo_visible() and not self._gizmo_read_only:
            geom = self._gizmo_geometry()
            if geom is not None:
                from .ui_canvas_gizmo import hit_test_gizmo
                handle = hit_test_gizmo(
                    event.position(), geom,
                    allow_move_scale=self._gizmo_allow_move_scale,
                    allow_rotate=True,
                )
                if handle != self._gizmo_hover_handle:
                    self._gizmo_hover_handle = handle
                    cur = self._cursor_for_gizmo_handle(handle, dragging=False)
                    if cur is not None:
                        self.setCursor(cur)
                    elif self.is_zoomed():
                        self.setCursor(Qt.CursorShape.OpenHandCursor)
                    else:
                        self.unsetCursor()
                    self.update()
        elif self.is_zoomed() and not self.is_color_picking():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan_dragging and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._pan_dragging = False
            if self.is_zoomed() and not self.is_color_picking():
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            elif not self.is_color_picking():
                self.unsetCursor()
            event.accept()
            return
        if self._fx_overlay_drag_handle is not None and event.button() == Qt.MouseButton.LeftButton:
            live_stk = self._fx_overlay_live_stack
            orig_stk = self._fx_overlay_stack
            on_commit = self._fx_overlay_on_commit
            self._fx_overlay_drag_handle = None
            self._fx_overlay_live_stack = None
            if not self.is_color_picking():
                self.unsetCursor()
            if live_stk is not None and live_stk != orig_stk and callable(on_commit):
                on_commit(live_stk)
            self.update()
            event.accept()
            return
        if self._mask_overlay_drag_role is not None and event.button() == Qt.MouseButton.LeftButton:
            live_m = self._mask_overlay_live
            orig_m = self._mask_overlay_mask
            on_commit = self._mask_overlay_on_commit
            self._mask_overlay_drag_role = None
            self._mask_overlay_live = None
            self._mask_overlay_drag_offset = None
            if not self.is_color_picking():
                self.unsetCursor()
            if live_m is not None and live_m != orig_m and callable(on_commit):
                on_commit(live_m)
            self.update()
            event.accept()
            return
        if self._canvas_items_controller is not None and self._canvas_items_controller.is_dragging():
            img_rect = self._active_gizmo_rect()
            if self._canvas_items_controller.handle_release(event, img_rect):
                self.update()
                event.accept()
                return
        if self._gizmo_drag_mode is not None and event.button() == Qt.MouseButton.LeftButton:
            live = self._gizmo_live_transform
            start = self._gizmo_drag_start_transform
            on_commit = self._gizmo_on_commit
            self._gizmo_drag_mode = None
            self._gizmo_drag_start_pos = None
            self._gizmo_drag_start_transform = None
            self._gizmo_drag_start_geom = None
            self._gizmo_live_transform = None
            self._gizmo_snap_guides = ()
            cur = self._cursor_for_gizmo_handle(self._gizmo_hover_handle, dragging=False)
            if cur is not None:
                self.setCursor(cur)
            else:
                self.unsetCursor()
            if live is not None and start is not None and live != start:
                self._gizmo_transform = live
                if callable(on_commit):
                    on_commit(live)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if (self._canvas_items_controller is not None
                and event.button() == Qt.MouseButton.LeftButton):
            target = self._active_gizmo_rect()
            if target is not None and not target.isEmpty() and self._canvas_items_controller.handle_double_click(event, target):
                self.update()
                event.accept()
                return
        if (self._gizmo_visible() and not self._gizmo_read_only
                and event.button() == Qt.MouseButton.LeftButton and callable(self._gizmo_on_reset)):
            geom = self._gizmo_geometry()
            if geom is not None:
                from .ui_canvas_gizmo import hit_test_gizmo
                if hit_test_gizmo(event.position(), geom, allow_move_scale=True, allow_rotate=True) is not None:
                    self.cancel_gizmo_drag(notify=False)
                    self._gizmo_on_reset()
                    event.accept()
                    return
        if event.button() == Qt.MouseButton.LeftButton and self.is_zoomed():
            self.reset_view_zoom()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if self._color_pick_callback is not None and event.key() == Qt.Key.Key_Escape:
            self.cancel_color_pick()
            event.accept()
            return
        if self._canvas_items_controller is not None and self._canvas_items_controller.is_dragging() and event.key() == Qt.Key.Key_Escape:
            self._canvas_items_controller.cancel_drag()
            self.update()
            event.accept()
            return
        if self._gizmo_drag_mode is not None and event.key() == Qt.Key.Key_Escape:
            self.cancel_gizmo_drag(notify=True)
            event.accept()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._gpu_overlay is not None:
            self._gpu_overlay.setGeometry(self.rect())
        if self._gpu_surface is not None:
            self._gpu_surface.setGeometry(self.rect())
            self._sync_gpu_surface()

    def sizeHint(self):
        return QSize(640, 280)

    def videoSink(self):
        return self._sink

    def set_frame(self, frame, provenance=None):
        try:
            self.set_image(preview_frame_image(frame) if frame.isValid() else QImage(), provenance)
        except (PreviewColorError, MemoryError) as error:
            self.clear_current()
            self.color_error = str(error)
            self.setToolTip(tr('Preview color unavailable. Unsupported format or color metadata; no guessed conversion is displayed.'))

    def set_image(self, image, provenance=None):
        self.image = image
        self.color_error = None
        self.frame_provenance = provenance if not image.isNull() else None
        self.frameChanged.emit(self.proxy_image if self.proxy_frame is not None else self.image)
        self._sync_gpu_surface()
        self.update()

    def clear_current(self):
        self.set_image(QImage())

    def set_proxy(self, image, frame, *, rendered=False, crisp=False, live=False):
        self.proxy_image, self.proxy_frame = image, frame
        self.proxy_is_rendered = bool(rendered)
        self.proxy_is_live = bool(live)
        self.proxy_is_crisp = bool(crisp)
        # Emit null too, so a cleared proxy cannot leave the last scope trace.
        self.frameChanged.emit(self.proxy_image if frame is not None else self.image)
        self._sync_gpu_surface()
        self.update()

    def clear_proxy(self):
        if self._gpu_surface is not None:
            self._gpu_surface.clear_frame_graph()
        if self.proxy_frame is not None:
            self.set_proxy(QImage(), None, rendered=False, crisp=False)

    def set_comparison_mode(self, mode):
        if mode not in ('off', 'side_by_side', 'wipe'):
            raise ValueError('Unknown reference comparison mode.')
        self.comparison_mode = mode
        self.update()

    def set_wipe_position(self, value):
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Wipe position must be between zero and one.')
        self.wipe_position = value
        self.update()

    def comparison_rects(self):
        bounds = QRectF(self.rect())
        if self.reference is not None and self.comparison_mode == 'side_by_side':
            gap = 4.
            width = max(0., (bounds.width() - gap) / 2)
            return (QRectF(0, 0, width, bounds.height()),
                    QRectF(width + gap, 0, width, bounds.height()))
        return bounds, bounds

    def _draw_image(self, painter, image, bounds, *, apply_assist: bool = True):
        if not image.isNull():
            draw_img = self._apply_exposure_assist(image) if apply_assist else image
            target = self._zoomed_target_rect(draw_img.width(), draw_img.height(), bounds)
            painter.save()
            # Preserve an outer comparison clip. QPainter's setClipRect call
            # can replace the active widget clip on the Windows raster engine,
            # which would let the reference image cover the current half of a
            # wipe comparison.
            clip = (painter.clipBoundingRect().intersected(bounds)
                    if painter.hasClipping() else bounds)
            painter.setClipRect(clip)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            pixel_ratio = (target.width() * dpr) / max(1.0, float(draw_img.width()))
            # Smooth high-quality resampling for crisp downscaling & normal zoom;
            # crisp native pixel edges when pixel-peeping past 2.5x native pixels.
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, pixel_ratio <= 2.5)
            painter.drawImage(target, draw_img)
            # Composition guide shown only while on-canvas transform gizmo is active
            if self._gizmo_visible() and target.width() >= 90 and target.height() >= 60:
                painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
                for step in (1 / 3, 2 / 3):
                    gx = target.left() + target.width() * step
                    gy = target.top() + target.height() * step
                    painter.drawLine(round(gx), round(target.top()), round(gx), round(target.bottom()))
                    painter.drawLine(round(target.left()), round(gy), round(target.right()), round(gy))
            # Subtle 9:16 social-video safe-area margin guide in Portrait editing mode
            if self._portrait_safe_zone and target.width() >= 60 and target.height() >= 90:
                safe = target.adjusted(
                    target.width() * 0.06,
                    target.height() * 0.09,
                    -target.width() * 0.06,
                    -target.height() * 0.16,
                )
                painter.setPen(QPen(QColor(220, 224, 240, 88), 1.0, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(safe)
            painter.restore()
            return target
        return QRectF()

    def _draw_zoom_pill(self, painter, bounds):
        if not self.is_zoomed() or bounds.width() < 80:
            return
        pct = int(round(self.view_zoom() * 100.0))
        text = tr('{pct}% · Drag pan · Double-click fit', pct=pct)
        pad = 8
        w = min(bounds.width() - 12, painter.fontMetrics().horizontalAdvance(text) + 2 * pad + 4)
        h = painter.fontMetrics().height() + 6
        rect = QRectF(bounds.right() - w - 6, bounds.bottom() - h - 6, w, h)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(18, 16, 30, 218))
        painter.setPen(QPen(QColor('#7d63d9'), 1))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor('#e9e4ff'))
        painter.drawText(rect.adjusted(pad, 0, -pad, 0), Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _label(self, painter, bounds, text, *, right=False):
        if bounds.width() < 20:
            return
        padding = 7
        max_width = bounds.width() - 8
        # Wipe mode uses one full-width bounds for both labels. Give each
        # label its own half so the badges remain separate at narrow widths.
        if bounds.width() > 220:
            max_width = min(max_width, (bounds.width() - 16) / 2)
        width = min(max_width, painter.fontMetrics().horizontalAdvance(str(text)) + 2 * padding + 4)
        height = painter.fontMetrics().height() + 6
        x = bounds.right() - width - 4 if right else bounds.left() + 4
        rect = QRectF(x, bounds.top() + 4, width, height)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(13, 15, 21, 215))
        painter.setPen(QPen(QColor('#272D3D'), 1))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor('#E2E5F0'))
        full_text = str(text)
        painter.drawText(rect.adjusted(padding, 0, -padding, 0), Qt.AlignmentFlag.AlignVCenter, full_text)
        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        # Pure obsidian studio backing; preserve #0d1117 during reference comparison.
        backing = QColor('#0d1117' if self.reference is not None else '#07080B')
        painter.fillRect(self.rect(), backing)
        if self.proxy_frame is not None:
            bounds = QRectF(self.rect())
            self._record_painted_pick_source(self.proxy_image, bounds)
            target = QRectF()
            if self._gizmo_drag_mode is not None and self._gizmo_live_transform is not None and not self.proxy_image.isNull():
                from .ui_canvas_gizmo import paint_live_transformed_frame
                target = self._zoomed_target_rect(self.proxy_image.width(), self.proxy_image.height(), bounds)
                painter.save()
                painter.setClipRect(bounds)
                paint_live_transformed_frame(
                    painter, self.proxy_image, target,
                    self._gizmo_drag_start_transform, self._gizmo_live_transform,
                    *self._gizmo_project_size,
                )
                painter.restore()
            else:
                target = self._draw_image(painter, self.proxy_image, bounds)
            if self._canvas_items_controller is not None and not target.isEmpty():
                painter.save()
                painter.setClipRect(bounds)
                self._canvas_items_controller.paint(painter, target, draw_content=not self.proxy_is_rendered)
                painter.restore()
            if self._gizmo_visible():
                self._paint_gizmo_overlay(painter)
            if self._beauty_face_boxes and not target.isEmpty():
                painter.save()
                painter.setClipRect(bounds)
                self._paint_beauty_face_boxes(painter, target)
                painter.restore()
            if self.proxy_is_live:
                size = self.proxy_image.width(),self.proxy_image.height()
                canvas = getattr(self,'live_canvas',None) or size
                label = ('GPU preview · {w}×{h} · f{frame}' if canvas==size else
                         'GPU canvas · {w}×{h} · fit · f{frame}')
                self._label(painter, bounds, tr(label,w=canvas[0],h=canvas[1],frame=self.proxy_frame))
            self._draw_zoom_pill(painter, bounds)
            self._paint_exposure_assist_badge(painter, bounds)
            if self._color_pick_callback is not None:
                self._draw_pick_banner(painter, bounds)
            painter.setPen(QPen(QColor('#1E222E'), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
            return
        reference_bounds, current_bounds = self.comparison_rects()
        comparing = self.reference is not None and self.comparison_mode != 'off'
        edge = (current_bounds.left() + current_bounds.width() * self.wipe_position
                if comparing and self.comparison_mode == 'wipe' else None)
        self._record_painted_pick_source(self.image, current_bounds, reference_edge=edge)
        cur_target = QRectF()
        if comparing and self.comparison_mode == 'side_by_side':
            self._draw_image(painter, self.reference._paint_image(), reference_bounds, apply_assist=False)
            cur_target = self._draw_image(painter, self.image, current_bounds)
        elif edge is not None:
            cur_target = self._draw_image(painter, self.image, current_bounds)
            painter.save()
            painter.setClipRect(QRectF(current_bounds.left(), current_bounds.top(),
                                      current_bounds.width() * self.wipe_position, current_bounds.height()))
            # Fill first: portrait/landscape differences must not expose current
            # pixels in the reference's letterbox region.
            painter.fillRect(current_bounds, backing)
            self._draw_image(painter, self.reference._paint_image(), reference_bounds, apply_assist=False)
            painter.restore()
            painter.setPen(QPen(QColor('#a486ff'), 2))
            painter.drawLine(round(edge), 0, round(edge), self.height())
        else:
            if self._gizmo_drag_mode is not None and self._gizmo_live_transform is not None and not self.image.isNull():
                from .ui_canvas_gizmo import paint_live_transformed_frame
                cur_target = self._zoomed_target_rect(self.image.width(), self.image.height(), current_bounds)
                painter.save()
                painter.setClipRect(current_bounds)
                paint_live_transformed_frame(
                    painter, self.image, cur_target,
                    self._gizmo_drag_start_transform, self._gizmo_live_transform,
                    *self._gizmo_project_size,
                )
                painter.restore()
            else:
                cur_target = self._draw_image(painter, self.image, current_bounds)
        if self._canvas_items_controller is not None and not comparing:
            overlay_target = cur_target if not cur_target.isEmpty() else self._active_gizmo_rect()
            if not overlay_target.isEmpty():
                painter.save()
                painter.setClipRect(current_bounds)
                # When full preview is already displayed, stickers/captions are burned in,
                # so draw crisp interactive selection handles & live drag previews!
                self._canvas_items_controller.paint(painter, overlay_target, draw_content=self.image.isNull())
                painter.restore()
        if self._gizmo_visible():
            self._paint_gizmo_overlay(painter)
        if self._beauty_face_boxes and not cur_target.isEmpty() and not comparing:
            painter.save()
            painter.setClipRect(current_bounds)
            self._paint_beauty_face_boxes(painter, cur_target)
            painter.restore()
        if getattr(self, '_framing_guide_mode', 'off') != 'off' and not cur_target.isEmpty() and not comparing:
            painter.save()
            painter.setClipRect(current_bounds)
            self._paint_framing_guides(painter, cur_target)
            painter.restore()
        if comparing:
            p = self.reference.provenance
            self._label(painter, reference_bounds, tr('Reference · f{frame}', frame=p.timeline_frame))
        p = self.frame_provenance
        if comparing or self.color_error:
            text = (tr('Current · f{frame}', frame=p.timeline_frame) if p is not None
                    else tr('Preview color unavailable') if self.color_error else tr('Current unavailable'))
            self._label(painter, current_bounds, text, right=comparing and self.comparison_mode == 'wipe')
        self._draw_zoom_pill(painter, current_bounds)
        self._paint_exposure_assist_badge(painter, current_bounds)
        if self._color_pick_callback is not None:
            self._draw_pick_banner(painter, current_bounds)
        painter.setPen(QPen(QColor('#1E222E'), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _paint_gizmo_overlay(self, painter):
        img_rect = self._active_gizmo_rect()
        active_fx_stk = self._fx_overlay_live_stack or self._fx_overlay_stack
        if (active_fx_stk is not None and active_fx_stk.has_active_nodes()) or len(self._fx_overlay_motion_keys) >= 2:
            from .ui_fx_canvas_overlay import paint_fx_canvas_overlay
            paint_fx_canvas_overlay(
                painter, active_fx_stk, img_rect,
                motion_keyframes=list(self._fx_overlay_motion_keys),
                project_size=self._fx_overlay_project_size,
                active_handle=self._fx_overlay_drag_handle,
            )
        active_mask = self._mask_overlay_live or self._mask_overlay_mask
        if active_mask is not None:
            from .ui_mask_canvas_overlay import mask_is_canvas_editable, paint_mask_canvas_overlay
            if mask_is_canvas_editable(active_mask):
                paint_mask_canvas_overlay(painter, active_mask, img_rect, active_role=self._mask_overlay_drag_role)
        geom = self._gizmo_geometry()
        if geom is None:
            return
        from .ui_canvas_gizmo import paint_transform_gizmo
        tr_val = self._gizmo_live_transform or self._gizmo_transform
        paint_transform_gizmo(
            painter, geom, tr_val,
            active_handle=self._gizmo_drag_mode,
            hover_handle=self._gizmo_hover_handle,
            snap_guides=self._gizmo_snap_guides,
            allow_move_scale=self._gizmo_allow_move_scale,
            read_only=self._gizmo_read_only,
        )

    def _draw_pick_banner(self, painter, bounds):
        hint = tr('Eyedropper: click picture to sample · Esc to cancel')
        padding = 9
        w = min(bounds.width() - 12, painter.fontMetrics().horizontalAdvance(hint) + 2 * padding + 4)
        h = painter.fontMetrics().height() + 8
        rect = QRectF(bounds.left() + 6, bounds.bottom() - h - 6, w, h)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(124, 92, 255, 225))
        painter.setPen(QPen(QColor('#cbbaff'), 1))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor('#ffffff'))
        painter.drawText(rect.adjusted(padding, 0, -padding, 0), Qt.AlignmentFlag.AlignVCenter, hint)
        painter.restore()


class PreviewReceiver(QObject):
    """One GUI-affine receiver per decoder generation, including all late events."""
    def __init__(self, owner, generation):
        super().__init__(owner)
        self.owner = owner
        self.generation = generation

    def current(self):
        return self.generation == self.owner._preview_generation and not self.owner.closing

    @Slot(QVideoFrame)
    def frame(self, frame):
        if self.current():
            self.owner.video_frame(frame, self.generation)

    @Slot(int)
    def position(self, value):
        if self.current():
            self.owner.playback_position(value)

    @Slot(QMediaPlayer.PlaybackState)
    def state(self, state):
        if self.current() and hasattr(self.owner, 'play_button'):
            if state != QMediaPlayer.PlaybackState.PlayingState and hasattr(self.owner, 'scope_feed'):
                self.owner.scope_feed.flush()
            self.owner.play_button.setText(tr('Pause') if state == QMediaPlayer.PlaybackState.PlayingState else tr('Play'))
            if hasattr(self.owner, 'shortcuts'): self.owner.shortcuts.update_enabled()

    @Slot(QMediaPlayer.MediaStatus)
    def status(self, status):
        if not self.current() or not hasattr(self.owner, 'scopes'):
            return
        if status == QMediaPlayer.MediaStatus.InvalidMedia:
            self.owner.retire_failed_preview(self.owner.player.errorString())
        elif status in (QMediaPlayer.MediaStatus.EndOfMedia, QMediaPlayer.MediaStatus.NoMedia):
            self.owner._preview_ended = status == QMediaPlayer.MediaStatus.EndOfMedia
            self.owner.video.clear_current()
            self.owner.update_reference_controls()
        elif status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            owner = self.owner
            if (status == QMediaPlayer.MediaStatus.LoadedMedia
                    and owner._pending_seek_frame is not None and owner._preview_autoplay is None
                    and owner._preview_tab_is_current()
                    and owner.player.playbackState() == QMediaPlayer.PlaybackState.StoppedState):
                # A seek issued while loading may only move the stopped clock.
                owner.seek_frame(owner._pending_seek_frame)
            owner._maybe_autoplay_preview()

    @Slot(QMediaPlayer.Error, str)
    def error(self, _error, message):
        if self.current():
            self.owner.retire_failed_preview(message)


class ColorReferenceMixin:
    def init_reference_state(self):
        self._preview_generation = 0
        self._preview_path = ''
        self._pending_seek_frame = None
        self._seek_target_frame = None
        self._last_accepted_frame = None
        self._preview_ended = False
        self._preview_failed = False
        self._preview_project = None
        self._preview_receiver = None

    def retire_failed_preview(self, message):
        if not self._preview_path:
            return
        key = self.preview_revision, self.loaded_preview_mode
        cached = self.preview_paths.get(key)
        if cached is not None and Path(cached).expanduser().absolute() == Path(self._preview_path):
            self.preview_paths.pop(key)
        # Revoke the failed generation and queued native seeks before stopping.
        # Do not delete the file or invalidate other versions of the render.
        self.invalidate_preview_frame(new_source=True)
        self._preview_failed = True
        self._preview_ended = False
        self._preview_project = None
        self.preview_revision = -1
        self._preview_autoplay = None
        self._preview_autoplay_scheduled = None
        self.player.stop()
        self.scopes.clear()
        hint = tr('Preview unavailable. Rebuild the preview to continue.')
        self.preview_label.setText(hint)
        self.play_button.setText(tr('Play'))
        self.update_playback_controls()
        from .i18n import tr_error
        self.statusBar().showMessage(tr('Playback: {error}', error=tr_error(message)) if message else hint, 12000)

    def replace_preview_player(self):
        """Do not reuse a decoder across source switches: old frames cannot leak."""
        self._preview_generation += 1
        old_player = getattr(self, 'player', None)
        old_receiver = self._preview_receiver
        old_sink = self.video._sink
        # Release the previous native player before binding shared audio to
        # its successor. Reattaching first can invalidate active ownership on
        # platform backends with asynchronous decoder teardown.
        if old_player is not None:
            self.cancel_preview_seek(old_player)
            old_player.stop()
            old_player.setVideoSink(None)
            old_player.setAudioOutput(None)
            old_player.setSource(QUrl())
            old_player.deleteLater()
        self.video._sink = QVideoSink(self.video)
        self._preview_receiver = PreviewReceiver(self, self._preview_generation)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.audio)
        if hasattr(self, 'audio_meter'):
            self.audio_meter.attach_player(self.player)
        self.player.setVideoSink(self.video.videoSink())
        r = self._preview_receiver
        # Explicit queued QObject slots keep all painting/scopes on the GUI
        # thread even if a platform backend emits from its decoding thread.
        connection = Qt.ConnectionType.QueuedConnection
        self.video.videoSink().videoFrameChanged.connect(r.frame, connection)
        self.player.positionChanged.connect(r.position, connection)
        self.player.playbackStateChanged.connect(r.state, connection)
        self.player.mediaStatusChanged.connect(r.status, connection)
        self.player.errorOccurred.connect(r.error, connection)
        if old_receiver is not None:
            old_receiver.deleteLater()
        old_sink.deleteLater()

    def cancel_preview_seek(self, player=None):
        """Retire queued transport calls before a player/source is invalidated.

        Decoder/status signals target PreviewReceiver, not this QMediaPlayer.
        Only discard native calls on the player whose source is being retired;
        never remove frame events or a successor player's events.
        """
        player = player if player is not None else getattr(self, 'player', None)
        if player is not None:
            QCoreApplication.removePostedEvents(player, QEvent.Type.MetaCall)

    def request_preview_seek(self, milliseconds):
        """Queue Qt's native slot, not a Python callback around setPosition.

        Qt 6.8/PySide can deadlock if Python holds the GIL in setPosition while
        the FFmpeg renderer's destruction calls QAudioOutput.disconnectNotify:
        that worker holds the QObject connection lock and requests the GIL,
        while the new renderer connects to the same output on the GUI thread.
        Native queued dispatch runs on the player's GUI thread after Python
        returns to Qt, without retaining the wrapper's GIL across the seek.
        Frame acceptance still requires the latest requested PTS/generation.
        """
        if (self.closing or self._preview_failed
                or self.player.source() != QUrl.fromLocalFile(self._preview_path)):
            return False
        try:
            # A loaded but stopped Qt decoder can update position without
            # emitting a frame. Enter Paused through a native queued slot
            # before seeking the still, never through Play.
            prime_still = (self._preview_autoplay is None and self._preview_tab_is_current()
                           and self._preview_decoder_ready()
                           and self.player.playbackState() == QMediaPlayer.PlaybackState.StoppedState)
            if prime_still and not QMetaObject.invokeMethod(
                    self.player, 'pause', Qt.ConnectionType.QueuedConnection):
                raise RuntimeError('Could not pause the loaded preview')
            queued = QMetaObject.invokeMethod(self.player, 'setPosition',
                                             Qt.ConnectionType.QueuedConnection,
                                             Q_ARG('qint64', int(milliseconds)))
        except (RuntimeError, TypeError):
            queued = False
        if not queued:
            self._preview_failed = True
            self._pending_seek_frame = None
            self.video.clear_current()
            self.scopes.clear()
            self.update_reference_controls()
            self.statusBar().showMessage(tr('Playback: {error}', error=tr('Could not seek the preview.')), 12000)
        return bool(queued)

    def build_reference_controls(self, layout=None):
        panel = QWidget()
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        self.capture_reference_button = self._icon_button(tr('Capture still'), 'icon-still.svg', self.capture_reference, width=26)
        self.capture_reference_button.setObjectName('captureReference')
        self.capture_reference_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.capture_reference_button.setToolTip(tr('Capture still'))
        self.clear_reference_button = self._icon_button(tr('Clear'), 'icon-delete.svg', self.clear_reference, width=26)
        self.clear_reference_button.setObjectName('clearReference')
        self.clear_reference_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.clear_reference_button.setAccessibleName(tr('Clear reference still'))
        self.clear_reference_button.setToolTip(tr('Clear reference still'))
        self.comparison_mode_choice = ReferenceModeCombo()
        self.comparison_mode_choice.setObjectName('referenceComparison')
        self.comparison_mode_choice.setProperty('compactMediaControl', True)
        self.comparison_mode_choice.setProperty('fixedHeaderCombo', True)
        self.comparison_mode_choice.setAccessibleName(tr('Reference comparison'))
        self.comparison_mode_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.comparison_mode_choice.setMinimumContentsLength(4)
        for text, key in (('Compare off', 'off'), ('Side by side', 'side_by_side'), ('Wipe', 'wipe')):
            self.comparison_mode_choice.addItem(tr(text), key)
        self.comparison_mode_choice.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.comparison_mode_choice.currentIndexChanged.connect(self.change_reference_comparison)
        for widget in (self.capture_reference_button, self.clear_reference_button, self.comparison_mode_choice):
            row.addWidget(widget)
        if layout is not None:
            layout.addWidget(panel)
        self.reference_controls = panel
        self.wipe_slider = QSlider(Qt.Orientation.Horizontal)
        self.wipe_slider.setObjectName('referenceWipe')
        self.wipe_slider.setRange(0, 100)
        self.wipe_slider.setValue(50)
        self.wipe_slider.setAccessibleName(tr('Reference wipe position'))
        self.wipe_slider.setToolTip(tr('Reference on the left; current preview on the right.'))
        self.wipe_slider.valueChanged.connect(lambda value: self.video.set_wipe_position(value / 100))
        self.wipe_slider.setMinimumWidth(34)
        self.wipe_slider.setMaximumWidth(64)
        self.wipe_slider.hide()
        row.addWidget(self.wipe_slider)
        self.reference_note = QLabel(tr('Info'))
        self.reference_note.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.reference_note.setAccessibleName(tr('Reference still information'))
        self.reference_note.setStyleSheet('color: #9692b0; padding: 2px 5px;')
        row.addWidget(self.reference_note)
        locale_events.changed.connect(self.update_reference_controls)
        self.update_reference_controls()
        return panel

    def reference_capture_available(self):
        p = self.video.frame_provenance
        return bool(p is not None and not self.video.image.isNull()
                    and p.generation == self._preview_generation
                    and p.revision == self.revision == self.preview_revision
                    and p.preview_mode == self.preview_mode == self.loaded_preview_mode
                    and p.preview_path == self._preview_path
                    and self.player.source() == QUrl.fromLocalFile(self._preview_path)
                    and self._pending_seek_frame is None and not self._preview_ended
                    and not self._preview_failed
                    and self.project.duration_frames > p.timeline_frame)

    def capture_reference(self, *_):
        if not self.reference_capture_available():
            self.statusBar().showMessage(tr('Wait for a current decoded preview frame before capturing a still.'), 7000)
            return False
        try:
            still = ReferenceStill.capture(self.video.image, self.video.frame_provenance)
        except (ValueError, MemoryError):
            self.statusBar().showMessage(tr('This preview frame cannot fit in the bounded reference memory. The existing still was kept.'), 9000)
            return False
        self.video.reference = still
        if self.comparison_mode_choice.currentData() == 'off':
            self.comparison_mode_choice.setCurrentIndex(self.comparison_mode_choice.findData('side_by_side'))
        self.update_reference_controls()
        self.video.update()
        return True

    def clear_reference(self, *_):
        self.video.reference = None
        self.comparison_mode_choice.setCurrentIndex(self.comparison_mode_choice.findData('off'))
        self.video.set_comparison_mode('off')
        self.wipe_slider.hide()
        self.update_reference_controls()
        self.video.update()

    def change_reference_comparison(self, *_):
        mode = self.comparison_mode_choice.currentData()
        self.video.set_comparison_mode(mode)
        self.wipe_slider.setVisible(mode == 'wipe' and self.video.reference is not None)

    def invalidate_preview_frame(self, *, new_source=False, clear_reference=False):
        if new_source:
            self.cancel_preview_seek()
            self._preview_generation += 1
            self._preview_path = ''
        self._pending_seek_frame = None
        self._seek_target_frame = None
        self._last_accepted_frame = None
        self.video.clear_current()
        if clear_reference:
            self.clear_reference()
        else:
            self.update_reference_controls()

    def update_reference_controls(self, *_):
        if not hasattr(self, 'capture_reference_button'):
            return
        still = self.video.reference
        self.capture_reference_button.setEnabled(self.reference_capture_available())
        self.capture_reference_button.setText(tr('Replace still') if still else tr('Capture still'))
        self.clear_reference_button.setEnabled(still is not None)
        self.clear_reference_button.setVisible(still is not None)
        self.comparison_mode_choice.setEnabled(still is not None)
        self.comparison_mode_choice.setVisible(still is not None)
        self.reference_note.setVisible(still is not None)
        self.capture_reference_button.setToolTip(tr(REFERENCE_LIMITS))
        self.reference_controls.setToolTip(tr(REFERENCE_LIMITS))
        if still:
            p = still.provenance
            mode = tr('Before') if p.preview_mode == 'bypass' else tr('After')
            self.reference_note.setText(tr('Info'))
            sources = '; '.join(f'{source.name} [V{source.track + 1}] · {source.clip_id}' for source in p.active_sources) or str(tr('Timeline background / overlays'))
            metadata = tr('Reference f{frame} · {mode}\nDecoded timestamp: {start}–{end} µs\nProject revision: {revision}\nActive video sources: {sources}\nPreview: {path}',
                          frame=p.timeline_frame, mode=mode, start=p.start_us, end=p.end_us,
                          revision=p.revision, sources=sources, path=p.preview_path)
            self.reference_note.setToolTip(str(metadata) + '\n\n' + str(tr(REFERENCE_LIMITS)))
            self.reference_note.setAccessibleDescription(metadata)
            self.video.setToolTip(self.reference_note.toolTip())
        else:
            self.reference_note.setText(tr('Info'))
            self.reference_note.setToolTip(tr(REFERENCE_LIMITS))
            self.reference_note.setAccessibleDescription(tr(REFERENCE_LIMITS))
            self.video.setToolTip(tr(REFERENCE_LIMITS))
        if getattr(self.video, 'color_error', None):
            self.video.setToolTip(str(tr('Preview color unavailable. Unsupported format or color metadata; no guessed conversion is displayed.')) + '\n' + self.video.toolTip())
