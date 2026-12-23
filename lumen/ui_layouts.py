"""CutCat Studio 2.1 multi-layout presets: Standard, Portrait 9:16 (Screen C),
Timeline Focus, Color Studio & Dual-Screen Secondary Monitor with 4-Up Pro Scopes (Screen D).
"""
from __future__ import annotations

import time
import numpy as np

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor, QFont, QGuiApplication, QImage, QKeySequence, QPainter, QPainterPath,
    QPen, QShortcut,
)
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QSlider, QSplitter, QVBoxLayout, QWidget,
)

from .color_scopes import (
    CHANNEL_COLORS, TARGET_COLORS, ScopeData, _density_image, _rebin_counts,
    analyze_qimage, vector_targets,
)
from .i18n import locale_events, tr


LAYOUT_MODES: tuple[tuple[str, str, str], ...] = (
    ('standard', 'Standard', 'Balanced horizontal studio layout: Left Asset Hub | Cinema Monitor | Right Property Inspector + Timeline.'),
    ('portrait', 'Portrait 9:16', 'Dedicated 9:16 vertical editing layout: Left Asset Hub & Timeline | Full-Height 9:16 Monitor | Full-Height Inspector.'),
    ('timeline_focus', 'Timeline Focus', 'Expanded multi-track timeline workspace for AMV / beat-sync / FX track cutting.'),
    ('color_studio', 'Color Studio', 'Wide monitor, RGB scopes & expanded DaVinci Color Wheels inspector.'),
    ('dual_screen', 'Dual-Screen', 'Detach a live synced Second-Screen Reference Monitor & 4-Up Pro Scopes window while Screen 1 maximizes Assets, Inspector & Timeline.'),
)


class _MirrorCanvas(QWidget):
    """Crisp live-mirrored cinema canvas for the Dual-Screen Secondary Monitor window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = QImage()
        self._show_safe_guides = True
        self._aspect_hint = (16, 9)
        self.setMinimumSize(360, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, image: QImage, aspect_hint: tuple[int, int] | None = None):
        self._image = image if isinstance(image, QImage) else QImage()
        if aspect_hint:
            self._aspect_hint = aspect_hint
        self.update()

    def set_safe_guides(self, enabled: bool):
        self._show_safe_guides = bool(enabled)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor('#07080B'))
        if self._image.isNull():
            p.setPen(QColor('#747A91'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr('Dual-Screen Monitor · waiting for timeline frame…'))
            return
        iw, ih = max(1, self._image.width()), max(1, self._image.height())
        rw, rh = max(1, self.width()), max(1, self.height())
        scale = min(rw / iw, rh / ih)
        dw, dh = iw * scale, ih * scale
        target = QRectF((rw - dw) / 2.0, (rh - dh) / 2.0, dw, dh)
        p.drawImage(target, self._image)
        if self._show_safe_guides:
            p.setPen(QPen(QColor(210, 214, 232, 72), 1.0, Qt.PenStyle.DashLine))
            p.drawRect(target.adjusted(dw * 0.05, dh * 0.05, -dw * 0.05, -dh * 0.05))


class QuadScopesDeck(QWidget):
    """Studio 2.1 Dual-Screen 4-Up Simultaneous Pro Scopes:
    RGB Parade | Luma Waveform | Vectorscope | RGB Histogram.
    Computes ScopeData once per synced frame for minimal overhead.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('quadScopesDeck')
        self._data: ScopeData | None = None
        self._cache: dict[tuple, list[QImage]] = {}
        self.setMinimumHeight(132)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        locale_events.changed.connect(self.update)

    def set_image(self, image: QImage) -> None:
        if image is None or image.isNull():
            self._data = None
            self._cache.clear()
            self.update()
            return
        try:
            self._data = analyze_qimage(image)
        except Exception:
            self._data = None
        self._cache.clear()
        self.update()

    def _plot(self, key: str, rect: QRectF) -> list[QImage]:
        w, h = max(1, round(rect.width()) + 1), max(1, round(rect.height()) + 1)
        ckey = (key, w, h)
        if ckey not in self._cache:
            if len(self._cache) >= 16:
                self._cache.clear()
            if key == 'parade':
                arrays = [_rebin_counts(c, w, h) for c in self._data.parade]
                maximum = max(1, *(int(c.max()) for c in arrays))
                imgs = [_density_image(c, col, maximum) for c, col in zip(arrays, CHANNEL_COLORS)]
            elif key == 'waveform':
                imgs = [_density_image(_rebin_counts(self._data.waveform, w, h), '#6EE7C8')]
            else:
                imgs = [_density_image(_rebin_counts(self._data.vectorscope, w, h), '#D4E4F7')]
            self._cache[ckey] = imgs
        return self._cache[ckey]

    @staticmethod
    def _draw_density(p: QPainter, rect: QRectF, img: QImage):
        dx = rect.width() / max(1, img.width() - 1) / 2.0 if img.width() > 1 else 0.0
        dy = rect.height() / max(1, img.height() - 1) / 2.0 if img.height() > 1 else 0.0
        p.drawImage(rect.adjusted(-dx, -dy, dx, dy), img)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#090A0E'))

        gap = 6.0
        pad = 2.0
        pane_w = max(40.0, (self.width() - 2 * pad - 3 * gap) / 4.0)
        pane_h = max(40.0, self.height() - 2 * pad)
        titles = (
            tr('RGB Parade'),
            tr('Luma Waveform'),
            tr('Vectorscope'),
            tr('RGB Histogram'),
        )
        hdr_font = p.font()
        hdr_font.setPointSizeF(8.0)
        hdr_font.setWeight(hdr_font.Weight.DemiBold)

        for idx, title in enumerate(titles):
            box = QRectF(pad + idx * (pane_w + gap), pad, pane_w, pane_h)
            p.setBrush(QColor('#0B0D12'))
            p.setPen(QPen(QColor('#1E222E'), 1.0))
            p.drawRoundedRect(box, 8.0, 8.0)
            p.setFont(hdr_font)
            p.setPen(QColor('#9DA4BC'))
            p.drawText(QRectF(box.left() + 9, box.top() + 4, box.width() - 18, 18),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            inner = box.adjusted(8.0, 24.0, -8.0, -8.0)
            if inner.width() < 8 or inner.height() < 8:
                continue
            if self._data is None:
                p.setPen(QColor('#4D5368'))
                p.drawText(inner, Qt.AlignmentFlag.AlignCenter, '—')
                continue
            if idx == 0:
                self._paint_parade(p, inner)
            elif idx == 1:
                self._paint_waveform(p, inner)
            elif idx == 2:
                self._paint_vectorscope(p, inner)
            else:
                self._paint_histogram(p, inner)

    def _paint_grid(self, p: QPainter, rect: QRectF, *, ire_labels: bool = False) -> QRectF:
        plot = rect.adjusted(22.0, 2.0, -2.0, -2.0) if (ire_labels and rect.width() > 70) else rect
        p.setPen(QPen(QColor(46, 54, 72, 110), 1.0, Qt.PenStyle.DotLine))
        sfont = QFont(p.font())
        sfont.setPointSizeF(6.5)
        for frac, ire in ((0.0, '0'), (0.25, '25'), (0.5, '50'), (0.75, '75'), (1.0, '100')):
            y = plot.bottom() - frac * plot.height()
            p.setPen(QPen(QColor(46, 54, 72, 110), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            if ire_labels and rect.width() > 70:
                p.setFont(sfont)
                p.setPen(QColor('#596178'))
                p.drawText(QRectF(rect.left(), y - 6.0, 19.0, 12.0),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, ire)
        return plot

    def _paint_parade(self, p: QPainter, rect: QRectF):
        plot = self._paint_grid(p, rect, ire_labels=True)
        gap = 5.0
        cw = max(1.0, (plot.width() - 2 * gap) / 3.0)
        imgs = self._plot('parade', QRectF(0, 0, cw, plot.height()))
        for ch in range(3):
            r = QRectF(plot.left() + ch * (cw + gap), plot.top(), cw, plot.height())
            self._draw_density(p, r, imgs[ch])

    def _paint_waveform(self, p: QPainter, rect: QRectF):
        plot = self._paint_grid(p, rect, ire_labels=True)
        img = self._plot('waveform', plot)[0]
        self._draw_density(p, plot, img)

    def _paint_vectorscope(self, p: QPainter, rect: QRectF):
        side = max(1.0, min(rect.width(), rect.height()) - 4.0)
        sq = QRectF(rect.center().x() - side / 2.0, rect.center().y() - side / 2.0, side, side)
        p.save()
        clip = QPainterPath()
        clip.addEllipse(sq)
        p.setClipPath(clip)
        img = self._plot('vectorscope', sq)[0]
        self._draw_density(p, sq, img)
        p.restore()
        p.setPen(QPen(QColor('#283044'), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(sq)
        p.setPen(QPen(QColor(58, 68, 92, 130), 1.0, Qt.PenStyle.DotLine))
        p.drawEllipse(sq.center(), side * 0.375, side * 0.375)
        p.drawLine(QPointF(sq.left(), sq.center().y()), QPointF(sq.right(), sq.center().y()))
        p.drawLine(QPointF(sq.center().x(), sq.top()), QPointF(sq.center().x(), sq.bottom()))
        # DaVinci skin-tone I-line (123 deg) for instant portrait white-balance checks
        rad = side * 0.48
        p.setPen(QPen(QColor(245, 184, 112, 110), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(sq.center(), QPointF(sq.center().x() - rad * 0.545, sq.center().y() - rad * 0.838))
        for amp in (1.0, 0.75):
            for (_name, (cb, cr)), col in zip(vector_targets(amp).items(), TARGET_COLORS):
                pt = QPointF(sq.center().x() + cb * sq.width(), sq.center().y() - cr * sq.height())
                p.setPen(QPen(QColor(col), 1.0, Qt.PenStyle.SolidLine if amp == 1.0 else Qt.PenStyle.DotLine))
                p.drawRect(QRectF(pt.x() - 2.5, pt.y() - 2.5, 5.0, 5.0))

    def _paint_histogram(self, p: QPainter, rect: QRectF):
        plot = self._paint_grid(p, rect, ire_labels=False)
        kernel = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float64)
        smoothed = [np.convolve(np.log1p(h.astype(np.float64)), kernel, mode='same') for h in self._data.histogram]
        max_count = max(1.0, *(float(s.max()) for s in smoothed))
        for vals_raw, col in zip(smoothed, CHANNEL_COLORS):
            vals = vals_raw / max_count
            path = QPainterPath()
            fill = QPainterPath()
            fill.moveTo(plot.left(), plot.bottom())
            for code, v in enumerate(vals):
                pt = QPointF(plot.left() + code / 255.0 * plot.width(), plot.bottom() - v * plot.height())
                if code == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
                fill.lineTo(pt)
            fill.lineTo(plot.right(), plot.bottom())
            fill.closeSubpath()
            fc = QColor(col)
            fc.setAlpha(58)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fc)
            p.drawPath(fill)
            p.setPen(QPen(QColor(col), 1.35))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)


class SecondaryMonitorWindow(QWidget):
    """Detached Dual-Screen Reference Monitor & 4-Up Pro Scopes window (Screen D)."""

    def __init__(self, owner):
        super().__init__(None, Qt.WindowType.Window)
        self.owner = owner
        self._last_scope_ts = 0.0
        self.setObjectName('secondaryMonitorWindow')
        self.setWindowTitle(tr('CutCat · Dual-Screen Monitor'))
        self.resize(1120, 720)
        self.setStyleSheet('''
            QWidget#secondaryMonitorWindow { background: #090A0E; color: #ECEEF5; }
            QFrame#secHeader, QFrame#panelCard {
                background: #0D0F15;
                border: 1px solid #1E222E;
                border-radius: 9px;
            }
            QLabel#timecodeReadout {
                color: #D2D7E8; font-family: Consolas, "Cascadia Mono", monospace;
                font-size: 9.5pt; font-weight: 600;
                padding: 2px 8px; background: #151822; border: 1px solid #222634; border-radius: 6px;
            }
            QLabel#secSpecBadge {
                color: #9DA4BC; font-size: 8.5pt; font-weight: 500;
                padding: 2px 9px; background: #151822; border: 1px solid #222634; border-radius: 6px;
            }
            QPushButton {
                background: #161922; border: 1px solid #242938; border-radius: 7px;
                padding: 4px 10px; color: #DCE0EE; font-size: 8.5pt;
            }
            QPushButton:hover { background: #1E2230; border-color: #3E465E; color: #FFFFFF; }
            QPushButton:checked { background: #231E3D; border-color: #7C5CFF; color: #FFFFFF; font-weight: 600; }
            QPushButton#secIconBtn {
                background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 4px;
            }
            QPushButton#secIconBtn:hover { background: #1D212E; border-color: #2D3346; }
            QPushButton#secPlayBtn {
                background: #7C5CFF; border: 1px solid #8E73FF; border-radius: 15px;
                min-width: 30px; max-width: 30px; min-height: 30px; max-height: 30px; padding: 0px;
            }
            QPushButton#secPlayBtn:hover { background: #8B6FFF; }
            QSlider::groove:horizontal { background: #222634; height: 3px; border-radius: 1px; }
            QSlider::sub-page:horizontal { background: #7C5CFF; height: 3px; border-radius: 1px; }
            QSlider::handle:horizontal {
                background: #ECEEF5; border: 2px solid #7C5CFF; width: 11px; height: 11px;
                margin: -5px 0; border-radius: 6px;
            }
            QSplitter::handle { background: #090A0E; height: 5px; }
            QSplitter::handle:hover { background: #2C274A; }
        ''')

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Studio 2.2 Screen D Top HUD Strip with brand mark
        from .ui import _make_brand_logo, _ui_icon
        hdr = QFrame(self)
        hdr.setObjectName('secHeader')
        hh = QHBoxLayout(hdr)
        hh.setContentsMargins(10, 5, 10, 5)
        hh.setSpacing(6)

        hh.addWidget(_make_brand_logo(), 0, Qt.AlignmentFlag.AlignVCenter)
        title_lbl = QLabel(tr('CutCat · Dual-Screen Monitor'))
        title_lbl.setStyleSheet('color: #ECEEF5; font-size: 9.5pt; font-weight: 600; background: transparent;')
        hh.addWidget(title_lbl)

        self.spec_badge = QLabel('')
        self.spec_badge.setObjectName('secSpecBadge')
        hh.addWidget(self.spec_badge)
        hh.addStretch()

        self.safe_btn = QPushButton(tr('Safe guides'))
        self.safe_btn.setCheckable(True)
        self.safe_btn.setChecked(True)
        hh.addWidget(self.safe_btn)

        self.quad_scopes_btn = QPushButton(tr('Quad Scopes'))
        self.quad_scopes_btn.setCheckable(True)
        self.quad_scopes_btn.setChecked(True)
        hh.addWidget(self.quad_scopes_btn)

        self.move_screen_btn = QPushButton(tr('Move to Screen 2'))
        self.move_screen_btn.clicked.connect(self.move_to_secondary_display)
        hh.addWidget(self.move_screen_btn)

        self.fullscreen_btn = QPushButton(tr('Fullscreen (F11)'))
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        hh.addWidget(self.fullscreen_btn)

        self.exit_btn = QPushButton(tr('Exit Dual-Screen'))
        self.exit_btn.clicked.connect(lambda: owner.apply_layout_mode('standard'))
        hh.addWidget(self.exit_btn)
        root.addWidget(hdr)

        # Vertical Split: Upper 68% Pure Monitor + Cinema Scrub/Transport | Lower 32% 4-Up Pro Scopes
        self.split = QSplitter(Qt.Orientation.Vertical, self)
        self.split.setChildrenCollapsible(False)

        top_stage = QWidget(self.split)
        tv = QVBoxLayout(top_stage)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(4)

        self.canvas = _MirrorCanvas(top_stage)
        self.safe_btn.toggled.connect(self.canvas.set_safe_guides)
        tv.addWidget(self.canvas, 1)

        # Studio 2.2 Screen D edge-to-edge scrub bar + sleek icon transport strip
        self.scrub = QSlider(Qt.Orientation.Horizontal, top_stage)
        self.scrub.setRange(0, max(1, int(getattr(owner.project, 'duration_frames', 1) or 1)))
        self.scrub.valueChanged.connect(lambda v: owner.seek_frame(v))
        tv.addWidget(self.scrub)

        bar = QFrame(top_stage)
        bar.setObjectName('panelCard')
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(10, 4, 10, 4)
        bh.setSpacing(6)

        self.timecode_label = QLabel('00:00:00:00 / 00:00:00:00')
        self.timecode_label.setObjectName('timecodeReadout')
        bh.addWidget(self.timecode_label)

        bh.addStretch()
        self.prev_btn = QPushButton()
        self.prev_btn.setObjectName('secIconBtn')
        self.prev_btn.setIcon(_ui_icon('icon-prev-frame.svg'))
        self.prev_btn.setIconSize(QSize(15, 15))
        self.prev_btn.setFixedSize(28, 28)
        self.prev_btn.setToolTip(tr('−1 frame'))
        self.prev_btn.clicked.connect(lambda: owner.seek_frame(owner.timeline.playhead - 1))

        self.play_btn = QPushButton()
        self.play_btn.setObjectName('secPlayBtn')
        self.play_btn.setIcon(_ui_icon('icon-play.svg'))
        self.play_btn.setIconSize(QSize(14, 14))
        self.play_btn.setToolTip(tr('Play') + ' / ' + tr('Pause'))
        self.play_btn.clicked.connect(owner.toggle_play)

        self.next_btn = QPushButton()
        self.next_btn.setObjectName('secIconBtn')
        self.next_btn.setIcon(_ui_icon('icon-next-frame.svg'))
        self.next_btn.setIconSize(QSize(15, 15))
        self.next_btn.setFixedSize(28, 28)
        self.next_btn.setToolTip(tr('+1 frame'))
        self.next_btn.clicked.connect(lambda: owner.seek_frame(owner.timeline.playhead + 1))

        for b in (self.prev_btn, self.play_btn, self.next_btn):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            bh.addWidget(b)
        bh.addStretch()

        fs_icon = QPushButton()
        fs_icon.setObjectName('secIconBtn')
        fs_icon.setIcon(_ui_icon('icon-monitor.svg'))
        fs_icon.setIconSize(QSize(15, 15))
        fs_icon.setFixedSize(28, 28)
        fs_icon.setToolTip(tr('Fullscreen (F11)'))
        fs_icon.setCursor(Qt.CursorShape.PointingHandCursor)
        fs_icon.clicked.connect(self.toggle_fullscreen)
        bh.addWidget(fs_icon)
        tv.addWidget(bar)

        self.quad_scopes = QuadScopesDeck(self.split)
        self.quad_scopes_btn.toggled.connect(self.quad_scopes.setVisible)

        self.split.addWidget(top_stage)
        self.split.addWidget(self.quad_scopes)
        self.split.setStretchFactor(0, 7)
        self.split.setStretchFactor(1, 3)
        self.split.setSizes([450, 200])
        root.addWidget(self.split, 1)

        QShortcut(QKeySequence(Qt.Key.Key_F11), self, self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, lambda: self.showNormal() if self.isFullScreen() else None)
        self._refresh_spec_badge()

    def _refresh_spec_badge(self):
        proj = getattr(self.owner, 'project', None)
        if proj is not None:
            fps = float(proj.fps)
            fps_txt = f'{int(round(fps))}' if abs(fps - round(fps)) < 1e-3 else f'{fps:.2f}'
            self.spec_badge.setText(f'{proj.width}×{proj.height} · {fps_txt} fps · Rec.709')

    def move_to_secondary_display(self):
        screens = QGuiApplication.screens()
        if len(screens) >= 2:
            owner_screen = self.owner.screen() if hasattr(self.owner, 'screen') else screens[0]
            target = next((s for s in screens if s is not owner_screen), screens[1])
            geo = target.availableGeometry()
            self.setGeometry(geo.adjusted(24, 24, -24, -24))
            return True
        return False

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def sync_image(self, image: QImage):
        self._refresh_spec_badge()
        self.canvas.set_frame(image, (self.owner.project.width, self.owner.project.height))
        if hasattr(self.owner, 'timecode_label'):
            self.timecode_label.setText(self.owner.timecode_label.text())
        if hasattr(self, 'scrub') and hasattr(self.owner, 'scrub'):
            self.scrub.blockSignals(True)
            self.scrub.setMaximum(max(1, self.owner.scrub.maximum()))
            self.scrub.setValue(self.owner.scrub.value())
            self.scrub.blockSignals(False)
        if self.quad_scopes.isVisible():
            now = time.monotonic()
            if self.quad_scopes._data is None or (now - self._last_scope_ts) >= 0.065:
                self._last_scope_ts = now
                self.quad_scopes.set_image(image)

    def closeEvent(self, event):
        if (getattr(self.owner, '_layout_mode', 'standard') == 'dual_screen'
                and not getattr(self.owner, 'closing', False)
                and not getattr(self.owner, '_closing_secondary', False)):
            self.owner.apply_layout_mode('standard', persist=False)
        event.accept()


class WorkspaceLayoutsMixin:
    """Adds Standard / Portrait 9:16 (Screen C) / Timeline Focus / Color Studio / Dual-Screen (Screen D) layouts."""

    def init_layout_modes(self):
        self._layout_mode = 'standard'
        self.secondary_monitor: SecondaryMonitorWindow | None = None
        self._closing_secondary = False
        self._portrait_outer_split: QSplitter | None = None
        self._portrait_left_split: QSplitter | None = None
        self._portrait_right_split: QSplitter | None = None

    def build_layout_switch(self) -> QComboBox:
        self.layout_mode_choice = QComboBox()
        self.layout_mode_choice.setObjectName('layoutModeChoice')
        self.layout_mode_choice.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.layout_mode_choice.setProperty('fixedHeaderCombo', True)
        self.layout_mode_choice.setProperty('compactTopBar', True)
        self.layout_mode_choice.setAccessibleName(tr('Workspace layout'))
        self.layout_mode_choice.setFixedWidth(96)
        self.layout_mode_choice.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._populate_layout_switch()
        self.layout_mode_choice.currentIndexChanged.connect(self._on_layout_choice_changed)
        locale_events.changed.connect(self._populate_layout_switch)
        return self.layout_mode_choice

    def _populate_layout_switch(self, *_):
        if not hasattr(self, 'layout_mode_choice'):
            return
        cur = getattr(self, '_layout_mode', 'standard')
        self.layout_mode_choice.blockSignals(True)
        self.layout_mode_choice.clear()
        for key, label, tip in LAYOUT_MODES:
            self.layout_mode_choice.addItem(tr(label), key)
            self.layout_mode_choice.setItemData(self.layout_mode_choice.count() - 1, tr(tip), Qt.ItemDataRole.ToolTipRole)
        idx = self.layout_mode_choice.findData(cur)
        self.layout_mode_choice.setCurrentIndex(max(0, idx))
        self.layout_mode_choice.setToolTip(tr('Switch workspace layout: Standard, Portrait 9:16, Timeline Focus, Color Studio, or Dual-Screen.'))
        self.layout_mode_choice.blockSignals(False)

    def _on_layout_choice_changed(self, *_):
        mode = self.layout_mode_choice.currentData()
        if mode and mode != getattr(self, '_layout_mode', 'standard'):
            self.apply_layout_mode(str(mode), persist=True, auto_canvas=(str(mode) == 'portrait'))

    def _sync_secondary_monitor_frame(self, image: QImage):
        win = getattr(self, 'secondary_monitor', None)
        if win is not None and win.isVisible():
            win.sync_image(image)

    def _restore_classic_hierarchy(self):
        """Ensure bin_card, viewer_card, side_tabs live in main_split, and main_split + timeline_card live in vertical_split."""
        if not hasattr(self, 'vertical_split') or not hasattr(self, 'main_split'):
            return
        if hasattr(self, 'video') and hasattr(self.video, 'set_portrait_safe_zone'):
            self.video.set_portrait_safe_zone(False)
        if self._portrait_outer_split is not None:
            # Re-attach core cards cleanly into classic horizontal/vertical splitters
            self.main_split.addWidget(self.bin_card)
            self.main_split.addWidget(self.viewer_card)
            self.main_split.addWidget(self.side_tabs)
            self.vertical_split.addWidget(self.main_split)
            self.vertical_split.addWidget(self.timeline_card)
            outer_layout = self.centralWidget().layout()
            outer_layout.removeWidget(self._portrait_outer_split)
            self._portrait_outer_split.hide()
            self._portrait_outer_split.deleteLater()
            self._portrait_outer_split = None
            self._portrait_left_split = None
            self._portrait_right_split = None
            outer_layout.addWidget(self.vertical_split, 1)
            self.vertical_split.show()
            self.viewer_card.show()
            self._set_portrait_compact_transport(False)

    def _set_portrait_compact_transport(self, compact: bool):
        """Keep Portrait 9:16 monitor transport bar strictly 1 sleek row (zero wrapping)."""
        for name in (
            'range_preview_button', 'preview_mode_choice', 'preview_button',
            'final_frame_preview_button', 'canvas_gizmo_button',
            'scopes_toggle_button', 'live_quality_button', 'dual_screen_quick_button',
            'monitor_zoom_out_btn', 'monitor_zoom_in_btn',
        ):
            w = getattr(self, name, None)
            if w is not None:
                if compact:
                    w.hide()
                elif name == 'scopes_toggle_button':
                    w.setVisible(getattr(self, 'workspace_mode', 'simple') == 'professional')
                elif name not in ('monitor_zoom_out_btn', 'monitor_zoom_in_btn'):
                    w.show()
        if hasattr(self, 'monitor_controls_bar'):
            self.monitor_controls_bar.sync_responsive_layout()

    def _enter_portrait_hierarchy(self):
        """Studio 2.1 Screen C Portrait 9:16 layout:
        Left-Center (Top Asset Library Hub + Bottom Wide Timeline) |
        Center-Right (Full-Height 9:16 Portrait Monitor) |
        Far-Right (Full-Height Pure Property Inspector).
        """
        if self._portrait_outer_split is not None:
            return
        if hasattr(self, 'scopes'):
            self.scopes.hide()
        if hasattr(self, 'video') and hasattr(self.video, 'set_portrait_safe_zone'):
            self.video.set_portrait_safe_zone(True)
        outer_layout = self.centralWidget().layout()
        outer_layout.removeWidget(self.vertical_split)
        self.vertical_split.hide()

        outer = QSplitter(Qt.Orientation.Horizontal)
        outer.setChildrenCollapsible(False)
        left_col = QSplitter(Qt.Orientation.Vertical)
        left_col.setChildrenCollapsible(False)

        # Zone 1: Left-Center stacked Wide Asset Hub (top) + Wide Timeline (bottom)
        left_col.addWidget(self.bin_card)
        left_col.addWidget(self.timeline_card)
        left_col.setStretchFactor(0, 54)
        left_col.setStretchFactor(1, 46)

        # Zone 2: Full-Height 9:16 Portrait Monitor | Zone 3: Full-Height Pure Property Inspector
        outer.addWidget(left_col)
        outer.addWidget(self.viewer_card)
        outer.addWidget(self.side_tabs)
        outer.setStretchFactor(0, 54)
        outer.setStretchFactor(1, 24)
        outer.setStretchFactor(2, 22)

        self.bin_card.show()
        self.timeline_card.show()
        self.viewer_card.show()
        self.side_tabs.show()
        outer_layout.addWidget(outer, 1)

        self._portrait_outer_split = outer
        self._portrait_left_split = left_col
        self._portrait_right_split = left_col
        self._set_portrait_compact_transport(True)

        total_w = max(1000, self.width())
        total_h = max(700, self.height())
        inspector_w = max(320, int(total_w * 0.22))
        monitor_w = max(290, int(total_w * 0.24))
        left_w = max(360, total_w - inspector_w - monitor_w)
        outer.setSizes([left_w, monitor_w, inspector_w])
        left_col.setSizes([max(300, int(total_h * 0.52)), max(220, int(total_h * 0.44))])

    def close_secondary_monitor(self):
        win = getattr(self, 'secondary_monitor', None)
        self.secondary_monitor = None
        if win is not None:
            self._closing_secondary = True
            try:
                win.close()
                win.deleteLater()
            except Exception:
                pass
            finally:
                self._closing_secondary = False

    def apply_layout_mode(self, mode: str, *, persist: bool = True, auto_canvas: bool = False):
        valid = {k for k, _, _ in LAYOUT_MODES}
        if mode not in valid:
            mode = 'standard'
        self._layout_mode = mode
        if hasattr(self, 'layout_mode_choice'):
            self.layout_mode_choice.blockSignals(True)
            idx = self.layout_mode_choice.findData(mode)
            if idx >= 0:
                self.layout_mode_choice.setCurrentIndex(idx)
            self.layout_mode_choice.blockSignals(False)

        if mode != 'dual_screen':
            self.close_secondary_monitor()

        if mode == 'portrait':
            self._enter_portrait_hierarchy()
            if hasattr(self, 'set_color_wide_mode'):
                self.set_color_wide_mode(False)
            if auto_canvas and self.project.width > self.project.height:
                self.edit(lambda: self.editor.set_canvas_size(1080, 1920))
            self.statusBar().showMessage(tr('Portrait 9:16 layout active — tall vertical preview for vertical footage.'), 4000)
        else:
            self._restore_classic_hierarchy()
            total_w = max(1000, self.width())
            total_h = max(700, self.height())
            if mode == 'standard':
                self.viewer_card.show()
                if hasattr(self, 'set_color_wide_mode'):
                    self.set_color_wide_mode(False)
                if hasattr(self, 'scopes') and hasattr(self, 'scopes_toggle_button'):
                    self.scopes.setVisible(False)
                    self.scopes_toggle_button.blockSignals(True)
                    self.scopes_toggle_button.setChecked(False)
                    self.scopes_toggle_button.blockSignals(False)
                self.main_split.setSizes([int(total_w * 0.24), int(total_w * 0.48), int(total_w * 0.28)])
                self.vertical_split.setSizes([int(total_h * 0.62), int(total_h * 0.32)])
            elif mode == 'timeline_focus':
                self.viewer_card.show()
                if hasattr(self, 'set_color_wide_mode'):
                    self.set_color_wide_mode(False)
                self.main_split.setSizes([int(total_w * 0.22), int(total_w * 0.48), int(total_w * 0.30)])
                self.vertical_split.setSizes([int(total_h * 0.42), int(total_h * 0.52)])
            elif mode == 'color_studio':
                self.viewer_card.show()
                if hasattr(self, 'set_color_wide_mode'):
                    self.set_color_wide_mode(False)
                if hasattr(self, 'scopes') and hasattr(self, 'scopes_toggle_button'):
                    show_sc = getattr(self, 'workspace_mode', 'simple') == 'professional'
                    self.scopes.setVisible(show_sc)
                    self.scopes_toggle_button.blockSignals(True)
                    self.scopes_toggle_button.setChecked(show_sc)
                    self.scopes_toggle_button.blockSignals(False)
                self.main_split.setSizes([240, int(total_w * 0.44), max(460, int(total_w * 0.36))])
                self.vertical_split.setSizes([int(total_h * 0.70), int(total_h * 0.24)])
                if hasattr(self, 'inspector_tabs'):
                    self.inspector_tabs.setCurrentIndex(1)
            elif mode == 'dual_screen':
                self.viewer_card.hide()
                self.main_split.setSizes([int(total_w * 0.43), 0, int(total_w * 0.57)])
                self.vertical_split.setSizes([int(total_h * 0.55), int(total_h * 0.41)])
                if hasattr(self, 'set_color_wide_mode'):
                    self.set_color_wide_mode(True)
                if self.secondary_monitor is None:
                    self.secondary_monitor = SecondaryMonitorWindow(self)
                self.secondary_monitor.move_to_secondary_display()
                self.secondary_monitor.show()
                cur_img = (self.video.proxy_image if (self.video.proxy_frame is not None and not self.video.proxy_image.isNull())
                           else self.video.image)
                self.secondary_monitor.sync_image(cur_img)
                self.statusBar().showMessage(tr('Dual-Screen layout active — drag monitor to Screen 2 or press F11 for fullscreen.'), 5000)

        if persist and hasattr(self, 'workspace_settings'):
            self.workspace_settings.setValue('layout_mode', mode)
            self.workspace_settings.sync()
