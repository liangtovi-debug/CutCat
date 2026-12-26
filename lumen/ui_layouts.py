"""CutCat Studio 2.1 multi-layout presets: Standard, Portrait 9:16 (Screen C),
Timeline Focus, Color Studio & Dual-Screen Secondary Monitor with 4-Up Pro Scopes (Screen D).
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor, QFont, QGuiApplication, QImage, QKeySequence, QPainter, QFontMetricsF,
    QPen, QShortcut,
)
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QSlider, QSplitter, QVBoxLayout, QWidget,
)

from .color_scopes import (
    ScopeData, analyze_qimage, paint_scope, scope_images, scope_description, VECTOR_EXPLANATION,
)
from .i18n import locale_events, tr


LAYOUT_MODES: tuple[tuple[str, str, str], ...] = (
    ('standard', 'Standard', 'Balanced horizontal studio layout: Left Asset Hub | Cinema Monitor | Right Property Inspector + Timeline.'),
    ('portrait', 'Portrait 9:16', 'Dedicated 9:16 vertical editing layout: Left Asset Hub & Timeline | Full-Height 9:16 Monitor | Full-Height Inspector.'),
    ('timeline_focus', 'Timeline Focus', 'Expanded multi-track timeline workspace for AMV / beat-sync / FX track cutting.'),
    ('color_studio', 'Color Studio', 'Wide monitor, RGB scopes & expanded Color Wheels inspector.'),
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
        self.setMinimumSize(300, 132)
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

    def set_analysis(self, data: ScopeData | None):
        if data is not self._data:
            self._data = data
            self._cache.clear()
            self.update()

    def _plot(self, key: str, rect: QRectF) -> list[QImage]:
        return scope_images(self._data, self._cache, key, rect)

    @staticmethod
    def _titles():
        return (tr('RGB Parade'), tr('Luma Waveform'), tr('Vectorscope'), tr('RGB Histogram'))

    def _title_font(self):
        font = self.font()
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def _pane_rects(self):
        metrics = QFontMetricsF(self._title_font())
        header = metrics.height() + 3
        minimum = max(128, max(map(metrics.horizontalAdvance, self._titles())) + 22)
        columns = 4 if self.width() >= minimum * 4 + 22 else 2
        rows = 4 // columns
        gap = 6
        width = (self.width() - 4 - (columns - 1)*gap) / columns
        height = (self.height() - 4 - (rows - 1)*gap) / rows
        panes = []
        for index in range(4):
            row, col = divmod(index, columns)
            x = 2 + col * (width + gap)
            y = 2 + row * (height + gap)
            title = QRectF(x + 7, y + 3, width - 14, header)
            plot = QRectF(x + 5, title.bottom() + 1, width - 10, height - header - 9)
            panes.append((title, plot))
        return tuple(panes)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#090A0E'))
        p.setFont(self._title_font())
        plots = (self._paint_parade, self._paint_waveform, self._paint_vectorscope, self._paint_histogram)
        for title, (head, area), draw in zip(self._titles(), self._pane_rects(), plots):
            box = head.united(area).adjusted(-5, -3, 5, 5)
            p.setBrush(QColor('#0B0D12'))
            p.setPen(QPen(QColor('#1E222E'), 1.0))
            p.drawRoundedRect(box, 8.0, 8.0)
            p.setPen(QColor('#BAC7DB'))
            p.drawText(head, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            if self._data is None:
                p.drawText(area, Qt.AlignmentFlag.AlignCenter, '—')
            elif min(area.width(), area.height()) >= 8:
                draw(p, area)

    def _paint_parade(self, p, rect):
        return paint_scope(p, 'parade', rect, self._data, self._cache)

    def _paint_waveform(self, p, rect):
        return paint_scope(p, 'waveform', rect, self._data, self._cache)

    def _paint_vectorscope(self, p, rect):
        return paint_scope(p, 'vectorscope', rect, self._data, self._cache)

    def _paint_histogram(self, p, rect):
        return paint_scope(p, 'histogram', rect, self._data, self._cache)


class SecondaryMonitorWindow(QWidget):
    """Detached Dual-Screen Reference Monitor & 4-Up Pro Scopes window (Screen D)."""

    def __init__(self, owner):
        super().__init__(None, Qt.WindowType.Window)
        self.owner = owner
        self._kind = 'none'
        self._pending = False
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
        self.title_lbl = title_lbl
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
        self.fs_icon = fs_icon
        bh.addWidget(fs_icon)
        tv.addWidget(bar)

        self.quad_scopes = QuadScopesDeck(self.split)
        self.quad_scopes_btn.toggled.connect(self._toggle_quad)

        self.split.addWidget(top_stage)
        self.split.addWidget(self.quad_scopes)
        self.split.setStretchFactor(0, 7)
        self.split.setStretchFactor(1, 3)
        self.split.setSizes([450, 200])
        root.addWidget(self.split, 1)

        QShortcut(QKeySequence(Qt.Key.Key_F11), self, self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, lambda: self.showNormal() if self.isFullScreen() else None)
        self._refresh_spec_badge()

        locale_events.changed.connect(self._retranslate)

    def _retranslate(self, *_):
        title = tr('CutCat · Dual-Screen Monitor')
        self.setWindowTitle(title)
        self.title_lbl.setText(title)
        self.safe_btn.setText(tr('Safe guides'))
        self.quad_scopes_btn.setText(tr('Quad Scopes'))
        self.move_screen_btn.setText(tr('Move to Screen 2'))
        self.fullscreen_btn.setText(tr('Fullscreen (F11)'))
        self.exit_btn.setText(tr('Exit Dual-Screen'))
        self.prev_btn.setToolTip(tr('−1 frame'))
        self.play_btn.setToolTip(tr('Play') + ' / ' + tr('Pause'))
        self.next_btn.setToolTip(tr('+1 frame'))
        self.fs_icon.setToolTip(tr('Fullscreen (F11)'))
        self._refresh_spec_badge()

    def _toggle_quad(self, visible):
        self.quad_scopes.setVisible(visible)
        if not visible:
            self.quad_scopes.set_analysis(None)
        self.owner.scope_feed.flush()

    def showEvent(self, event):
        super().showEvent(event)
        self.owner.scope_feed.flush()

    def hideEvent(self, event):
        self.sync_image(QImage())
        super().hideEvent(event)

    def _refresh_spec_badge(self, *_):
        proj = self.owner.project
        fps = float(proj.fps)
        fps_txt = f'{int(round(fps))}' if abs(fps - round(fps)) < 1e-3 else f'{fps:.2f}'
        if self._kind == 'mirror':
            status = tr('Unverified · scopes off')
        elif self._kind == 'none':
            status = tr('No preview frame')
        elif self._pending:
            status = tr('Updating · previous proxy') if self._kind == 'proxy' else tr('Updating · previous preview')
        elif self._kind == 'proxy':
            status = tr('Live proxy · 8-bit RGB · unverified')
        else:
            status = tr('Sampled RGB8 · Rec.709 preview')
        self.spec_badge.setText(f'{proj.width}×{proj.height} · {fps_txt} fps\n{status}')
        tip = scope_description(self._kind == 'proxy', self.quad_scopes._data)
        self.spec_badge.setToolTip(tip)
        self.quad_scopes.setAccessibleDescription(str(status))
        self.quad_scopes.setToolTip(tip + '\n\n' + tr(VECTOR_EXPLANATION))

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

    def sync_image(self, image: QImage, *, kind='mirror', frame=None, data=None, pending=False):
        """Present an owner-validated snapshot, never infer a colorspace from a pixmap."""
        from .timeline_interchange import frames_to_smpte
        project = self.owner.project
        if image.isNull():
            kind, data, pending = 'none', None, False
        self.canvas.set_frame(image, (project.width, project.height))
        self._kind = kind
        self._pending = pending and self.quad_scopes.isVisible()
        self.quad_scopes.set_analysis(data if self.quad_scopes.isVisible() else None)
        self._refresh_spec_badge()
        # A player's positionChanged may arrive after the displayed frame.
        at = self.owner.timeline.playhead if frame is None else frame
        self.timecode_label.setText(f'{frames_to_smpte(at, project.fps)} / '
                                    f'{frames_to_smpte(project.duration_frames, project.fps)}')
        blocked = self.scrub.blockSignals(True)
        try:
            self.scrub.setMaximum(max(0, project.duration_frames - 1))
            self.scrub.setValue(at)
        finally:
            self.scrub.blockSignals(blocked)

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
                self.scope_feed.flush()
                self.statusBar().showMessage(tr('Dual-Screen layout active — drag monitor to Screen 2 or press F11 for fullscreen.'), 5000)

        if persist and hasattr(self, 'workspace_settings'):
            self.workspace_settings.setValue('layout_mode', mode)
            self.workspace_settings.sync()
