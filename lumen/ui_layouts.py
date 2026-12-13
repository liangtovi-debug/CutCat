"""CapCut-style multi-layout presets: Standard, Portrait 9:16, Timeline Focus,
Color Studio & Dual-Screen Secondary Monitor.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget,
)

from .i18n import locale_events, tr


LAYOUT_MODES: tuple[tuple[str, str, str], ...] = (
    ('standard', 'Standard', 'Balanced horizontal studio layout: Media | Viewer & Scopes | Inspector + Timeline.'),
    ('portrait', 'Portrait 9:16', 'CapCut-style vertical editing layout: full-height 9:16 portrait monitor beside Media, Inspector & Timeline.'),
    ('timeline_focus', 'Timeline Focus', 'Expanded multi-track timeline workspace for AMV / beat-sync / FX track cutting.'),
    ('color_studio', 'Color Studio', 'Wide monitor, RGB scopes & expanded DaVinci Color Wheels inspector.'),
    ('dual_screen', 'Dual-Screen', 'Detach a live synced Second-Screen Monitor window (supports multi-display & F11 fullscreen) while Screen 1 maximizes Timeline & Inspector.'),
)


class _MirrorCanvas(QWidget):
    """Crisp live-mirrored canvas for the Dual-Screen Secondary Monitor window."""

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
        p.fillRect(self.rect(), QColor('#09090f'))
        if self._image.isNull():
            p.setPen(QColor('#7f7b9c'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr('Dual-Screen Monitor · waiting for timeline frame…'))
            return
        iw, ih = max(1, self._image.width()), max(1, self._image.height())
        rw, rh = max(1, self.width()), max(1, self.height())
        scale = min(rw / iw, rh / ih)
        dw, dh = iw * scale, ih * scale
        target = QRectF((rw - dw) / 2.0, (rh - dh) / 2.0, dw, dh)
        p.drawImage(target, self._image)
        if self._show_safe_guides:
            p.setPen(QPen(QColor(180, 156, 255, 72), 1.0, Qt.PenStyle.DashLine))
            p.drawRect(target.adjusted(dw * 0.05, dh * 0.05, -dw * 0.05, -dh * 0.05))


class SecondaryMonitorWindow(QWidget):
    """Detached Dual-Screen Monitor window with transport, safe zones & F11 fullscreen."""

    def __init__(self, owner):
        super().__init__(None, Qt.WindowType.Window)
        self.owner = owner
        self.setObjectName('secondaryMonitorWindow')
        self.setWindowTitle(tr('CutCat · Dual-Screen Monitor'))
        self.resize(920, 600)
        self.setStyleSheet('''
            QWidget#secondaryMonitorWindow { background: #0c0c13; color: #f0eef9; }
            QFrame#panelCard {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #161622, stop:1 #13131d);
                border: 1px solid #28283e; border-radius: 10px;
            }
            QLabel#timecodeReadout {
                color: #cab8ff; font-family: Consolas, monospace; font-size: 9.5pt; font-weight: 600;
                padding: 2px 6px; background: transparent;
            }
            QPushButton {
                background: #1f1f2e; border: 1px solid #313048; border-radius: 7px;
                padding: 4px 10px; color: #eae7f6; font-size: 8.5pt;
            }
            QPushButton:hover { background: #2a293f; border-color: #5b508a; color: #ffffff; }
            QPushButton:checked { background: #34285d; border-color: #9073f7; color: #f6f2ff; }
        ''')

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.canvas = _MirrorCanvas(self)
        root.addWidget(self.canvas, 1)

        bar = QFrame(self)
        bar.setObjectName('panelCard')
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(10, 6, 10, 6)
        bh.setSpacing(6)

        self.timecode_label = QLabel('00:00:00:00')
        self.timecode_label.setObjectName('timecodeReadout')
        bh.addWidget(self.timecode_label)

        self.play_btn = QPushButton(tr('Play / Pause'))
        self.play_btn.clicked.connect(owner.toggle_play)
        self.prev_btn = QPushButton('−1f')
        self.prev_btn.clicked.connect(lambda: owner.seek_frame(owner.timeline.playhead - 1))
        self.next_btn = QPushButton('+1f')
        self.next_btn.clicked.connect(lambda: owner.seek_frame(owner.timeline.playhead + 1))
        for b in (self.play_btn, self.prev_btn, self.next_btn):
            bh.addWidget(b)

        bh.addStretch()

        self.safe_btn = QPushButton(tr('Safe guides'))
        self.safe_btn.setCheckable(True)
        self.safe_btn.setChecked(True)
        self.safe_btn.toggled.connect(self.canvas.set_safe_guides)
        bh.addWidget(self.safe_btn)

        self.move_screen_btn = QPushButton(tr('Move to Screen 2'))
        self.move_screen_btn.clicked.connect(self.move_to_secondary_display)
        bh.addWidget(self.move_screen_btn)

        self.fullscreen_btn = QPushButton(tr('Fullscreen (F11)'))
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        bh.addWidget(self.fullscreen_btn)

        self.exit_btn = QPushButton(tr('Exit Dual-Screen'))
        self.exit_btn.clicked.connect(lambda: owner.apply_layout_mode('standard'))
        bh.addWidget(self.exit_btn)

        root.addWidget(bar)
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, lambda: self.showNormal() if self.isFullScreen() else None)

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
        self.canvas.set_frame(image, (self.owner.project.width, self.owner.project.height))
        if hasattr(self.owner, 'timecode_label'):
            self.timecode_label.setText(self.owner.timecode_label.text())

    def closeEvent(self, event):
        if (getattr(self.owner, '_layout_mode', 'standard') == 'dual_screen'
                and not getattr(self.owner, 'closing', False)
                and not getattr(self.owner, '_closing_secondary', False)):
            self.owner.apply_layout_mode('standard', persist=False)
        event.accept()


class WorkspaceLayoutsMixin:
    """Adds Standard / Portrait 9:16 / Timeline Focus / Color Studio / Dual-Screen layouts."""

    def init_layout_modes(self):
        self._layout_mode = 'standard'
        self.secondary_monitor: SecondaryMonitorWindow | None = None
        self._closing_secondary = False
        self._portrait_outer_split: QSplitter | None = None
        self._portrait_right_split: QSplitter | None = None

    def build_layout_switch(self) -> QComboBox:
        self.layout_mode_choice = QComboBox()
        self.layout_mode_choice.setObjectName('layoutModeChoice')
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
        if self._portrait_outer_split is not None:
            # Re-attach core cards cleanly into classic splitters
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
            self._portrait_right_split = None
            outer_layout.addWidget(self.vertical_split, 1)
            self.vertical_split.show()
            self.viewer_card.show()
            if hasattr(self, 'scopes'):
                self.scopes.setVisible(getattr(self, 'workspace_mode', 'simple') == 'professional')

    def _enter_portrait_hierarchy(self):
        """CapCut-style Portrait 9:16 layout: tall full-height 9:16 Monitor + right Media/Inspector & Timeline."""
        if self._portrait_outer_split is not None:
            return
        if hasattr(self, 'scopes'):
            self.scopes.hide()
        outer_layout = self.centralWidget().layout()
        outer_layout.removeWidget(self.vertical_split)
        self.vertical_split.hide()

        outer = QSplitter(Qt.Orientation.Horizontal)
        outer.setChildrenCollapsible(False)
        right = QSplitter(Qt.Orientation.Vertical)
        right.setChildrenCollapsible(False)

        # Top-right: Media + Inspector side-by-side; Left: full-height Portrait Monitor!
        self.main_split.addWidget(self.bin_card)
        self.main_split.addWidget(self.side_tabs)
        right.addWidget(self.main_split)
        right.addWidget(self.timeline_card)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)

        outer.addWidget(self.viewer_card)
        outer.addWidget(right)
        outer.setStretchFactor(0, 2)
        outer.setStretchFactor(1, 5)
        self.viewer_card.show()
        self.main_split.show()
        self.timeline_card.show()
        outer_layout.addWidget(outer, 1)

        self._portrait_outer_split = outer
        self._portrait_right_split = right
        total_w = max(1000, self.width())
        outer.setSizes([max(360, int(total_w * 0.31)), max(640, int(total_w * 0.69))])
        self.main_split.setSizes([240, max(360, int(total_w * 0.45))])
        right.setSizes([max(360, int(self.height() * 0.58)), max(220, int(self.height() * 0.36))])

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
            if auto_canvas and self.project.width > self.project.height:
                self.edit(lambda: self.editor.set_canvas_size(1080, 1920))
            self.statusBar().showMessage(tr('Portrait 9:16 layout active — tall vertical preview for vertical footage.'), 4000)
        else:
            self._restore_classic_hierarchy()
            total_w = max(1000, self.width())
            total_h = max(700, self.height())
            if mode == 'standard':
                self.viewer_card.show()
                self.main_split.setSizes([int(total_w * 0.21), int(total_w * 0.44), int(total_w * 0.35)])
                self.vertical_split.setSizes([int(total_h * 0.62), int(total_h * 0.32)])
            elif mode == 'timeline_focus':
                self.viewer_card.show()
                self.main_split.setSizes([int(total_w * 0.20), int(total_w * 0.46), int(total_w * 0.34)])
                self.vertical_split.setSizes([int(total_h * 0.42), int(total_h * 0.52)])
            elif mode == 'color_studio':
                self.viewer_card.show()
                self.main_split.setSizes([195, int(total_w * 0.46), max(460, int(total_w * 0.39))])
                self.vertical_split.setSizes([int(total_h * 0.70), int(total_h * 0.24)])
                if hasattr(self, 'inspector') and hasattr(self, 'side_tabs'):
                    self.side_tabs.setCurrentWidget(self.inspector)
                    self.inspector_tabs.setCurrentIndex(1)
            elif mode == 'dual_screen':
                self.viewer_card.hide()
                self.main_split.setSizes([int(total_w * 0.34), 0, int(total_w * 0.66)])
                self.vertical_split.setSizes([int(total_h * 0.48), int(total_h * 0.46)])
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
