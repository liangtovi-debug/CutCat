"""Visual obsidian-lavender Picture-in-Picture & Split-Screen Studio dialog."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from .i18n import tr
from .pip_layout import compute_pip_layout

_TILES: tuple[tuple[str, str, tuple[float, float, float, float]], ...] = (
    ('pip_tl', 'Top-Left PiP', (0.06, 0.08, 0.36, 0.36)),
    ('pip_tr', 'Top-Right PiP', (0.58, 0.08, 0.36, 0.36)),
    ('split_left', 'Left Split 50%', (0.02, 0.04, 0.47, 0.92)),
    ('pip_bl', 'Bottom-Left PiP', (0.06, 0.56, 0.36, 0.36)),
    ('pip_br', 'Bottom-Right PiP', (0.58, 0.56, 0.36, 0.36)),
    ('split_right', 'Right Split 50%', (0.51, 0.04, 0.47, 0.92)),
    ('split_top', 'Top Split 50%', (0.04, 0.04, 0.92, 0.44)),
    ('split_bottom', 'Bottom Split 50%', (0.04, 0.52, 0.92, 0.44)),
    ('full', 'Full Screen Reset', (0.04, 0.04, 0.92, 0.92)),
)


class _PipLayoutTile(QPushButton):
    """Clickable mini-screen schematic showing exact PiP / split-screen placement."""

    def __init__(self, layout_id: str, label: str, box: tuple[float, float, float, float], parent=None):
        super().__init__(parent)
        self.layout_id = layout_id
        self._label = label
        self._box = box
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(134, 78)
        self.setToolTip(tr(label))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        checked = self.isChecked()
        painter.setBrush(QColor('#231e3d' if checked else '#161424'))
        painter.setPen(QPen(QColor('#a589ff' if checked else '#2d2944'), 1.6 if checked else 1.0))
        painter.drawRoundedRect(rect, 8, 8)

        # Mini 16:9 canvas screen inside top area
        screen = QRectF(rect.left() + 18, rect.top() + 8, rect.width() - 36, 44)
        painter.setBrush(QColor('#0d0c16'))
        painter.setPen(QPen(QColor('#353052'), 1))
        painter.drawRoundedRect(screen, 4, 4)

        bx, by, bw, bh = self._box
        sub = QRectF(
            screen.left() + screen.width() * bx,
            screen.top() + screen.height() * by,
            screen.width() * bw,
            screen.height() * bh,
        )
        painter.setBrush(QColor('#8b6dff' if checked else '#4b3f82'))
        painter.setPen(QPen(QColor('#d2c4ff' if checked else '#7768b8'), 1))
        painter.drawRoundedRect(sub, 3, 3)

        painter.setPen(QColor('#f4f2ff' if checked else '#c4bfdc'))
        font = painter.font()
        font.setPointSize(8)
        font.setBold(checked)
        painter.setFont(font)
        painter.drawText(QRectF(rect.left() + 4, rect.bottom() - 21, rect.width() - 8, 18),
                         Qt.AlignmentFlag.AlignCenter, tr(self._label))


class PipLayoutDialog(QDialog):
    """One-click PiP & Split-Screen Studio dialog (single atomic Undo step)."""

    def __init__(self, window, clip, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.clip_id = clip.id
        self.setObjectName('pipLayoutDialog')
        self.setWindowTitle(tr('PiP & Split-Screen Studio'))
        self.setMinimumWidth(460)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        intro = QLabel(tr('Click a visual layout tile to position this video clip with transparent exterior compositing (reveals V1 underneath).'))
        intro.setWordWrap(True)
        root.addWidget(intro)

        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        self.tiles: dict[str, _PipLayoutTile] = {}
        self.selected_layout = 'pip_br'
        for idx, (lid, label, box) in enumerate(_TILES):
            tile = _PipLayoutTile(lid, label, box)
            tile.clicked.connect(lambda _c=False, key=lid: self._select_tile(key))
            self.tiles[lid] = tile
            grid.addWidget(tile, idx // 3, idx % 3)
        root.addWidget(grid_host, 0, Qt.AlignmentFlag.AlignCenter)

        form = QFormLayout()
        form.setSpacing(8)
        self.pip_scale_spin = QDoubleSpinBox()
        self.pip_scale_spin.setRange(20.0, 65.0)
        self.pip_scale_spin.setSingleStep(2.0)
        self.pip_scale_spin.setDecimals(0)
        self.pip_scale_spin.setValue(36.0)
        self.pip_scale_spin.setSuffix(' %')
        self.pip_scale_spin.setKeyboardTracking(False)
        self.pip_scale_spin.valueChanged.connect(self._refresh_readout)
        form.addRow(tr('Corner PiP size'), self.pip_scale_spin)

        self.entrance_combo = QComboBox()
        self.entrance_combo.addItem(tr('Static (no entrance animation)'), 'none')
        self.entrance_combo.addItem(tr('Bezier Slide-In · Expo Whip'), 'slide_in')
        self.entrance_combo.addItem(tr('Bezier Pop-In · Elastic Bounce'), 'pop_in')
        self.entrance_combo.currentIndexChanged.connect(self._refresh_readout)
        form.addRow(tr('Entrance motion'), self.entrance_combo)
        root.addLayout(form)

        self.readout_label = QLabel('')
        self.readout_label.setWordWrap(True)
        self.readout_label.setStyleSheet(
            'background: #1a172c; border: 1px solid #322d52; border-radius: 8px; '
            'padding: 7px 10px; color: #dcd8f5; font-family: Consolas, monospace; font-size: 11px;'
        )
        root.addWidget(self.readout_label)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel_btn = QPushButton(tr('Cancel'))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr('Apply Layout'))
        self.apply_btn.setProperty('primary', True)
        self.apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_btn.clicked.connect(self._apply)
        actions.addWidget(cancel_btn)
        actions.addWidget(self.apply_btn)
        root.addLayout(actions)

        self._select_tile('pip_br')

    def _select_tile(self, layout_id: str):
        self.selected_layout = layout_id
        for key, tile in self.tiles.items():
            tile.setChecked(key == layout_id)
        is_corner = layout_id.startswith('pip_')
        self.pip_scale_spin.setEnabled(is_corner)
        self.entrance_combo.setEnabled(layout_id != 'full')
        self._refresh_readout()

    def _refresh_readout(self):
        project = self.window.project
        clip = next((c for c in project.clips if c.id == self.clip_id), None)
        dur = clip.duration if clip else 60
        plan = compute_pip_layout(
            self.selected_layout, project.width, project.height, dur,
            pip_scale=self.pip_scale_spin.value() / 100.0,
            entrance='none' if self.selected_layout == 'full' else self.entrance_combo.currentData(),
        )
        tr_t = plan.transform
        keys_note = f' · {len(plan.motion_keyframes)} Bezier keys' if plan.motion_keyframes else ''
        self.readout_label.setText(
            f'X={tr_t.x:+.1f} px  Y={tr_t.y:+.1f} px  Scale={tr_t.scale * 100:.0f}%  '
            f'AlphaOuter={"ON" if plan.composite.transparent_outside_transform else "OFF"}{keys_note}'
        )

    def _apply(self):
        layout_id = self.selected_layout
        pip_scale = self.pip_scale_spin.value() / 100.0
        entrance = 'none' if layout_id == 'full' else self.entrance_combo.currentData()
        ok = self.window.edit(lambda: self.window.editor.apply_clip_pip_layout(
            self.clip_id, layout_id, pip_scale=pip_scale, entrance=entrance,
        ))
        if ok is not None:
            self.accept()
