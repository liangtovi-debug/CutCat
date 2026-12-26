"""Visual Multi-Node Color Grading Graph Editor Dialog (Serial / Parallel / Layer / Outside + Power Windows)."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QVBoxLayout, QWidget,
)

from .color_node_graph import COLOR_NODE_KINDS, COLOR_NODE_MASKS, ColorGraphNode
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


class _NodeGraphCanvas(QWidget):
    """Interactive visual node-flow diagram with cubic Bezier cables."""

    node_selected = Signal(int)

    _KIND_COLORS = {
        'serial': '#7C5CFF',
        'parallel': '#38BDF8',
        'layer': '#F59E0B',
        'outside': '#EC4899',
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(580, 190)
        self.nodes: list[ColorGraphNode] = []
        self.selected_idx: int = -1
        self._rects: list[QRectF] = []

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#0C0E15'))
        # Subtle grid dots
        p.setPen(QColor('#1C2130'))
        for gx in range(16, self.width(), 24):
            for gy in range(16, self.height(), 24):
                p.drawPoint(gx, gy)

        in_rect = QRectF(14, self.height() * 0.5 - 18, 44, 36)
        out_rect = QRectF(self.width() - 58, self.height() * 0.5 - 18, 44, 36)
        p.setBrush(QColor('#181D2B'))
        p.setPen(QPen(QColor('#3E4863'), 1.2))
        p.drawRoundedRect(in_rect, 6, 6)
        p.drawRoundedRect(out_rect, 6, 6)
        p.setPen(QColor('#A8B2CC'))
        p.drawText(in_rect, Qt.AlignmentFlag.AlignCenter, 'IN')
        p.drawText(out_rect, Qt.AlignmentFlag.AlignCenter, 'OUT')

        self._rects = []
        n = len(self.nodes)
        if n == 0:
            self._draw_cable(p, QPointF(in_rect.right(), in_rect.center().y()),
                             QPointF(out_rect.left(), out_rect.center().y()), '#4B5572')
            return
        avail_w = max(120.0, out_rect.left() - in_rect.right() - 28.0)
        card_w = min(116.0, max(72.0, (avail_w - (n - 1) * 18.0) / n))
        card_h = 62.0
        step = (avail_w - card_w) / max(1, n - 1) if n > 1 else 0.0
        start_x = in_rect.right() + 14.0 if n > 1 else (in_rect.right() + out_rect.left() - card_w) * 0.5
        prev_out = QPointF(in_rect.right(), in_rect.center().y())
        for idx, node in enumerate(self.nodes):
            y_off = -24.0 if (node.kind == 'parallel' and idx % 2 == 0) else (24.0 if node.kind == 'parallel' else 0.0)
            cx = start_x + idx * step
            cy = self.height() * 0.5 - card_h * 0.5 + y_off
            rect = QRectF(cx, cy, card_w, card_h)
            self._rects.append(rect)
            col = self._KIND_COLORS.get(node.kind, '#7C5CFF')
            self._draw_cable(p, prev_out, QPointF(rect.left(), rect.center().y()), col)
            p.setBrush(QColor('#181B29') if node.enabled else QColor('#12131B'))
            p.setPen(QPen(QColor('#FFFFFF' if idx == self.selected_idx else col), 2.2 if idx == self.selected_idx else 1.2))
            p.drawRoundedRect(rect, 8, 8)
            p.setBrush(QColor(col))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(rect.left() + 6, rect.top() + 6, rect.width() - 12, 4), 2, 2)
            p.setPen(QColor('#F1F3FA') if node.enabled else QColor('#6D748C'))
            p.drawText(rect.adjusted(6, 14, -6, -22), Qt.AlignmentFlag.AlignCenter,
                       f'{idx + 1:02d} {node.name[:10]}')
            p.setPen(QColor(col))
            badge = f'{node.kind.upper()}' + (' · ◐' if node.mask_shape != 'none' else '')
            p.drawText(rect.adjusted(4, 38, -4, -4), Qt.AlignmentFlag.AlignCenter, badge)
            if node.kind != 'parallel':
                prev_out = QPointF(rect.right(), rect.center().y())
        self._draw_cable(p, QPointF(self._rects[-1].right(), self._rects[-1].center().y()),
                         QPointF(out_rect.left(), out_rect.center().y()), '#7C5CFF')

    @staticmethod
    def _draw_cable(painter: QPainter, a: QPointF, b: QPointF, hex_col: str):
        path = QPainterPath(a)
        dx = max(18.0, abs(b.x() - a.x()) * 0.45)
        path.cubicTo(QPointF(a.x() + dx, a.y()), QPointF(b.x() - dx, b.y()), b)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(hex_col), 1.8))
        painter.drawPath(path)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        for idx, rect in enumerate(self._rects):
            if rect.contains(event.position()):
                self.selected_idx = idx
                self.node_selected.emit(idx)
                self.update()
                return


class ColorNodeGraphDialog(QDialog):
    """Interactive Multi-Node Color Graph Editor for the selected timeline clip."""

    def __init__(self, window, clip_id: str):
        super().__init__(window)
        self._window = window
        self._clip_id = clip_id
        clip = next(c for c in window.project.clips if c.id == clip_id)
        self._clip = clip
        self._nodes: list[ColorGraphNode] = deepcopy(list(getattr(clip.grade, 'node_graph', ())))
        if not self._nodes:
            self._nodes = [ColorGraphNode(id=f'n-{uuid4().hex[:6]}', name=tr('Primary Grade'), kind='serial')]

        self.setWindowTitle(tr('Color Node Graph Editor (Serial / Parallel / Layer / Outside)'))
        self.resize(740, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        for kind, lbl in (
            ('serial', tr('+ Serial')),
            ('parallel', tr('+ Parallel')),
            ('layer', tr('+ Layer')),
            ('outside', tr('+ Outside')),
        ):
            btn = QPushButton(lbl)
            btn.setObjectName('timelineChip')
            btn.clicked.connect(lambda _c=False, k=kind: self._add_node(k))
            bar.addWidget(btn)
        self.del_btn = QPushButton(tr('Delete Node'))
        self.del_btn.clicked.connect(self._delete_selected)
        bar.addStretch(1)
        bar.addWidget(self.del_btn)
        layout.addLayout(bar)

        self.canvas = _NodeGraphCanvas(self)
        self.canvas.nodes = self._nodes
        self.canvas.selected_idx = 0
        self.canvas.node_selected.connect(self._load_node)
        layout.addWidget(self.canvas)

        form = QFormLayout()
        form.setSpacing(6)
        self.name_edit = QLineEdit()
        self.name_edit.textEdited.connect(self._sync_from_fields)
        self.enabled_check = QCheckBox(tr('Node enabled'))
        self.enabled_check.toggled.connect(self._sync_from_fields)
        self.kind_combo = QComboBox()
        _kind_labels = {
            'serial': tr('Serial Node'),
            'parallel': tr('Parallel Node'),
            'layer': tr('Layer Node'),
            'outside': tr('Outside Node'),
        }
        for k in COLOR_NODE_KINDS:
            self.kind_combo.addItem(_kind_labels.get(k, k.capitalize()), k)
        self.kind_combo.currentIndexChanged.connect(self._sync_from_fields)
        form.addRow(tr('Node name'), self.name_edit)
        form.addRow(tr('Node type'), self.kind_combo)
        form.addRow('', self.enabled_check)

        self._spins: dict[str, QDoubleSpinBox] = {}
        for key, lbl, lo, hi, step in (
            ('exposure', tr('Exposure (stops)'), -3.0, 3.0, 0.05),
            ('contrast', tr('Contrast'), 0.2, 2.5, 0.05),
            ('saturation', tr('Saturation'), 0.0, 2.5, 0.05),
            ('temperature', tr('Temperature'), -1.0, 1.0, 0.02),
            ('tint', tr('Tint'), -1.0, 1.0, 0.02),
            ('blend_weight', tr('Mix weight'), 0.0, 1.0, 0.05),
        ):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi); sp.setSingleStep(step); sp.setDecimals(2)
            sp.valueChanged.connect(self._sync_from_fields)
            self._spins[key] = sp
            form.addRow(lbl, sp)

        self.mask_combo = QComboBox()
        _mask_labels = {
            'none': tr('No Window'),
            'ellipse': tr('Ellipse Window'),
            'rectangle': tr('Rectangle Window'),
        }
        for ms in COLOR_NODE_MASKS:
            self.mask_combo.addItem(_mask_labels.get(ms, ms.capitalize()), ms)
        self.mask_combo.currentIndexChanged.connect(self._sync_from_fields)
        self.mask_invert = QCheckBox(tr('Invert power window'))
        self.mask_invert.toggled.connect(self._sync_from_fields)
        form.addRow(tr('Power window'), self.mask_combo)
        form.addRow('', self.mask_invert)

        lut_row = QHBoxLayout()
        self.lut_edit = QLineEdit()
        self.lut_edit.setPlaceholderText(tr('Optional node 3D .cube LUT'))
        self.lut_edit.textChanged.connect(self._sync_from_fields)
        lut_btn = QPushButton(tr('Browse…'))
        lut_btn.clicked.connect(self._browse_lut)
        lut_row.addWidget(self.lut_edit, 1)
        lut_row.addWidget(lut_btn)
        form.addRow(tr('Node 3D LUT'), lut_row)
        layout.addLayout(form)

        buttons = QDialogButtonBox()
        apply_btn = QPushButton(tr('Apply Node Graph'))
        apply_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(apply_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        apply_btn.clicked.connect(self._commit)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._loading = False
        self._load_node(0)
        apply_ui_layout_tokens(self)

    def _add_node(self, kind: str):
        if len(self._nodes) >= 16:
            return
        self._nodes.append(ColorGraphNode(
            id=f'n-{uuid4().hex[:6]}',
            name=f'{kind.capitalize()} {len(self._nodes) + 1}',
            kind=kind,
        ))
        self.canvas.selected_idx = len(self._nodes) - 1
        self._load_node(self.canvas.selected_idx)
        self.canvas.update()

    def _delete_selected(self):
        idx = self.canvas.selected_idx
        if 0 <= idx < len(self._nodes):
            self._nodes.pop(idx)
            self.canvas.selected_idx = min(idx, len(self._nodes) - 1)
            self._load_node(self.canvas.selected_idx)
            self.canvas.update()

    def _load_node(self, idx: int):
        self._loading = True
        try:
            if not 0 <= idx < len(self._nodes):
                return
            n = self._nodes[idx]
            self.name_edit.setText(n.name)
            self.enabled_check.setChecked(n.enabled)
            self.kind_combo.setCurrentIndex(max(0, self.kind_combo.findData(n.kind)))
            for k, sp in self._spins.items():
                sp.setValue(float(getattr(n, k)))
            self.mask_combo.setCurrentIndex(max(0, self.mask_combo.findData(n.mask_shape)))
            self.mask_invert.setChecked(bool(n.mask_invert))
            self.lut_edit.setText(n.lut_path or '')
        finally:
            self._loading = False

    def _sync_from_fields(self, *_):
        if self._loading:
            return
        idx = self.canvas.selected_idx
        if not 0 <= idx < len(self._nodes):
            return
        n = self._nodes[idx]
        n.name = self.name_edit.text().strip() or n.name
        n.enabled = bool(self.enabled_check.isChecked())
        n.kind = str(self.kind_combo.currentData() or 'serial')
        for k, sp in self._spins.items():
            setattr(n, k, float(sp.value()))
        n.mask_shape = str(self.mask_combo.currentData() or 'none')
        n.mask_invert = bool(self.mask_invert.isChecked())
        n.lut_path = self.lut_edit.text().strip()
        self.canvas.update()

    def _browse_lut(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Select 3D LUT (.cube)'), str(Path.home()), tr('3D LUT (*.cube)'))
        if path:
            self.lut_edit.setText(path)

    def _commit(self):
        grade = deepcopy(self._clip.grade)
        grade.enabled = True
        grade.node_graph = deepcopy(self._nodes)
        self._window.edit(lambda: self._window.editor.update_clip(self._clip_id, grade=grade))
        self._window.statusBar().showMessage(
            tr('Applied Color Node Graph ({count} nodes, single Undo).', count=len(self._nodes)), 4000
        )
        self.accept()


def open_color_node_graph_dialog(window):
    clip = window.selected_clip()
    if clip is None or not window.project.is_video_track(clip.track):
        QMessageBox.information(window, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
        return
    dlg = ColorNodeGraphDialog(window, clip.id)
    dlg.exec()
    dlg.deleteLater()
