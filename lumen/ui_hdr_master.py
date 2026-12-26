"""10-bit HDR10 / HLG Mastering Studio Dialog with Live PQ/HLG Nit Waveform Scope."""
from __future__ import annotations

import copy
from pathlib import Path
import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QLabel,
    QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from .hdr_master import HDRScopeStats, compute_hdr_nit_scope, export_hdr_master
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


class _HDRNitScopeWidget(QWidget):
    """Logarithmic 0..10000 nits HDR waveform scope with 100/400/1000/4000 nit graticules."""

    _GRID_NITS = (100.0, 400.0, 1000.0, 4000.0, 10000.0)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 180)
        self._stats: HDRScopeStats | None = None

    def set_stats(self, stats: HDRScopeStats | None):
        self._stats = stats
        self.update()

    @staticmethod
    def _nit_to_y(nits: float, rect: QRectF) -> float:
        # Log10 scale from 1 nit -> 10000 nits
        norm = math.log10(max(1.0, min(10000.0, float(nits)))) / 4.0
        return rect.bottom() - norm * rect.height()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#090B11'))
        plot = QRectF(self.rect()).adjusted(54, 14, -14, -22)
        p.setPen(QColor('#1E2436'))
        p.drawRect(plot)

        for n in self._GRID_NITS:
            y = self._nit_to_y(n, plot)
            p.setPen(QPen(QColor('#F59E0B' if n == 1000.0 else '#242B40'), 1, Qt.PenStyle.DashLine))
            p.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
            p.setPen(QColor('#F5C451' if n == 1000.0 else '#7B84A0'))
            p.drawText(QRectF(4, y - 8, 46, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f'{int(n)}')

        if self._stats is None or not self._stats.column_max_nits:
            p.setPen(QColor('#6C738B'))
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, tr('No frame loaded for HDR scope'))
            return

        cols = len(self._stats.column_max_nits)
        bw = plot.width() / max(1, cols)
        for idx, (mx, av) in enumerate(zip(self._stats.column_max_nits, self._stats.column_avg_nits)):
            x = plot.left() + idx * bw
            y_max = self._nit_to_y(mx, plot)
            y_avg = self._nit_to_y(av, plot)
            bar_col = QColor('#F43F5E') if mx > 1000.0 else QColor('#38BDF8')
            bar_col.setAlpha(150)
            p.fillRect(QRectF(x, y_max, max(1.5, bw - 1), plot.bottom() - y_max), bar_col)
            p.setPen(QPen(QColor('#FDE047'), 2))
            p.drawLine(int(x), int(y_avg), int(x + bw), int(y_avg))

        footer = (
            f'Peak: {self._stats.peak_nits:.0f} nits · Avg: {self._stats.avg_nits:.0f} nits · '
            f'P99: {self._stats.p99_nits:.0f} nits · >1000 nits: {self._stats.over_1000_pct:.1f}%'
        )
        p.setPen(QColor('#C8D0E8'))
        p.drawText(QRectF(plot.left(), plot.bottom() + 3, plot.width(), 18), Qt.AlignmentFlag.AlignLeft, footer)


class HDRMasterDialog(QDialog):
    """Inspect HDR nit scope and export true 10-bit BT.2020 HDR10 (PQ) or HLG master MP4."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('HDR10 / HLG 10-bit Mastering & Nit Scope'))
        self.resize(560, 440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        intro = QLabel(tr('Inspect logarithmic 0–10,000 nit luminance distribution and deliver 10-bit BT.2020 HEVC masters with full SMPTE ST 2084 (HDR10) or ARIB STD-B67 (HLG) metadata.'))
        intro.setWordWrap(True)
        intro.setProperty('secondaryText', True)
        layout.addWidget(intro)

        self.scope = _HDRNitScopeWidget(self)
        layout.addWidget(self.scope, 1)

        form = QFormLayout()
        form.setSpacing(8)
        self.std_combo = QComboBox()
        self.std_combo.addItem(tr('HDR10 · SMPTE ST 2084 PQ · BT.2020 10-bit'), 'pq_hdr10')
        self.std_combo.addItem(tr('HLG · ARIB STD-B67 · BT.2020 10-bit'), 'hlg')
        self.std_combo.currentIndexChanged.connect(self._refresh_scope)
        form.addRow(tr('HDR Transfer Standard'), self.std_combo)

        self.max_cll_spin = QSpinBox()
        self.max_cll_spin.setRange(200, 10000)
        self.max_cll_spin.setValue(1000)
        self.max_cll_spin.setSuffix(' nits')
        form.addRow(tr('MaxCLL (Peak Luminance)'), self.max_cll_spin)

        self.max_fall_spin = QSpinBox()
        self.max_fall_spin.setRange(100, 4000)
        self.max_fall_spin.setValue(400)
        self.max_fall_spin.setSuffix(' nits')
        form.addRow(tr('MaxFALL (Frame Average)'), self.max_fall_spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox()
        export_btn = QPushButton(tr('Export 10-bit HDR Master…'))
        export_btn.setObjectName('primary')
        close_btn = QPushButton(tr('Close'))
        buttons.addButton(export_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(close_btn, QDialogButtonBox.ButtonRole.RejectRole)
        export_btn.clicked.connect(self._export)
        close_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._refresh_scope()
        apply_ui_layout_tokens(self)

    def _refresh_scope(self):
        from .live_preview_cache import render_live_composite_frame
        rgb_u8 = render_live_composite_frame(self._window.project, self._window.timeline.playhead, max_width=480)
        if rgb_u8 is not None:
            stats = compute_hdr_nit_scope(rgb_u8.astype('float32') / 255.0, standard=self.std_combo.currentData())
            self.scope.set_stats(stats)
        else:
            self.scope.set_stats(None)

    def _export(self):
        win = self._window
        if not win.project.clips:
            QMessageBox.information(self, tr('Timeline is empty'), tr('Add at least one clip to the timeline before exporting.'))
            return
        std = self.std_combo.currentData()
        max_cll = int(self.max_cll_spin.value())
        max_fall = min(max_cll, int(self.max_fall_spin.value()))
        path, _ = QFileDialog.getSaveFileName(
            self, tr('Export 10-bit HDR Master MP4'), str(Path.home() / f'cutcat_{std}_10bit.mp4'), tr('MP4 video (*.mp4)')
        )
        if not path:
            return
        if not path.lower().endswith('.mp4'):
            path += '.mp4'
        snapshot = copy.deepcopy(win.project)
        self.accept()
        win.start_job(
            tr('Exporting 10-bit HDR master…'),
            lambda cancel, progress: export_hdr_master(
                snapshot, path, standard=std, max_cll=max_cll, max_fall=max_fall,
                peak_nits=max_cll, cancel=cancel, progress=progress,
            ),
            lambda result: QMessageBox.information(win, tr('Export complete'), tr('10-bit HDR master saved:\n{path}', path=result)),
            'export',
        )


def open_hdr_master_dialog(window):
    dlg = HDRMasterDialog(window)
    dlg.exec()
    dlg.deleteLater()
