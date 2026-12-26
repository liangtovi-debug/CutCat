"""Interactive 5-Band Parametric FFT EQ, Audio DSP Rack & VST3/AU Plugin Discovery Dialog."""
from __future__ import annotations

from copy import deepcopy
import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton, QTabWidget,
    QVBoxLayout, QWidget,
)

from .audio_fx_rack import (
    AudioEqBand, AudioFxRack, DEFAULT_EQ_FREQS, REVERB_PRESETS,
    VOICE_EFFECT_PRESETS, compute_audio_fft_spectrum, discover_external_audio_plugins,
)
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


class _ParametricEQCanvas(QWidget):
    """Draggable 5-band Parametric EQ response curve overlaid on real clip FFT audio spectrum."""

    bands_changed = Signal()

    def __init__(self, bands: list[AudioEqBand], parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 210)
        self.bands: list[AudioEqBand] = list(bands)
        self.fft_freqs: list[float] = []
        self.fft_db: list[float] = []
        self._drag_idx: int | None = None

    def set_spectrum(self, freqs: list[float], db_vals: list[float]):
        self.fft_freqs = list(freqs)
        self.fft_db = list(db_vals)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(42, 14, -14, -24)

    @staticmethod
    def _freq_to_x(freq: float, plot: QRectF) -> float:
        lo, hi = math.log10(20.0), math.log10(20000.0)
        t = (math.log10(max(20.0, min(20000.0, freq))) - lo) / (hi - lo)
        return plot.left() + t * plot.width()

    @staticmethod
    def _x_to_freq(x: float, plot: QRectF) -> float:
        t = max(0.0, min(1.0, (x - plot.left()) / max(1.0, plot.width())))
        lo, hi = math.log10(20.0), math.log10(20000.0)
        return 10.0 ** (lo + t * (hi - lo))

    @staticmethod
    def _db_to_y(db: float, plot: QRectF) -> float:
        t = (max(-18.0, min(18.0, db)) + 18.0) / 36.0
        return plot.bottom() - t * plot.height()

    @staticmethod
    def _y_to_db(y: float, plot: QRectF) -> float:
        t = max(0.0, min(1.0, (plot.bottom() - y) / max(1.0, plot.height())))
        return -18.0 + t * 36.0

    def _combined_gain_db(self, freq: float) -> float:
        total = 0.0
        lf = math.log2(max(20.0, freq))
        for b in self.bands:
            bw = 1.0 / max(0.3, float(b.q))
            d = (lf - math.log2(max(20.0, b.freq_hz))) / max(0.15, bw)
            total += float(b.gain_db) * math.exp(-0.5 * d * d)
        return max(-18.0, min(18.0, total))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#0A0C12'))
        plot = self._plot_rect()
        p.setPen(QColor('#1E2436'))
        p.drawRect(plot)

        # Frequency & dB grid lines
        for f_grid, lbl in ((50, '50'), (100, '100'), (250, '250'), (1000, '1k'), (4000, '4k'), (10000, '10k')):
            x = self._freq_to_x(f_grid, plot)
            p.setPen(QColor('#1C2131'))
            p.drawLine(int(x), int(plot.top()), int(x), int(plot.bottom()))
            p.setPen(QColor('#7A829C'))
            p.drawText(QRectF(x - 18, plot.bottom() + 2, 36, 18), Qt.AlignmentFlag.AlignCenter, lbl)
        for db_g in (-12, -6, 0, 6, 12):
            y = self._db_to_y(db_g, plot)
            p.setPen(QColor('#2E3650' if db_g == 0 else '#191E2D'))
            p.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
            p.setPen(QColor('#7A829C'))
            p.drawText(QRectF(2, y - 8, 36, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f'{db_g:+d}')

        # Real-time FFT spectrum background fill
        if self.fft_freqs and len(self.fft_freqs) == len(self.fft_db):
            spec_path = QPainterPath()
            for idx, (ff, db) in enumerate(zip(self.fft_freqs, self.fft_db)):
                x = self._freq_to_x(ff, plot)
                norm = max(0.0, min(1.0, (db + 60.0) / 60.0))
                y = plot.bottom() - norm * plot.height() * 0.85
                if idx == 0:
                    spec_path.moveTo(x, plot.bottom())
                    spec_path.lineTo(x, y)
                else:
                    spec_path.lineTo(x, y)
            spec_path.lineTo(self._freq_to_x(self.fft_freqs[-1], plot), plot.bottom())
            spec_path.closeSubpath()
            p.setBrush(QColor(45, 212, 191, 48))
            p.setPen(QPen(QColor(45, 212, 191, 120), 1.0))
            p.drawPath(spec_path)

        # Combined Parametric EQ response curve
        eq_path = QPainterPath()
        steps = 120
        for i in range(steps + 1):
            x = plot.left() + (i / steps) * plot.width()
            g = self._combined_gain_db(self._x_to_freq(x, plot))
            y = self._db_to_y(g, plot)
            if i == 0:
                eq_path.moveTo(x, y)
            else:
                eq_path.lineTo(x, y)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor('#A78BFA'), 2.2))
        p.drawPath(eq_path)

        # Draggable band nodes
        for idx, b in enumerate(self.bands):
            cx = self._freq_to_x(b.freq_hz, plot)
            cy = self._db_to_y(b.gain_db, plot)
            p.setBrush(QColor('#F59E0B' if idx == self._drag_idx else '#7C5CFF'))
            p.setPen(QPen(QColor('#FFFFFF'), 1.5))
            p.drawEllipse(QPointF(cx, cy), 6.5, 6.5)
            p.setPen(QColor('#E5E8F5'))
            p.drawText(QRectF(cx - 26, cy - 22, 52, 16), Qt.AlignmentFlag.AlignCenter, f'{b.gain_db:+.1f}dB')

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        plot = self._plot_rect()
        for idx, b in enumerate(self.bands):
            pt = QPointF(self._freq_to_x(b.freq_hz, plot), self._db_to_y(b.gain_db, plot))
            if (pt - event.position()).manhattanLength() <= 14.0:
                self._drag_idx = idx
                return

    def mouseMoveEvent(self, event):
        if self._drag_idx is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        plot = self._plot_rect()
        b = self.bands[self._drag_idx]
        nf = round(self._x_to_freq(event.position().x(), plot), 1)
        ng = round(self._y_to_db(event.position().y(), plot), 1)
        self.bands[self._drag_idx] = AudioEqBand(freq_hz=nf, gain_db=ng, q=b.q)
        self.bands_changed.emit()
        self.update()

    def mouseReleaseEvent(self, _event):
        self._drag_idx = None


class AudioFxRackDialog(QDialog):
    """Pro Audio DSP Rack: 5-band Parametric FFT EQ, De-Esser, Gate, Reverb, Voice FX & Plugin Scanner."""

    def __init__(self, window, clip_id: str):
        super().__init__(window)
        self._window = window
        self._clip_id = clip_id
        clip = next(c for c in window.project.clips if c.id == clip_id)
        self._clip = clip
        self._media = next((m for m in window.project.media if m.id == clip.media_id), None)
        existing = getattr(clip, 'audio_fx_rack', None)
        self._rack = deepcopy(existing) if isinstance(existing, AudioFxRack) else AudioFxRack(enabled=True)

        self.setWindowTitle(tr('Pro Audio DSP Rack · Parametric FFT EQ & Effects'))
        self.resize(620, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        self.enable_check = QCheckBox(tr('Enable Pro Audio DSP Rack for this clip'))
        self.enable_check.setChecked(bool(self._rack.enabled))
        layout.addWidget(self.enable_check)

        tabs = QTabWidget()
        # Tab 1: Parametric FFT EQ + Dynamics + Reverb + Voice FX
        dsp_tab = QWidget()
        dl = QVBoxLayout(dsp_tab)
        dl.setSpacing(8)
        self.eq_canvas = _ParametricEQCanvas(self._rack.eq_bands, dsp_tab)
        dl.addWidget(self.eq_canvas)

        form = QFormLayout()
        form.setSpacing(6)
        self.deesser_spin = QDoubleSpinBox()
        self.deesser_spin.setRange(0.0, 1.0); self.deesser_spin.setSingleStep(0.1)
        self.deesser_spin.setValue(float(self._rack.deesser_amount))
        form.addRow(tr('De-Esser (6–8 kHz sibilance)'), self.deesser_spin)

        self.gate_spin = QDoubleSpinBox()
        self.gate_spin.setRange(-80.0, 0.0); self.gate_spin.setSingleStep(2.0); self.gate_spin.setSuffix(' dB')
        self.gate_spin.setValue(float(self._rack.noise_gate_db))
        form.addRow(tr('Noise Gate (−80 dB = off)'), self.gate_spin)

        self.reverb_combo = QComboBox()
        for rp in REVERB_PRESETS:
            self.reverb_combo.addItem(tr(rp.capitalize()), rp)
        self.reverb_combo.setCurrentIndex(max(0, self.reverb_combo.findData(self._rack.reverb_preset)))
        form.addRow(tr('Space Reverb'), self.reverb_combo)

        self.reverb_mix_spin = QDoubleSpinBox()
        self.reverb_mix_spin.setRange(0.0, 1.0); self.reverb_mix_spin.setSingleStep(0.05)
        self.reverb_mix_spin.setValue(float(self._rack.reverb_mix))
        form.addRow(tr('Reverb wet mix'), self.reverb_mix_spin)

        self.voice_combo = QComboBox()
        for ve in VOICE_EFFECT_PRESETS:
            self.voice_combo.addItem(tr(ve.capitalize()), ve)
        self.voice_combo.setCurrentIndex(max(0, self.voice_combo.findData(self._rack.voice_effect)))
        form.addRow(tr('Voice Changer Effect'), self.voice_combo)

        self.pitch_spin = QDoubleSpinBox()
        self.pitch_spin.setRange(-12.0, 12.0); self.pitch_spin.setSingleStep(0.5); self.pitch_spin.setSuffix(' st')
        self.pitch_spin.setValue(float(getattr(self._rack, 'pitch_semitones', 0.0)))
        form.addRow(tr('Pitch shift (semitones)'), self.pitch_spin)

        self.pan_spin = QDoubleSpinBox()
        self.pan_spin.setRange(-1.0, 1.0); self.pan_spin.setSingleStep(0.1)
        self.pan_spin.setValue(float(getattr(self._rack, 'pan', 0.0)))
        form.addRow(tr('Stereo pan (−1 L · +1 R)'), self.pan_spin)

        self.spatial_spin = QDoubleSpinBox()
        self.spatial_spin.setRange(0.0, 1.0); self.spatial_spin.setSingleStep(0.1)
        self.spatial_spin.setValue(float(getattr(self._rack, 'spatial_width', 0.0)))
        form.addRow(tr('3D Spatial Stereo Width (0..1)'), self.spatial_spin)
        dl.addLayout(form)
        tabs.addTab(dsp_tab, tr('Parametric EQ & DSP'))

        # Tab 2: Installed System VST3 / CLAP / AU Plugin Scanner
        plug_tab = QWidget()
        pl = QVBoxLayout(plug_tab)
        p_note = QLabel(tr('Discovered local VST3 / CLAP / AU audio plugins on this computer (read-only discovery; built-in FFmpeg DSP always works offline with zero third-party crashes).'))
        p_note.setWordWrap(True)
        p_note.setProperty('secondaryText', True)
        pl.addWidget(p_note)
        self.plugin_list = QListWidget()
        plugins = discover_external_audio_plugins()
        if plugins:
            for item in plugins:
                self.plugin_list.addItem(f'[{item.fmt}] {item.name} — {item.path}')
        else:
            self.plugin_list.addItem(tr('No system VST3 / CLAP / AU audio plugins found in standard OS folders.'))
        pl.addWidget(self.plugin_list, 1)
        tabs.addTab(plug_tab, tr('System Audio Plugins ({count})', count=len(plugins)))
        layout.addWidget(tabs, 1)

        buttons = QDialogButtonBox()
        reset_btn = QPushButton(tr('Reset Flat'))
        reset_btn.clicked.connect(self._reset_flat)
        apply_btn = QPushButton(tr('Apply Audio DSP'))
        apply_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(reset_btn, QDialogButtonBox.ButtonRole.ResetRole)
        buttons.addButton(apply_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        apply_btn.clicked.connect(self._commit)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        if self._media is not None and self._media.has_audio:
            freqs, db = compute_audio_fft_spectrum(self._media.path)
            self.eq_canvas.set_spectrum(freqs, db)
        apply_ui_layout_tokens(self)

    def _reset_flat(self):
        self.eq_canvas.bands = [AudioEqBand(f, 0.0, 1.2) for f in DEFAULT_EQ_FREQS]
        self.eq_canvas.update()
        self.deesser_spin.setValue(0.0)
        self.gate_spin.setValue(-80.0)
        self.reverb_combo.setCurrentIndex(0)
        self.voice_combo.setCurrentIndex(0)
        self.pitch_spin.setValue(0.0)
        self.pan_spin.setValue(0.0)
        self.spatial_spin.setValue(0.0)

    def _commit(self):
        rack = AudioFxRack(
            enabled=bool(self.enable_check.isChecked()),
            eq_bands=list(self.eq_canvas.bands),
            deesser_amount=float(self.deesser_spin.value()),
            noise_gate_db=float(self.gate_spin.value()),
            reverb_preset=str(self.reverb_combo.currentData() or 'none'),
            reverb_mix=float(self.reverb_mix_spin.value()),
            voice_effect=str(self.voice_combo.currentData() or 'none'),
            pitch_semitones=float(self.pitch_spin.value()),
            pan=float(self.pan_spin.value()),
            spatial_width=float(self.spatial_spin.value()),
        )
        self._window.edit(lambda: self._window.editor.update_clip(self._clip_id, audio_fx_rack=rack))
        self._window.statusBar().showMessage(tr('Applied Pro Audio DSP Rack (single Undo).'), 4000)
        self.accept()


def open_audio_fx_rack_dialog(window):
    clip = window.selected_clip()
    if clip is None:
        QMessageBox.information(window, tr('Select a clip'), tr('Select a clip on the timeline first.'))
        return
    dlg = AudioFxRackDialog(window, clip.id)
    dlg.exec()
    dlg.deleteLater()
