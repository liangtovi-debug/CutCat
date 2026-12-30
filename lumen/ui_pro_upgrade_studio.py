"""4-Tab Pro Engine Upgrade Studio:
1. Pro Color Science (Dehaze / Backlight Rescue / Clarity / Highlight Roll-Off / 8-Band HSL / 27 Blend Modes)
2. Interactive Brush Liquefy Canvas (Push / Pinch / Bloat / Swirl / Reconstruct -> Non-Destructive Live FX)
3. Continuous Analytical Curve Speed & Beat-to-Speed-Curve Studio (Zero Stair-Steps + Pitch-Preserved Audio)
4. Pro Formant Voice Changer, Musical Auto-Tune, Harmonic Exciter & DJ Vinyl Scratch
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .blend_modes_27 import BLEND_MODES_27
from .brush_liquefy_engine import (
    LIQUEFY_TOOLS, LiquefySession, LiquefyStroke, apply_brush_liquefy_rgb,
)
from .color_science_pro import (
    HSL_BANDS_8, ProColorScienceConfig, apply_pro_color_science_rgb,
)
from .curve_speed_engine import (
    CURVE_SPEED_PROFILES, curve_average_speed, curve_output_duration,
    generate_beat_speed_curve, render_continuous_curve_speed_video,
)
from .i18n import tr
from .live_fx_stack import LiveFxNode, LiveFxStack
from .media import probe
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens
from .vocal_formant_fx import (
    SCALE_KEYS, VOICE_FORMANT_PRESETS, VocalFormantConfig, render_vocal_formant_fx,
)


def _pro_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_pro_engines') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_pro_engines')
    base.mkdir(parents=True, exist_ok=True)
    return base


class BrushLiquefyCanvas(QWidget):
    """Interactive mouse-painted 2D brush liquefy preview canvas with circular brush cursor."""
    strokesChanged = Signal()

    def __init__(self, base_rgb: np.ndarray, session: LiquefySession, parent=None):
        super().__init__(parent)
        self._base_rgb = np.ascontiguousarray(base_rgb, dtype=np.uint8)
        self.session = session
        self.tool: str = 'push'
        self.brush_radius: float = 0.14
        self.brush_strength: float = 0.60
        self._drag_start: tuple[float, float] | None = None
        self._hover_pos: QPointF | None = None
        self._pixmap = _rgb_to_pixmap(self._base_rgb)
        self.setMinimumSize(460, 250)
        self.setMouseTracking(True)

    def refresh_preview(self):
        out = apply_brush_liquefy_rgb(self._base_rgb, self.session.strokes)
        self._pixmap = _rgb_to_pixmap(out)
        self.update()

    def _image_rect(self) -> QRectF:
        bw, bh = max(1, self.width() - 8), max(1, self.height() - 8)
        iw, ih = max(1, self._pixmap.width()), max(1, self._pixmap.height())
        scale = min(bw / iw, bh / ih)
        rw, rh = iw * scale, ih * scale
        return QRectF((self.width() - rw) * 0.5, (self.height() - rh) * 0.5, rw, rh)

    def _to_norm(self, pt: QPointF) -> tuple[float, float]:
        r = self._image_rect()
        nx = max(0.0, min(1.0, (pt.x() - r.left()) / max(1.0, r.width())))
        ny = max(0.0, min(1.0, (pt.y() - r.top()) / max(1.0, r.height())))
        return nx, ny

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = self._to_norm(event.position())
            if self.tool != 'push':
                nx, ny = self._drag_start
                self.session.add_stroke(LiquefyStroke(self.tool, nx, ny, nx, ny, self.brush_radius, self.brush_strength))
                self.refresh_preview()
                self.strokesChanged.emit()
            event.accept()

    def mouseMoveEvent(self, event):
        self._hover_pos = event.position()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drag_start is not None:
            x0, y0 = self._drag_start
            x1, y1 = self._to_norm(event.position())
            self._drag_start = None
            if self.tool == 'push' and (abs(x1 - x0) > 0.004 or abs(y1 - y0) > 0.004):
                self.session.add_stroke(LiquefyStroke('push', x0, y0, x1, y1, self.brush_radius, self.brush_strength))
                self.refresh_preview()
                self.strokesChanged.emit()
            event.accept()

    def leaveEvent(self, event):
        self._hover_pos = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor('#07080D'))
        r = self._image_rect()
        p.drawPixmap(r.toRect(), self._pixmap)
        p.setPen(QPen(QColor('#262C3C'), 1))
        p.drawRect(r)
        if self._hover_pos is not None and r.contains(self._hover_pos):
            rad_px = self.brush_radius * min(r.width(), r.height())
            p.setPen(QPen(QColor('#A78BFA'), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self._hover_pos, rad_px, rad_px)


class ProUpgradeStudioDialog(QDialog):
    """4-Tab Pro Studio: Color Science/Dehaze/8-HSL, Brush Liquefy, Continuous Curve Speed, Formant Voice FX."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._audio_media = [m for m in window.project.media if m.has_audio and Path(m.path).is_file()]
        self._sample_rgb = _sample_window_preview_rgb(window, 480, 270)
        self._hsl_values: dict[str, list[float]] = {k: [0.0, 0.0, 0.0] for k, _, _, _ in HSL_BANDS_8}
        self._liquefy_session = LiquefySession()

        self.setWindowTitle(tr('Pro Color Science, Brush Liquefy, Continuous Speed & Formant Voice Studio'))
        self.resize(880, 690)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_color_tab(), tr('Dehaze · Clarity · 8-Band HSL'))
        self.tabs.addTab(self._build_liquefy_tab(), tr('Interactive Brush Liquefy'))
        self.tabs.addTab(self._build_curve_speed_tab(), tr('Continuous Curve Speed'))
        self.tabs.addTab(self._build_voice_formant_tab(), tr('Formant Voice & Auto-Tune'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_color_preview()
        self._refresh_curve_summary()
        apply_ui_layout_tokens(self)

    def _target_video_clip(self):
        c = self._window.selected_parameter_clip() if hasattr(self._window, 'selected_parameter_clip') else None
        if c is not None and self._window.project.is_video_track(c.track):
            return c
        return next((x for x in self._window.project.clips if self._window.project.is_video_track(x.track)), None)

    # --- Tab 1: Pro Color Science, Dehaze, Backlight Rescue, Clarity & 8-Band HSL ---
    def _build_color_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.col_preview = QLabel()
        self.col_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.col_preview.setMinimumHeight(210)
        self.col_preview.setStyleSheet('background:#07080D; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.col_preview)

        form = QFormLayout()
        r1 = QHBoxLayout()
        self.col_dehaze = QDoubleSpinBox(); self.col_dehaze.setRange(0.0, 1.0); self.col_dehaze.setSingleStep(0.1); self.col_dehaze.setValue(0.30)
        self.col_backlight = QDoubleSpinBox(); self.col_backlight.setRange(0.0, 1.0); self.col_backlight.setSingleStep(0.1); self.col_backlight.setValue(0.25)
        self.col_clarity = QDoubleSpinBox(); self.col_clarity.setRange(-1.0, 1.0); self.col_clarity.setSingleStep(0.1); self.col_clarity.setValue(0.20)
        r1.addWidget(QLabel(tr('Dehaze'))); r1.addWidget(self.col_dehaze)
        r1.addWidget(QLabel(tr('Backlight Rescue'))); r1.addWidget(self.col_backlight)
        r1.addWidget(QLabel(tr('Clarity'))); r1.addWidget(self.col_clarity)
        form.addRow(tr('Dehaze & Clarity'), r1)

        r2 = QHBoxLayout()
        self.col_bright = QDoubleSpinBox(); self.col_bright.setRange(-1.0, 1.0); self.col_bright.setSingleStep(0.1); self.col_bright.setValue(0.0)
        self.col_rolloff = QDoubleSpinBox(); self.col_rolloff.setRange(0.0, 1.0); self.col_rolloff.setSingleStep(0.1); self.col_rolloff.setValue(0.30)
        self.col_fade = QDoubleSpinBox(); self.col_fade.setRange(0.0, 1.0); self.col_fade.setSingleStep(0.1); self.col_fade.setValue(0.0)
        self.col_vib = QDoubleSpinBox(); self.col_vib.setRange(-1.0, 1.0); self.col_vib.setSingleStep(0.1); self.col_vib.setValue(0.15)
        r2.addWidget(QLabel(tr('Tone'))); r2.addWidget(self.col_bright)
        r2.addWidget(QLabel(tr('Highlight Roll-Off'))); r2.addWidget(self.col_rolloff)
        r2.addWidget(QLabel(tr('Fade'))); r2.addWidget(self.col_fade)
        r2.addWidget(QLabel(tr('Vibrance'))); r2.addWidget(self.col_vib)
        form.addRow(tr('Tone & Curves'), r2)

        r3 = QHBoxLayout()
        self.hsl_band_combo = QComboBox()
        for bk, blbl, _, _ in HSL_BANDS_8:
            self.hsl_band_combo.addItem(tr(blbl), bk)
        self.hsl_band_combo.currentIndexChanged.connect(self._load_hsl_band_spins)
        self.hsl_h = QDoubleSpinBox(); self.hsl_h.setRange(-30.0, 30.0); self.hsl_h.setSingleStep(2.0); self.hsl_h.setSuffix('°')
        self.hsl_s = QDoubleSpinBox(); self.hsl_s.setRange(-1.0, 1.0); self.hsl_s.setSingleStep(0.1)
        self.hsl_l = QDoubleSpinBox(); self.hsl_l.setRange(-1.0, 1.0); self.hsl_l.setSingleStep(0.1)
        r3.addWidget(self.hsl_band_combo)
        r3.addWidget(QLabel(tr('Hue'))); r3.addWidget(self.hsl_h)
        r3.addWidget(QLabel(tr('Sat'))); r3.addWidget(self.hsl_s)
        r3.addWidget(QLabel(tr('Lum'))); r3.addWidget(self.hsl_l)
        form.addRow(tr('8-Band HSL'), r3)

        r4 = QHBoxLayout()
        self.col_density = QDoubleSpinBox(); self.col_density.setRange(-1.0, 1.0); self.col_density.setSingleStep(0.1)
        self.col_grain_sh = QDoubleSpinBox(); self.col_grain_sh.setRange(0.0, 1.0); self.col_grain_sh.setSingleStep(0.1)
        self.col_grain_hi = QDoubleSpinBox(); self.col_grain_hi.setRange(0.0, 1.0); self.col_grain_hi.setSingleStep(0.1)
        r4.addWidget(QLabel(tr('Color Density'))); r4.addWidget(self.col_density)
        r4.addWidget(QLabel(tr('Shadow Grain'))); r4.addWidget(self.col_grain_sh)
        r4.addWidget(QLabel(tr('Highlight Grain'))); r4.addWidget(self.col_grain_hi)
        form.addRow(tr('Density & Grain'), r4)
        layout.addLayout(form)

        for sp in (self.col_dehaze, self.col_backlight, self.col_clarity, self.col_bright,
                   self.col_rolloff, self.col_fade, self.col_vib, self.col_density,
                   self.col_grain_sh, self.col_grain_hi):
            sp.valueChanged.connect(self._refresh_color_preview)
        for sp in (self.hsl_h, self.hsl_s, self.hsl_l):
            sp.valueChanged.connect(self._store_hsl_band_spins)

        btn_mount = QPushButton(tr('Mount Pro Color Science as Live Non-Destructive FX (1 Undo)'))
        btn_mount.clicked.connect(self._mount_color_live_fx)
        layout.addWidget(btn_mount)
        return tab

    def _load_hsl_band_spins(self):
        bk = str(self.hsl_band_combo.currentData() or 'red')
        h, s, l = self._hsl_values.get(bk, [0.0, 0.0, 0.0])
        for sp, v in ((self.hsl_h, h), (self.hsl_s, s), (self.hsl_l, l)):
            sp.blockSignals(True); sp.setValue(v); sp.blockSignals(False)

    def _store_hsl_band_spins(self):
        bk = str(self.hsl_band_combo.currentData() or 'red')
        self._hsl_values[bk] = [self.hsl_h.value(), self.hsl_s.value(), self.hsl_l.value()]
        self._refresh_color_preview()

    def _color_params_dict(self) -> dict:
        return {
            'perceptual_brightness': self.col_bright.value(),
            'fade_lift': self.col_fade.value(),
            'highlight_rolloff': self.col_rolloff.value(),
            'dehaze': self.col_dehaze.value(),
            'backlight_rescue': self.col_backlight.value(),
            'clarity': self.col_clarity.value(),
            'hsl_bands': {k: list(v) for k, v in self._hsl_values.items() if any(abs(x) > 1e-3 for x in v)},
            'sat_to_sat_vibrance': self.col_vib.value(),
            'sat_to_lum_density': self.col_density.value(),
            'grain_shadows': self.col_grain_sh.value(),
            'grain_highlights': self.col_grain_hi.value(),
        }

    def _refresh_color_preview(self):
        cfg = ProColorScienceConfig.from_params(self._color_params_dict())
        out = apply_pro_color_science_rgb(self._sample_rgb, cfg)
        self.col_preview.setPixmap(_rgb_to_pixmap(out).scaled(460, 206, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _mount_color_live_fx(self):
        clip = self._target_video_clip()
        if clip is None:
            QMessageBox.information(self, tr('Dehaze · Clarity · 8-Band HSL'), tr('Please place a video clip on the timeline first.'))
            return
        cur = getattr(clip, 'live_fx_stack', None)
        base = cur if isinstance(cur, LiveFxStack) else LiveFxStack()
        new_stk = base.with_added(LiveFxNode(kind='pro_color_lab', params=self._color_params_dict()))
        self._window.edit(lambda: self._window.editor.update_clip(clip.id, live_fx_stack=new_stk))
        self.status_lbl.setText(tr('Mounted Pro Color Science (Dehaze / HSL / Clarity) onto clip (1 Undo).'))

    # --- Tab 2: Interactive Brush Liquefy Canvas ---
    def _build_liquefy_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        hint = QLabel(tr('Drag directly on the frame to Push / Pinch / Bloat / Swirl / Reconstruct. Commits as a non-destructive 2D displacement Live FX node (works identically on 4K export).'))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.liq_canvas = BrushLiquefyCanvas(self._sample_rgb, self._liquefy_session)
        self.liq_canvas.strokesChanged.connect(self._update_liq_counter)
        layout.addWidget(self.liq_canvas, 1)

        ctl = QHBoxLayout()
        self.liq_tool = QComboBox()
        for tk, tlbl in LIQUEFY_TOOLS:
            self.liq_tool.addItem(tr(tlbl), tk)
        self.liq_tool.currentIndexChanged.connect(lambda: setattr(self.liq_canvas, 'tool', str(self.liq_tool.currentData() or 'push')))
        self.liq_rad = QDoubleSpinBox(); self.liq_rad.setRange(0.03, 0.35); self.liq_rad.setSingleStep(0.02); self.liq_rad.setValue(0.14)
        self.liq_rad.valueChanged.connect(lambda v: setattr(self.liq_canvas, 'brush_radius', float(v)))
        self.liq_str = QDoubleSpinBox(); self.liq_str.setRange(0.1, 1.0); self.liq_str.setSingleStep(0.1); self.liq_str.setValue(0.60)
        self.liq_str.valueChanged.connect(lambda v: setattr(self.liq_canvas, 'brush_strength', float(v)))
        ctl.addWidget(QLabel(tr('Brush Tool'))); ctl.addWidget(self.liq_tool, 1)
        ctl.addWidget(QLabel(tr('Brush Size'))); ctl.addWidget(self.liq_rad)
        ctl.addWidget(QLabel(tr('Strength'))); ctl.addWidget(self.liq_str)
        layout.addLayout(ctl)

        btns = QHBoxLayout()
        self.liq_count_lbl = QLabel(tr('Strokes: 0'))
        btn_u = QPushButton(tr('Undo Stroke')); btn_u.clicked.connect(self._liq_undo)
        btn_r = QPushButton(tr('Redo Stroke')); btn_r.clicked.connect(self._liq_redo)
        btn_c = QPushButton(tr('Reset Mesh')); btn_c.clicked.connect(self._liq_reset)
        btn_m = QPushButton(tr('Mount Live Liquefy onto Clip (1 Undo)')); btn_m.clicked.connect(self._mount_liquefy_live)
        btns.addWidget(self.liq_count_lbl)
        btns.addWidget(btn_u); btns.addWidget(btn_r); btns.addWidget(btn_c); btns.addWidget(btn_m, 1)
        layout.addLayout(btns)
        return tab

    def _update_liq_counter(self):
        self.liq_count_lbl.setText(tr('Strokes: {n}', n=len(self._liquefy_session.strokes)))

    def _liq_undo(self):
        if self._liquefy_session.undo():
            self.liq_canvas.refresh_preview(); self._update_liq_counter()

    def _liq_redo(self):
        if self._liquefy_session.redo():
            self.liq_canvas.refresh_preview(); self._update_liq_counter()

    def _liq_reset(self):
        self._liquefy_session.reset(); self.liq_canvas.refresh_preview(); self._update_liq_counter()

    def _mount_liquefy_live(self):
        clip = self._target_video_clip()
        if clip is None:
            QMessageBox.information(self, tr('Interactive Brush Liquefy'), tr('Please place a video clip on the timeline first.'))
            return
        cur = getattr(clip, 'live_fx_stack', None)
        base = cur if isinstance(cur, LiveFxStack) else LiveFxStack()
        new_stk = base.with_added(LiveFxNode(kind='brush_liquefy', params={'strokes': self._liquefy_session.to_dicts(), 'smooth_sigma': 1.0, 'intensity': 1.0}))
        self._window.edit(lambda: self._window.editor.update_clip(clip.id, live_fx_stack=new_stk))
        self.status_lbl.setText(tr('Mounted Brush Liquefy ({n} strokes) onto clip (1 Undo).', n=len(self._liquefy_session.strokes)))

    # --- Tab 3: Continuous Analytical Curve Speed & Beat Auto-Ramp ---
    def _build_curve_speed_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        hint = QLabel(tr('True continuous analytical piecewise-linear curve speed (zero discrete stair-steps) with closed-form logarithmic-mean timing and pitch-preserved variable-rate STFT audio.'))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        self.cs_src = QComboBox()
        for m in self._video_media:
            self.cs_src.addItem(m.name, m.path)
        form.addRow(tr('Target Video Clip'), self.cs_src)

        self.cs_profile = QComboBox()
        for pk, plbl, _pts in CURVE_SPEED_PROFILES:
            self.cs_profile.addItem(tr(plbl), pk)
        self.cs_profile.currentIndexChanged.connect(self._refresh_curve_summary)
        form.addRow(tr('Continuous Speed Profile'), self.cs_profile)

        r_opt = QHBoxLayout()
        self.cs_pitch = QCheckBox(tr('Preserve Audio Pitch (STFT Phase Vocoder)')); self.cs_pitch.setChecked(True)
        self.cs_blend = QCheckBox(tr('Smooth Slow-Mo Frame Blending')); self.cs_blend.setChecked(True)
        r_opt.addWidget(self.cs_pitch); r_opt.addWidget(self.cs_blend)
        form.addRow(tr('Quality Options'), r_opt)

        r_beat = QHBoxLayout()
        self.cs_gear = QSpinBox(); self.cs_gear.setRange(0, 4); self.cs_gear.setValue(2)
        btn_beat = QPushButton(tr('Auto-Generate Curve From Timeline Markers / Beats'))
        btn_beat.clicked.connect(self._build_beat_curve_preview)
        r_beat.addWidget(QLabel(tr('Beat Gear (0-4)'))); r_beat.addWidget(self.cs_gear); r_beat.addWidget(btn_beat, 1)
        form.addRow(tr('Beat Auto-Curve'), r_beat)
        layout.addLayout(form)

        self._custom_curve_pts = None
        self.cs_summary = QLabel('')
        self.cs_summary.setStyleSheet('background:#121622; border:1px solid #262C3C; border-radius:6px; padding:10px; font-family:Consolas,monospace;')
        layout.addWidget(self.cs_summary)

        btn_render = QPushButton(tr('Render Silky Continuous Curve-Speed MP4 & Import'))
        btn_render.clicked.connect(self._render_continuous_speed)
        layout.addWidget(btn_render)
        layout.addStretch(1)
        return tab

    def _active_curve_pts(self):
        if self._custom_curve_pts is not None:
            return self._custom_curve_pts
        pk = str(self.cs_profile.currentData() or 'hero_smooth')
        prof = next((p for p in CURVE_SPEED_PROFILES if p[0] == pk), CURVE_SPEED_PROFILES[0])
        return prof[2]

    def _refresh_curve_summary(self):
        self._custom_curve_pts = None
        pts = self._active_curve_pts()
        avg = curve_average_speed(pts, 10.0)
        d_out = curve_output_duration(pts, 10.0)
        self.cs_summary.setText(tr(
            'Control Knots: {n}  ·  Harmonic Avg Speed: {avg:.2f}x  ·  10.0s source -> {out:.2f}s continuous output',
            n=len(pts), avg=avg, out=d_out,
        ))

    def _build_beat_curve_preview(self):
        fps = max(1.0, float(self._window.project.fps))
        markers = [m.start_frame / fps for m in getattr(self._window.project, 'timeline_markers', ())]
        dur = max(4.0, self._window.project.duration_frames / fps)
        if not markers:
            # Generate evenly spaced 120 BPM musical beats over clip duration
            markers = [0.5 * i for i in range(1, int(dur * 2))]
        pts = generate_beat_speed_curve(markers, dur, gear=self.cs_gear.value())
        self._custom_curve_pts = [(p.u, p.speed) for p in pts]
        avg = curve_average_speed(pts, dur)
        self.cs_summary.setText(tr(
            'Beat Auto-Curve Ready: {n} knots  ·  Harmonic Avg: {avg:.2f}x  ·  Gear {g}',
            n=len(pts), avg=avg, g=self.cs_gear.value(),
        ))

    def _render_continuous_speed(self):
        src = self.cs_src.currentData()
        if not src:
            QMessageBox.information(self, tr('Continuous Curve Speed'), tr('Please import a video clip first.'))
            return
        out = _pro_out_dir(self._window) / f'{Path(src).stem}_curvespd_{uuid4().hex[:6]}.mp4'
        try:
            res = render_continuous_curve_speed_video(
                src, out, self._active_curve_pts(),
                preserve_pitch=self.cs_pitch.isChecked(),
                smooth_slow_blend=self.cs_blend.isChecked(),
            )
            probed = probe(out)
            media = replace(probed, path=str(out.resolve()), name=f'{out.stem} [CurveSpeed]{out.suffix}')
            self._window.edit(lambda: self._window.editor.add_media(media))
            self.status_lbl.setText(tr(
                'Continuous curve-speed MP4 rendered ({frames}f, avg {avg:.2f}x) -> {name}',
                frames=res.output_frames, avg=res.average_speed, name=out.name,
            ))
        except Exception as exc:
            QMessageBox.warning(self, tr('Continuous Curve Speed'), str(exc))

    # --- Tab 4: Pro Formant Voice Changer, Musical Auto-Tune & DJ Scratch ---
    def _build_voice_formant_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.vf_src = QComboBox()
        for m in self._audio_media:
            self.vf_src.addItem(m.name, m.path)
        form.addRow(tr('Source Audio / Video Clip'), self.vf_src)

        self.vf_preset = QComboBox()
        for pk, plbl, *_ in VOICE_FORMANT_PRESETS:
            self.vf_preset.addItem(tr(plbl), pk)
        self.vf_preset.currentIndexChanged.connect(self._load_voice_preset)
        form.addRow(tr('Voice Preset (12)'), self.vf_preset)

        r1 = QHBoxLayout()
        self.vf_pitch = QDoubleSpinBox(); self.vf_pitch.setRange(-12.0, 12.0); self.vf_pitch.setSingleStep(0.5); self.vf_pitch.setSuffix(' st')
        self.vf_formant = QDoubleSpinBox(); self.vf_formant.setRange(-6.0, 6.0); self.vf_formant.setSingleStep(0.5); self.vf_formant.setSuffix(' st')
        self.vf_crisp = QDoubleSpinBox(); self.vf_crisp.setRange(0.0, 1.0); self.vf_crisp.setSingleStep(0.1); self.vf_crisp.setValue(0.55)
        r1.addWidget(QLabel(tr('Vocal Pitch'))); r1.addWidget(self.vf_pitch)
        r1.addWidget(QLabel(tr('Formant'))); r1.addWidget(self.vf_formant)
        r1.addWidget(QLabel(tr('Crispness'))); r1.addWidget(self.vf_crisp)
        form.addRow(tr('Pitch & Formant'), r1)

        r2 = QHBoxLayout()
        self.vf_autotune = QDoubleSpinBox(); self.vf_autotune.setRange(0.0, 1.0); self.vf_autotune.setSingleStep(0.1)
        self.vf_key = QComboBox()
        for k in SCALE_KEYS:
            self.vf_key.addItem(k, k)
        self.vf_mode = QComboBox()
        for mk, ml in (('major', 'Major'), ('minor', 'Minor'), ('pentatonic', 'Pentatonic')):
            self.vf_mode.addItem(tr(ml), mk)
        r2.addWidget(QLabel(tr('Auto-Tune'))); r2.addWidget(self.vf_autotune)
        r2.addWidget(self.vf_key); r2.addWidget(self.vf_mode)
        form.addRow(tr('Musical Scale Auto-Tune'), r2)

        r3 = QHBoxLayout()
        self.vf_metal = QDoubleSpinBox(); self.vf_metal.setRange(0.0, 1.0); self.vf_metal.setSingleStep(0.1)
        self.vf_scratch = QDoubleSpinBox(); self.vf_scratch.setRange(0.0, 1.0); self.vf_scratch.setSingleStep(0.1)
        r3.addWidget(QLabel(tr('Robot Ring-Mod'))); r3.addWidget(self.vf_metal)
        r3.addWidget(QLabel(tr('DJ Vinyl Scratch'))); r3.addWidget(self.vf_scratch)
        form.addRow(tr('Creative FX'), r3)
        layout.addLayout(form)

        btn_vfx = QPushButton(tr('Process Vocal Formant FX & Import'))
        btn_vfx.clicked.connect(self._render_voice_fx)
        layout.addWidget(btn_vfx)
        layout.addStretch(1)
        self._load_voice_preset()
        return tab

    def _load_voice_preset(self):
        pk = str(self.vf_preset.currentData() or 'studio_polish')
        cfg = VocalFormantConfig.from_preset(pk)
        self.vf_pitch.setValue(cfg.pitch_semitones)
        self.vf_formant.setValue(cfg.formant_semitones)
        self.vf_crisp.setValue(cfg.crispness)
        self.vf_autotune.setValue(cfg.autotune_strength)
        self.vf_metal.setValue(cfg.metallic_mod)
        self.vf_scratch.setValue(cfg.vinyl_scratch)

    def _render_voice_fx(self):
        src = self.vf_src.currentData()
        if not src:
            QMessageBox.information(self, tr('Formant Voice & Auto-Tune'), tr('Please import an audio or video clip first.'))
            return
        ext = '.wav' if Path(src).suffix.lower() in ('.wav', '.mp3', '.flac', '.aac', '.m4a') else '.mp4'
        out = _pro_out_dir(self._window) / f'{Path(src).stem}_vocalfx_{uuid4().hex[:6]}{ext}'
        cfg = VocalFormantConfig(
            pitch_semitones=self.vf_pitch.value(),
            formant_semitones=self.vf_formant.value(),
            crispness=self.vf_crisp.value(),
            autotune_strength=self.vf_autotune.value(),
            scale_key=str(self.vf_key.currentData() or 'C'),
            scale_mode=str(self.vf_mode.currentData() or 'major'),
            metallic_mod=self.vf_metal.value(),
            vinyl_scratch=self.vf_scratch.value(),
        )
        try:
            render_vocal_formant_fx(src, out, cfg)
            probed = probe(out)
            media = replace(probed, path=str(out.resolve()), name=f'{out.stem} [VocalFX]{out.suffix}')
            self._window.edit(lambda: self._window.editor.add_media(media))
            self.status_lbl.setText(tr('Vocal Formant FX rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Formant Voice & Auto-Tune'), str(exc))


def open_pro_upgrade_studio_dialog(window, initial_tab: int = 0) -> None:
    dlg = ProUpgradeStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()
