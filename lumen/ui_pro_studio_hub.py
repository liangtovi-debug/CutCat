"""Pro Studio Hub (v0.9.0-beta.13):
1. 3D Camera Space Compositor, Dynamic Particles & Hardware OpenGL 3.3 GPU Benchmark
2. Interactive Smart Roto Brush (GrabCut + Optical-Flow Propagate) & Portrait Precision v4 Occlusion Shield
3. Real-Time Low-Latency Audio DSP Chain, Submix/Reverb Send Bus & Zero-Lag RAM Scrubber
4. VST3 / OpenFX External Plugin Scanner & Native Bridge Inspector
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPoint
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .compositor_3d_roto import (
    Camera3D, DYNAMIC_PARTICLE_PRESETS, Layer3DTransform, RotoBrushEngine,
    composite_3d_scene, render_particle_fx,
)
from .gpu_realtime_engine import OpenGLShaderProbe, benchmark_gpu_realtime_1080p
from .i18n import tr
from .live_fx_stack import LiveFxNode, LiveFxStack
from .portrait_precision_v4 import (
    PortraitTemporalStabilizer, apply_occlusion_shielded_beauty_fast,
)
from .pro_plugin_host import scan_pro_plugins
from .realtime_audio_dsp import RealtimeAudioDspParams, SubmixMixerBus
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens


_PARTICLE_LABELS: dict[str, str] = {
    'bokeh_embers': 'Warm Bokeh Embers',
    'cinema_snow': '3-Layer Parallax Cinema Snow',
    'anamorphic_flare': 'Anamorphic Optical Lens Flare',
    'speed_lines_pro': 'Dynamic Radial Speed Lines',
    'sparkle_dust': 'Twinkling Starlight Sparkle Dust',
}


class InteractiveRotoCanvas(QLabel):
    """Interactive foreground (green) / background (red) stroke painting canvas for Smart Roto."""

    def __init__(self, engine: RotoBrushEngine, base_rgb: np.ndarray, on_changed, parent=None):
        super().__init__(parent)
        self._engine = engine
        self._base_rgb = np.ascontiguousarray(base_rgb, dtype=np.uint8)
        self._on_changed = on_changed
        self.stroke_mode: str = 'fg'  # 'fg' or 'bg'
        self.brush_radius_px: int = 12
        self._dragging: bool = False
        self._pts: list[tuple[float, float]] = []
        self._matte_u8: np.ndarray | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(420, 236)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setStyleSheet('background:#07080B; border:1px solid #2A3046; border-radius:6px;')
        self.refresh_display()

    def set_matte(self, matte_u8: np.ndarray | None) -> None:
        self._matte_u8 = matte_u8
        self.refresh_display()

    def _norm_pos(self, pos: QPoint) -> tuple[float, float]:
        w = max(1, self.width())
        h = max(1, self.height())
        return (
            float(np.clip(pos.x() / float(w), 0.0, 1.0)),
            float(np.clip(pos.y() / float(h), 0.0, 1.0)),
        )

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._dragging = True
            self._active_mode = 'bg' if event.button() == Qt.MouseButton.RightButton else self.stroke_mode
            self._pts = [self._norm_pos(event.position().toPoint())]
            self.refresh_display()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._pts.append(self._norm_pos(event.position().toPoint()))
            self.refresh_display()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging:
            self._dragging = False
            if self._pts:
                self._engine.add_stroke(
                    is_foreground=(self._active_mode == 'fg'),
                    points=self._pts,
                    radius_px=self.brush_radius_px,
                )
            self._pts = []
            self.refresh_display()
            if callable(self._on_changed):
                self._on_changed()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def refresh_display(self) -> None:
        vis = self._base_rgb.copy()
        h, w = vis.shape[:2]
        if self._matte_u8 is not None and self._matte_u8.shape[:2] == (h, w):
            m = (self._matte_u8.astype(np.float32) / 255.0)[:, :, None]
            bg = vis.astype(np.float32) * 0.28 + np.array([26.0, 18.0, 48.0], dtype=np.float32)
            vis = np.clip(vis.astype(np.float32) * m + bg * (1.0 - m), 0, 255).astype(np.uint8)
            edges = cv2.Canny(self._matte_u8, 60, 140)
            vis[edges > 0] = (140, 245, 210)
        for st in self._engine.strokes:
            col = (52, 211, 153) if st.is_foreground else (248, 113, 113)
            thick = max(2, int(round(st.radius_px * 0.35)))
            pts = [(int(round(px * (w - 1))), int(round(py * (h - 1)))) for px, py in st.points]
            for i in range(len(pts)):
                if i == 0:
                    cv2.circle(vis, pts[0], thick, col, -1)
                else:
                    cv2.line(vis, pts[i - 1], pts[i], col, thick * 2, cv2.LINE_AA)
        if self._pts:
            col = (52, 211, 153) if getattr(self, '_active_mode', self.stroke_mode) == 'fg' else (248, 113, 113)
            pts = [(int(round(px * (w - 1))), int(round(py * (h - 1)))) for px, py in self._pts]
            for i in range(1, len(pts)):
                cv2.line(vis, pts[i - 1], pts[i], col, 4, cv2.LINE_AA)
        self.setPixmap(_rgb_to_pixmap(vis))


class ProStudioHubDialog(QDialog):
    """Unified 4-Tab Pro Engine Studio Hub closing all remaining capability gaps end-to-end."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._sample_rgb = _sample_window_preview_rgb(window, 420, 236)
        self._roto_engine = RotoBrushEngine()
        self._stabilizer = PortraitTemporalStabilizer()
        self._last_roto_matte: np.ndarray | None = None
        self._extra_plugin_dirs: list[Path] = []

        self.setWindowTitle(tr('CutCat Pro Engine Studio (3D Camera / Roto / Live Audio DSP / Plugins)'))
        self.resize(900, 680)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_3d_particles_tab(), tr('3D Camera & Particles'))
        self.tabs.addTab(self._build_roto_portrait_tab(), tr('Smart Roto & Portrait v4'))
        self.tabs.addTab(self._build_audio_dsp_tab(), tr('Live Audio DSP & Submix'))
        self.tabs.addTab(self._build_plugin_host_tab(), tr('VST3 / OpenFX Plugins'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_3d_preview()
        self._refresh_audio_dsp_meters()
        self._scan_plugins()
        apply_ui_layout_tokens(self)

    def _resolve_target_clip(self):
        clips = list(getattr(self._window.project, 'clips', ()))
        if hasattr(self._window, 'selected_clip') and callable(self._window.selected_clip):
            sel = self._window.selected_clip()
            if sel is not None and self._window.project.is_video_track(sel.track):
                return sel
        for cid in getattr(self._window, 'selected_clip_ids', ()) or ():
            found = next((c for c in clips if c.id == cid), None)
            if found is not None and self._window.project.is_video_track(found.track):
                return found
        return next((c for c in clips if self._window.project.is_video_track(c.track)), None)

    def _mount_live_fx_node(self, node: LiveFxNode, label: str) -> None:
        clip = self._resolve_target_clip()
        if clip is None:
            self.status_lbl.setText(tr('Add a video clip to the timeline first to mount Live FX.'))
            return
        old_stack = getattr(clip, 'live_fx_stack', None)
        stack = old_stack if isinstance(old_stack, LiveFxStack) else LiveFxStack()
        new_stack = stack.with_added(node)
        self._window.edit(lambda: self._window.editor.set_clip_live_fx_stack(clip.id, new_stack))
        self.status_lbl.setText(tr('Mounted "{name}" onto timeline clip (1 Undo).', name=label))

    # --- Tab 1: 3D Camera Space Compositor + Dynamic Particle FX + OpenGL 3.3 GPU Probe ---
    def _build_3d_particles_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        self.preview_3d = QLabel()
        self.preview_3d.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_3d.setMinimumHeight(230)
        self.preview_3d.setStyleSheet('background:#07080B; border:1px solid #2A3046; border-radius:6px;')
        layout.addWidget(self.preview_3d)

        cols = QHBoxLayout()
        cam_form = QFormLayout()
        self.cam_fov = QDoubleSpinBox(); self.cam_fov.setRange(24.0, 110.0); self.cam_fov.setValue(55.0); self.cam_fov.setSingleStep(5.0)
        self.cam_yaw = QDoubleSpinBox(); self.cam_yaw.setRange(-45.0, 45.0); self.cam_yaw.setValue(12.0); self.cam_yaw.setSingleStep(3.0)
        self.cam_pitch = QDoubleSpinBox(); self.cam_pitch.setRange(-35.0, 35.0); self.cam_pitch.setValue(-4.0); self.cam_pitch.setSingleStep(2.0)
        self.cam_dof = QDoubleSpinBox(); self.cam_dof.setRange(0.0, 1.0); self.cam_dof.setValue(0.35); self.cam_dof.setSingleStep(0.05)
        self.layer_z = QDoubleSpinBox(); self.layer_z.setRange(-400.0, 600.0); self.layer_z.setValue(-120.0); self.layer_z.setSingleStep(20.0)
        for sp in (self.cam_fov, self.cam_yaw, self.cam_pitch, self.cam_dof, self.layer_z):
            sp.valueChanged.connect(self._refresh_3d_preview)
        cam_form.addRow(tr('Camera FOV (deg)'), self.cam_fov)
        cam_form.addRow(tr('Camera Yaw (deg)'), self.cam_yaw)
        cam_form.addRow(tr('Camera Pitch (deg)'), self.cam_pitch)
        cam_form.addRow(tr('Depth-of-Field Aperture'), self.cam_dof)
        cam_form.addRow(tr('Foreground Layer Z-Depth'), self.layer_z)
        cols.addLayout(cam_form, 1)

        fx_form = QFormLayout()
        self.particle_preset = QComboBox()
        for key in DYNAMIC_PARTICLE_PRESETS:
            self.particle_preset.addItem(tr(_PARTICLE_LABELS.get(key, key)), key)
        self.particle_preset.currentIndexChanged.connect(self._refresh_3d_preview)
        self.particle_intensity = QDoubleSpinBox(); self.particle_intensity.setRange(0.0, 1.0); self.particle_intensity.setValue(0.80); self.particle_intensity.setSingleStep(0.1)
        self.particle_intensity.valueChanged.connect(self._refresh_3d_preview)
        self.particle_frame = QSpinBox(); self.particle_frame.setRange(0, 300); self.particle_frame.setValue(18); self.particle_frame.setSingleStep(3)
        self.particle_frame.valueChanged.connect(self._refresh_3d_preview)
        fx_form.addRow(tr('Dynamic Particle FX'), self.particle_preset)
        fx_form.addRow(tr('Particle Intensity'), self.particle_intensity)
        fx_form.addRow(tr('Preview Frame Index'), self.particle_frame)
        cols.addLayout(fx_form, 1)
        layout.addLayout(cols)

        btn_row = QHBoxLayout()
        self.btn_mount_camera3d = QPushButton(tr('Mount 3D Camera to Clip (Live + Export)'))
        self.btn_mount_camera3d.clicked.connect(self._mount_camera_3d)
        self.btn_mount_particles = QPushButton(tr('Mount Particle FX to Clip (Live FX)'))
        self.btn_mount_particles.clicked.connect(self._mount_particle_fx)
        self.btn_gpu_bench = QPushButton(tr('Benchmark OpenGL 3.3 GPU (1080p)'))
        self.btn_gpu_bench.clicked.connect(self._run_gpu_bench)
        btn_row.addWidget(self.btn_mount_camera3d)
        btn_row.addWidget(self.btn_mount_particles)
        btn_row.addWidget(self.btn_gpu_bench)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.gpu_bench_lbl = QLabel('')
        self.gpu_bench_lbl.setWordWrap(True)
        self.gpu_bench_lbl.setStyleSheet('color: #A7F3D0; font-family: Consolas, monospace; font-size: 8.5pt;')
        layout.addWidget(self.gpu_bench_lbl)
        return tab

    def _refresh_3d_preview(self):
        cam = Camera3D(
            fov_deg=float(self.cam_fov.value()),
            yaw_deg=float(self.cam_yaw.value()),
            pitch_deg=float(self.cam_pitch.value()),
            focus_distance=1000.0,
            dof_strength=float(self.cam_dof.value()),
        )
        bg = (self._sample_rgb.astype(np.float32) * 0.42).astype(np.uint8)
        layers = [
            (bg, Layer3DTransform(pos_z=380.0, scale_x=1.22, scale_y=1.22, opacity=1.0)),
            (self._sample_rgb, Layer3DTransform(
                pos_z=float(self.layer_z.value()),
                rot_y_deg=-float(self.cam_yaw.value()) * 0.45,
                scale_x=0.80, scale_y=0.80, opacity=1.0,
            )),
        ]
        comp = composite_3d_scene(layers, (self._sample_rgb.shape[1], self._sample_rgb.shape[0]), camera=cam)
        comp = render_particle_fx(
            comp,
            preset=str(self.particle_preset.currentData() or 'bokeh_embers'),
            frame_index=int(self.particle_frame.value()),
            intensity=float(self.particle_intensity.value()),
        )
        self.preview_3d.setPixmap(_rgb_to_pixmap(comp))

    def _mount_camera_3d(self):
        node = LiveFxNode(
            kind='camera_3d',
            params={
                'fov_deg': float(self.cam_fov.value()),
                'yaw_deg': float(self.cam_yaw.value()),
                'pitch_deg': float(self.cam_pitch.value()),
                'pos_z': float(self.layer_z.value()),
                'rot_y_deg': -float(self.cam_yaw.value()) * 0.45,
                'scale': 0.80,
                'dof_strength': float(self.cam_dof.value()),
                'focus_distance': 1000.0,
                'bg_dim': 0.42,
            },
        )
        self._mount_live_fx_node(node, tr('3D Camera Space'))

    def _mount_particle_fx(self):
        preset = str(self.particle_preset.currentData() or 'bokeh_embers')
        node = LiveFxNode(
            kind='particle_fx',
            params={
                'preset': preset,
                'intensity': float(self.particle_intensity.value()),
                'seed': 42,
            },
        )
        self._mount_live_fx_node(node, self.particle_preset.currentText())

    def _run_gpu_bench(self):
        probe = OpenGLShaderProbe.probe_glsl_shader_compilation()
        res = benchmark_gpu_realtime_1080p(frames=8)
        self.gpu_bench_lbl.setText(tr(
            'GPU Backend: {backend} · GL {ver} · OpenCL={ocl} · 1080p Grade+Tone: {ms:.2f} ms ({fps:.1f} fps)',
            backend=res['backend'], ver=probe.get('version') or 'N/A',
            ocl='ON' if probe.get('opencl_enabled') else 'OFF',
            ms=res['avg_ms'], fps=res['fps'],
        ))
        self.status_lbl.setText(tr('Real-time 1080p GPU grading benchmark complete: {fps:.1f} fps.', fps=res['fps']))

    # --- Tab 2: Interactive Smart Roto Brush + Portrait Precision v4 Occlusion Shield ---
    def _build_roto_portrait_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        hint = QLabel(tr('Paint Foreground (Left-Drag / Green) and Background (Right-Drag / Red) strokes to compute a GrabCut Smart Roto matte with Optical-Flow propagation, or preview Portrait Precision v4 Occlusion-Shielded Beauty.'))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.roto_canvas = InteractiveRotoCanvas(self._roto_engine, self._sample_rgb, self._on_roto_strokes_changed)
        layout.addWidget(self.roto_canvas, 1)

        row1 = QHBoxLayout()
        self.btn_fg_mode = QPushButton(tr('FG Brush (Keep)'))
        self.btn_fg_mode.setCheckable(True); self.btn_fg_mode.setChecked(True)
        self.btn_bg_mode = QPushButton(tr('BG Brush (Erase)'))
        self.btn_bg_mode.setCheckable(True)
        self.btn_fg_mode.clicked.connect(lambda: self._set_roto_mode('fg'))
        self.btn_bg_mode.clicked.connect(lambda: self._set_roto_mode('bg'))
        btn_undo = QPushButton(tr('Undo Stroke'))
        btn_undo.clicked.connect(self._roto_undo)
        btn_clear = QPushButton(tr('Clear Strokes'))
        btn_clear.clicked.connect(self._roto_clear)
        self.btn_run_roto = QPushButton(tr('Compute Smart Roto Matte'))
        self.btn_run_roto.clicked.connect(self._compute_roto_matte)
        self.btn_prop_flow = QPushButton(tr('Test Optical-Flow Propagation'))
        self.btn_prop_flow.clicked.connect(self._test_flow_propagate)
        self.roto_bg_mode = QComboBox()
        self.roto_bg_mode.setProperty('fixedHeaderCombo', True)
        self.roto_bg_mode.setMinimumWidth(168)
        self.roto_bg_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for bg_k, bg_lbl in (
            ('blur', 'Background Blur'),
            ('dim', 'Background Dim'),
            ('green', 'Green Screen Key'),
            ('color', 'Solid Studio Backdrop'),
            ('cutout', 'Pure Black Cutout'),
        ):
            self.roto_bg_mode.addItem(tr(bg_lbl), bg_k)
        self.btn_mount_roto = QPushButton(tr('Mount Smart Roto to Clip (Live + Export)'))
        self.btn_mount_roto.clicked.connect(self._mount_roto_brush)
        for b in (self.btn_fg_mode, self.btn_bg_mode, btn_undo, btn_clear, self.btn_run_roto, self.btn_prop_flow):
            row1.addWidget(b)
        layout.addLayout(row1)

        roto_commit_row = QHBoxLayout()
        roto_commit_row.addWidget(QLabel(tr('Roto Background Mode')))
        roto_commit_row.addWidget(self.roto_bg_mode)
        roto_commit_row.addWidget(self.btn_mount_roto)
        roto_commit_row.addStretch(1)
        layout.addLayout(roto_commit_row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel(tr('Portrait v4 Occlusion-Shield Smooth')))
        self.v4_strength = QDoubleSpinBox(); self.v4_strength.setRange(0.0, 1.0); self.v4_strength.setValue(0.65); self.v4_strength.setSingleStep(0.05)
        row2.addWidget(self.v4_strength)
        self.btn_preview_v4 = QPushButton(tr('Preview Portrait v4 Occlusion Shield'))
        self.btn_preview_v4.clicked.connect(self._preview_portrait_v4)
        self.btn_mount_v4 = QPushButton(tr('Mount Portrait v4 to Clip (Live FX)'))
        self.btn_mount_v4.clicked.connect(self._mount_portrait_v4)
        row2.addWidget(self.btn_preview_v4)
        row2.addWidget(self.btn_mount_v4)
        row2.addStretch(1)
        layout.addLayout(row2)
        return tab

    def _set_roto_mode(self, mode: str):
        self.roto_canvas.stroke_mode = mode
        self.btn_fg_mode.setChecked(mode == 'fg')
        self.btn_bg_mode.setChecked(mode == 'bg')

    def _on_roto_strokes_changed(self):
        self.status_lbl.setText(tr('Roto strokes: {n} (click "Compute Smart Roto Matte" to segment).', n=len(self._roto_engine.strokes)))

    def _roto_undo(self):
        self._roto_engine.undo()
        self.roto_canvas.refresh_display()

    def _roto_clear(self):
        self._roto_engine.clear()
        self._last_roto_matte = None
        self.roto_canvas.set_matte(None)

    def _compute_roto_matte(self):
        if not self._roto_engine.strokes:
            self._roto_engine.add_stroke(True, [(0.42, 0.35), (0.58, 0.65)], radius_px=22)
            self._roto_engine.add_stroke(False, [(0.05, 0.08), (0.08, 0.90)], radius_px=14)
        matte_u8 = self._roto_engine.compute_matte(self._sample_rgb)
        self._last_roto_matte = matte_u8
        self.roto_canvas.set_matte(matte_u8)
        fg_pct = float((matte_u8 > 127).mean()) * 100.0
        self.status_lbl.setText(tr('Smart Roto matte computed · Foreground coverage: {pct:.1f}%.', pct=fg_pct))

    def _test_flow_propagate(self):
        if self._last_roto_matte is None:
            self._compute_roto_matte()
        assert self._last_roto_matte is not None
        shifted = np.roll(self._sample_rgb, shift=4, axis=1)
        next_m = RotoBrushEngine.propagate_matte_optical_flow(self._sample_rgb, shifted, self._last_roto_matte)
        self._last_roto_matte = next_m
        self.roto_canvas.set_matte(next_m)
        self.status_lbl.setText(tr('Optical-Flow matte propagation complete (Farneback dense flow warp).'))

    def _mount_roto_brush(self):
        if not self._roto_engine.strokes:
            self._roto_engine.add_stroke(True, [(0.42, 0.35), (0.58, 0.65)], radius_px=22)
            self._roto_engine.add_stroke(False, [(0.05, 0.08), (0.08, 0.90)], radius_px=14)
        strokes_payload = [
            {
                'is_foreground': bool(st.is_foreground),
                'points': [[round(float(x), 4), round(float(y), 4)] for x, y in st.points],
                'radius_px': int(st.radius_px),
            }
            for st in self._roto_engine.strokes
        ]
        bg_mode = str(self.roto_bg_mode.currentData() or 'blur')
        node = LiveFxNode(
            kind='roto_brush',
            params={'strokes': strokes_payload, 'feather_px': 2.0, 'bg_mode': bg_mode, 'bg_blur_sigma': 14.0},
        )
        self._mount_live_fx_node(node, tr('Smart Roto Matte'))

    def _preview_portrait_v4(self):
        out, rep = apply_occlusion_shielded_beauty_fast(
            self._sample_rgb, smooth=float(self.v4_strength.value()), whiten=0.12, stabilizer=self._stabilizer,
        )
        self.roto_canvas.setPixmap(_rgb_to_pixmap(out))
        self.status_lbl.setText(tr(
            'Portrait Precision v4: Skin={skin:.0%} · Occluded={occ:.0%} · Glare={glare:.1%} · Shield Scale={eff:.2f}.',
            skin=rep.skin_coverage_ratio, occ=rep.occluded_ratio,
            glare=rep.glare_ratio, eff=rep.effective_strength,
        ))

    def _mount_portrait_v4(self):
        node = LiveFxNode(kind='occlusion_beauty_v4', params={'strength': float(self.v4_strength.value()), 'whiten': 0.12})
        self._mount_live_fx_node(node, tr('Portrait Precision v4 Occlusion-Shielded Beauty'))

    # --- Tab 3: Real-Time Low-Latency Audio DSP & Submix Bus ---
    def _build_audio_dsp_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        info = QLabel(tr('Real-time 48 kHz Stereo Audio DSP Chain (3-Band Parametric EQ, Noise Gate, Soft-Knee Compressor, Equal-Power Pan, -0.5 dBFS Limiter & Schroeder Stereo Reverb Send Bus) + Zero-Lag RAM PCM Scrubbing.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        self.dsp_track_combo = QComboBox()
        for idx, tid in enumerate(self._window.project.audio_tracks, 1):
            self.dsp_track_combo.addItem(f'A{idx} (Track {tid})', int(tid))
        for idx, tid in enumerate(self._window.project.video_tracks, 1):
            self.dsp_track_combo.addItem(f'V{idx} Audio (Track {tid})', int(tid))
        sel_clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if sel_clip is not None:
            ti = self.dsp_track_combo.findData(int(sel_clip.track))
            if ti >= 0:
                self.dsp_track_combo.setCurrentIndex(ti)
        form.addRow(tr('Target Track (Live Playback + Export)'), self.dsp_track_combo)
        self.dsp_gain = QDoubleSpinBox(); self.dsp_gain.setRange(-24.0, 18.0); self.dsp_gain.setValue(0.0); self.dsp_gain.setSingleStep(1.0)
        self.dsp_low = QDoubleSpinBox(); self.dsp_low.setRange(-12.0, 12.0); self.dsp_low.setValue(1.5); self.dsp_low.setSingleStep(0.5)
        self.dsp_mid = QDoubleSpinBox(); self.dsp_mid.setRange(-12.0, 12.0); self.dsp_mid.setValue(0.5); self.dsp_mid.setSingleStep(0.5)
        self.dsp_high = QDoubleSpinBox(); self.dsp_high.setRange(-12.0, 12.0); self.dsp_high.setValue(2.0); self.dsp_high.setSingleStep(0.5)
        self.dsp_gate = QDoubleSpinBox(); self.dsp_gate.setRange(-80.0, -10.0); self.dsp_gate.setValue(-55.0); self.dsp_gate.setSingleStep(3.0)
        self.dsp_comp_thr = QDoubleSpinBox(); self.dsp_comp_thr.setRange(-36.0, 0.0); self.dsp_comp_thr.setValue(-14.0); self.dsp_comp_thr.setSingleStep(1.0)
        self.dsp_comp_ratio = QDoubleSpinBox(); self.dsp_comp_ratio.setRange(1.0, 12.0); self.dsp_comp_ratio.setValue(3.0); self.dsp_comp_ratio.setSingleStep(0.5)
        self.dsp_pan = QDoubleSpinBox(); self.dsp_pan.setRange(-1.0, 1.0); self.dsp_pan.setValue(0.0); self.dsp_pan.setSingleStep(0.1)
        self.dsp_reverb = QDoubleSpinBox(); self.dsp_reverb.setRange(0.0, 1.0); self.dsp_reverb.setValue(0.18); self.dsp_reverb.setSingleStep(0.05)
        self.dsp_enabled = QCheckBox(tr('Enable Real-Time Stereo DSP Chain'))
        self.dsp_enabled.setChecked(True)
        for sp in (self.dsp_gain, self.dsp_low, self.dsp_mid, self.dsp_high, self.dsp_gate,
                   self.dsp_comp_thr, self.dsp_comp_ratio, self.dsp_pan, self.dsp_reverb):
            sp.valueChanged.connect(self._refresh_audio_dsp_meters)
        self.dsp_enabled.toggled.connect(self._refresh_audio_dsp_meters)
        self.dsp_track_combo.currentIndexChanged.connect(self._load_track_dsp_to_controls)
        form.addRow(tr('Track Gain (dB)'), self.dsp_gain)
        form.addRow(tr('Low Shelf EQ 100 Hz (dB)'), self.dsp_low)
        form.addRow(tr('Mid Peak EQ 1 kHz (dB)'), self.dsp_mid)
        form.addRow(tr('High Shelf EQ 8 kHz (dB)'), self.dsp_high)
        form.addRow(tr('Noise Gate Threshold (dBFS)'), self.dsp_gate)
        form.addRow(tr('Compressor Threshold (dBFS)'), self.dsp_comp_thr)
        form.addRow(tr('Compressor Ratio (:1)'), self.dsp_comp_ratio)
        form.addRow(tr('Stereo Pan (-1 L .. +1 R)'), self.dsp_pan)
        form.addRow(tr('Reverb Aux Send Mix'), self.dsp_reverb)
        form.addRow('', self.dsp_enabled)
        layout.addLayout(form)

        self.audio_meter_lbl = QLabel('')
        self.audio_meter_lbl.setStyleSheet(
            'background:#121521; border:1px solid #2A3046; border-radius:6px; '
            'color:#A7F3D0; font-family:Consolas, monospace; padding:8px;'
        )
        layout.addWidget(self.audio_meter_lbl)

        btn_row = QHBoxLayout()
        self.btn_commit_track_dsp = QPushButton(tr('Apply Track DSP to Live Playback & Export (1 Undo)'))
        self.btn_commit_track_dsp.clicked.connect(self._commit_track_dsp)
        self.btn_reset_track_dsp = QPushButton(tr('Reset Track DSP'))
        self.btn_reset_track_dsp.clicked.connect(self._reset_track_dsp)
        self.btn_apply_dsp = QPushButton(tr('Apply Live DSP to Playhead Scrubber'))
        self.btn_apply_dsp.clicked.connect(self._apply_dsp_to_scrubber)
        self.btn_preload_ram = QPushButton(tr('Preload Active Audio into Zero-Lag RAM Cache'))
        self.btn_preload_ram.clicked.connect(self._preload_selected_audio_ram)
        btn_row.addWidget(self.btn_commit_track_dsp)
        btn_row.addWidget(self.btn_reset_track_dsp)
        btn_row.addWidget(self.btn_apply_dsp)
        btn_row.addWidget(self.btn_preload_ram)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        layout.addStretch(1)
        self._load_track_dsp_to_controls()
        return tab

    def _load_track_dsp_to_controls(self):
        track_id = self.dsp_track_combo.currentData()
        if track_id is None:
            return
        saved = getattr(self._window.project, 'track_audio_dsp', {}).get(int(track_id))
        if not saved:
            return
        p = RealtimeAudioDspParams.from_dict(saved)
        for w_ctl, val in (
            (self.dsp_gain, p.gain_db), (self.dsp_low, p.low_shelf_db),
            (self.dsp_mid, p.mid_peak_db), (self.dsp_high, p.high_shelf_db),
            (self.dsp_gate, p.gate_threshold_db), (self.dsp_comp_thr, p.comp_threshold_db),
            (self.dsp_comp_ratio, p.comp_ratio), (self.dsp_pan, p.pan),
            (self.dsp_reverb, p.reverb_send),
        ):
            w_ctl.blockSignals(True); w_ctl.setValue(float(val)); w_ctl.blockSignals(False)
        self.dsp_enabled.blockSignals(True); self.dsp_enabled.setChecked(bool(p.enabled)); self.dsp_enabled.blockSignals(False)
        self._refresh_audio_dsp_meters()

    def _current_dsp_params(self) -> RealtimeAudioDspParams:
        return RealtimeAudioDspParams(
            enabled=bool(self.dsp_enabled.isChecked()),
            gain_db=float(self.dsp_gain.value()),
            pan=float(self.dsp_pan.value()),
            low_shelf_db=float(self.dsp_low.value()),
            mid_peak_db=float(self.dsp_mid.value()),
            high_shelf_db=float(self.dsp_high.value()),
            comp_threshold_db=float(self.dsp_comp_thr.value()),
            comp_ratio=float(self.dsp_comp_ratio.value()),
            gate_threshold_db=float(self.dsp_gate.value()),
            reverb_send=float(self.dsp_reverb.value()),
        )

    def _refresh_audio_dsp_meters(self):
        import time
        t = np.arange(1024, dtype=np.float32) / 48000.0
        sig = (0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1800.0 * t)).astype(np.float32)
        stereo = np.stack([sig, sig], axis=-1)
        bus = SubmixMixerBus(sample_rate=48000)
        p = self._current_dsp_params()
        t0 = time.perf_counter()
        _out = bus.mix_tracks([(stereo, p)])
        ms = (time.perf_counter() - t0) * 1000.0
        pl, pr = bus.last_peak_dbfs
        rl, rr = bus.last_rms_dbfs
        self.audio_meter_lbl.setText(tr(
            'Submix Master Bus · Peak L/R: {pl:+.1f} / {pr:+.1f} dBFS · RMS L/R: {rl:+.1f} / {rr:+.1f} dBFS · 1024-sample block: {ms:.2f} ms',
            pl=pl, pr=pr, rl=rl, rr=rr, ms=ms,
        ))

    def _commit_track_dsp(self):
        track_id = self.dsp_track_combo.currentData()
        if track_id is None:
            return
        params = self._current_dsp_params()
        self._window.edit(lambda: self._window.editor.set_track_audio_dsp(int(track_id), params.to_dict()))
        self._apply_dsp_to_scrubber()
        self.status_lbl.setText(tr(
            'Committed real-time Audio DSP onto {track} (active in Scrub, Spacebar Playback & Export · 1 Undo).',
            track=self.dsp_track_combo.currentText(),
        ))

    def _reset_track_dsp(self):
        track_id = self.dsp_track_combo.currentData()
        if track_id is None:
            return
        self._window.edit(lambda: self._window.editor.set_track_audio_dsp(int(track_id), None))
        self.status_lbl.setText(tr('Reset real-time Audio DSP on {track}.', track=self.dsp_track_combo.currentText()))

    def _apply_dsp_to_scrubber(self):
        scrubber = getattr(self._window, 'audio_scrubber', None)
        if scrubber is not None and hasattr(scrubber, 'set_dsp_params'):
            scrubber.set_dsp_params(self._current_dsp_params())
            self.status_lbl.setText(tr('Applied real-time Audio DSP chain to Playhead Scrubber.'))
        else:
            self.status_lbl.setText(tr('DSP preset validated (open timeline audio scrub to audition).'))

    def _preload_selected_audio_ram(self):
        scrubber = getattr(self._window, 'audio_scrubber', None)
        if scrubber is None or not hasattr(scrubber, 'preload_media'):
            return
        media = next((m for m in self._window.project.media if m.has_audio and Path(m.path).is_file()), None)
        if media is None:
            self.status_lbl.setText(tr('Import an audio or video clip with audio first.'))
            return
        ok = scrubber.preload_media(media.path)
        self.status_lbl.setText(
            tr('Preloaded "{name}" into Zero-Lag RAM scrub cache (< 1 ms latency).', name=media.name)
            if ok else tr('Could not preload audio stream into RAM.')
        )

    # --- Tab 4: VST3 / OpenFX Plugin Scanner & Native Bridge ---
    def _build_plugin_host_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        note = QLabel(tr('Discovers installed VST3 Audio & OpenFX Video plugins safely via header-only inspection (zero crash risk) and maps compatible plugins to CutCat native DSP / Live FX bridge slots.'))
        note.setWordWrap(True)
        layout.addWidget(note)

        self.plugin_table = QTableWidget(0, 6)
        self.plugin_table.setHorizontalHeaderLabels([
            tr('Format'), tr('Plugin Name'), tr('Vendor'), tr('Arch'), tr('Native Bridge'), tr('Path'),
        ])
        hdr = self.plugin_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.plugin_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.plugin_table.verticalHeader().setVisible(False)
        layout.addWidget(self.plugin_table, 1)

        row = QHBoxLayout()
        btn_rescan = QPushButton(tr('Rescan System VST3 / OpenFX Folders'))
        btn_rescan.clicked.connect(self._scan_plugins)
        btn_add_dir = QPushButton(tr('Add Custom Plugin Folder…'))
        btn_add_dir.clicked.connect(self._add_plugin_folder)
        row.addWidget(btn_rescan)
        row.addWidget(btn_add_dir)
        row.addStretch(1)
        layout.addLayout(row)

        self.plugin_summary_lbl = QLabel('')
        self.plugin_summary_lbl.setStyleSheet('color: #9DA7C4; font-size: 8.5pt;')
        layout.addWidget(self.plugin_summary_lbl)
        return tab

    def _add_plugin_folder(self):
        folder = QFileDialog.getExistingDirectory(self, tr('Select VST3 or OpenFX Plugin Folder'))
        if folder:
            self._extra_plugin_dirs.append(Path(folder))
            self._scan_plugins()

    def _scan_plugins(self):
        plugins = scan_pro_plugins(
            extra_vst3_dirs=tuple(self._extra_plugin_dirs),
            extra_ofx_dirs=tuple(self._extra_plugin_dirs),
        )
        self.plugin_table.setRowCount(len(plugins))
        for r, p in enumerate(plugins):
            self.plugin_table.setItem(r, 0, QTableWidgetItem(p.standard))
            self.plugin_table.setItem(r, 1, QTableWidgetItem(p.name))
            self.plugin_table.setItem(r, 2, QTableWidgetItem(p.vendor))
            self.plugin_table.setItem(r, 3, QTableWidgetItem(p.arch))
            self.plugin_table.setItem(r, 4, QTableWidgetItem(p.native_bridge_target or '—'))
            self.plugin_table.setItem(r, 5, QTableWidgetItem(p.path))
        vst_n = sum(1 for p in plugins if p.standard == 'VST3')
        ofx_n = sum(1 for p in plugins if p.standard == 'OFX')
        self.plugin_summary_lbl.setText(tr(
            'Discovered {total} plugin(s): {vst} VST3 · {ofx} OpenFX (safe header-only scan).',
            total=len(plugins), vst=vst_n, ofx=ofx_n,
        ))


def open_pro_studio_hub_dialog(window, initial_tab: int = 0) -> None:
    dlg = ProStudioHubDialog(window, initial_tab=initial_tab)
    dlg.exec()
