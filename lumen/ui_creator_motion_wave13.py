"""Wave 13 Motion & Multicam Studio: Auto-Speaker Multicam, Animated Data Charts/Maps & Kinetic Typography."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from .animated_charts_maps import (
    CHART_MODES, TRAVEL_PRESETS, parse_chart_rows,
    render_animated_chart_frame_rgb, render_animated_chart_mp4,
)
from .i18n import tr
from .kinetic_typography import (
    KINETIC_PRESETS, KineticTemplateSpec, render_kinetic_frame_rgb, render_kinetic_typography_mp4,
)
from .media import probe
from .podcast_multicam_cut import analyze_multicam_files, render_switched_multicam_mp4
from .ui_color_advanced import _rgb_to_pixmap
from .ui_style import apply_ui_layout_tokens


def _motion13_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_motion_w13') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_motion_w13')
    base.mkdir(parents=True, exist_ok=True)
    return base


class CreatorMotionWave13Dialog(QDialog):
    """3-Tab Creator Studio: Auto-Speaker Multicam, Animated Charts/Travel Maps & Kinetic Typography."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._last_segments = []

        self.setWindowTitle(tr('Creator Motion & Auto-Speaker Multicam Studio'))
        self.resize(840, 670)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_multicam_tab(), tr('Auto-Speaker Podcast Multicam'))
        self.tabs.addTab(self._build_charts_tab(), tr('Animated Charts & Travel Maps'))
        self.tabs.addTab(self._build_kinetic_tab(), tr('Kinetic Typography Templates'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_chart_preview()
        self._refresh_kinetic_preview()
        apply_ui_layout_tokens(self)

    def _import_mp4(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Auto-Speaker Podcast Multicam Switcher ---
    def _build_multicam_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('Automatically switch between 2–3 podcast/interview camera angles based on active speaker audio energy with anti-ping-pong minimum shot hold.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        self.mc_cam1 = QComboBox(); self.mc_cam2 = QComboBox(); self.mc_cam3 = QComboBox()
        self.mc_cam3.addItem(tr('None (2-Camera Podcast)'), '')
        for m in self._video_media:
            self.mc_cam1.addItem(m.name, m.path)
            self.mc_cam2.addItem(m.name, m.path)
            self.mc_cam3.addItem(m.name, m.path)
        if self.mc_cam2.count() > 1:
            self.mc_cam2.setCurrentIndex(1)
        form.addRow(tr('Camera A (Host)'), self.mc_cam1)
        form.addRow(tr('Camera B (Guest)'), self.mc_cam2)
        form.addRow(tr('Camera C (Optional Wide Shot)'), self.mc_cam3)

        r_p = QHBoxLayout()
        self.mc_hold = QDoubleSpinBox(); self.mc_hold.setRange(0.5, 10.0); self.mc_hold.setValue(2.0); self.mc_hold.setSuffix(' s')
        self.mc_thr = QDoubleSpinBox(); self.mc_thr.setRange(-70.0, -15.0); self.mc_thr.setValue(-42.0); self.mc_thr.setSuffix(' dB')
        self.mc_margin = QDoubleSpinBox(); self.mc_margin.setRange(1.0, 15.0); self.mc_margin.setValue(3.5); self.mc_margin.setSuffix(' dB')
        r_p.addWidget(QLabel(tr('Min Shot Hold'))); r_p.addWidget(self.mc_hold)
        r_p.addWidget(QLabel(tr('Silence Gate'))); r_p.addWidget(self.mc_thr)
        r_p.addWidget(QLabel(tr('Switch Margin'))); r_p.addWidget(self.mc_margin)
        form.addRow(tr('Switching Rules'), r_p)
        layout.addLayout(form)

        self.mc_log = QPlainTextEdit()
        self.mc_log.setReadOnly(True)
        layout.addWidget(self.mc_log, 1)

        act = QHBoxLayout()
        btn_an = QPushButton(tr('Analyze Active Speakers & Preview Cut List'))
        btn_an.clicked.connect(self._analyze_multicam)
        btn_ren = QPushButton(tr('Render Auto-Switched Multicam MP4 & Import'))
        btn_ren.clicked.connect(self._render_multicam)
        act.addWidget(btn_an)
        act.addWidget(btn_ren)
        layout.addLayout(act)
        return tab

    def _selected_cam_paths(self) -> list[str]:
        paths = [str(self.mc_cam1.currentData() or ''), str(self.mc_cam2.currentData() or '')]
        c3 = str(self.mc_cam3.currentData() or '')
        if c3:
            paths.append(c3)
        return [p for p in paths if p and Path(p).is_file()]

    def _analyze_multicam(self):
        cams = self._selected_cam_paths()
        if len(cams) < 2:
            QMessageBox.information(self, tr('Auto-Speaker Podcast Multicam'), tr('Please import at least 2 camera video clips first.'))
            return
        try:
            wide_i = 2 if len(cams) >= 3 else None
            segs = analyze_multicam_files(
                cams, min_shot_sec=self.mc_hold.value(),
                silence_threshold_db=self.mc_thr.value(),
                switch_margin_db=self.mc_margin.value(),
                wide_angle_index=wide_i,
            )
            self._last_segments = segs
            lines = [f'Computed {len(segs)} speaker-driven camera cuts:']
            for i, s in enumerate(segs[:40], 1):
                lines.append(f'  #{i:02d}  {s.start_sec:6.2f}s -> {s.end_sec:6.2f}s  |  Cam {s.camera_index + 1} ({s.camera_name})  |  {s.avg_rms_db:.1f} dBFS')
            self.mc_log.setPlainText('\n'.join(lines))
            self.status_lbl.setText(tr('Auto-speaker plan ready: {n} cuts detected.', n=len(segs)))
        except Exception as exc:
            QMessageBox.warning(self, tr('Auto-Speaker Podcast Multicam'), str(exc))

    def _render_multicam(self):
        cams = self._selected_cam_paths()
        if len(cams) < 2:
            QMessageBox.information(self, tr('Auto-Speaker Podcast Multicam'), tr('Please import at least 2 camera video clips first.'))
            return
        if not self._last_segments:
            self._analyze_multicam()
        if not self._last_segments:
            return
        out = _motion13_out_dir(self._window) / f'podcast_multicam_{uuid4().hex[:6]}.mp4'
        try:
            render_switched_multicam_mp4(cams, self._last_segments, out)
            self._import_mp4(out, 'AutoMulticam')
            self.status_lbl.setText(tr('Auto-switched multicam MP4 rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Auto-Speaker Podcast Multicam'), str(exc))

    # --- Tab 2: Animated Data Charts & Travel Maps ---
    def _build_charts_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.chart_preview = QLabel()
        self.chart_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chart_preview.setMinimumHeight(200)
        self.chart_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.chart_preview)

        form = QFormLayout()
        r_m = QHBoxLayout()
        self.chart_mode = QComboBox()
        for k, lbl in CHART_MODES:
            self.chart_mode.addItem(tr(lbl), k)
        self.travel_preset = QComboBox()
        for k, lbl, _ in TRAVEL_PRESETS:
            self.travel_preset.addItem(tr(lbl), k)
        r_m.addWidget(self.chart_mode, 1)
        r_m.addWidget(self.travel_preset, 1)
        form.addRow(tr('Chart / Map Style'), r_m)

        r_t = QHBoxLayout()
        self.chart_title = QLineEdit(tr('2026 Creator Growth Metrics'))
        self.chart_unit = QLineEdit('K')
        self.chart_dur = QDoubleSpinBox(); self.chart_dur.setRange(1.5, 15.0); self.chart_dur.setValue(4.0); self.chart_dur.setSuffix(' s')
        r_t.addWidget(self.chart_title, 3)
        r_t.addWidget(QLabel(tr('Unit'))); r_t.addWidget(self.chart_unit, 1)
        r_t.addWidget(self.chart_dur, 1)
        form.addRow(tr('Title / Unit / Duration'), r_t)

        self.chart_data = QPlainTextEdit('Q1 Vlog: 42\nQ2 Shorts: 78\nQ3 Podcast: 112\nQ4 Cinema: 165')
        self.chart_data.setMaximumHeight(96)
        form.addRow(tr('Data Rows (Label: Value)'), self.chart_data)
        layout.addLayout(form)

        for w in (self.chart_mode, self.travel_preset):
            w.currentIndexChanged.connect(self._refresh_chart_preview)
        self.chart_title.textChanged.connect(self._refresh_chart_preview)
        self.chart_unit.textChanged.connect(self._refresh_chart_preview)
        self.chart_data.textChanged.connect(self._refresh_chart_preview)

        btn = QPushButton(tr('Render Animated Chart / Travel Map MP4 & Import'))
        btn.clicked.connect(self._render_chart)
        layout.addWidget(btn)
        return tab

    def _refresh_chart_preview(self):
        rows = parse_chart_rows(self.chart_data.toPlainText())
        rgb = render_animated_chart_frame_rgb(
            str(self.chart_mode.currentData() or 'bar_race'),
            self.chart_title.text().strip(),
            rows, 0.78,
            width=640, height=360,
            unit_suffix=self.chart_unit.text().strip(),
            travel_preset=str(self.travel_preset.currentData() or 'east_asia'),
        )
        self.chart_preview.setPixmap(_rgb_to_pixmap(rgb).scaled(420, 195, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_chart(self):
        rows = parse_chart_rows(self.chart_data.toPlainText())
        out = _motion13_out_dir(self._window) / f'chart_map_{uuid4().hex[:6]}.mp4'
        try:
            render_animated_chart_mp4(
                str(self.chart_mode.currentData() or 'bar_race'),
                self.chart_title.text().strip(),
                rows, out,
                duration_sec=self.chart_dur.value(),
                unit_suffix=self.chart_unit.text().strip(),
                travel_preset=str(self.travel_preset.currentData() or 'east_asia'),
            )
            self._import_mp4(out, 'ChartMap')
            self.status_lbl.setText(tr('Animated chart/map MP4 rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Animated Charts & Travel Maps'), str(exc))

    # --- Tab 3: Kinetic Typography & Parametric JSON Templates ---
    def _build_kinetic_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.kin_preview = QLabel()
        self.kin_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.kin_preview.setMinimumHeight(200)
        self.kin_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.kin_preview)

        form = QFormLayout()
        self.kin_preset = QComboBox()
        for k, lbl in KINETIC_PRESETS:
            self.kin_preset.addItem(tr(lbl), k)
        form.addRow(tr('Kinetic Animation Style'), self.kin_preset)

        self.kin_head = QLineEdit('CUTCAT STUDIO')
        self.kin_sub = QLineEdit(tr('NEXT-GEN DESKTOP EDITOR'))
        form.addRow(tr('Headline Text'), self.kin_head)
        form.addRow(tr('Subline Text'), self.kin_sub)

        r_c = QHBoxLayout()
        self.kin_accent = QLineEdit('#7C5CFF')
        self.kin_dur = QDoubleSpinBox(); self.kin_dur.setRange(1.0, 12.0); self.kin_dur.setValue(3.5); self.kin_dur.setSuffix(' s')
        r_c.addWidget(QLabel(tr('Accent Hex'))); r_c.addWidget(self.kin_accent)
        r_c.addWidget(QLabel(tr('Duration'))); r_c.addWidget(self.kin_dur)
        form.addRow(tr('Accent & Timing'), r_c)
        layout.addLayout(form)

        self.kin_preset.currentIndexChanged.connect(self._refresh_kinetic_preview)
        self.kin_head.textChanged.connect(self._refresh_kinetic_preview)
        self.kin_sub.textChanged.connect(self._refresh_kinetic_preview)
        self.kin_accent.textChanged.connect(self._refresh_kinetic_preview)

        act = QHBoxLayout()
        btn_save = QPushButton(tr('Save Template JSON…'))
        btn_save.clicked.connect(self._save_kin_tpl)
        btn_load = QPushButton(tr('Load Template JSON…'))
        btn_load.clicked.connect(self._load_kin_tpl)
        btn_ren = QPushButton(tr('Render Kinetic Title MP4 & Import'))
        btn_ren.clicked.connect(self._render_kinetic)
        act.addWidget(btn_save); act.addWidget(btn_load); act.addWidget(btn_ren)
        layout.addLayout(act)
        return tab

    def _kin_spec(self, *, w: int = 1280, h: int = 720) -> KineticTemplateSpec:
        return KineticTemplateSpec(
            preset=str(self.kin_preset.currentData() or 'elastic_pop'),
            headline=self.kin_head.text().strip() or 'CUTCAT STUDIO',
            subline=self.kin_sub.text().strip(),
            accent_hex=self.kin_accent.text().strip() or '#7C5CFF',
            width=w, height=h, duration_sec=self.kin_dur.value(),
        )

    def _refresh_kinetic_preview(self):
        rgb = render_kinetic_frame_rgb(self._kin_spec(w=640, h=360), frame_idx=28)
        self.kin_preview.setPixmap(_rgb_to_pixmap(rgb).scaled(420, 195, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _save_kin_tpl(self):
        p, _ = QFileDialog.getSaveFileName(self, tr('Save Kinetic Template JSON'), str(_motion13_out_dir(self._window) / 'kinetic_title.json'), 'JSON (*.json)')
        if p:
            Path(p).write_text(self._kin_spec().to_json(), encoding='utf-8')
            self.status_lbl.setText(tr('Saved kinetic template -> {name}', name=Path(p).name))

    def _load_kin_tpl(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Load Kinetic Template JSON'), str(_motion13_out_dir(self._window)), 'JSON (*.json)')
        if not p:
            return
        try:
            spec = KineticTemplateSpec.from_json(Path(p).read_text(encoding='utf-8'))
            idx = self.kin_preset.findData(spec.preset)
            if idx >= 0:
                self.kin_preset.setCurrentIndex(idx)
            self.kin_head.setText(spec.headline)
            self.kin_sub.setText(spec.subline)
            self.kin_accent.setText(spec.accent_hex)
            self.kin_dur.setValue(spec.duration_sec)
            self._refresh_kinetic_preview()
        except Exception as exc:
            QMessageBox.warning(self, tr('Kinetic Typography Templates'), str(exc))

    def _render_kinetic(self):
        out = _motion13_out_dir(self._window) / f'kinetic_title_{uuid4().hex[:6]}.mp4'
        try:
            render_kinetic_typography_mp4(self._kin_spec(), out)
            self._import_mp4(out, 'KineticTitle')
            self.status_lbl.setText(tr('Kinetic typography MP4 rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Kinetic Typography Templates'), str(exc))


def open_creator_motion_wave13_dialog(window, initial_tab: int = 0) -> None:
    dlg = CreatorMotionWave13Dialog(window, initial_tab=initial_tab)
    dlg.exec()
