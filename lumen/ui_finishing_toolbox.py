"""Post-Production Finishing Toolbox: Subtitle Pro, Broadcast Slate/Loudness QC & Keyframe Contact Sheet."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .broadcast_slate_loudness import (
    BroadcastSlateConfig, LOUDNESS_STANDARDS, SLATE_MODES,
    conform_media_loudness, measure_media_loudness, render_broadcast_slate_mp4,
    render_clapperboard_frame_rgb,
)
from .i18n import tr
from .keyframe_contact_sheet import extract_smart_keyframes, render_mediainfo_contact_sheet
from .media import probe
from .subtitle_toolbox import convert_subtitle_file, audit_subtitle_qc, parse_subtitles
from .ui_color_advanced import _rgb_to_pixmap
from .ui_style import apply_ui_layout_tokens


def _finishing_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_finishing_toolbox') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_finishing_toolbox')
    base.mkdir(parents=True, exist_ok=True)
    return base


class FinishingToolboxDialog(QDialog):
    """3-Tab Post-Production Finishing Suite: Subtitles, Broadcast Slate/Loudness QC & Keyframe/Contact Sheet."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._media_items = [m for m in window.project.media if Path(m.path).is_file()]
        self._video_media = [m for m in self._media_items if m.has_video]

        self.setWindowTitle(tr('Post-Production Finishing Toolbox · Subtitles, Broadcast Slate & Keyframe Sheet'))
        self.resize(820, 660)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_subtitle_tab(), tr('Subtitle Pro Toolbox'))
        self.tabs.addTab(self._build_slate_loudness_tab(), tr('Broadcast Slate & Loudness QC'))
        self.tabs.addTab(self._build_keyframe_sheet_tab(), tr('Sharpest Keyframes & Contact Sheet'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_slate_preview()
        apply_ui_layout_tokens(self)

    def _import_mp4(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Subtitle Pro Toolbox ---
    def _build_subtitle_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('Convert SRT / WebVTT / Styled ASS / TXT losslessly, shift timecodes, retime FPS drift (e.g. 23.976 ↔ 25 fps), and auto-fix overlaps, reading speed (CPS) & line wrap.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        r_src = QHBoxLayout()
        self.sub_src = QLineEdit()
        self.sub_src.setPlaceholderText(tr('Choose source .srt / .vtt / .ass file…'))
        btn_src = QPushButton(tr('Browse…'))
        btn_src.clicked.connect(self._pick_sub_file)
        r_src.addWidget(self.sub_src, 1)
        r_src.addWidget(btn_src)
        form.addRow(tr('Source Subtitle File'), r_src)

        r_time = QHBoxLayout()
        self.sub_offset = QSpinBox(); self.sub_offset.setRange(-300000, 300000); self.sub_offset.setSingleStep(100); self.sub_offset.setSuffix(' ms')
        self.sub_src_fps = QDoubleSpinBox(); self.sub_src_fps.setRange(15.0, 120.0); self.sub_src_fps.setDecimals(3); self.sub_src_fps.setValue(24.0)
        self.sub_dst_fps = QDoubleSpinBox(); self.sub_dst_fps.setRange(15.0, 120.0); self.sub_dst_fps.setDecimals(3); self.sub_dst_fps.setValue(24.0)
        r_time.addWidget(QLabel(tr('Offset'))); r_time.addWidget(self.sub_offset)
        r_time.addWidget(QLabel(tr('Src FPS'))); r_time.addWidget(self.sub_src_fps)
        r_time.addWidget(QLabel(tr('Target FPS'))); r_time.addWidget(self.sub_dst_fps)
        form.addRow(tr('Shift & FPS Retiming'), r_time)

        r_out = QHBoxLayout()
        self.sub_fmt = QComboBox()
        for ext, lbl in (('srt', 'SubRip (.srt)'), ('vtt', 'WebVTT (.vtt)'), ('ass', 'Styled Broadcast (.ass)'), ('txt', 'Clean Transcript (.txt)')):
            self.sub_fmt.addItem(tr(lbl), ext)
        self.sub_repair = QCheckBox(tr('Auto-Fix Overlaps, Min Duration & Line Wrap'))
        self.sub_repair.setChecked(True)
        r_out.addWidget(self.sub_fmt, 1)
        r_out.addWidget(self.sub_repair, 1)
        form.addRow(tr('Output Format & Repair'), r_out)
        layout.addLayout(form)

        self.sub_log = QPlainTextEdit()
        self.sub_log.setReadOnly(True)
        self.sub_log.setMinimumHeight(140)
        layout.addWidget(self.sub_log, 1)

        row_b = QHBoxLayout()
        btn_qc = QPushButton(tr('Run Subtitle Broadcast QC Audit'))
        btn_qc.clicked.connect(self._audit_subs)
        btn_conv = QPushButton(tr('Convert & Repair Subtitle File…'))
        btn_conv.clicked.connect(self._convert_subs)
        row_b.addWidget(btn_qc)
        row_b.addWidget(btn_conv)
        layout.addLayout(row_b)
        return tab

    def _pick_sub_file(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Select Subtitle File'), '', 'Subtitles (*.srt *.vtt *.ass *.ssa)')
        if p:
            self.sub_src.setText(p)

    def _audit_subs(self):
        p = Path(self.sub_src.text().strip())
        if not p.is_file():
            QMessageBox.information(self, tr('Subtitle Pro Toolbox'), tr('Please select an existing subtitle file first.'))
            return
        cues = parse_subtitles(p.read_text(encoding='utf-8-sig', errors='replace'))
        issues = audit_subtitle_qc(cues)
        lines = [f'Parsed {len(cues)} cues from {p.name} | QC Issues: {len(issues)}']
        for iss in issues[:40]:
            lines.append(f'  Cue #{iss.cue_index} [{iss.kind}]: {iss.detail}')
        self.sub_log.setPlainText('\n'.join(lines))
        self.status_lbl.setText(tr('Subtitle QC audit finished: {cues} cues, {issues} issue(s).', cues=len(cues), issues=len(issues)))

    def _convert_subs(self):
        p = Path(self.sub_src.text().strip())
        if not p.is_file():
            QMessageBox.information(self, tr('Subtitle Pro Toolbox'), tr('Please select an existing subtitle file first.'))
            return
        ext = str(self.sub_fmt.currentData() or 'srt')
        out, _ = QFileDialog.getSaveFileName(self, tr('Export Converted Subtitle'), str(p.with_name(f'{p.stem}_fixed.{ext}')), f'Subtitle (*.{ext})')
        if not out:
            return
        try:
            saved, n_cues, before_iss = convert_subtitle_file(
                p, out,
                offset_ms=self.sub_offset.value(),
                source_fps=self.sub_src_fps.value(),
                target_fps=self.sub_dst_fps.value(),
                auto_repair=self.sub_repair.isChecked(),
            )
            self.sub_log.setPlainText(f'Exported {n_cues} cues -> {saved}\nQC issues detected before repair: {before_iss}')
            self.status_lbl.setText(tr('Converted subtitle exported ({n} cues) -> {name}', n=n_cues, name=saved.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Subtitle Pro Toolbox'), str(exc))

    # --- Tab 2: Broadcast Slate, SMPTE Bars & Batch Loudness QC ---
    def _build_slate_loudness_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.slate_preview = QLabel()
        self.slate_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slate_preview.setMinimumHeight(185)
        self.slate_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.slate_preview)

        form = QFormLayout()
        self.slate_mode = QComboBox()
        for k, lbl in SLATE_MODES:
            self.slate_mode.addItem(tr(lbl), k)
        self.slate_mode.currentIndexChanged.connect(self._refresh_slate_preview)
        form.addRow(tr('Leader / Slate Type'), self.slate_mode)

        r_meta = QHBoxLayout()
        self.slate_title = QLineEdit('CUTCAT PRODUCTION')
        self.slate_take = QLineEdit('SCENE 01 · TAKE 01')
        self.slate_dur = QDoubleSpinBox(); self.slate_dur.setRange(2.0, 12.0); self.slate_dur.setValue(5.0); self.slate_dur.setSuffix(' s')
        self.slate_title.textChanged.connect(self._refresh_slate_preview)
        self.slate_take.textChanged.connect(self._refresh_slate_preview)
        r_meta.addWidget(self.slate_title, 2)
        r_meta.addWidget(self.slate_take, 2)
        r_meta.addWidget(self.slate_dur, 1)
        form.addRow(tr('Title / Scene / Duration'), r_meta)

        btn_slate = QPushButton(tr('Generate Broadcast Slate / SMPTE Bars MP4 & Import'))
        btn_slate.clicked.connect(self._render_slate)
        form.addRow('', btn_slate)

        self.loud_std = QComboBox()
        for k, lbl, lufs, tp in LOUDNESS_STANDARDS:
            self.loud_std.addItem(tr(lbl), (k, lufs, tp))
        form.addRow(tr('Loudness QC Standard'), self.loud_std)

        r_loud = QHBoxLayout()
        btn_scan = QPushButton(tr('Audit Project Media Loudness'))
        btn_scan.clicked.connect(self._audit_loudness)
        btn_conf = QPushButton(tr('Conform First Media Clip…'))
        btn_conf.clicked.connect(self._conform_first_clip)
        r_loud.addWidget(btn_scan)
        r_loud.addWidget(btn_conf)
        form.addRow('', r_loud)
        layout.addLayout(form)

        self.loud_log = QPlainTextEdit()
        self.loud_log.setReadOnly(True)
        self.loud_log.setMaximumHeight(125)
        layout.addWidget(self.loud_log)
        return tab

    def _slate_cfg(self) -> BroadcastSlateConfig:
        return BroadcastSlateConfig(
            mode=str(self.slate_mode.currentData() or 'clapper_2pop'),
            project_title=self.slate_title.text().strip() or 'CUTCAT PRODUCTION',
            scene_take=self.slate_take.text().strip() or 'SCENE 01 · TAKE 01',
            duration_sec=self.slate_dur.value(),
        )

    def _refresh_slate_preview(self):
        cfg = BroadcastSlateConfig(
            mode=str(self.slate_mode.currentData() or 'clapper_2pop'),
            project_title=self.slate_title.text().strip() or 'CUTCAT PRODUCTION',
            scene_take=self.slate_take.text().strip() or 'SCENE 01 · TAKE 01',
            width=640, height=360, fps=24.0, duration_sec=self.slate_dur.value(),
        )
        rgb = render_clapperboard_frame_rgb(cfg, frame_idx=0)
        self.slate_preview.setPixmap(_rgb_to_pixmap(rgb).scaled(380, 180, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _render_slate(self):
        out = _finishing_out_dir(self._window) / f'broadcast_slate_{uuid4().hex[:6]}.mp4'
        try:
            render_broadcast_slate_mp4(self._slate_cfg(), out)
            self._import_mp4(out, 'Slate')
            self.status_lbl.setText(tr('Broadcast slate rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Broadcast Slate & Loudness QC'), str(exc))

    def _audit_loudness(self):
        if not self._media_items:
            QMessageBox.information(self, tr('Broadcast Slate & Loudness QC'), tr('Please import media clips first.'))
            return
        _k, tgt_lufs, max_tp = self.loud_std.currentData()
        lines = [f'Standard: {tgt_lufs:.1f} LUFS / {max_tp:.1f} dBTP']
        passed = 0
        for m in self._media_items[:12]:
            row = measure_media_loudness(m.path, target_lufs=tgt_lufs, max_tp_dbtp=max_tp)
            if row.compliant:
                passed += 1
            lines.append(f'  [{row.status_note}] {Path(m.path).name}: {row.integrated_lufs:.1f} LUFS | TP {row.true_peak_dbtp:+.1f} dBTP | LRA {row.lra_lu:.1f}')
        self.loud_log.setPlainText('\n'.join(lines))
        self.status_lbl.setText(tr('Loudness audit complete: {ok}/{tot} compliant.', ok=passed, tot=min(len(self._media_items), 12)))

    def _conform_first_clip(self):
        if not self._media_items:
            QMessageBox.information(self, tr('Broadcast Slate & Loudness QC'), tr('Please import media clips first.'))
            return
        _k, tgt_lufs, max_tp = self.loud_std.currentData()
        src = Path(self._media_items[0].path)
        out = _finishing_out_dir(self._window) / f'{src.stem}_lufs{int(abs(tgt_lufs))}_{uuid4().hex[:5]}{src.suffix}'
        try:
            conform_media_loudness(src, out, target_lufs=tgt_lufs, max_tp_dbtp=max_tp)
            self._import_mp4(out, f'{int(tgt_lufs)}LUFS')
            self.status_lbl.setText(tr('Loudness conformed & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Broadcast Slate & Loudness QC'), str(exc))

    # --- Tab 3: Smart Sharpest-Keyframe Extractor & MediaInfo Contact Sheet ---
    def _build_keyframe_sheet_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('Automatically score frames by focus sharpness, midtone exposure & face presence to export razor-sharp cover stills, or render a technical MediaInfo MxN video contact sheet.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        self.kf_combo = QComboBox()
        for m in self._video_media:
            self.kf_combo.addItem(m.name, m.id)
        form.addRow(tr('Video Clip'), self.kf_combo)

        r1 = QHBoxLayout()
        self.kf_count = QSpinBox(); self.kf_count.setRange(2, 24); self.kf_count.setValue(6)
        self.kf_faces = QCheckBox(tr('Prioritize Clear Faces'))
        self.kf_faces.setChecked(True)
        r1.addWidget(QLabel(tr('Top Stills'))); r1.addWidget(self.kf_count)
        r1.addWidget(self.kf_faces)
        form.addRow(tr('Smart Keyframe Extraction'), r1)

        r2 = QHBoxLayout()
        self.cs_cols = QSpinBox(); self.cs_cols.setRange(2, 8); self.cs_cols.setValue(4)
        self.cs_rows = QSpinBox(); self.cs_rows.setRange(2, 8); self.cs_rows.setValue(3)
        r2.addWidget(QLabel(tr('Columns'))); r2.addWidget(self.cs_cols)
        r2.addWidget(QLabel(tr('Rows'))); r2.addWidget(self.cs_rows)
        form.addRow(tr('MediaInfo Contact Sheet Grid'), r2)
        layout.addLayout(form)

        row_b = QHBoxLayout()
        btn_kf = QPushButton(tr('Extract Top-K Sharpest Keyframe Stills…'))
        btn_kf.clicked.connect(self._extract_keyframes)
        btn_cs = QPushButton(tr('Export Technical MediaInfo Contact Sheet PNG…'))
        btn_cs.clicked.connect(self._export_contact_sheet)
        row_b.addWidget(btn_kf)
        row_b.addWidget(btn_cs)
        layout.addLayout(row_b)

        self.kf_log = QPlainTextEdit()
        self.kf_log.setReadOnly(True)
        layout.addWidget(self.kf_log, 1)
        return tab

    def _current_kf_media(self):
        mid = self.kf_combo.currentData()
        return next((m for m in self._video_media if m.id == mid), None)

    def _extract_keyframes(self):
        m = self._current_kf_media()
        if m is None:
            QMessageBox.information(self, tr('Sharpest Keyframes & Contact Sheet'), tr('Please import a video clip first.'))
            return
        out_dir = QFileDialog.getExistingDirectory(self, tr('Select Folder for Extracted Keyframes'), str(_finishing_out_dir(self._window)))
        if not out_dir:
            return
        try:
            kfs = extract_smart_keyframes(m.path, out_dir, top_k=self.kf_count.value(), detect_faces=self.kf_faces.isChecked())
            lines = [f'Extracted {len(kfs)} sharp keyframe stills to {out_dir}:']
            for kf in kfs:
                lines.append(f'  t={kf.timestamp_sec:6.2f}s | Sharp={kf.sharpness_score:.1f} | Exp={kf.exposure_score:.1f} | Faces={kf.face_count} -> {kf.output_path.name if kf.output_path else ""}')
            self.kf_log.setPlainText('\n'.join(lines))
            self.status_lbl.setText(tr('Extracted {n} sharpest keyframe stills.', n=len(kfs)))
        except Exception as exc:
            QMessageBox.warning(self, tr('Sharpest Keyframes & Contact Sheet'), str(exc))

    def _export_contact_sheet(self):
        m = self._current_kf_media()
        if m is None:
            QMessageBox.information(self, tr('Sharpest Keyframes & Contact Sheet'), tr('Please import a video clip first.'))
            return
        default_p = _finishing_out_dir(self._window) / f'{Path(m.path).stem}_contact_sheet.png'
        out, _ = QFileDialog.getSaveFileName(self, tr('Save MediaInfo Contact Sheet PNG'), str(default_p), 'PNG Image (*.png)')
        if not out:
            return
        try:
            saved = render_mediainfo_contact_sheet(m.path, out, cols=self.cs_cols.value(), rows=self.cs_rows.value())
            self.kf_log.setPlainText(f'Exported technical MediaInfo contact sheet ({self.cs_cols.value()}x{self.cs_rows.value()}) -> {saved}')
            self.status_lbl.setText(tr('Contact sheet exported -> {name}', name=saved.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Sharpest Keyframes & Contact Sheet'), str(exc))


def open_finishing_toolbox_dialog(window, initial_tab: int = 0) -> None:
    dlg = FinishingToolboxDialog(window, initial_tab=initial_tab)
    dlg.exec()
