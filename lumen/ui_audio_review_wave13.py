"""Wave 13 Pro Audio & Client Review Studio: Rubber-Band Envelope, 5.1 Surround, Voice Isolation & HTML Review."""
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

from .audio_envelope_rubberband import (
    WaveformEnvelopeEditor, envelope_points_to_keyframes, keyframes_to_envelope_points,
)
from .audio_surround_51 import (
    SURROUND_PRESETS, Surround51Config, compute_51_channel_gains, render_surround_51_master,
)
from .html_review_package import (
    export_interactive_html_review_package, parse_review_feedback_csv,
)
from .i18n import tr
from .media import probe
from .neural_voice_isolation import VOICE_ISOLATION_PRESETS, render_isolated_voice
from .ui_style import apply_ui_layout_tokens


def _audio13_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_audio_review_w13') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_audio_review_w13')
    base.mkdir(parents=True, exist_ok=True)
    return base


class AudioReviewWave13Dialog(QDialog):
    """4-Tab Pro Audio & Review Suite: Rubber-Band Envelope, 5.1 Surround, Voice Isolation & HTML Review Pack."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._media_items = [m for m in window.project.media if Path(m.path).is_file()]
        self._audio_media = [m for m in self._media_items if m.has_audio]
        self._video_media = [m for m in self._media_items if m.has_video]

        self.setWindowTitle(tr('Pro Audio Envelope, 5.1 Surround, Voice Isolation & HTML Client Review'))
        self.resize(840, 650)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_envelope_tab(), tr('Waveform Volume Envelope'))
        self.tabs.addTab(self._build_surround_tab(), tr('5.1 Cinema Surround Bus'))
        self.tabs.addTab(self._build_voice_iso_tab(), tr('Studio Voice Isolation'))
        self.tabs.addTab(self._build_html_review_tab(), tr('HTML Client Review Pack'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_surround_readout()
        apply_ui_layout_tokens(self)

    def _import_media(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    def _target_clip(self):
        sel_id = getattr(self._window, 'selected_clip_id', None)
        clips = list(getattr(self._window.project, 'clips', ()))
        if sel_id:
            found = next((c for c in clips if c.id == sel_id), None)
            if found is not None:
                return found
        return clips[0] if clips else None

    # --- Tab 1: Interactive Waveform Rubber-Band Volume Envelope ---
    def _build_envelope_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        hint = QLabel(tr('Draw volume automation directly on the waveform: double-click to add keyframe points, drag vertically (-24 dB to +12 dB) or horizontally, right-click a point to delete.'))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.env_editor = WaveformEnvelopeEditor()
        clip = self._target_clip()
        if clip is not None and clip.audio_gain_keyframes:
            total_s = max(48000, int(round((clip.duration / max(1.0, float(self._window.project.fps))) * 48000)))
            self.env_editor.set_points(keyframes_to_envelope_points(clip.audio_gain_keyframes, total_s))
        layout.addWidget(self.env_editor)

        row_b = QHBoxLayout()
        btn_flat = QPushButton(tr('Reset Flat 0 dB'))
        btn_flat.clicked.connect(lambda: self.env_editor.set_points([]))
        btn_apply = QPushButton(tr('Apply Volume Envelope to Selected Clip (1 Undo)'))
        btn_apply.clicked.connect(self._commit_envelope)
        row_b.addWidget(btn_flat)
        row_b.addWidget(btn_apply)
        layout.addLayout(row_b)
        layout.addStretch(1)
        return tab

    def _commit_envelope(self):
        clip = self._target_clip()
        if clip is None:
            QMessageBox.information(self, tr('Waveform Volume Envelope'), tr('Please place an audio or video clip on the timeline first.'))
            return
        fps = float(self._window.project.fps)
        total_samples = max(4800, int(round((clip.duration / max(1.0, fps)) * 48000)))
        kfs = envelope_points_to_keyframes(self.env_editor.points(), total_samples)
        self._window.edit(lambda: self._window.editor.update_clip(clip.id, audio_gain_keyframes=kfs))
        self.status_lbl.setText(tr('Committed {n} rubber-band volume keyframe(s) to timeline clip (1 Undo).', n=len(kfs)))

    # --- Tab 2: 5.1 Cinema Surround Sound Panner & Mastering ---
    def _build_surround_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.sur_src = QComboBox()
        for m in self._audio_media:
            self.sur_src.addItem(m.name, m.path)
        form.addRow(tr('Source Audio / Video Clip'), self.sur_src)

        self.sur_preset = QComboBox()
        for k, lbl, *_ in SURROUND_PRESETS:
            self.sur_preset.addItem(tr(lbl), k)
        self.sur_preset.currentIndexChanged.connect(self._apply_surround_preset)
        form.addRow(tr('5.1 Room Panning Preset'), self.sur_preset)

        r1 = QHBoxLayout()
        self.sur_x = QDoubleSpinBox(); self.sur_x.setRange(-1.0, 1.0); self.sur_x.setSingleStep(0.1); self.sur_x.setValue(0.0)
        self.sur_y = QDoubleSpinBox(); self.sur_y.setRange(-1.0, 1.0); self.sur_y.setSingleStep(0.1); self.sur_y.setValue(0.85)
        self.sur_fc = QDoubleSpinBox(); self.sur_fc.setRange(0.0, 1.0); self.sur_fc.setSingleStep(0.1); self.sur_fc.setValue(0.72)
        self.sur_lfe = QDoubleSpinBox(); self.sur_lfe.setRange(0.0, 1.0); self.sur_lfe.setSingleStep(0.1); self.sur_lfe.setValue(0.25)
        for sp in (self.sur_x, self.sur_y, self.sur_fc, self.sur_lfe):
            sp.valueChanged.connect(self._refresh_surround_readout)
        r1.addWidget(QLabel(tr('Left/Right'))); r1.addWidget(self.sur_x)
        r1.addWidget(QLabel(tr('Rear/Front'))); r1.addWidget(self.sur_y)
        r1.addWidget(QLabel(tr('Center'))); r1.addWidget(self.sur_fc)
        r1.addWidget(QLabel(tr('Sub LFE'))); r1.addWidget(self.sur_lfe)
        form.addRow(tr('2D Spatial Coordinates'), r1)

        self.sur_fmt = QComboBox()
        for ext, lbl in (('.wav', '6-Channel ITU 5.1 Master (.wav)'), ('.ac3', 'Cinema 5.1 Broadcast (.ac3)'), ('.mp4', 'Video + 5.1 AAC Master (.mp4)')):
            self.sur_fmt.addItem(tr(lbl), ext)
        form.addRow(tr('Output 5.1 Format'), self.sur_fmt)
        layout.addLayout(form)

        self.sur_readout = QLabel('')
        self.sur_readout.setStyleSheet('background:#121622; border:1px solid #262C3C; border-radius:6px; padding:10px; font-family:Consolas,monospace;')
        layout.addWidget(self.sur_readout)

        btn = QPushButton(tr('Render 6-Channel 5.1 Surround Master & Import'))
        btn.clicked.connect(self._render_surround)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _apply_surround_preset(self):
        key = str(self.sur_preset.currentData() or 'cinema_dialogue')
        for k, _l, px, py, fc, lfe in SURROUND_PRESETS:
            if k == key:
                for sp, val in ((self.sur_x, px), (self.sur_y, py), (self.sur_fc, fc), (self.sur_lfe, lfe)):
                    sp.blockSignals(True); sp.setValue(val); sp.blockSignals(False)
                break
        self._refresh_surround_readout()

    def _surround_cfg(self) -> Surround51Config:
        return Surround51Config(pan_x=self.sur_x.value(), pan_y=self.sur_y.value(), center_focus=self.sur_fc.value(), lfe_send=self.sur_lfe.value())

    def _refresh_surround_readout(self):
        g = compute_51_channel_gains(self._surround_cfg())
        self.sur_readout.setText(
            f"ITU 5.1 Gains ->  FL: {g['FL']:.2f}  |  FR: {g['FR']:.2f}  |  FC: {g['FC']:.2f}  |  LFE(120Hz): {g['LFE']:.2f}  |  BL: {g['BL']:.2f}  |  BR: {g['BR']:.2f}"
        )

    def _render_surround(self):
        src = str(self.sur_src.currentData() or '')
        if not src or not Path(src).is_file():
            QMessageBox.information(self, tr('5.1 Cinema Surround Bus'), tr('Please import an audio or video clip first.'))
            return
        ext = str(self.sur_fmt.currentData() or '.wav')
        out = _audio13_out_dir(self._window) / f'{Path(src).stem}_51_{uuid4().hex[:5]}{ext}'
        try:
            render_surround_51_master(src, out, self._surround_cfg())
            self._import_media(out, '5.1')
            self.status_lbl.setText(tr('6-channel 5.1 surround master rendered -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('5.1 Cinema Surround Bus'), str(exc))

    # --- Tab 3: One-Click Studio Voice Isolation ---
    def _build_voice_iso_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('Isolate crisp spoken dialogue from noisy street, cafe, or wind recordings using our 5-stage adaptive voice-isolation chain (automatically accelerates with local RNNoise .rnnn models when provided).'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        self.iso_src = QComboBox()
        for m in self._audio_media:
            self.iso_src.addItem(m.name, m.path)
        form.addRow(tr('Noisy Dialogue Clip'), self.iso_src)

        self.iso_preset = QComboBox()
        for k, lbl in VOICE_ISOLATION_PRESETS:
            self.iso_preset.addItem(tr(lbl), k)
        self.iso_preset.setCurrentIndex(1)
        form.addRow(tr('Isolation Strength Preset'), self.iso_preset)

        r_s = QHBoxLayout()
        self.iso_strength = QDoubleSpinBox(); self.iso_strength.setRange(0.2, 1.0); self.iso_strength.setSingleStep(0.1); self.iso_strength.setValue(0.80)
        self.iso_lufs = QDoubleSpinBox(); self.iso_lufs.setRange(-24.0, -10.0); self.iso_lufs.setValue(-16.0); self.iso_lufs.setSuffix(' LUFS')
        r_s.addWidget(QLabel(tr('Suppression'))); r_s.addWidget(self.iso_strength)
        r_s.addWidget(QLabel(tr('Target Loudness'))); r_s.addWidget(self.iso_lufs)
        form.addRow(tr('Voice Polish Options'), r_s)

        r_rn = QHBoxLayout()
        self.iso_rnnn = QLineEdit()
        self.iso_rnnn.setPlaceholderText(tr('Optional local RNNoise .rnnn model path…'))
        btn_rn = QPushButton(tr('Browse…'))
        btn_rn.clicked.connect(self._pick_rnnn)
        r_rn.addWidget(self.iso_rnnn, 1); r_rn.addWidget(btn_rn)
        form.addRow(tr('Optional RNNoise Model'), r_rn)
        layout.addLayout(form)

        btn = QPushButton(tr('Isolate Studio Voice & Import Clean Clip'))
        btn.clicked.connect(self._render_voice_iso)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _pick_rnnn(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Select RNNoise Model'), '', 'RNNoise (*.rnnn)')
        if p:
            self.iso_rnnn.setText(p)

    def _render_voice_iso(self):
        src = str(self.iso_src.currentData() or '')
        if not src or not Path(src).is_file():
            QMessageBox.information(self, tr('Studio Voice Isolation'), tr('Please import an audio or video clip first.'))
            return
        sp = Path(src)
        ext = '.wav' if sp.suffix.lower() in {'.wav', '.mp3', '.flac', '.m4a', '.ogg'} else '.mp4'
        out = _audio13_out_dir(self._window) / f'{sp.stem}_voiceiso_{uuid4().hex[:5]}{ext}'
        try:
            res = render_isolated_voice(
                sp, out,
                preset=str(self.iso_preset.currentData() or 'street_cafe'),
                strength=self.iso_strength.value(),
                rnnoise_model_path=self.iso_rnnn.text().strip() or None,
                normalize_lufs=self.iso_lufs.value(),
            )
            self._import_media(res.output_path, 'VoiceIso')
            self.status_lbl.setText(tr('Voice isolated ({eng}, -{db:.1f} dB noise floor) -> {name}', eng=res.engine_used, db=res.noise_floor_reduction_db, name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Studio Voice Isolation'), str(exc))

    # --- Tab 4: Self-Contained Interactive HTML Client Review Pack ---
    def _build_html_review_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(tr('Export a zero-server portable HTML5 client-review package: clients open index.html in any browser, log frame-accurate timecode notes, and send back a CSV that imports straight into timeline markers.'))
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        self.rev_src = QComboBox()
        for m in self._video_media:
            self.rev_src.addItem(m.name, m.path)
        form.addRow(tr('Review Video Clip'), self.rev_src)

        self.rev_title = QLineEdit(tr('CutCat Studio Client Review Cut'))
        form.addRow(tr('Review Page Title'), self.rev_title)
        layout.addLayout(form)

        row_b = QHBoxLayout()
        btn_exp = QPushButton(tr('Export Interactive HTML Client Review Folder…'))
        btn_exp.clicked.connect(self._export_html_review)
        btn_imp = QPushButton(tr('Import Client Feedback CSV into Timeline Markers…'))
        btn_imp.clicked.connect(self._import_review_csv)
        row_b.addWidget(btn_exp)
        row_b.addWidget(btn_imp)
        layout.addLayout(row_b)

        self.rev_log = QPlainTextEdit()
        self.rev_log.setReadOnly(True)
        layout.addWidget(self.rev_log, 1)
        return tab

    def _export_html_review(self):
        src = str(self.rev_src.currentData() or '')
        if not src or not Path(src).is_file():
            QMessageBox.information(self, tr('HTML Client Review Pack'), tr('Please import a video clip first.'))
            return
        folder = QFileDialog.getExistingDirectory(self, tr('Select Destination Folder for HTML Review Package'), str(_audio13_out_dir(self._window)))
        if not folder:
            return
        try:
            idx_html = export_interactive_html_review_package(
                src, Path(folder) / f'{Path(src).stem}_review_pack',
                project_title=self.rev_title.text().strip(),
                fps=float(self._window.project.fps),
            )
            self.rev_log.setPlainText(f'Exported self-contained HTML5 client review package:\n  {idx_html}\nOpen index.html in any browser to annotate timecodes and export CSV.')
            self.status_lbl.setText(tr('Interactive HTML review package exported -> {name}', name=idx_html.parent.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('HTML Client Review Pack'), str(exc))

    def _import_review_csv(self):
        p, _ = QFileDialog.getOpenFileName(self, tr('Import Client Review CSV'), '', 'CSV (*.csv)')
        if not p:
            return
        try:
            comments = parse_review_feedback_csv(p)
            fps = float(self._window.project.fps)
            added = 0
            def _apply():
                nonlocal added
                for c in comments:
                    frame = max(0, int(round(c.timecode_sec * fps)))
                    label = f'[{c.category}] {c.author}: {c.note}'
                    self._window.editor.add_timeline_marker(frame, label=label)
                    added += 1
            if comments:
                self._window.edit(_apply)
            self.rev_log.setPlainText(f'Imported {added} client feedback marker(s) from {Path(p).name} into timeline (1 Undo).')
            self.status_lbl.setText(tr('Imported {n} client review marker(s) into timeline.', n=added))
        except Exception as exc:
            QMessageBox.warning(self, tr('HTML Client Review Pack'), str(exc))


def open_audio_review_wave13_dialog(window, initial_tab: int = 0) -> None:
    dlg = AudioReviewWave13Dialog(window, initial_tab=initial_tab)
    dlg.exec()
