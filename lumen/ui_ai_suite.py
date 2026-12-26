"""Unified Offline AI Creative Suite Dialog: Inpainting, Super-Resolution, Diarization/Filler Cut & Auto-SFX."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .ai_auto_sfx import apply_auto_sfx_to_editor, plan_auto_sfx_placements
from .ai_diarize_filler import (
    apply_filler_cleanup_to_editor, detect_filler_captions, diarize_project_captions,
)
from .ai_inpaint import inpaint_video_region
from .ai_upscale import upscale_video_clip
from .i18n import tr
from .media import probe
from .ui_style import apply_ui_layout_tokens


class AISuiteDialog(QDialog):
    """All-in-one local offline AI tools: Object Removal, Super-Res, Diarization/Filler Cut & Smart SFX."""

    def __init__(self, window, *, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Offline AI Creative Suite (Inpaint · Super-Res · Diarize · Auto-SFX)'))
        self.resize(620, 480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        self.tabs = QTabWidget()

        # Tab 1: Video Object Removal / Inpainting
        inp_tab = QWidget()
        il = QVBoxLayout(inp_tab)
        il.addWidget(QLabel(tr('Remove unwanted objects, signs or watermarks cleanly offline using spatial-temporal inpainting.')))
        ifrm = QFormLayout()
        self.inp_x0 = QDoubleSpinBox(); self.inp_x0.setRange(0.0, 0.98); self.inp_x0.setValue(0.75); self.inp_x0.setSingleStep(0.05)
        self.inp_y0 = QDoubleSpinBox(); self.inp_y0.setRange(0.0, 0.98); self.inp_y0.setValue(0.05); self.inp_y0.setSingleStep(0.05)
        self.inp_x1 = QDoubleSpinBox(); self.inp_x1.setRange(0.02, 1.0); self.inp_x1.setValue(0.96); self.inp_x1.setSingleStep(0.05)
        self.inp_y1 = QDoubleSpinBox(); self.inp_y1.setRange(0.02, 1.0); self.inp_y1.setValue(0.18); self.inp_y1.setSingleStep(0.05)
        self.inp_method = QComboBox()
        self.inp_method.addItem(tr('Telea Fast Marching (balanced)'), 'telea')
        self.inp_method.addItem(tr('Navier-Stokes Fluid (smooth gradients)'), 'ns')
        ifrm.addRow(tr('Region Left (0–1)'), self.inp_x0)
        ifrm.addRow(tr('Region Top (0–1)'), self.inp_y0)
        ifrm.addRow(tr('Region Right (0–1)'), self.inp_x1)
        ifrm.addRow(tr('Region Bottom (0–1)'), self.inp_y1)
        ifrm.addRow(tr('Inpaint algorithm'), self.inp_method)
        il.addLayout(ifrm)
        inp_btn = QPushButton(tr('Remove Object on Selected Clip'))
        inp_btn.setObjectName('primary')
        inp_btn.clicked.connect(self._run_inpaint)
        il.addWidget(inp_btn)
        il.addStretch(1)
        self.tabs.addTab(inp_tab, tr('Object Removal'))

        # Tab 2: Super-Resolution Upscaler
        sr_tab = QWidget()
        sl = QVBoxLayout(sr_tab)
        sl.addWidget(QLabel(tr('Upscale selected clip 2× or 4× offline (uses verified local ONNX model if chosen, else built-in detail-preserving engine).')))
        sfrm = QFormLayout()
        self.sr_scale = QComboBox()
        self.sr_scale.addItem(tr('2× Super-Resolution (recommended)'), 2)
        self.sr_scale.addItem(tr('4× Super-Resolution (capped at 4K)'), 4)
        self.sr_sharp = QDoubleSpinBox(); self.sr_sharp.setRange(0.0, 1.0); self.sr_sharp.setValue(0.35); self.sr_sharp.setSingleStep(0.05)
        onnx_row = QHBoxLayout()
        self.sr_onnx = QLineEdit()
        self.sr_onnx.setPlaceholderText(tr('Optional local Real-ESRGAN .onnx model (leave blank for built-in)'))
        obtn = QPushButton(tr('Browse…'))
        obtn.clicked.connect(self._browse_onnx)
        onnx_row.addWidget(self.sr_onnx, 1); onnx_row.addWidget(obtn)
        sfrm.addRow(tr('Scale factor'), self.sr_scale)
        sfrm.addRow(tr('Detail recovery'), self.sr_sharp)
        sfrm.addRow(tr('Optional ONNX model'), onnx_row)
        sl.addLayout(sfrm)
        sr_btn = QPushButton(tr('Upscale Selected Clip'))
        sr_btn.setObjectName('primary')
        sr_btn.clicked.connect(self._run_upscale)
        sl.addWidget(sr_btn)
        sl.addStretch(1)
        self.tabs.addTab(sr_tab, tr('Super-Resolution'))

        # Tab 3: Multi-Speaker Diarization & Filler-Word Cleanup
        df_tab = QWidget()
        dl = QVBoxLayout(df_tab)
        dl.addWidget(QLabel(tr('Tag multiple speakers ([Speaker 1], [Speaker 2]…) offline via voice timbre clustering, and auto-clean Chinese/English filler words (嗯/啊/那个/uh/um).')))
        dfrm = QFormLayout()
        self.spk_spin = QSpinBox(); self.spk_spin.setRange(2, 6); self.spk_spin.setValue(2)
        dfrm.addRow(tr('Expected speakers'), self.spk_spin)
        dl.addLayout(dfrm)
        row_df = QHBoxLayout()
        diarize_btn = QPushButton(tr('Tag Speakers on Captions'))
        diarize_btn.setObjectName('primary')
        diarize_btn.clicked.connect(self._run_diarize)
        filler_btn = QPushButton(tr('Scan & Remove Filler Words'))
        filler_btn.clicked.connect(self._run_filler_clean)
        row_df.addWidget(diarize_btn); row_df.addWidget(filler_btn)
        dl.addLayout(row_df)
        self.df_status = QLabel()
        self.df_status.setWordWrap(True)
        dl.addWidget(self.df_status)
        dl.addStretch(1)
        self.tabs.addTab(df_tab, tr('Speakers & Fillers'))

        # Tab 4: Smart SFX Auto-Match
        sfx_tab = QWidget()
        xl = QVBoxLayout(sfx_tab)
        xl.addWidget(QLabel(tr('Analyze timeline transitions, video cuts & title entrances and automatically place matching CC0 sound effects onto an SFX track (single Undo).')))
        self.sfx_list = QListWidget()
        self._placements = plan_auto_sfx_placements(window.project)
        for pl in self._placements:
            self.sfx_list.addItem(f'f{pl.frame} · {pl.reason} → {pl.sound_name} ({pl.gain_db:+.0f} dB)')
        if not self._placements:
            self.sfx_list.addItem(tr('No cuts, transitions or captions detected yet.'))
        xl.addWidget(self.sfx_list, 1)
        sfx_btn = QPushButton(tr('Auto-Place {count} Matched SFX on Timeline', count=len(self._placements)))
        sfx_btn.setObjectName('primary')
        sfx_btn.setEnabled(bool(self._placements))
        sfx_btn.clicked.connect(self._run_auto_sfx)
        xl.addWidget(sfx_btn)
        self.tabs.addTab(sfx_tab, tr('Smart Auto-SFX'))

        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        layout.addWidget(self.tabs, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        apply_ui_layout_tokens(self)

    def _selected_video_clip_media(self):
        clip = self._window.selected_clip()
        if clip is None or not self._window.project.is_video_track(clip.track):
            QMessageBox.information(self, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
            return None, None
        media = next((m for m in self._window.project.media if m.id == clip.media_id), None)
        if media is None or not media.has_video:
            QMessageBox.information(self, tr('Select a video clip'), tr('Select a video clip on the timeline first.'))
            return None, None
        return clip, media

    def _browse_onnx(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Select local ONNX model'), str(Path.home()), tr('ONNX model (*.onnx)'))
        if path:
            self.sr_onnx.setText(path)

    def _run_inpaint(self):
        clip, media = self._selected_video_clip_media()
        if clip is None:
            return
        win = self._window
        box = (self.inp_x0.value(), self.inp_y0.value(), self.inp_x1.value(), self.inp_y1.value())
        method = str(self.inp_method.currentData())
        out_dir = (win.project_path.parent / 'ai_inpaint') if win.project_path else (Path.home() / '.cutcat' / 'inpaint')
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_dir / f'inpaint_{clip.id[:8]}.mp4'
        i = 1
        while out_mp4.exists():
            out_mp4 = out_dir / f'inpaint_{clip.id[:8]}_{i}.mp4'; i += 1
        src_path = media.path
        dur = max(1, int(clip.duration))
        self.accept()
        win.start_job(
            tr('Removing object via offline inpainting…'),
            lambda cancel, progress: inpaint_video_region(src_path, box, out_mp4, max_frames=dur, method=method, cancel=cancel, progress=progress),
            lambda res: self._insert_derived_clip(res, clip.start, tr('Inpainted clip inserted: {name}', name=res.name)),
            'preview',
        )

    def _run_upscale(self):
        clip, media = self._selected_video_clip_media()
        if clip is None:
            return
        win = self._window
        scale = int(self.sr_scale.currentData())
        sharp = float(self.sr_sharp.value())
        onnx = self.sr_onnx.text().strip() or None
        out_dir = (win.project_path.parent / 'ai_upscale') if win.project_path else (Path.home() / '.cutcat' / 'upscale')
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_dir / f'upscale_{scale}x_{clip.id[:8]}.mp4'
        i = 1
        while out_mp4.exists():
            out_mp4 = out_dir / f'upscale_{scale}x_{clip.id[:8]}_{i}.mp4'; i += 1
        src_path = media.path
        dur = max(1, int(clip.duration))
        self.accept()
        win.start_job(
            tr('Upscaling clip ({scale}×)…', scale=scale),
            lambda cancel, progress: upscale_video_clip(src_path, out_mp4, scale=scale, sharpen=sharp, onnx_model_path=onnx, max_frames=dur, cancel=cancel, progress=progress),
            lambda res: self._insert_derived_clip(res, clip.start, tr('Upscaled clip inserted: {name}', name=res.name)),
            'preview',
        )

    def _insert_derived_clip(self, result_path: Path, start_frame: int, status_msg: str):
        win = self._window
        m = probe(result_path)
        def _commit():
            added = win.editor.add_media(m)
            track = win.project.video_tracks[min(1, len(win.project.video_tracks) - 1)]
            return win.editor.add_clip(added.id, track, start_frame)
        win.edit(_commit)
        win.statusBar().showMessage(status_msg, 5000)

    def _run_diarize(self):
        win = self._window
        if not win.project.captions:
            self.df_status.setText(tr('Add or transcribe captions first before speaker diarization.'))
            return
        mapping = diarize_project_captions(win.project, num_speakers=int(self.spk_spin.value()))
        def _tag():
            for cap in win.editor.project.captions:
                spk = mapping.get(cap.id)
                if spk is not None:
                    clean = cap.text
                    if clean.startswith('[Speaker ') and ']' in clean:
                        clean = clean.split(']', 1)[1].strip()
                    cap.text = f'[Speaker {spk}] {clean}'
            return len(mapping)
        count = win.edit(_tag) or 0
        self.df_status.setText(tr('Tagged {count} caption(s) with speaker labels (single Undo).', count=count))

    def _run_filler_clean(self):
        win = self._window
        hits = detect_filler_captions(win.project.captions)
        if not hits:
            self.df_status.setText(tr('No filler words (嗯/啊/那个/uh/um) found in current captions.'))
            return
        res = win.edit(lambda: apply_filler_cleanup_to_editor(win.editor))
        if res is not None:
            rem, cln = res
            self.df_status.setText(tr('Filler cleanup complete: removed {rem} pure-filler cues, cleaned {cln} captions (single Undo).', rem=rem, cln=cln))

    def _run_auto_sfx(self):
        win = self._window
        count = win.edit(lambda: apply_auto_sfx_to_editor(win.editor, self._placements)) or 0
        win.statusBar().showMessage(tr('Placed {count} matched CC0 sound effect(s) onto SFX track (single Undo).', count=count), 5000)
        self.accept()


def open_ai_suite_dialog(window, *, initial_tab: int = 0):
    dlg = AISuiteDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
