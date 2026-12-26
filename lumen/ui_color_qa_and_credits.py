"""Sequence Color Consistency, Color-Blindness Accessibility Proofing & Rolling End Credits Dialog."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from .batch_color_match import batch_match_sequence_color
from .color_accessibility_sheet import (
    CVD_MODES, render_quad_look_comparison_png, simulate_color_vision_rgb,
)
from .credits_and_cta import render_rolling_credits_video, render_social_cta_frame_rgb
from .i18n import tr
from .media import probe
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens


class ColorQaCreditsDialog(QDialog):
    """3-Tab Cinema Color QA & Credits Suite: Batch Sequence Match, CVD Proofing/4-Up Sheet & Rolling Credits."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._sample_rgb = _sample_window_preview_rgb(window, 400, 225)

        self.setWindowTitle(tr('Color QA & Movie Credits · Batch Shot Match, Accessibility Proofing & Rolling Crawl'))
        self.resize(780, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_batch_match_tab(), tr('Batch Sequence Color Match'))
        self.tabs.addTab(self._build_cvd_sheet_tab(), tr('Color-Blindness & 4-Up Look Sheet'))
        self.tabs.addTab(self._build_credits_cta_tab(), tr('Rolling End Credits & Social CTA'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_cvd_preview()
        self._refresh_cta_preview()
        apply_ui_layout_tokens(self)

    # --- Tab 1: Batch Sequence Color Consistency Matcher ---
    def _build_batch_match_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Use your selected clip as the Hero Reference Shot and automatically harmonize exposure, contrast, saturation and color temperature across all sibling clips in 1 Undo.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        hero_name = next((m.name for m in self._window.project.media if clip and m.id == clip.media_id), tr('None selected'))
        self.hero_lbl = QLabel(tr('Hero Reference Clip: {name}', name=hero_name))
        layout.addWidget(self.hero_lbl)

        form = QFormLayout()
        self.match_scope = QComboBox()
        self.match_scope.addItem(tr('Same Video Track Only'), 'track')
        self.match_scope.addItem(tr('All Video Clips on Timeline'), 'all_video')
        form.addRow(tr('Match Scope'), self.match_scope)

        self.match_str = QDoubleSpinBox(); self.match_str.setRange(0.1, 1.0); self.match_str.setSingleStep(0.1); self.match_str.setValue(0.75)
        form.addRow(tr('Harmonization Strength'), self.match_str)
        layout.addLayout(form)

        btn = QPushButton(tr('Match Sequence Color to Hero Clip (1 Undo)'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_batch_match)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_batch_match(self):
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is None:
            QMessageBox.information(self, tr('Select a clip'), tr('Select a clip on the timeline first.'))
            return
        n = batch_match_sequence_color(
            self._window.editor, clip.id,
            scope=str(self.match_scope.currentData() or 'track'),
            strength=float(self.match_str.value()),
        )
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self.status_lbl.setText(tr('Harmonized color across {n} sibling clip(s) (1 Undo).', n=n))

    # --- Tab 2: Color-Blindness Accessibility Proofing & 4-Up Look Comparison Sheet ---
    def _build_cvd_sheet_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Proof subtitles, graphics and color grading for color-vision accessibility (Protanopia / Deuteranopia / Tritanopia) or export a 2×2 4-Up Look Comparison Sheet for client review.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        top = QHBoxLayout()
        top.addWidget(QLabel(tr('Vision Simulation Mode')))
        self.cvd_combo = QComboBox()
        for key, lbl in CVD_MODES:
            self.cvd_combo.addItem(tr(lbl), key)
        self.cvd_combo.setCurrentIndex(2)
        self.cvd_combo.currentIndexChanged.connect(self._refresh_cvd_preview)
        top.addWidget(self.cvd_combo, 1)
        layout.addLayout(top)

        self.cvd_preview = QLabel()
        self.cvd_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cvd_preview.setMinimumHeight(230)
        self.cvd_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.cvd_preview, 1)

        sheet_btn = QPushButton(tr('Export 4-Up Director Look Comparison Sheet PNG…'))
        sheet_btn.setObjectName('primary')
        sheet_btn.clicked.connect(self._export_quad_sheet)
        layout.addWidget(sheet_btn)
        return tab

    def _refresh_cvd_preview(self):
        mode = str(self.cvd_combo.currentData() or 'normal')
        sim = simulate_color_vision_rgb(self._sample_rgb, mode)
        self.cvd_preview.setPixmap(_rgb_to_pixmap(sim))

    def _export_quad_sheet(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Export 4-Up Look Comparison Sheet'), 'look_comparison_4up.png', 'PNG Image (*.png)')
        if not path:
            return
        out = render_quad_look_comparison_png(self._sample_rgb, path)
        self.status_lbl.setText(tr('Exported 4-Up Director Look Sheet -> {name}', name=out.name))

    # --- Tab 3: Rolling End Credits & Social CTA Preview ---
    def _build_credits_cta_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.credits_edit = QTextEdit()
        self.credits_edit.setPlainText(
            "# CAST & CREW\nDirector | Alex Lin\nCinematography | Studio Unit A\nColorist | CutCat Studio\n\n# SPECIAL THANKS\nThank You For Watching"
        )
        self.credits_edit.setMaximumHeight(140)
        layout.addWidget(self.credits_edit)

        c_row = QHBoxLayout()
        self.cred_dur = QDoubleSpinBox(); self.cred_dur.setRange(3.0, 120.0); self.cred_dur.setValue(8.0); self.cred_dur.setSuffix(' s')
        cred_btn = QPushButton(tr('Render Rolling End Credits MP4 & Import'))
        cred_btn.setObjectName('primary')
        cred_btn.clicked.connect(self._run_credits)
        c_row.addWidget(QLabel(tr('Crawl Duration'))); c_row.addWidget(self.cred_dur); c_row.addWidget(cred_btn, 1)
        layout.addLayout(c_row)

        # Social CTA Banner live preview
        self.cta_preview = QLabel()
        self.cta_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cta_preview.setMinimumHeight(170)
        self.cta_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.cta_preview)

        cta_row = QHBoxLayout()
        self.cta_chan = QLineEdit(tr('CutCat Studio Official'))
        self.cta_btn_txt = QLineEdit(tr('FOLLOW + LIKE'))
        self.cta_chan.textChanged.connect(self._refresh_cta_preview)
        self.cta_btn_txt.textChanged.connect(self._refresh_cta_preview)
        cta_row.addWidget(QLabel(tr('Channel'))); cta_row.addWidget(self.cta_chan, 1)
        cta_row.addWidget(QLabel(tr('CTA Pill'))); cta_row.addWidget(self.cta_btn_txt, 1)
        layout.addLayout(cta_row)
        return tab

    def _refresh_cta_preview(self):
        prev = render_social_cta_frame_rgb(self._sample_rgb, 0.5, channel_name=self.cta_chan.text(), cta_text=self.cta_btn_txt.text())
        self.cta_preview.setPixmap(_rgb_to_pixmap(prev))

    def _run_credits(self):
        out_dir = Path(tempfile.gettempdir()) / 'cutcat_credits'
        out = out_dir / f'end_credits_{uuid4().hex[:6]}.mp4'
        res = render_rolling_credits_video(
            self.credits_edit.toPlainText(), out,
            width=self._window.project.width, height=self._window.project.height,
            duration_sec=float(self.cred_dur.value()),
        )
        probed = probe(res)
        media = replace(probed, path=str(res.resolve()), name=f'End Credits ({int(self.cred_dur.value())}s).mp4')
        self._window.edit(lambda: self._window.editor.add_media(media))
        self.status_lbl.setText(tr('Rolling end credits rendered & imported -> {name}', name=res.name))


def open_color_qa_credits_dialog(window, initial_tab: int = 0):
    dlg = ColorQaCreditsDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
