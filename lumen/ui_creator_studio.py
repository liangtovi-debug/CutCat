"""Viral Creator Studio Dialog: AI Highlight Finder, Auto Cover Thumbnail Designer, LRC Lyrics & Collage Grid."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from .highlight_finder import HighlightSegment, analyze_video_highlights, apply_highlights_to_editor
from .i18n import tr
from .lyrics_and_collage import (
    COLLAGE_LAYOUTS, apply_collage_grid_to_editor, import_lrc_to_editor,
)
from .thumbnail_maker import ASPECT_SIZES, HeroFrameCandidate, pick_hero_frames, render_thumbnail_cover_png
from .ui_style import apply_ui_layout_tokens


def _rgb_to_pixmap(rgb: np.ndarray, max_w: int = 380, max_h: int = 214) -> QPixmap:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    pm = QPixmap.fromImage(QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy())
    return pm.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


class CreatorStudioDialog(QDialog):
    """3-Tab Viral Creator Suite: Highlight Finder, Auto Cover Thumbnail Maker, LRC Lyrics & Collage Grid."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._highlights: list[HighlightSegment] = []
        self._hero_candidates: list[HeroFrameCandidate] = []
        self._active_hero_rgb: np.ndarray = self._default_hero_rgb()

        self.setWindowTitle(tr('Viral Creator Studio · Highlights, Cover Thumbnail, LRC Lyrics & Collage Grid'))
        self.resize(760, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_highlight_tab(), tr('AI Highlight & Shorts Finder'))
        self.tabs.addTab(self._build_cover_tab(), tr('Auto Cover Thumbnail Designer'))
        self.tabs.addTab(self._build_lyrics_collage_tab(), tr('LRC Lyrics & Collage Grid'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_cover_preview()
        apply_ui_layout_tokens(self)

    def _default_hero_rgb(self) -> np.ndarray:
        if self._video_media:
            cap = cv2.VideoCapture(str(self._video_media[0].path))
            if cap.isOpened():
                ok, bgr = cap.read()
                cap.release()
                if ok and bgr is not None:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:, :] = (32, 38, 64)
        return img

    # --- Tab 1: AI Highlight & Shorts Finder ---
    def _build_highlight_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Score audio energy hooks and visual motion peaks offline to surface the strongest viral short-form moments automatically.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.hl_media = QComboBox()
        for m in self._video_media:
            self.hl_media.addItem(m.name, m.id)
        form.addRow(tr('Source Video'), self.hl_media)

        p_row = QHBoxLayout()
        self.hl_len = QDoubleSpinBox(); self.hl_len.setRange(3.0, 90.0); self.hl_len.setSingleStep(5.0); self.hl_len.setValue(15.0); self.hl_len.setSuffix(' s')
        self.hl_topk = QSpinBox(); self.hl_topk.setRange(1, 10); self.hl_topk.setValue(4)
        p_row.addWidget(QLabel(tr('Clip Length'))); p_row.addWidget(self.hl_len)
        p_row.addWidget(QLabel(tr('Top Picks'))); p_row.addWidget(self.hl_topk)
        form.addRow(tr('Segment Options'), p_row)

        self.hl_vertical = QCheckBox(tr('Switch timeline to 9:16 Vertical Shorts (1080×1920)'))
        form.addRow('', self.hl_vertical)
        layout.addLayout(form)

        analyze_btn = QPushButton(tr('Analyze Highlight Moments'))
        analyze_btn.setObjectName('primary')
        analyze_btn.clicked.connect(self._run_highlight_analysis)
        layout.addWidget(analyze_btn)

        self.hl_list = QListWidget()
        self.hl_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        layout.addWidget(self.hl_list, 1)

        ins_btn = QPushButton(tr('Insert Selected Highlights to Timeline'))
        ins_btn.clicked.connect(self._insert_highlights)
        layout.addWidget(ins_btn)
        return tab

    def _run_highlight_analysis(self):
        mid = self.hl_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        self._highlights = analyze_video_highlights(
            media.path, target_clip_sec=float(self.hl_len.value()), top_k=int(self.hl_topk.value()),
        )
        self.hl_list.clear()
        for idx, seg in enumerate(self._highlights):
            item = QListWidgetItem(
                f'#{idx + 1} · {tr("Score")} {seg.score:.0f} · {seg.start_sec:.1f}s – {seg.end_sec:.1f}s · {tr(seg.reason)}'
            )
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.hl_list.addItem(item)
            item.setSelected(True)

    def _insert_highlights(self):
        mid = self.hl_media.currentData()
        if not mid or not self._highlights:
            return
        picked = [self._highlights[it.data(Qt.ItemDataRole.UserRole)] for it in self.hl_list.selectedItems()]
        if not picked:
            picked = self._highlights[:1]
        created = apply_highlights_to_editor(
            self._window.editor, str(mid), picked, vertical_9_16=bool(self.hl_vertical.isChecked()),
        )
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self._window.statusBar().showMessage(tr('Inserted {n} highlight clip(s) onto timeline (1 Undo).', n=len(created)), 5000)

    # --- Tab 2: Auto Cover Thumbnail Designer ---
    def _build_cover_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        top = QHBoxLayout()
        self.cov_media = QComboBox()
        for m in self._video_media:
            self.cov_media.addItem(m.name, m.id)
        pick_btn = QPushButton(tr('Auto-Pick Best Hero Frames'))
        pick_btn.clicked.connect(self._run_hero_picker)
        top.addWidget(QLabel(tr('Source Video')))
        top.addWidget(self.cov_media, 1)
        top.addWidget(pick_btn)
        layout.addLayout(top)

        self.hero_list = QListWidget()
        self.hero_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.hero_list.setIconSize(QSize(128, 72))
        self.hero_list.setMaximumHeight(104)
        self.hero_list.setFlow(QListWidget.Flow.LeftToRight)
        self.hero_list.setWrapping(False)
        self.hero_list.currentRowChanged.connect(self._on_hero_selected)
        layout.addWidget(self.hero_list)

        body = QHBoxLayout()
        self.cover_preview = QLabel()
        self.cover_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cover_preview.setMinimumSize(320, 196)
        self.cover_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        body.addWidget(self.cover_preview, 1)

        form = QFormLayout()
        self.cov_headline = QLineEdit(tr('HIGHLIGHT CUT'))
        self.cov_sub = QLineEdit(tr('4K Cinema Workflow'))
        self.cov_badge = QLineEdit('4K 60FPS')
        self.cov_aspect = QComboBox()
        for asp in ASPECT_SIZES:
            self.cov_aspect.addItem(asp, asp)
        self.cov_accent = QComboBox()
        for lbl, hx in ((tr('Studio Violet'), '#7C5CFF'), (tr('Sunset Amber'), '#F59E0B'), (tr('Cinema Crimson'), '#EF4444'), (tr('Emerald Mint'), '#10B981')):
            self.cov_accent.addItem(lbl, hx)
        self.cov_pop = QDoubleSpinBox(); self.cov_pop.setRange(0.90, 1.40); self.cov_pop.setSingleStep(0.05); self.cov_pop.setValue(1.12)
        for w in (self.cov_headline, self.cov_sub, self.cov_badge):
            w.textChanged.connect(self._refresh_cover_preview)
        self.cov_aspect.currentIndexChanged.connect(self._refresh_cover_preview)
        self.cov_accent.currentIndexChanged.connect(self._refresh_cover_preview)
        self.cov_pop.valueChanged.connect(self._refresh_cover_preview)

        form.addRow(tr('Main Headline'), self.cov_headline)
        form.addRow(tr('Subheadline'), self.cov_sub)
        form.addRow(tr('Corner Badge'), self.cov_badge)
        form.addRow(tr('Cover Aspect Ratio'), self.cov_aspect)
        form.addRow(tr('Accent Theme Color'), self.cov_accent)
        form.addRow(tr('Contrast Pop'), self.cov_pop)
        body.addLayout(form, 1)
        layout.addLayout(body)

        exp_btn = QPushButton(tr('Export Cover Thumbnail PNG…'))
        exp_btn.setObjectName('primary')
        exp_btn.clicked.connect(self._export_cover_png)
        layout.addWidget(exp_btn)
        return tab

    def _run_hero_picker(self):
        mid = self.cov_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        self._hero_candidates = pick_hero_frames(media.path, count=4)
        self.hero_list.clear()
        for cand in self._hero_candidates:
            pm = _rgb_to_pixmap(cand.rgb_u8, 128, 72)
            icon = QIcon()
            icon.addPixmap(pm, QIcon.Mode.Normal, QIcon.State.Off)
            icon.addPixmap(pm, QIcon.Mode.Selected, QIcon.State.Off)
            item = QListWidgetItem(icon, f'{cand.time_sec:.1f}s · ★{cand.score:.0f}')
            self.hero_list.addItem(item)
        if self._hero_candidates:
            self.hero_list.setCurrentRow(0)

    def _on_hero_selected(self, row: int):
        if 0 <= row < len(self._hero_candidates):
            self._active_hero_rgb = self._hero_candidates[row].rgb_u8
            self._refresh_cover_preview()

    def _refresh_cover_preview(self):
        tmp = Path(tempfile.gettempdir()) / 'cutcat_cover_preview.png'
        try:
            render_thumbnail_cover_png(
                self._active_hero_rgb, tmp,
                headline=self.cov_headline.text(),
                subheadline=self.cov_sub.text(),
                badge=self.cov_badge.text(),
                aspect=str(self.cov_aspect.currentData() or '16:9'),
                accent_color=str(self.cov_accent.currentData() or '#7C5CFF'),
                contrast_pop=float(self.cov_pop.value()),
            )
            pm = QPixmap(str(tmp))
            self.cover_preview.setPixmap(pm.scaled(340, 210, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        except Exception:
            pass

    def _export_cover_png(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Export Cover Thumbnail PNG'), 'cover_thumbnail.png', 'PNG Image (*.png)')
        if not path:
            return
        out = render_thumbnail_cover_png(
            self._active_hero_rgb, path,
            headline=self.cov_headline.text(),
            subheadline=self.cov_sub.text(),
            badge=self.cov_badge.text(),
            aspect=str(self.cov_aspect.currentData() or '16:9'),
            accent_color=str(self.cov_accent.currentData() or '#7C5CFF'),
            contrast_pop=float(self.cov_pop.value()),
        )
        self._window.statusBar().showMessage(tr('Exported cover thumbnail PNG -> {name}', name=out.name), 5000)

    # --- Tab 3: LRC Lyrics Importer & Multi-Screen Collage Grid ---
    def _build_lyrics_collage_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        # Section A: LRC Lyrics
        lrc_box = QGroupBox(tr('LRC Synchronized Music Lyrics Importer'))
        ll = QVBoxLayout(lrc_box)
        l_top = QHBoxLayout()
        load_btn = QPushButton(tr('Load .lrc File…'))
        load_btn.clicked.connect(self._load_lrc_file)
        self.lrc_replace = QCheckBox(tr('Replace existing captions'))
        l_top.addWidget(load_btn); l_top.addWidget(self.lrc_replace); l_top.addStretch(1)
        ll.addLayout(l_top)

        self.lrc_editor = QTextEdit()
        self.lrc_editor.setPlaceholderText('[00:01.00] First lyric line\n[00:01.00] Translated bilingual line\n[00:04.50] Second lyric line')
        self.lrc_editor.setMaximumHeight(130)
        ll.addWidget(self.lrc_editor)

        imp_btn = QPushButton(tr('Import LRC Lyrics to Subtitle Track'))
        imp_btn.setObjectName('primary')
        imp_btn.clicked.connect(self._import_lrc)
        ll.addWidget(imp_btn)
        layout.addWidget(lrc_box)

        # Section B: Multi-Screen Collage Grid
        col_box = QGroupBox(tr('Multi-Screen Split & Video Collage Grid'))
        cl = QVBoxLayout(col_box)
        c_note = QLabel(tr('Arranges selected clips (or overlapping video clips at the playhead) cleanly into a multi-screen layout in 1 Undo.'))
        c_note.setWordWrap(True)
        c_note.setProperty('secondaryText', True)
        cl.addWidget(c_note)

        c_row = QHBoxLayout()
        self.collage_combo = QComboBox()
        for spec in COLLAGE_LAYOUTS:
            self.collage_combo.addItem(tr(spec.label), spec.key)
        apply_col = QPushButton(tr('Apply Collage Grid Layout'))
        apply_col.setObjectName('primary')
        apply_col.clicked.connect(self._apply_collage)
        c_row.addWidget(self.collage_combo, 1)
        c_row.addWidget(apply_col)
        cl.addLayout(c_row)
        layout.addWidget(col_box)
        layout.addStretch(1)
        return tab

    def _load_lrc_file(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Open LRC Lyrics File'), '', 'LRC Lyrics (*.lrc *.txt)')
        if path:
            self.lrc_editor.setPlainText(Path(path).read_text(encoding='utf-8', errors='replace'))

    def _import_lrc(self):
        raw = self.lrc_editor.toPlainText().strip()
        if not raw:
            QMessageBox.information(self, tr('Empty Lyrics'), tr('Load an .lrc file or paste timestamped lyrics first.'))
            return
        try:
            count = import_lrc_to_editor(self._window.editor, raw, replace=bool(self.lrc_replace.isChecked()))
        except ValueError as exc:
            QMessageBox.warning(self, tr('Invalid LRC Lyrics'), str(exc))
            return
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self._window.statusBar().showMessage(tr('Imported {count} synchronized lyric caption(s) (1 Undo).', count=count), 5000)

    def _apply_collage(self):
        proj = self._window.project
        selected_ids = list(getattr(self._window, 'selected_clip_ids', []))
        if len(selected_ids) < 2:
            # Fall back to all video clips overlapping the current playhead, or all video clips
            ph = int(getattr(self._window, 'playhead', 0))
            at_ph = [c.id for c in proj.clips if proj.is_video_track(c.track) and c.start <= ph < c.end]
            selected_ids = at_ph if len(at_ph) >= 2 else [c.id for c in proj.clips if proj.is_video_track(c.track)]
        if not selected_ids:
            QMessageBox.information(self, tr('No Video Clips'), tr('Add two or more video clips to the timeline first.'))
            return
        layout_key = str(self.collage_combo.currentData() or '2_side')
        count = apply_collage_grid_to_editor(self._window.editor, selected_ids, layout_key)
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self._window.statusBar().showMessage(tr('Applied multi-screen collage grid to {count} clip(s) (1 Undo).', count=count), 5000)


def open_creator_studio_dialog(window, initial_tab: int = 0):
    dlg = CreatorStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
