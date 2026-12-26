"""Motion & Multi-Platform Delivery Studio: Audio Visualizer, Ken Burns Slideshow, Multi-Aspect Pack & Cue Sheet."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QMessageBox, QProgressBar, QPushButton, QTabWidget,
    QTextEdit, QVBoxLayout, QWidget,
)

from .audio_visualizer import (
    VISUALIZER_STYLES, _hex_to_rgb, render_audio_visualizer_frame,
    render_audio_visualizer_video,
)
from .cue_sheet_review import (
    export_cue_sheet_csv, format_cue_sheet_markdown,
    generate_publish_chapters_text, import_review_notes_to_editor,
)
from .i18n import tr
from .media import probe
from .multi_aspect_export import DELIVERY_ASPECTS, export_multi_aspect_pack
from .photo_slideshow import KEN_BURNS_MODES, render_ken_burns_slideshow_video
from .ui_color_advanced import _rgb_to_pixmap
from .ui_style import apply_ui_layout_tokens


def _motion_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_deliverables') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_deliverables')
    base.mkdir(parents=True, exist_ok=True)
    return base


class DeliveryMotionStudioDialog(QDialog):
    """4-Tab Delivery & Motion Suite: Audio Visualizer, Ken Burns Slideshow, Multi-Aspect Pack & Cue Sheet."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._audio_media = [m for m in window.project.media if m.has_audio and Path(m.path).is_file()]
        self._vis_cover_path = ''
        self._photo_paths: list[Path] = []
        self._kb_bgm_path = ''

        self.setWindowTitle(tr('Motion & Delivery Studio · Audio Visualizer, Photo Slideshow, Multi-Aspect & Cue Sheet'))
        self.resize(780, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_visualizer_tab(), tr('Audio Spectrum Visualizer'))
        self.tabs.addTab(self._build_slideshow_tab(), tr('Ken Burns Photo Slideshow'))
        self.tabs.addTab(self._build_multi_aspect_tab(), tr('Multi-Aspect Export Pack'))
        self.tabs.addTab(self._build_cuesheet_tab(), tr('Cue Sheet & Review Notes'))
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_vis_preview()
        apply_ui_layout_tokens(self)

    def _import_result(self, path: Path, tag: str):
        probed = probe(path)
        media = replace(probed, path=str(path.resolve()), name=f'{path.stem} [{tag}]{path.suffix}')
        self._window.edit(lambda: self._window.editor.add_media(media))

    # --- Tab 1: Reactive Audio Visualizer ---
    def _build_visualizer_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.vis_preview = QLabel()
        self.vis_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vis_preview.setMinimumHeight(200)
        self.vis_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.vis_preview)

        form = QFormLayout()
        self.vis_media = QComboBox()
        for m in self._audio_media:
            self.vis_media.addItem(m.name, m.id)
        form.addRow(tr('Source Audio / Music'), self.vis_media)

        self.vis_style = QComboBox()
        for key, lbl in VISUALIZER_STYLES:
            self.vis_style.addItem(tr(lbl), key)
        self.vis_style.currentIndexChanged.connect(self._refresh_vis_preview)
        form.addRow(tr('Visualizer Style'), self.vis_style)

        self.vis_res = QComboBox()
        for lbl, wh in (('1280×720 (16:9 HD)', (1280, 720)), ('1920×1080 (16:9 FHD)', (1920, 1080)), ('1080×1920 (9:16 Vertical)', (1080, 1920))):
            self.vis_res.addItem(lbl, wh)
        form.addRow(tr('Output Resolution'), self.vis_res)

        col_row = QHBoxLayout()
        self.vis_color = QComboBox()
        for lbl, hx in ((tr('Studio Violet'), '#7C5CFF'), (tr('Neon Cyan'), '#06B6D4'), (tr('Sunset Amber'), '#F59E0B'), (tr('Emerald Mint'), '#10B981')):
            self.vis_color.addItem(lbl, hx)
        self.vis_color.currentIndexChanged.connect(self._refresh_vis_preview)
        cov_btn = QPushButton(tr('Center Cover Art…'))
        cov_btn.clicked.connect(self._pick_vis_cover)
        col_row.addWidget(self.vis_color, 1); col_row.addWidget(cov_btn)
        form.addRow(tr('Accent Color & Cover'), col_row)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Audio Visualizer Video & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_visualizer)
        layout.addWidget(btn)
        return tab

    def _pick_vis_cover(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose Center Cover Art'), '', 'Images (*.png *.jpg *.jpeg *.webp)')
        if path:
            self._vis_cover_path = path
            self._refresh_vis_preview()

    def _refresh_vis_preview(self):
        t = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        demo_bands = np.clip(0.35 + 0.55 * np.sin(t * 9.0) ** 2 * np.exp(-t * 0.9), 0.08, 1.0)
        demo_wave = (np.sin(np.linspace(0, 16, 256)) * 0.55 + np.sin(np.linspace(0, 41, 256)) * 0.25).astype(np.float32)
        frame = render_audio_visualizer_frame(
            demo_bands, demo_wave, 384, 216,
            style=str(self.vis_style.currentData() or 'radial_ring'),
            accent_rgb=_hex_to_rgb(str(self.vis_color.currentData() or '#7C5CFF')),
        )
        self.vis_preview.setPixmap(_rgb_to_pixmap(frame))

    def _run_visualizer(self):
        mid = self.vis_media.currentData()
        media = next((m for m in self._audio_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Audible Media'), tr('Import a video or audio file with an audio track first.'))
            return
        w, h = self.vis_res.currentData() or (1280, 720)
        out = _motion_out_dir(self._window) / f'{Path(media.name).stem}_visualizer_{uuid4().hex[:6]}.mp4'
        res = render_audio_visualizer_video(
            media.path, out, style=str(self.vis_style.currentData() or 'radial_ring'),
            width=w, height=h, accent_hex=str(self.vis_color.currentData() or '#7C5CFF'),
            cover_image=self._vis_cover_path or None,
        )
        self._import_result(res, 'Visualizer')
        self.status_lbl.setText(tr('Reactive audio visualizer rendered -> {name}', name=res.name))

    # --- Tab 2: Ken Burns Dynamic Photo Slideshow ---
    def _build_slideshow_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        top = QHBoxLayout()
        add_btn = QPushButton(tr('Add Photos…'))
        add_btn.clicked.connect(self._add_photos)
        bgm_btn = QPushButton(tr('Optional BGM Audio…'))
        bgm_btn.clicked.connect(self._pick_kb_bgm)
        clr_btn = QPushButton(tr('Clear List'))
        clr_btn.clicked.connect(self._clear_photos)
        top.addWidget(add_btn); top.addWidget(bgm_btn); top.addWidget(clr_btn); top.addStretch(1)
        layout.addLayout(top)

        self.photo_list = QListWidget()
        layout.addWidget(self.photo_list, 1)

        form = QFormLayout()
        self.kb_mode = QComboBox()
        for key, lbl in KEN_BURNS_MODES:
            self.kb_mode.addItem(tr(lbl), key)
        form.addRow(tr('Ken Burns Camera Motion'), self.kb_mode)

        t_row = QHBoxLayout()
        self.kb_dur = QDoubleSpinBox(); self.kb_dur.setRange(1.5, 12.0); self.kb_dur.setValue(3.0); self.kb_dur.setSuffix(' s')
        self.kb_xf = QDoubleSpinBox(); self.kb_xf.setRange(0.0, 2.0); self.kb_xf.setSingleStep(0.1); self.kb_xf.setValue(0.6); self.kb_xf.setSuffix(' s')
        t_row.addWidget(QLabel(tr('Per Slide'))); t_row.addWidget(self.kb_dur)
        t_row.addWidget(QLabel(tr('Crossfade'))); t_row.addWidget(self.kb_xf)
        form.addRow(tr('Slide Timing'), t_row)
        layout.addLayout(form)

        btn = QPushButton(tr('Render Ken Burns Slideshow Video & Import'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_slideshow)
        layout.addWidget(btn)
        return tab

    def _add_photos(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr('Select Photos for Slideshow'), '', 'Images (*.png *.jpg *.jpeg *.webp *.bmp)')
        for p in paths:
            path = Path(p)
            self._photo_paths.append(path)
            self.photo_list.addItem(path.name)

    def _pick_kb_bgm(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Select Background Music'), '', 'Audio (*.mp3 *.wav *.m4a *.flac *.aac *.mp4)')
        if path:
            self._kb_bgm_path = path

    def _clear_photos(self):
        self._photo_paths.clear()
        self.photo_list.clear()

    def _run_slideshow(self):
        if not self._photo_paths:
            QMessageBox.information(self, tr('No Photos Selected'), tr('Add at least one photo image first.'))
            return
        out = _motion_out_dir(self._window) / f'slideshow_{uuid4().hex[:6]}.mp4'
        res = render_ken_burns_slideshow_video(
            self._photo_paths, out,
            slide_sec=float(self.kb_dur.value()),
            crossfade_sec=float(self.kb_xf.value()),
            width=self._window.project.width, height=self._window.project.height,
            motion_style=str(self.kb_mode.currentData() or 'alternating'),
            audio_path=self._kb_bgm_path or None,
        )
        self._import_result(res, 'Slideshow')
        self.status_lbl.setText(tr('Ken Burns photo slideshow rendered -> {name}', name=res.name))

    # --- Tab 3: Multi-Aspect Simultaneous Delivery Pack ---
    def _build_multi_aspect_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Render your active timeline master once and automatically generate multiple platform aspect-ratio MP4 deliverables in one batch.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        form = QFormLayout()
        self.ma_name = QLineEdit(self._window.project.name or 'CutCat_Delivery')
        form.addRow(tr('Base Filename'), self.ma_name)

        dir_row = QHBoxLayout()
        self.ma_dir = QLineEdit(str(_motion_out_dir(self._window) / 'multi_aspect'))
        b = QPushButton(tr('Browse…'))
        b.clicked.connect(lambda: self._pick_dir(self.ma_dir))
        dir_row.addWidget(self.ma_dir, 1); dir_row.addWidget(b)
        form.addRow(tr('Output Folder'), dir_row)

        self.ma_framing = QComboBox()
        self.ma_framing.addItem(tr('Smart Center Crop (Full-Bleed Fill)'), 'fill')
        self.ma_framing.addItem(tr('Blurred Backdrop Fit (Keep Full Frame)'), 'blur_pad')
        form.addRow(tr('Aspect Framing Mode'), self.ma_framing)
        layout.addLayout(form)

        box = QGroupBox(tr('Target Delivery Aspect Ratios'))
        bl = QVBoxLayout(box)
        self._ratio_checks: dict[str, QCheckBox] = {}
        for idx, spec in enumerate(DELIVERY_ASPECTS):
            chk = QCheckBox(tr(spec.label))
            chk.setChecked(idx < 3)
            self._ratio_checks[spec.key] = chk
            bl.addWidget(chk)
        layout.addWidget(box)

        self.ma_prog = QProgressBar(); self.ma_prog.setRange(0, 100)
        layout.addWidget(self.ma_prog)

        btn = QPushButton(tr('Export Multi-Aspect Delivery Pack'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_multi_aspect)
        layout.addWidget(btn)
        return tab

    def _pick_dir(self, edit: QLineEdit):
        chosen = QFileDialog.getExistingDirectory(self, tr('Select Output Folder'), edit.text())
        if chosen:
            edit.setText(chosen)

    def _run_multi_aspect(self):
        ratios = [k for k, chk in self._ratio_checks.items() if chk.isChecked()]
        if not ratios:
            QMessageBox.information(self, tr('No Aspect Ratio'), tr('Check at least one aspect ratio to export.'))
            return
        res = export_multi_aspect_pack(
            self._window.project,
            self.ma_dir.text().strip() or str(_motion_out_dir(self._window)),
            self.ma_name.text().strip() or 'CutCat_Delivery',
            ratios,
            framing_mode=str(self.ma_framing.currentData() or 'fill'),
            progress=lambda f: self.ma_prog.setValue(int(round(f * 100))),
        )
        ok_n = sum(1 for r in res if r.ok)
        self.status_lbl.setText(tr('Multi-aspect pack exported: {ok}/{total} formats ready.', ok=ok_n, total=len(res)))

    # --- Tab 4: Cue Sheet, Chapters & Review Notes CSV ---
    def _build_cuesheet_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        cue_box = QGroupBox(tr('Music & Footage Cue Sheet'))
        cl = QVBoxLayout(cue_box)
        self.cue_preview = QTextEdit()
        self.cue_preview.setReadOnly(True)
        self.cue_preview.setPlainText(format_cue_sheet_markdown(self._window.project))
        self.cue_preview.setMaximumHeight(160)
        cl.addWidget(self.cue_preview)
        c_row = QHBoxLayout()
        exp_csv = QPushButton(tr('Export Cue Sheet CSV…'))
        exp_csv.setObjectName('primary')
        exp_csv.clicked.connect(self._export_cue_csv)
        imp_rev = QPushButton(tr('Import Review Notes CSV to Markers…'))
        imp_rev.clicked.connect(self._import_review_csv)
        c_row.addWidget(exp_csv); c_row.addWidget(imp_rev); c_row.addStretch(1)
        cl.addLayout(c_row)
        layout.addWidget(cue_box)

        ch_box = QGroupBox(tr('Copy-Ready Video Chapters Description'))
        chl = QVBoxLayout(ch_box)
        self.chapters_edit = QTextEdit()
        self.chapters_edit.setPlainText(generate_publish_chapters_text(self._window.project))
        self.chapters_edit.setMaximumHeight(120)
        chl.addWidget(self.chapters_edit)
        copy_btn = QPushButton(tr('Copy Chapters to Clipboard'))
        copy_btn.clicked.connect(self._copy_chapters)
        chl.addWidget(copy_btn)
        layout.addWidget(ch_box)
        return tab

    def _export_cue_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Export Cue Sheet CSV'), 'cue_sheet.csv', 'CSV File (*.csv)')
        if path:
            out = export_cue_sheet_csv(self._window.project, path)
            self.status_lbl.setText(tr('Exported cue sheet CSV -> {name}', name=out.name))

    def _copy_chapters(self):
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(self.chapters_edit.toPlainText())
            self.status_lbl.setText(tr('Copied timestamped chapters to clipboard.'))

    def _import_review_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Import Review Notes CSV'), '', 'CSV Files (*.csv *.txt)')
        if not path:
            return
        try:
            count = import_review_notes_to_editor(self._window.editor, path)
        except ValueError as exc:
            QMessageBox.warning(self, tr('Invalid Review CSV'), str(exc))
            return
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self.chapters_edit.setPlainText(generate_publish_chapters_text(self._window.project))
        self.status_lbl.setText(tr('Imported {count} client review note(s) as timeline markers (1 Undo).', count=count))


def open_delivery_motion_studio_dialog(window, initial_tab: int = 0):
    dlg = DeliveryMotionStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
