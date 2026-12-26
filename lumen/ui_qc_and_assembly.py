"""QC Auditor, Editorial Logging / Rough-Cut Assembly & Animated WebP / APNG Exporter Dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from .i18n import tr
from .rough_cut_assembly import (
    SORT_MODES, assemble_rough_cut, get_media_rating, set_media_rating,
)
from .timeline_qc_audit import QcAuditReport, audit_timeline_qc, auto_fix_timeline_qc
from .ui_style import apply_ui_layout_tokens
from .webp_apng_export import export_animated_apng, export_animated_webp


class QcAssemblyDialog(QDialog):
    """3-Tab Broadcast QC, Editorial Rough-Cut Assembly & Animated WebP/APNG Sticker Exporter."""

    def __init__(self, window, initial_tab: int = 0, ratings_path: str | Path | None = None):
        super().__init__(window)
        self._window = window
        self._ratings_path = ratings_path
        self._video_media = [m for m in window.project.media if m.has_video and not getattr(m, 'compound_id', '')]
        self._last_report: QcAuditReport | None = None

        self.setWindowTitle(tr('QC & Story Assembly · Broadcast Audit, Rough-Cut Logging & WebP/APNG'))
        self.resize(780, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_qc_tab(), tr('Broadcast Timeline QC Audit'))
        self.tabs.addTab(self._build_assembly_tab(), tr('Clip Logging & Rough-Cut Assembly'))
        self.tabs.addTab(self._build_webp_tab(), tr('Animated WebP & APNG Stickers'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._run_qc_audit()
        self._refresh_logging_list()
        apply_ui_layout_tokens(self)

    # --- Tab 1: Broadcast Timeline QC Audit ---
    def _build_qc_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        top = QHBoxLayout()
        self.qc_summary = QLabel('')
        scan_btn = QPushButton(tr('Re-Scan Timeline QC'))
        scan_btn.clicked.connect(self._run_qc_audit)
        top.addWidget(self.qc_summary, 1)
        top.addWidget(scan_btn)
        layout.addLayout(top)

        self.qc_list = QListWidget()
        self.qc_list.itemDoubleClicked.connect(self._jump_to_qc_issue)
        layout.addWidget(self.qc_list, 1)

        opts = QHBoxLayout()
        self.fix_gaps = QCheckBox(tr('Close V1 Black Gaps')); self.fix_gaps.setChecked(True)
        self.fix_flash = QCheckBox(tr('Remove Flash Frames (≤3f)')); self.fix_flash.setChecked(True)
        self.fix_caps = QCheckBox(tr('Resolve Caption Overlaps')); self.fix_caps.setChecked(True)
        opts.addWidget(self.fix_gaps); opts.addWidget(self.fix_flash); opts.addWidget(self.fix_caps); opts.addStretch(1)
        layout.addLayout(opts)

        fix_btn = QPushButton(tr('Auto-Fix Checked QC Issues (1 Undo)'))
        fix_btn.setObjectName('primary')
        fix_btn.clicked.connect(self._apply_qc_autofix)
        layout.addWidget(fix_btn)
        return tab

    def _run_qc_audit(self):
        rep = audit_timeline_qc(self._window.project)
        self._last_report = rep
        self.qc_list.clear()
        if not rep.issues:
            self.qc_summary.setText(tr('QC Passed: 0 errors, 0 warnings. Timeline is broadcast-clean.'))
            self.qc_list.addItem(tr('No timeline gaps, flash frames, offline files or overlaps detected.'))
            return
        self.qc_summary.setText(tr(
            'QC Found: {err} Error(s) · {warn} Warning(s) · {tot} Total (double-click to jump)',
            err=rep.error_count, warn=rep.warning_count, tot=len(rep.issues),
        ))
        for issue in rep.issues:
            it = QListWidgetItem(f'[{issue.severity}] f{issue.frame} · {issue.message}')
            it.setData(Qt.ItemDataRole.UserRole, issue.frame)
            self.qc_list.addItem(it)

    def _jump_to_qc_issue(self, item: QListWidgetItem):
        frame = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(frame, int) and hasattr(self._window, 'seek_to_frame'):
            self._window.seek_to_frame(frame)

    def _apply_qc_autofix(self):
        n = auto_fix_timeline_qc(
            self._window.editor,
            close_v1_gaps=bool(self.fix_gaps.isChecked()),
            remove_flash_frames=bool(self.fix_flash.isChecked()),
            fix_caption_overlaps=bool(self.fix_caps.isChecked()),
        )
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self._run_qc_audit()
        self.status_lbl.setText(tr('QC auto-fix resolved {n} issue(s) (1 Undo).', n=n))

    # --- Tab 2: Clip Logging & Auto Rough-Cut Assembly ---
    def _build_assembly_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        flag_row = QHBoxLayout()
        fav_btn = QPushButton(tr('★ Mark Favorite'))
        fav_btn.clicked.connect(lambda: self._set_selected_flag('favorite', 5))
        neu_btn = QPushButton(tr('• Mark Neutral'))
        neu_btn.clicked.connect(lambda: self._set_selected_flag('neutral', 0))
        rej_btn = QPushButton(tr('✕ Mark Reject'))
        rej_btn.clicked.connect(lambda: self._set_selected_flag('reject', 0))
        flag_row.addWidget(fav_btn); flag_row.addWidget(neu_btn); flag_row.addWidget(rej_btn); flag_row.addStretch(1)
        layout.addLayout(flag_row)

        self.log_list = QListWidget()
        layout.addWidget(self.log_list, 1)

        form = QFormLayout()
        self.asm_filter = QComboBox()
        self.asm_filter.addItem(tr('Exclude Rejected Clips'), 'exclude_rejects')
        self.asm_filter.addItem(tr('Favorites Only (★)'), 'favorites_only')
        self.asm_filter.addItem(tr('All Video Media'), 'all')
        form.addRow(tr('Clip Selection Filter'), self.asm_filter)

        self.asm_sort = QComboBox()
        for key, lbl in SORT_MODES:
            self.asm_sort.addItem(tr(lbl), key)
        form.addRow(tr('Assembly Sort Order'), self.asm_sort)

        t_row = QHBoxLayout()
        self.asm_head = QDoubleSpinBox(); self.asm_head.setRange(0.0, 10.0); self.asm_head.setSingleStep(0.25); self.asm_head.setSuffix(' s')
        self.asm_tail = QDoubleSpinBox(); self.asm_tail.setRange(0.0, 10.0); self.asm_tail.setSingleStep(0.25); self.asm_tail.setSuffix(' s')
        self.asm_max = QDoubleSpinBox(); self.asm_max.setRange(0.0, 120.0); self.asm_max.setSingleStep(1.0); self.asm_max.setSuffix(' s')
        self.asm_xf = QSpinBox(); self.asm_xf.setRange(0, 48); self.asm_xf.setValue(0); self.asm_xf.setSuffix(' f')
        t_row.addWidget(QLabel(tr('Trim Head'))); t_row.addWidget(self.asm_head)
        t_row.addWidget(QLabel(tr('Trim Tail'))); t_row.addWidget(self.asm_tail)
        t_row.addWidget(QLabel(tr('Max Len'))); t_row.addWidget(self.asm_max)
        t_row.addWidget(QLabel(tr('Dissolve'))); t_row.addWidget(self.asm_xf)
        form.addRow(tr('Trim & Transition'), t_row)

        self.asm_replace = QCheckBox(tr('Replace existing V1 clips'))
        form.addRow('', self.asm_replace)
        layout.addLayout(form)

        btn = QPushButton(tr('Assemble Rough Cut onto Timeline (1 Undo)'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_assembly)
        layout.addWidget(btn)
        return tab

    def _refresh_logging_list(self):
        self.log_list.clear()
        badge_map = {'favorite': '★', 'neutral': '•', 'reject': '✕'}
        for m in self._video_media:
            r = get_media_rating(m.path, self._ratings_path)
            it = QListWidgetItem(f"{badge_map.get(r.flag, '•')}  {m.name}  ({m.duration:.1f}s · {m.width}×{m.height})")
            it.setData(Qt.ItemDataRole.UserRole, m.path)
            self.log_list.addItem(it)

    def _set_selected_flag(self, flag: str, stars: int):
        item = self.log_list.currentItem()
        if item is None:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            set_media_rating(path, flag=flag, stars=stars, ratings_path=self._ratings_path)
            row = self.log_list.currentRow()
            self._refresh_logging_list()
            if 0 <= row < self.log_list.count():
                self.log_list.setCurrentRow(row)

    def _run_assembly(self):
        try:
            count = assemble_rough_cut(
                self._window.editor,
                filter_mode=str(self.asm_filter.currentData() or 'exclude_rejects'),
                sort_mode=str(self.asm_sort.currentData() or 'name'),
                trim_head_sec=float(self.asm_head.value()),
                trim_tail_sec=float(self.asm_tail.value()),
                max_clip_sec=float(self.asm_max.value()),
                crossfade_frames=int(self.asm_xf.value()),
                replace_v1=bool(self.asm_replace.isChecked()),
                ratings_path=self._ratings_path,
            )
        except ValueError as exc:
            QMessageBox.information(self, tr('Rough-Cut Assembly'), str(exc))
            return
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self._run_qc_audit()
        self.status_lbl.setText(tr('Assembled {count} clip(s) into rough cut on V1 (1 Undo).', count=count))

    # --- Tab 3: Animated WebP & APNG Stickers ---
    def _build_webp_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        self.wp_media = QComboBox()
        for m in self._video_media:
            if Path(m.path).is_file():
                self.wp_media.addItem(m.name, m.id)
        form.addRow(tr('Source Video'), self.wp_media)

        self.wp_fmt = QComboBox()
        self.wp_fmt.addItem(tr('Animated WebP Sticker / Loop (.webp)'), 'webp')
        self.wp_fmt.addItem(tr('Lossless Animated PNG / APNG (.png)'), 'apng')
        form.addRow(tr('Sticker Format'), self.wp_fmt)

        r1 = QHBoxLayout()
        self.wp_start = QDoubleSpinBox(); self.wp_start.setRange(0.0, 3600.0); self.wp_start.setSuffix(' s')
        self.wp_dur = QDoubleSpinBox(); self.wp_dur.setRange(0.3, 15.0); self.wp_dur.setValue(3.0); self.wp_dur.setSuffix(' s')
        r1.addWidget(QLabel(tr('Start'))); r1.addWidget(self.wp_start)
        r1.addWidget(QLabel(tr('Span'))); r1.addWidget(self.wp_dur)
        form.addRow(tr('Time Range'), r1)

        r2 = QHBoxLayout()
        self.wp_width = QSpinBox(); self.wp_width.setRange(128, 1280); self.wp_width.setSingleStep(64); self.wp_width.setValue(512); self.wp_width.setSuffix(' px')
        self.wp_fps = QSpinBox(); self.wp_fps.setRange(6, 30); self.wp_fps.setValue(15); self.wp_fps.setSuffix(' fps')
        self.wp_qual = QSpinBox(); self.wp_qual.setRange(30, 100); self.wp_qual.setValue(80)
        r2.addWidget(QLabel(tr('Width'))); r2.addWidget(self.wp_width)
        r2.addWidget(QLabel(tr('FPS'))); r2.addWidget(self.wp_fps)
        r2.addWidget(QLabel(tr('Quality'))); r2.addWidget(self.wp_qual)
        form.addRow(tr('Output Specs'), r2)
        layout.addLayout(form)

        btn = QPushButton(tr('Export Animated WebP / APNG Sticker…'))
        btn.setObjectName('primary')
        btn.clicked.connect(self._run_webp_export)
        layout.addWidget(btn)
        layout.addStretch(1)
        return tab

    def _run_webp_export(self):
        mid = self.wp_media.currentData()
        media = next((m for m in self._video_media if m.id == mid), None)
        if media is None:
            QMessageBox.information(self, tr('No Video Media'), tr('Import a video file into the project first.'))
            return
        fmt = str(self.wp_fmt.currentData() or 'webp')
        if fmt == 'apng':
            path, _ = QFileDialog.getSaveFileName(self, tr('Export Animated APNG'), f'{Path(media.name).stem}_loop.png', 'APNG (*.png)')
            if not path:
                return
            out = export_animated_apng(media.path, path, start_sec=self.wp_start.value(), duration_sec=self.wp_dur.value(), width=self.wp_width.value(), fps=self.wp_fps.value())
        else:
            path, _ = QFileDialog.getSaveFileName(self, tr('Export Animated WebP'), f'{Path(media.name).stem}_sticker.webp', 'WebP (*.webp)')
            if not path:
                return
            out = export_animated_webp(media.path, path, start_sec=self.wp_start.value(), duration_sec=self.wp_dur.value(), width=self.wp_width.value(), fps=self.wp_fps.value(), quality=self.wp_qual.value())
        self.status_lbl.setText(tr('Exported animated sticker -> {name}', name=out.name))


def open_qc_assembly_dialog(window, initial_tab: int = 0):
    dlg = QcAssemblyDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
