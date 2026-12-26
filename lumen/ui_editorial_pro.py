"""Editorial Pro Power Tools Dialog: Render-in-Place Cache, Sequence/Snapshot Diff & Batch Media Transcoder."""
from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
    QProgressBar, QPushButton, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from .batch_transcode import TRANSCODE_PRESETS, batch_transcode_files
from .i18n import tr
from .render_in_place import diff_timeline_states, render_clip_in_place
from .ui_style import apply_ui_layout_tokens


class EditorialProDialog(QDialog):
    """3-Tab Editorial Powerhouse: Render-in-Place, Sequence/Snapshot Diff & Batch Transcoder."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._transcode_files: list[Path] = []
        self._diff_states: dict[str, tuple[str, object]] = {}

        self.setWindowTitle(tr('Editorial Power Tools · Render-in-Place, Timeline Diff & Batch Transcoder'))
        self.resize(740, 560)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_rip_tab(), tr('Render-in-Place Cache'))
        self.tabs.addTab(self._build_diff_tab(), tr('Sequence & Snapshot Diff'))
        self.tabs.addTab(self._build_transcode_tab(), tr('Batch Media Transcoder'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        apply_ui_layout_tokens(self)

    # --- Tab 1: Render-in-Place ---
    def _build_rip_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Pre-render a heavy graded, beauty-retouched or VFX clip into a clean intermediate file and swap it onto the timeline in 1 Undo (original source media stays safe in the Media Bin).'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is not None:
            media = next((m for m in self._window.project.media if m.id == clip.media_id), None)
            name = media.name if media else clip.id[:8]
            info = tr('Selected clip: {name} · {frames} frames (T{track})', name=name, frames=clip.duration, track=clip.track)
        else:
            info = tr('No clip currently selected on the timeline.')
        self.rip_info = QLabel(info)
        layout.addWidget(self.rip_info)

        form = QFormLayout()
        self.rip_profile = QComboBox()
        self.rip_profile.addItem(tr('H.264 8-bit Fast Cache (.mp4)'), 'h264_8bit')
        self.rip_profile.addItem(tr('ProRes 422 HQ 10-bit Master (.mov)'), 'prores_10bit')
        form.addRow(tr('Intermediate Format'), self.rip_profile)

        dir_row = QHBoxLayout()
        default_dir = str(Path(tempfile.gettempdir()) / 'cutcat_render_cache')
        self.rip_dir = QLineEdit(default_dir)
        pick_btn = QPushButton(tr('Browse…'))
        pick_btn.clicked.connect(lambda: self._pick_dir(self.rip_dir))
        dir_row.addWidget(self.rip_dir, 1); dir_row.addWidget(pick_btn)
        form.addRow(tr('Cache Folder'), dir_row)
        layout.addLayout(form)

        self.rip_status = QLabel('')
        self.rip_status.setWordWrap(True)
        layout.addWidget(self.rip_status)

        run_btn = QPushButton(tr('Render Selected Clip In-Place'))
        run_btn.setObjectName('primary')
        run_btn.clicked.connect(self._run_render_in_place)
        layout.addWidget(run_btn)
        layout.addStretch(1)
        return tab

    def _run_render_in_place(self):
        clip = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
        if clip is None:
            QMessageBox.information(self, tr('Select a clip'), tr('Select a clip on the timeline first.'))
            return
        res = render_clip_in_place(
            self._window.editor, clip.id, self.rip_dir.text().strip() or tempfile.gettempdir(),
            profile=str(self.rip_profile.currentData() or 'h264_8bit'),
        )
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self.rip_status.setText(tr('Rendered in-place cleanly -> {name} (1 Undo).', name=res.rendered_path.name))

    # --- Tab 2: Sequence & Snapshot Diff ---
    def _build_diff_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(tr('Compare any two sequences or version snapshots side-by-side to audit added, removed, trimmed, or re-graded clips and captions.'))
        note.setWordWrap(True)
        note.setProperty('secondaryText', True)
        layout.addWidget(note)

        self.diff_a_combo = QComboBox()
        self.diff_b_combo = QComboBox()
        self._populate_diff_sources()

        row = QHBoxLayout()
        row.addWidget(QLabel(tr('Baseline (A)')))
        row.addWidget(self.diff_a_combo, 1)
        row.addWidget(QLabel(tr('Compare (B)')))
        row.addWidget(self.diff_b_combo, 1)
        cmp_btn = QPushButton(tr('Compare Timelines'))
        cmp_btn.setObjectName('primary')
        cmp_btn.clicked.connect(self._run_diff)
        row.addWidget(cmp_btn)
        layout.addLayout(row)

        self.diff_output = QTextEdit()
        self.diff_output.setReadOnly(True)
        layout.addWidget(self.diff_output, 1)
        self._run_diff()
        return tab

    def _populate_diff_sources(self):
        self._diff_states.clear()
        proj = self._window.project
        proj_dict = proj.to_dict()
        shared_media = proj_dict.get('media', [])
        self._diff_states['current'] = (tr('Current Active Timeline'), proj_dict)
        for seq in getattr(proj, 'sequences', []):
            key = f'seq:{seq.id}'
            st = dict(getattr(seq, 'state', {}) or {})
            st.setdefault('media', shared_media)
            self._diff_states[key] = (f"[{tr('Sequence')}] {seq.name}", st)
        for snap in getattr(proj, 'version_snapshots', []):
            key = f'snap:{snap.id}'
            st = dict(getattr(snap, 'state', {}) or {})
            st.setdefault('media', shared_media)
            self._diff_states[key] = (f"[{tr('Snapshot')}] {snap.name}", st)

        for combo in (self.diff_a_combo, self.diff_b_combo):
            combo.clear()
            for key, (label, _data) in self._diff_states.items():
                combo.addItem(label, key)
        if self.diff_b_combo.count() > 1:
            self.diff_a_combo.setCurrentIndex(1)
            self.diff_b_combo.setCurrentIndex(0)

    def _run_diff(self):
        ka = str(self.diff_a_combo.currentData() or 'current')
        kb = str(self.diff_b_combo.currentData() or 'current')
        if ka not in self._diff_states or kb not in self._diff_states:
            return
        la, da = self._diff_states[ka]
        lb, db = self._diff_states[kb]
        report = diff_timeline_states(da, db, label_a=la, label_b=lb)
        self.diff_output.setPlainText(report.format_summary())

    # --- Tab 3: Batch Media Transcoder ---
    def _build_transcode_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        btn_row = QHBoxLayout()
        add_files = QPushButton(tr('Add Media Files…'))
        add_files.clicked.connect(self._add_transcode_files)
        add_proj = QPushButton(tr('Add All Project Media'))
        add_proj.clicked.connect(self._add_project_media)
        clear_btn = QPushButton(tr('Clear Queue'))
        clear_btn.clicked.connect(self._clear_transcode_queue)
        btn_row.addWidget(add_files); btn_row.addWidget(add_proj); btn_row.addWidget(clear_btn); btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.queue_list = QListWidget()
        layout.addWidget(self.queue_list, 1)

        form = QFormLayout()
        self.preset_combo = QComboBox()
        for preset in TRANSCODE_PRESETS:
            self.preset_combo.addItem(tr(preset.label), preset.key)
        self.preset_combo.currentIndexChanged.connect(self._update_preset_desc)
        form.addRow(tr('Transcode Preset'), self.preset_combo)

        self.preset_desc = QLabel('')
        self.preset_desc.setWordWrap(True)
        self.preset_desc.setProperty('secondaryText', True)
        form.addRow('', self.preset_desc)

        out_row = QHBoxLayout()
        self.trans_out_dir = QLineEdit(str(Path(tempfile.gettempdir()) / 'cutcat_transcoded'))
        b = QPushButton(tr('Browse…'))
        b.clicked.connect(lambda: self._pick_dir(self.trans_out_dir))
        out_row.addWidget(self.trans_out_dir, 1); out_row.addWidget(b)
        form.addRow(tr('Output Folder'), out_row)
        layout.addLayout(form)

        self.trans_progress = QProgressBar()
        self.trans_progress.setRange(0, 100)
        layout.addWidget(self.trans_progress)

        self.trans_status = QLabel('')
        self.trans_status.setWordWrap(True)
        layout.addWidget(self.trans_status)

        run_btn = QPushButton(tr('Start Batch Transcode'))
        run_btn.setObjectName('primary')
        run_btn.clicked.connect(self._run_batch_transcode)
        layout.addWidget(run_btn)
        self._update_preset_desc()
        return tab

    def _pick_dir(self, edit: QLineEdit):
        chosen = QFileDialog.getExistingDirectory(self, tr('Select Output Folder'), edit.text())
        if chosen:
            edit.setText(chosen)

    def _update_preset_desc(self):
        idx = self.preset_combo.currentIndex()
        if 0 <= idx < len(TRANSCODE_PRESETS):
            self.preset_desc.setText(tr(TRANSCODE_PRESETS[idx].description))

    def _add_transcode_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr('Select Media Files to Transcode'), '', 'Media (*.mp4 *.mov *.mkv *.avi *.wav *.mp3 *.m4a)')
        for p in paths:
            path = Path(p)
            if path not in self._transcode_files:
                self._transcode_files.append(path)
                self.queue_list.addItem(str(path))

    def _add_project_media(self):
        for m in self._window.project.media:
            path = Path(m.path)
            if path.is_file() and path not in self._transcode_files:
                self._transcode_files.append(path)
                self.queue_list.addItem(str(path))

    def _clear_transcode_queue(self):
        self._transcode_files.clear()
        self.queue_list.clear()

    def _run_batch_transcode(self):
        if not self._transcode_files:
            QMessageBox.information(self, tr('Empty Queue'), tr('Add at least one media file to the transcode queue first.'))
            return
        preset_key = str(self.preset_combo.currentData() or 'proxy_720p')
        results = batch_transcode_files(
            self._transcode_files,
            self.trans_out_dir.text().strip() or tempfile.gettempdir(),
            preset_key,
            progress=lambda frac: self.trans_progress.setValue(int(round(frac * 100))),
        )
        ok_n = sum(1 for r in results if r.ok)
        self.trans_status.setText(tr('Batch transcode finished: {ok}/{total} succeeded.', ok=ok_n, total=len(results)))


def open_editorial_pro_dialog(window, initial_tab: int = 0):
    dlg = EditorialProDialog(window, initial_tab=initial_tab)
    dlg.exec()
    dlg.deleteLater()
