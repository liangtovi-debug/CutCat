"""Multi-Sequence Manager, Project Version Snapshots & Smart Media Bins / Metadata Inspector Dialog."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QTabWidget,
    QTextEdit, QVBoxLayout, QWidget,
)

from .i18n import tr, tr_error
from .sequences_snapshots import (
    create_sequence, restore_version_snapshot, save_version_snapshot, switch_sequence,
)
from .smart_bins import SMART_BIN_RULES, evaluate_smart_bin, inspect_media_metadata


class ProjectOrganizerDialog(QDialog):
    """3-tab pro organizer: Multi-Sequences | Version Snapshots | Smart Bins & Metadata."""

    def __init__(self, window, *, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Sequences, Version Snapshots & Smart Bins'))
        self.resize(680, 500)

        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # ── Tab 1: Multi-Sequences ───────────────────────────────────────────
        seq_tab = QWidget()
        sl = QVBoxLayout(seq_tab)
        sl.addWidget(QLabel(tr('Manage multiple timelines inside one project (e.g., 16:9 Master, 9:16 Vertical Cut, 15s Teaser) sharing the same Media Bin.')))
        self.seq_list = QListWidget()
        self.seq_list.itemDoubleClicked.connect(lambda *_: self._switch_seq())
        sl.addWidget(self.seq_list, 1)

        seq_add = QHBoxLayout()
        self.seq_name = QLineEdit()
        self.seq_name.setPlaceholderText(tr('New sequence name (e.g. Vertical 9:16 Cut)'))
        self.seq_format = QComboBox()
        self.seq_format.addItem(tr('Same as current'), (None, None))
        self.seq_format.addItem('16:9 · 1920×1080', (1920, 1080))
        self.seq_format.addItem('9:16 · 1080×1920', (1080, 1920))
        self.seq_format.addItem('1:1 · 1080×1080', (1080, 1080))
        seq_add.addWidget(self.seq_name, 1)
        seq_add.addWidget(self.seq_format)
        sl.addLayout(seq_add)

        seq_btns = QHBoxLayout()
        btn_new_seq = QPushButton(tr('New Empty Sequence'))
        btn_new_seq.clicked.connect(lambda: self._create_seq(duplicate=False))
        btn_dup_seq = QPushButton(tr('Duplicate Current Sequence'))
        btn_dup_seq.clicked.connect(lambda: self._create_seq(duplicate=True))
        btn_switch = QPushButton(tr('Switch to Selected'))
        btn_switch.clicked.connect(self._switch_seq)
        for b in (btn_new_seq, btn_dup_seq, btn_switch):
            seq_btns.addWidget(b, 1)
        sl.addLayout(seq_btns)
        self.tabs.addTab(seq_tab, tr('Sequences'))

        # ── Tab 2: Version Snapshots ─────────────────────────────────────────
        snap_tab = QWidget()
        vsl = QVBoxLayout(snap_tab)
        vsl.addWidget(QLabel(tr('Save named timeline checkpoints (Rough Cut, Client v2, Final Color) and roll back cleanly at any time (single Undo).')))
        self.snap_list = QListWidget()
        vsl.addWidget(self.snap_list, 1)

        snap_form = QFormLayout()
        self.snap_name = QLineEdit()
        self.snap_name.setPlaceholderText(tr('Snapshot name (e.g. v1 Rough Cut)'))
        self.snap_note = QLineEdit()
        self.snap_note.setPlaceholderText(tr('Optional milestone note…'))
        snap_form.addRow(tr('Checkpoint name'), self.snap_name)
        snap_form.addRow(tr('Note'), self.snap_note)
        vsl.addLayout(snap_form)

        snap_btns = QHBoxLayout()
        btn_save_snap = QPushButton(tr('Save Version Snapshot'))
        btn_save_snap.clicked.connect(self._save_snap)
        btn_restore_snap = QPushButton(tr('Restore Selected Snapshot'))
        btn_restore_snap.clicked.connect(self._restore_snap)
        snap_btns.addWidget(btn_save_snap, 1)
        snap_btns.addWidget(btn_restore_snap, 1)
        vsl.addLayout(snap_btns)
        self.tabs.addTab(snap_tab, tr('Version Snapshots'))

        # ── Tab 3: Smart Bins & Technical Metadata Inspector ─────────────────
        bin_tab = QWidget()
        bl = QVBoxLayout(bin_tab)
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel(tr('Smart Bin filter')))
        self.rule_combo = QComboBox()
        for rkey, rlbl in SMART_BIN_RULES:
            self.rule_combo.addItem(tr(rlbl), rkey)
        self.rule_combo.currentIndexChanged.connect(self._refresh_smart_bin)
        top_row.addWidget(self.rule_combo, 1)
        bl.addLayout(top_row)

        split_row = QHBoxLayout()
        self.bin_results = QListWidget()
        self.bin_results.currentItemChanged.connect(self._inspect_selected_media)
        self.meta_view = QTextEdit()
        self.meta_view.setReadOnly(True)
        self.meta_view.setPlaceholderText(tr('Select a media item to inspect codec, bitrate, pixel format, color tags & timecode…'))
        split_row.addWidget(self.bin_results, 1)
        split_row.addWidget(self.meta_view, 1)
        bl.addLayout(split_row, 1)
        self.tabs.addTab(bin_tab, tr('Smart Bins & Metadata'))

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        self._refresh_all()

    def _refresh_all(self):
        self._refresh_sequences()
        self._refresh_snapshots()
        self._refresh_smart_bin()

    def _refresh_sequences(self):
        self.seq_list.clear()
        seqs = getattr(self._window.project, 'sequences', ())
        active_id = getattr(self._window.project, 'active_sequence_id', '')
        if not seqs:
            item = QListWidgetItem(
                f'● {self._window.project.name or "Main"} ({self._window.project.width}×{self._window.project.height})'
            )
            item.setData(Qt.ItemDataRole.UserRole, '')
            self.seq_list.addItem(item)
            return
        for s in seqs:
            prefix = '● ' if s.id == active_id else '   '
            w = s.state.get('width', self._window.project.width)
            h = s.state.get('height', self._window.project.height)
            n_clips = len(s.state.get('clips', ()))
            item = QListWidgetItem(f'{prefix}{s.name} · {w}×{h} · {n_clips} clips · {s.created_at}')
            item.setData(Qt.ItemDataRole.UserRole, s.id)
            self.seq_list.addItem(item)

    def _refresh_snapshots(self):
        self.snap_list.clear()
        for snap in reversed(getattr(self._window.project, 'version_snapshots', ())):
            note_s = f' — {snap.note}' if snap.note else ''
            item = QListWidgetItem(f'{snap.name} · {snap.clip_count} clips · {snap.created_at}{note_s}')
            item.setData(Qt.ItemDataRole.UserRole, snap.id)
            self.snap_list.addItem(item)

    def _refresh_smart_bin(self, *_):
        self.bin_results.clear()
        rule = str(self.rule_combo.currentData() or 'all')
        for m in evaluate_smart_bin(self._window.project, rule):
            res_s = f'{m.width}×{m.height}' if m.has_video else tr('Audio')
            item = QListWidgetItem(f'{m.name}  ({res_s}, {m.duration:.1f}s)')
            item.setData(Qt.ItemDataRole.UserRole, m.path)
            self.bin_results.addItem(item)

    def _inspect_selected_media(self, cur, _prev=None):
        if cur is None:
            self.meta_view.clear()
            return
        path = str(cur.data(Qt.ItemDataRole.UserRole) or '')
        try:
            meta = inspect_media_metadata(path)
            mb = meta.file_size_bytes / (1024 * 1024)
            lines = [
                f'{tr("File")}: {meta.name} ({mb:.2f} MB)',
                f'{tr("Container")}: {meta.container_format}',
                f'{tr("Duration")}: {meta.duration_sec:.2f} s  ·  {meta.bitrate_kbps} kbps',
                f'{tr("Timecode")}: {meta.timecode}',
                f'{tr("Video")}: {meta.video_codec} · {meta.resolution} · {meta.fps_text}',
                f'{tr("Pixel / Color")}: {meta.pixel_format} · {meta.color_space}',
                f'{tr("Audio")}: {meta.audio_codec} · {meta.audio_sample_rate} Hz · {meta.audio_channels} ch',
                f'{tr("Path")}: {meta.path}',
            ]
            self.meta_view.setPlainText('\n'.join(lines))
        except Exception as exc:
            self.meta_view.setPlainText(tr_error(exc))

    def _create_seq(self, *, duplicate: bool):
        name = self.seq_name.text().strip() or tr('Sequence {n}', n=len(getattr(self._window.project, 'sequences', ())) + 2)
        w, h = self.seq_format.currentData() or (None, None)
        try:
            before = self._window.editor.revision
            create_sequence(self._window.editor, name, width=w, height=h, duplicate_current=duplicate)
            if self._window.editor.revision != before:
                self._window.changed()
            self.seq_name.clear()
            self._refresh_all()
            self._window.statusBar().showMessage(tr('Switched to new sequence "{name}" (single Undo).', name=name), 4000)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _switch_seq(self):
        cur = self.seq_list.currentItem()
        if cur is None:
            return
        sid = str(cur.data(Qt.ItemDataRole.UserRole) or '')
        if not sid:
            return
        try:
            before = self._window.editor.revision
            seq = switch_sequence(self._window.editor, sid)
            if self._window.editor.revision != before:
                self._window.changed()
            self._refresh_all()
            self._window.statusBar().showMessage(tr('Switched to sequence "{name}".', name=seq.name), 4000)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _save_snap(self):
        name = self.snap_name.text().strip() or tr('Snapshot v{n}', n=len(getattr(self._window.project, 'version_snapshots', ())) + 1)
        try:
            before = self._window.editor.revision
            save_version_snapshot(self._window.editor, name, self.snap_note.text().strip())
            if self._window.editor.revision != before:
                self._window.changed()
            self.snap_name.clear()
            self.snap_note.clear()
            self._refresh_snapshots()
            self._window.statusBar().showMessage(tr('Saved project snapshot "{name}".', name=name), 4000)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _restore_snap(self):
        cur = self.snap_list.currentItem()
        if cur is None:
            return
        sid = str(cur.data(Qt.ItemDataRole.UserRole) or '')
        try:
            before = self._window.editor.revision
            snap = restore_version_snapshot(self._window.editor, sid)
            if self._window.editor.revision != before:
                self._window.changed()
            self._refresh_all()
            self._window.statusBar().showMessage(tr('Restored project snapshot "{name}" (single Undo).', name=snap.name), 4000)
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))


def open_project_organizer_dialog(window, *, initial_tab: int = 0):
    dlg = ProjectOrganizerDialog(window, initial_tab=initial_tab)
    dlg.exec()
