"""Commercial Stability, Native C/GPU Engine Telemetry, .lumen Snapshot Vault & Sanitized Diagnostics UI."""
from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .crash_diagnostics import build_sanitized_diagnostic_bundle, record_editor_action
from .gpu_shader_compositor import benchmark_4k_multitrack_gpu_pipeline
from .i18n import tr
from .native_media_graph import native_graph_status, trim_global_native_graph
from .project_contract import ProjectSnapshotVault, save_project_with_contract
from .session_watchdog import get_session_watchdog
from .ui_style import apply_ui_layout_tokens


class StabilityDiagnosticsDialog(QDialog):
    """Unified 3-Tab Commercial Reliability, Native Media Graph & Read-Only Snapshot Hub."""

    def __init__(self, window, initial_tab: int = 0, prior_crash_notice: dict | None = None):
        super().__init__(window)
        self._window = window
        self._prior_crash_notice = prior_crash_notice
        self.setWindowTitle(tr('CutCat Commercial Stability, Native Engine & Snapshot Vault'))
        self.resize(880, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_native_engine_tab(), tr('Native C Graph & 4K GPU Engine'))
        self.tabs.addTab(self._build_snapshot_vault_tab(), tr('.lumen Read-Only Snapshot Vault'))
        self.tabs.addTab(self._build_watchdog_diag_tab(), tr('Session Watchdog & Crash Diagnostics'))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._refresh_native_engine()
        self._refresh_snapshots()
        self._refresh_watchdog()
        apply_ui_layout_tokens(self)

    # --- Tab 1: Native C Media Graph & Full-GPU 4K Shader Compositor ---
    def _build_native_engine_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        desc = QLabel(tr(
            'Resident C Native Media Graph (D3D11VA hardware decode + WGL_NV_DX_interop2 zero-copy VRAM texture binding) '
            'paired with the 6-stage OpenGL 3.3 Full-GPU Multi-Track Shader Compositor (Multi-Track Blend, SDF Masks, '
            'Transitions, 3D Camera + DoF, Portrait Beauty & RGBA Captions).'
        ))
        desc.setWordWrap(True)
        layout.addWidget(desc)

        self.native_info_box = QPlainTextEdit()
        self.native_info_box.setReadOnly(True)
        self.native_info_box.setMinimumHeight(210)
        self.native_info_box.setStyleSheet(
            'background:#0F121D; color:#CBD5F5; font-family:Consolas, monospace; '
            'border:1px solid #2A3046; border-radius:6px; padding:8px;'
        )
        layout.addWidget(self.native_info_box, 1)

        row = QHBoxLayout()
        self.btn_refresh_engine = QPushButton(tr('Refresh Engine Telemetry'))
        self.btn_refresh_engine.clicked.connect(self._refresh_native_engine)
        self.btn_bench_4k = QPushButton(tr('Run Live 4K 6-Stage GPU Compositor Benchmark'))
        self.btn_bench_4k.clicked.connect(self._run_4k_benchmark)
        self.btn_trim_pool = QPushButton(tr('Release Idle Native Decoder Slots'))
        self.btn_trim_pool.clicked.connect(self._trim_native_pool)
        row.addWidget(self.btn_refresh_engine)
        row.addWidget(self.btn_bench_4k)
        row.addWidget(self.btn_trim_pool)
        row.addStretch(1)
        layout.addLayout(row)
        return tab

    def _refresh_native_engine(self):
        st = native_graph_status()
        gpu_surface = getattr(getattr(self._window, 'video', None), '_gpu_surface', None)
        gl_ver = getattr(gpu_surface, 'gl_version', '') if gpu_surface is not None else ''
        gpu_on = bool(getattr(getattr(self._window, 'video', None), '_gpu_surface_enabled', False))
        lines = [
            f"Native C Media Graph DLL : {'ACTIVE (cutcat_native_graph.dll)' if st.get('available') else 'FALLBACK (Python/FFmpeg)'}",
            f"Hardware Decode (D3D11VA): {'ENABLED' if st.get('hw_enabled') else 'SOFTWARE'}",
            f"Zero-Copy WGL Interop2   : {'READY' if st.get('interop_ready') else 'STANDBY (initializes on GL draw)'}",
            f"Monitor GPU Direct Mode  : {'ON' if gpu_on else 'OFF'} {('(' + gl_ver + ')') if gl_ver else ''}",
            f"Open Resident Streams    : {st.get('open_streams', 0)} / 8 (LRU evictions: {st.get('evictions', 0)})",
            f"Frames Decoded / HW / ZC : {st.get('frames_decoded', 0)} total · {st.get('hw_frames_decoded', 0)} HW · {st.get('zerocopy_binds', 0)} zero-copy binds",
            f"CPU Fallback Downloads   : {st.get('cpu_fallbacks', 0)}",
            f"Bounded Ring-Buffer RAM  : {st.get('active_mb', 0.0):.2f} MiB active / {st.get('peak_mb', 0.0):.2f} MiB peak (budget {st.get('budget_mb', 256.0):.0f} MiB)",
        ]
        self.native_info_box.setPlainText('\n'.join(lines))

    def _run_4k_benchmark(self):
        res = benchmark_4k_multitrack_gpu_pipeline(frames=24)
        if res.get('available'):
            msg = tr(
                '4K (3840x2160) 6-Stage Full-GPU Shader Compositor: {ms:.2f} ms/frame ({fps:.1f} fps).',
                ms=res['avg_ms'], fps=res['fps'],
            )
        else:
            msg = tr('OpenGL 3.3 GPU context is unavailable on this display adapter.')
        self.status_lbl.setText(msg)
        self._refresh_native_engine()

    def _trim_native_pool(self):
        trim_global_native_graph(aggressive=True)
        self._refresh_native_engine()
        self.status_lbl.setText(tr('Released all idle native decoder slots and reclaimed ring-buffer memory.'))

    # --- Tab 2: .lumen Read-Only Backup Snapshot Vault ---
    def _build_snapshot_vault_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        hint = QLabel(tr(
            'Every explicit save and schema upgrade archives an immutable OS read-only (.lumen.bak) snapshot with SHA-256 verification, '
            'preventing project corruption from crashes or accidental overwrites.'
        ))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.snap_table = QTableWidget(0, 5)
        self.snap_table.setHorizontalHeaderLabels([
            tr('Snapshot ID'), tr('Created (UTC)'), tr('Reason'), tr('Read-Only'), tr('SHA-256'),
        ])
        hdr = self.snap_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.snap_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.snap_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.snap_table.verticalHeader().setVisible(False)
        layout.addWidget(self.snap_table, 1)

        row = QHBoxLayout()
        self.btn_create_snap = QPushButton(tr('Create Immutable Milestone Snapshot'))
        self.btn_create_snap.clicked.connect(self._create_milestone_snapshot)
        self.btn_verify_snap = QPushButton(tr('Verify Selected SHA-256'))
        self.btn_verify_snap.clicked.connect(self._verify_selected_snapshot)
        self.btn_restore_snap = QPushButton(tr('Rollback to Selected Snapshot'))
        self.btn_restore_snap.clicked.connect(self._restore_selected_snapshot)
        row.addWidget(self.btn_create_snap)
        row.addWidget(self.btn_verify_snap)
        row.addWidget(self.btn_restore_snap)
        row.addStretch(1)
        layout.addLayout(row)
        return tab

    def _current_vault(self) -> ProjectSnapshotVault | None:
        p = getattr(self._window, 'project_path', None) or getattr(self._window, 'path', None)
        if not p:
            return None
        return ProjectSnapshotVault(Path(p))

    def _refresh_snapshots(self):
        vault = self._current_vault()
        if vault is None:
            self.snap_table.setRowCount(0)
            self.status_lbl.setText(tr('Save the current project (.lumen) first to enable its Read-Only Snapshot Vault.'))
            return
        snaps = vault.list_snapshots()
        self.snap_table.setRowCount(len(snaps))
        for r, s in enumerate(snaps):
            self.snap_table.setItem(r, 0, QTableWidgetItem(s.snapshot_id))
            self.snap_table.setItem(r, 1, QTableWidgetItem(s.created_utc))
            self.snap_table.setItem(r, 2, QTableWidgetItem(s.reason))
            self.snap_table.setItem(r, 3, QTableWidgetItem(tr('Locked (RO)') if s.read_only else tr('Writable')))
            self.snap_table.setItem(r, 4, QTableWidgetItem(s.sha256[:24] + '…'))

    def _selected_snapshot_id(self) -> str | None:
        row = self.snap_table.currentRow()
        if row < 0:
            return None
        item = self.snap_table.item(row, 0)
        return item.text() if item is not None else None

    def _create_milestone_snapshot(self):
        p = getattr(self._window, 'project_path', None) or getattr(self._window, 'path', None)
        if not p:
            self.status_lbl.setText(tr('Save the project to disk first before creating a milestone snapshot.'))
            return
        _sha, snap = save_project_with_contract(self._window.project, Path(p), reason='manual_milestone')
        record_editor_action('snapshot_milestone', snap.snapshot_id if snap else '')
        self._refresh_snapshots()
        if snap is not None:
            self.status_lbl.setText(tr('Created immutable read-only snapshot {sid}.', sid=snap.snapshot_id))

    def _verify_selected_snapshot(self):
        vault = self._current_vault()
        sid = self._selected_snapshot_id()
        if vault is None or not sid:
            self.status_lbl.setText(tr('Select a snapshot row first.'))
            return
        ok, msg = vault.verify_snapshot(sid)
        self.status_lbl.setText(msg)

    def _restore_selected_snapshot(self):
        vault = self._current_vault()
        sid = self._selected_snapshot_id()
        if vault is None or not sid:
            self.status_lbl.setText(tr('Select a snapshot row first.'))
            return
        ans = QMessageBox.question(
            self, tr('Rollback to Selected Snapshot'),
            tr('Verify SHA-256 and restore snapshot {sid}? Current project state will also be backed up automatically.', sid=sid),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        dest, _sha = vault.restore_snapshot(sid)
        if hasattr(self._window, 'open_project_path'):
            self._window.open_project_path(str(dest), confirm_discard=False)
        self._refresh_snapshots()
        self.status_lbl.setText(tr('Restored verified read-only snapshot {sid}.', sid=sid))

    # --- Tab 3: 4-8h Long-Session Memory Watchdog & Sanitized Crash Diagnostics ---
    def _build_watchdog_diag_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        notice = QLabel(tr(
            'Continuous 4-8 hour session memory watchdog (automatic cache trim + cyclic GC) and strictly privacy-scrubbed '
            'crash diagnostic packager. API keys, tokens, OS usernames, and emails are always redacted. Zero automatic uploads.'
        ))
        notice.setWordWrap(True)
        layout.addWidget(notice)

        self.diag_preview = QPlainTextEdit()
        self.diag_preview.setReadOnly(True)
        self.diag_preview.setStyleSheet(
            'background:#0F121D; color:#A7F3D0; font-family:Consolas, monospace; '
            'border:1px solid #2A3046; border-radius:6px; padding:8px;'
        )
        layout.addWidget(self.diag_preview, 1)

        row = QHBoxLayout()
        self.btn_hygiene = QPushButton(tr('Run Memory Hygiene & Cache Reclaim Now'))
        self.btn_hygiene.clicked.connect(self._run_hygiene_now)
        self.btn_export_diag = QPushButton(tr('Export Sanitized Diagnostic Bundle (.zip)…'))
        self.btn_export_diag.clicked.connect(self._export_sanitized_bundle)
        row.addWidget(self.btn_hygiene)
        row.addWidget(self.btn_export_diag)
        row.addStretch(1)
        layout.addLayout(row)
        return tab

    def _refresh_watchdog(self):
        wd = get_session_watchdog()
        s = wd.summary()
        lines = [
            f"Session Uptime        : {s['uptime_sec']:.1f} s",
            f"Baseline RSS          : {s['baseline_rss_mb']:.2f} MiB",
            f"Current RSS           : {s['current_rss_mb']:.2f} MiB (delta {s['rss_delta_mb']:+.2f} MiB)",
            f"Peak Working Set RSS  : {s['peak_rss_mb']:.2f} MiB",
            f"Private Commit Memory : {s['private_mb']:.2f} MiB",
            f"Live Python Objects   : {s['gc_objects']:,}",
            f"Hygiene Reclaim Runs  : {s['hygiene_runs']}",
            f"Status                : {s['warning'] or 'HEALTHY (flat bounded memory)'}",
        ]
        if self._prior_crash_notice:
            lines.append('')
            lines.append('--- Prior Abnormal Exit Diagnostic Package Ready for Review ---')
            lines.append(f"Bundle: {self._prior_crash_notice.get('bundle_path')}")
            lines.append(f"SHA-256: {self._prior_crash_notice.get('sha256')}")
            lines.append(str(self._prior_crash_notice.get('summary_preview', ''))[:1200])
        self.diag_preview.setPlainText('\n'.join(lines))

    def _run_hygiene_now(self):
        rep = get_session_watchdog().run_hygiene(aggressive=True)
        self._refresh_watchdog()
        self.status_lbl.setText(tr(
            'Memory hygiene reclaimed {n} cyclic objects (RSS now {rss:.1f} MiB).',
            n=rep['gc_collected'], rss=rep['memory_after']['rss_mb'],
        ))

    def _export_sanitized_bundle(self):
        folder = QFileDialog.getExistingDirectory(self, tr('Choose Folder for Sanitized Diagnostic Bundle'))
        if not folder:
            return
        receipt = build_sanitized_diagnostic_bundle(
            incident_kind='user_requested',
            extra={'watchdog': get_session_watchdog().summary()},
            output_dir=Path(folder),
        )
        self.diag_preview.setPlainText(
            f"Exported: {receipt.bundle_path}\nSHA-256: {receipt.sha256}\nSize: {receipt.size_bytes} bytes\n\n"
            + receipt.summary_preview
        )
        self.status_lbl.setText(tr('Exported sanitized diagnostic bundle ({kb:.1f} KB).', kb=receipt.size_bytes / 1024.0))


def open_stability_diagnostics_dialog(window, initial_tab: int = 0, prior_crash_notice: dict | None = None) -> None:
    dlg = StabilityDiagnosticsDialog(window, initial_tab=initial_tab, prior_crash_notice=prior_crash_notice)
    dlg.exec()
