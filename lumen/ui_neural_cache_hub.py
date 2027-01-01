"""Unified Smart Background Render Cache Manager & DirectML / ONNX Neural Acceleration Hub."""
from __future__ import annotations

import os
from pathlib import Path
import threading

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .gpu_realtime_engine import OpenGLShaderProbe, benchmark_gpu_realtime_1080p
from .i18n import tr
from .neural_model_downloader import (
    NEURAL_DOWNLOAD_CATALOG, download_and_verify_neural_model,
)
from .neural_onnx_bridge import (
    DEFAULT_NEURAL_MODEL_DIR, NEURAL_MODEL_SLOTS, detect_onnx_runtime_status,
    discover_neural_models, import_neural_model, run_neural_hardware_benchmark,
)
from .smart_render_cache import (
    CACHE_STATE_CACHED, CACHE_STATE_CLEAN, CACHE_STATE_COLORS,
    CACHE_STATE_NEEDS, CACHE_STATE_RENDERING, SmartRenderCacheManager,
)
from .ui_style import apply_ui_layout_tokens


_SLOT_TO_CATALOG = {
    'frame_interp': 'rife',
    'object_remove': 'lama',
    'super_res': 'realesrgan',
    'voice_denoise': 'rnnoise',
}
_CATALOG_BY_ID = {spec.slot_id: spec for spec in NEURAL_DOWNLOAD_CATALOG}


class _NeuralModelDownloadWorker(QThread):
    progressed = Signal(int, int)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self._spec = spec
        self.cancel_event = threading.Event()

    def run(self):
        try:
            res = download_and_verify_neural_model(
                self._spec.url,
                self._spec.filename,
                expected_sha256=self._spec.sha256,
                cancel=self.cancel_event,
                progress=lambda got, tot: self.progressed.emit(int(got), int(tot)),
            )
            self.completed.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class NeuralCacheHubDialog(QDialog):
    """2-Tab Studio Hub: Smart Background Render Cache & Optional DirectML/ONNX Neural GPU Bridge."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._controller = getattr(window, 'smart_cache_controller', None)
        self._manager: SmartRenderCacheManager = (
            self._controller.manager if self._controller is not None else SmartRenderCacheManager()
        )
        self._dl_worker: _NeuralModelDownloadWorker | None = None

        self.setWindowTitle(tr('Smart Render Cache & DirectML / ONNX Neural Acceleration Hub'))
        self.resize(840, 620)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_cache_tab(), tr('Smart Background Render Cache'))
        self.tabs.addTab(self._build_neural_tab(), tr('DirectML / ONNX Neural Acceleration'))
        self.tabs.setCurrentIndex(max(0, min(1, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        if self._controller is not None:
            self._controller.spans_changed.connect(self._refresh_cache_table)

        self._refresh_cache_table()
        self._refresh_neural_panel()
        apply_ui_layout_tokens(self)

    def closeEvent(self, event):
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.cancel_event.set()
            self._dl_worker.wait(500)
        if self._controller is not None:
            try:
                self._controller.spans_changed.disconnect(self._refresh_cache_table)
            except (RuntimeError, TypeError):
                pass
        super().closeEvent(event)

    # --- Tab 1: Smart Background Render Cache ---
    def _build_cache_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        banner = QFrame()
        banner.setObjectName('hubBannerCard')
        banner.setStyleSheet('QFrame#hubBannerCard { background: #141724; border: 1px solid #282E44; border-radius: 7px; }')
        bv = QVBoxLayout(banner)
        bv.setContentsMargins(10, 8, 10, 8)
        bv.setSpacing(5)

        legend = QLabel(tr(
            'Timeline Render Bar Legend:  Red = Heavy FX needs pre-render  ·  Amber = Rendering in background  ·  Blue = Cached & fingerprint-matched (editing a clip invalidates only that clip).'
        ))
        legend.setWordWrap(True)
        legend.setStyleSheet('color: #D4DAEE; font-size: 8.5pt;')
        bv.addWidget(legend)

        toggles = QHBoxLayout()
        self.chk_show_bar = QCheckBox(tr('Show Red / Blue Smart Render Bar on Timeline'))
        self.chk_show_bar.setChecked(bool(getattr(self._window.timeline, 'show_smart_render_bar', True)))
        self.chk_show_bar.toggled.connect(self._on_toggle_bar)

        self.chk_auto_idle = QCheckBox(tr('Auto Pre-Render Heavy Clips After 2s Idle'))
        self.chk_auto_idle.setChecked(bool(self._manager.auto_idle_render))
        self.chk_auto_idle.toggled.connect(self._on_toggle_auto_idle)
        toggles.addWidget(self.chk_show_bar)
        toggles.addWidget(self.chk_auto_idle)
        toggles.addStretch(1)
        bv.addLayout(toggles)

        self.cache_stats_lbl = QLabel('')
        self.cache_stats_lbl.setStyleSheet('color: #8E97B3; font-size: 8pt; font-family: Consolas, monospace;')
        bv.addWidget(self.cache_stats_lbl)
        layout.addWidget(banner)

        self.cache_table = QTableWidget(0, 5)
        self.cache_table.setHorizontalHeaderLabels([
            tr('Clip'), tr('Frames'), tr('Heavy FX Reason'), tr('Cache Status'), tr('Fingerprint'),
        ])
        self.cache_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.cache_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.cache_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.cache_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.cache_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.cache_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.cache_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.cache_table.verticalHeader().setVisible(False)
        layout.addWidget(self.cache_table, 1)

        actions = QHBoxLayout()
        self.btn_prerender_now = QPushButton(tr('Pre-Render All Red Clips Now'))
        self.btn_prerender_now.clicked.connect(self._prerender_now)
        self.btn_refresh_cache = QPushButton(tr('Refresh Status'))
        self.btn_refresh_cache.clicked.connect(self._refresh_cache_table)
        self.btn_enforce_quota = QPushButton(tr('Enforce LRU Disk Quota'))
        self.btn_enforce_quota.clicked.connect(self._enforce_disk_quota)
        self.btn_clear_cache = QPushButton(tr('Clear Disk Cache'))
        self.btn_clear_cache.clicked.connect(self._clear_disk_cache)
        actions.addWidget(self.btn_prerender_now)
        actions.addWidget(self.btn_refresh_cache)
        actions.addWidget(self.btn_enforce_quota)
        actions.addWidget(self.btn_clear_cache)
        actions.addStretch(1)
        layout.addLayout(actions)
        return tab

    def _on_toggle_bar(self, checked: bool):
        if hasattr(self._window, 'toggle_smart_render_cache'):
            self._window.toggle_smart_render_cache(checked)
        if hasattr(self._window, 'smart_cache_bar_action'):
            self._window.smart_cache_bar_action.blockSignals(True)
            self._window.smart_cache_bar_action.setChecked(checked)
            self._window.smart_cache_bar_action.blockSignals(False)
        self._refresh_cache_table()

    def _on_toggle_auto_idle(self, checked: bool):
        if self._controller is not None:
            self._controller.set_auto_idle(checked)
        else:
            self._manager.auto_idle_render = bool(checked)

    def _refresh_cache_table(self, *_):
        spans = self._manager.classify_project(self._window.project)
        stats = self._manager.cache_stats()
        n_red = sum(1 for s in spans if s.state == CACHE_STATE_NEEDS)
        n_amber = sum(1 for s in spans if s.state == CACHE_STATE_RENDERING)
        n_blue = sum(1 for s in spans if s.state == CACHE_STATE_CACHED)
        self.cache_stats_lbl.setText(tr(
            'Disk Cache: {files} file(s) · {mb:.2f} MB  |  Red: {red}  ·  Amber: {amber}  ·  Blue: {blue}  |  Folder: {folder}',
            files=stats['file_count'], mb=stats['total_mb'],
            red=n_red, amber=n_amber, blue=n_blue, folder=stats['cache_dir'],
        ))
        self.cache_table.setRowCount(len(spans))
        state_labels = {
            CACHE_STATE_CLEAN: tr('Clean (No Cache Needed)'),
            CACHE_STATE_NEEDS: tr('Red · Needs Cache'),
            CACHE_STATE_RENDERING: tr('Amber · Rendering…'),
            CACHE_STATE_CACHED: tr('Blue · Cached Ready'),
        }
        for row, sp in enumerate(spans):
            self.cache_table.setItem(row, 0, QTableWidgetItem(sp.clip_name))
            self.cache_table.setItem(row, 1, QTableWidgetItem(f'f{sp.start_frame}–f{sp.end_frame}'))
            self.cache_table.setItem(row, 2, QTableWidgetItem(sp.reason or '—'))
            st_item = QTableWidgetItem(state_labels.get(sp.state, sp.state))
            col_hex = CACHE_STATE_COLORS.get(sp.state)
            if col_hex:
                st_item.setForeground(QColor(col_hex))
            self.cache_table.setItem(row, 3, st_item)
            self.cache_table.setItem(row, 4, QTableWidgetItem(sp.fingerprint[:10] if sp.fingerprint else '—'))

    def _prerender_now(self):
        if self._controller is not None:
            started = self._controller.start_prerender_now(retry_failed=True)
            if started > 0:
                self.status_lbl.setText(tr('Started background smart cache render for {n} Red clip(s)…', n=started))
            else:
                self.status_lbl.setText(tr('All heavy timeline clips are already cached (Blue) or no heavy clips exist.'))
        self._refresh_cache_table()

    def _enforce_disk_quota(self):
        rep = self._manager.enforce_quota()
        if self._controller is not None:
            self._controller.refresh_spans()
        self._refresh_cache_table()
        quota_gb = getattr(self._manager, 'max_cache_bytes', 4 * 1024 ** 3) / (1024.0 ** 3)
        evicted = int(getattr(rep, 'evicted_files', 0))
        self.status_lbl.setText(tr(
            'LRU disk quota check complete ({gb:.1f} GB limit): evicted {n} stale segment(s).',
            gb=quota_gb, n=evicted,
        ))

    def _clear_disk_cache(self):
        if self._controller is not None:
            self._controller.cancel_active()
        removed = self._manager.clear_cache()
        if self._controller is not None:
            self._controller.refresh_spans()
        self._refresh_cache_table()
        self.status_lbl.setText(tr('Cleared {n} cached render segment(s) from disk.', n=removed))

    # --- Tab 2: DirectML / ONNX Neural Acceleration ---
    def _build_neural_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        hw_card = QFrame()
        hw_card.setObjectName('hubBannerCard')
        hw_card.setStyleSheet('QFrame#hubBannerCard { background: #141724; border: 1px solid #282E44; border-radius: 7px; }')
        hv = QVBoxLayout(hw_card)
        hv.setContentsMargins(10, 8, 10, 8)
        hv.setSpacing(4)
        self.runtime_title_lbl = QLabel('')
        self.runtime_title_lbl.setStyleSheet('color: #ECEAF8; font-weight: 700; font-size: 9.5pt;')
        self.runtime_detail_lbl = QLabel('')
        self.runtime_detail_lbl.setWordWrap(True)
        self.runtime_detail_lbl.setStyleSheet('color: #9DA7C4; font-size: 8.5pt;')
        slim_note = QLabel(tr(
            'Zero-bloat architecture: CutCat keeps its base installer slim with no bundled neural checkpoints. Import verified local .onnx / .rnnn models below to accelerate Super Slow-Motion, Object Removal, and Voice Isolation on DirectML / ONNX automatically.'
        ))
        slim_note.setWordWrap(True)
        slim_note.setStyleSheet('color: #7D87A6; font-size: 8pt;')
        hv.addWidget(self.runtime_title_lbl)
        hv.addWidget(self.runtime_detail_lbl)
        hv.addWidget(slim_note)
        layout.addWidget(hw_card)

        self.neural_table = QTableWidget(len(NEURAL_MODEL_SLOTS), 4)
        self.neural_table.setHorizontalHeaderLabels([
            tr('Acceleration Slot'), tr('Status & Model'), tr('SHA-256 Verification'), tr('Action'),
        ])
        self.neural_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.neural_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.neural_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.neural_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.neural_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.neural_table.verticalHeader().setVisible(False)
        self.neural_table.verticalHeader().setDefaultSectionSize(40)
        layout.addWidget(self.neural_table, 1)

        row_b = QHBoxLayout()
        btn_bench = QPushButton(tr('Run Live Hardware Benchmark'))
        btn_bench.clicked.connect(self._run_hardware_benchmark)
        btn_rescan = QPushButton(tr('Rescan Model Folder'))
        btn_rescan.clicked.connect(self._refresh_neural_panel)
        btn_open_dir = QPushButton(tr('Open Models Folder'))
        btn_open_dir.clicked.connect(self._open_models_dir)
        row_b.addWidget(btn_bench)
        row_b.addWidget(btn_rescan)
        row_b.addWidget(btn_open_dir)
        row_b.addStretch(1)
        layout.addLayout(row_b)

        self.bench_lbl = QLabel(tr('Click "Run Live Hardware Benchmark" to measure 1080p Live CST, Optical Flow & DirectML GPU latency.'))
        self.bench_lbl.setWordWrap(True)
        self.bench_lbl.setStyleSheet('color: #A7F3D0; font-family: Consolas, monospace; font-size: 8pt; padding: 4px 2px;')
        layout.addWidget(self.bench_lbl)
        return tab

    def _run_hardware_benchmark(self):
        self.bench_lbl.setText(tr('Running live 1080p CST / Optical Flow / ONNX benchmark…'))
        try:
            res = run_neural_hardware_benchmark()
            gpu_res = benchmark_gpu_realtime_1080p(frames=6)
            gl_probe = OpenGLShaderProbe.probe_glsl_shader_compilation()
            gpu_line = tr(
                'OpenGL {ver} GPU 1080p Grade+Tone: {ms:.2f} ms ({fps:.1f} fps · {backend})',
                ver=gl_probe.get('version') or 'N/A',
                ms=gpu_res['avg_ms'], fps=gpu_res['fps'], backend=gpu_res['backend'],
            )
            self.bench_lbl.setText(f'{res.summary_text}\n{gpu_line}')
            self.status_lbl.setText(tr('Hardware benchmark complete: 1080p Live CST {ms:.1f} ms ({fps:.1f} fps).', ms=res.lut_1080p_ms, fps=res.lut_1080p_fps))
        except Exception as exc:
            self.bench_lbl.setText(str(exc))

    def _refresh_neural_panel(self):
        rt = detect_onnx_runtime_status()
        if rt.available:
            self.runtime_title_lbl.setText(tr(
                'Active Neural Backend: {backend} (onnxruntime {ver})',
                backend=rt.backend_label, ver=rt.version,
            ))
            self.runtime_detail_lbl.setText(tr(
                'Detected Execution Providers: {providers}  ·  Models folder: {folder}',
                providers=', '.join(rt.providers), folder=str(DEFAULT_NEURAL_MODEL_DIR),
            ))
        else:
            self.runtime_title_lbl.setText(tr('Active Backend: Built-in CPU Engines (onnxruntime optional)'))
            self.runtime_detail_lbl.setText(tr(
                'Install onnxruntime-directml (Windows GPU) or onnxruntime to activate GPU neural models. Models folder: {folder}',
                folder=str(DEFAULT_NEURAL_MODEL_DIR),
            ))

        discovered = discover_neural_models()
        for row, (slot, title, _patterns, fallback) in enumerate(NEURAL_MODEL_SLOTS):
            self.neural_table.setItem(row, 0, QTableWidgetItem(tr(title)))
            rec = discovered.get(slot)
            if rec is not None:
                mb = rec.size_bytes / (1024.0 * 1024.0)
                st_item = QTableWidgetItem(tr('Ready · {name} ({mb:.1f} MB)', name=rec.name, mb=mb))
                st_item.setForeground(QColor('#34D399'))
                sha_item = QTableWidgetItem(rec.sha256[:16] + '…')
            else:
                st_item = QTableWidgetItem(tr('Fallback · {fb}', fb=tr(fallback)))
                st_item.setForeground(QColor('#9DA7C4'))
                sha_item = QTableWidgetItem('—')
            self.neural_table.setItem(row, 1, st_item)
            self.neural_table.setItem(row, 2, sha_item)

            act_box = QWidget()
            ah = QHBoxLayout(act_box)
            ah.setContentsMargins(2, 2, 2, 2)
            ah.setSpacing(4)
            btn = QPushButton(tr('Import Model…'))
            btn.clicked.connect(lambda _=False, s=slot: self._import_slot_model(s))
            ah.addWidget(btn)
            cat_id = _SLOT_TO_CATALOG.get(slot)
            spec = _CATALOG_BY_ID.get(cat_id) if cat_id else None
            if spec is not None:
                dl_btn = QPushButton(tr('Download ({mb:.0f} MB)', mb=spec.approx_mb))
                dl_btn.setToolTip(f'{spec.license_name} · {spec.url}')
                dl_btn.clicked.connect(lambda _=False, sp=spec: self._download_slot_model(sp))
                ah.addWidget(dl_btn)
            self.neural_table.setCellWidget(row, 3, act_box)

    def _download_slot_model(self, spec):
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self.status_lbl.setText(tr('A neural model download is already running.'))
            return
        self.status_lbl.setText(tr('Downloading {name} ({mb:.1f} MB) with SHA-256 verification…', name=spec.filename, mb=spec.approx_mb))
        worker = _NeuralModelDownloadWorker(spec, self)
        self._dl_worker = worker
        worker.progressed.connect(lambda got, tot: self.status_lbl.setText(
            tr('Downloading {name}: {mb:.1f} MB…', name=spec.filename, mb=got / (1024.0 * 1024.0))
        ))
        worker.completed.connect(self._on_download_complete)
        worker.failed.connect(self._on_download_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_download_complete(self, receipt: dict):
        self._dl_worker = None
        self._refresh_neural_panel()
        self.status_lbl.setText(tr(
            'Downloaded & SHA-256 verified model "{path}" ({sha}…).',
            path=Path(receipt.get('path', '')).name, sha=str(receipt.get('sha256', ''))[:16],
        ))

    def _on_download_failed(self, err: str):
        self._dl_worker = None
        self.status_lbl.setText(tr('Model download did not complete: {err}', err=err))

    def _import_slot_model(self, slot: str):
        flt = tr('Neural Voice Models (*.rnnn *.onnx)') if slot == 'voice_denoise' else tr('ONNX Neural Models (*.onnx)')
        path, _ = QFileDialog.getOpenFileName(self, tr('Import Local Neural Model'), '', flt)
        if not path:
            return
        try:
            rec = import_neural_model(path, slot)
            self._refresh_neural_panel()
            self.status_lbl.setText(tr(
                'Imported verified model "{name}" (SHA-256: {sha}…).',
                name=rec.name, sha=rec.sha256[:16],
            ))
        except Exception as exc:
            QMessageBox.warning(self, tr('Import Local Neural Model'), str(exc))

    def _open_models_dir(self):
        DEFAULT_NEURAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == 'nt':
            try:
                os.startfile(str(DEFAULT_NEURAL_MODEL_DIR))  # type: ignore[attr-defined]
                return
            except OSError:
                pass
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(DEFAULT_NEURAL_MODEL_DIR)))


def open_neural_cache_hub_dialog(window, initial_tab: int = 0) -> None:
    dlg = NeuralCacheHubDialog(window, initial_tab=initial_tab)
    dlg.exec()
