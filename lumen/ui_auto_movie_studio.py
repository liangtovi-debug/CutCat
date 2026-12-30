"""P0-2 Interactive Previewable & Editable Beauty / Atmosphere Auto-Edit Studio Dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
)

from .auto_movie_pipeline import (
    AUTO_MOVIE_ASPECTS, AUTO_MOVIE_MOODS, AutoMovieConfig, AutoMoviePlan,
    apply_auto_movie_plan, build_auto_movie_plan,
)
from .i18n import tr
from .ui_style import apply_ui_layout_tokens


class AutoMovieStudioDialog(QDialog):
    """Closed-loop Beauty/Atmosphere One-Click Auto-Edit planner: analyze -> preview/edit plan -> apply (1 Undo)."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.plan: AutoMoviePlan | None = None

        self.setWindowTitle(tr('Beauty & Atmosphere Auto-Edit Studio'))
        self.resize(900, 680)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        intro = QLabel(tr(
            'Offline-first portrait & atmosphere auto-editing: analyzes sharpness, face framing, natural motion & beats, '
            'lets you inspect and edit the shot plan before applying, keeps original identity intact, and defaults to zero voiceover.'
        ))
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        r1 = QHBoxLayout()
        self.mood_combo = QComboBox()
        for mk, ml, *_ in AUTO_MOVIE_MOODS:
            self.mood_combo.addItem(tr(ml), mk)
        self.aspect_combo = QComboBox()
        for ak, al, _, _ in AUTO_MOVIE_ASPECTS:
            self.aspect_combo.addItem(tr(al), ak)
        self.dur_spin = QDoubleSpinBox()
        self.dur_spin.setRange(0.0, 300.0)
        self.dur_spin.setSingleStep(5.0)
        self.dur_spin.setSpecialValueText(tr('Auto'))
        self.dur_spin.setSuffix(' s')
        r1.addWidget(QLabel(tr('Mood'))); r1.addWidget(self.mood_combo, 1)
        r1.addWidget(QLabel(tr('Aspect'))); r1.addWidget(self.aspect_combo, 1)
        r1.addWidget(QLabel(tr('Target Length'))); r1.addWidget(self.dur_spin)
        form.addRow(tr('Creative Direction'), r1)

        r2 = QHBoxLayout()
        self.music_combo = QComboBox()
        self.music_combo.addItem(tr('Auto-pick audio track (optional)'), '')
        for m in window.project.media:
            if m.has_audio and Path(m.path).is_file():
                self.music_combo.addItem(m.name, m.id)
        self.beat_check = QCheckBox(tr('Sync cuts to beats')); self.beat_check.setChecked(True)
        self.grade_check = QCheckBox(tr('Subtle mood grade')); self.grade_check.setChecked(True)
        self.replace_check = QCheckBox(tr('Replace prior auto-edit')); self.replace_check.setChecked(True)
        r2.addWidget(self.music_combo, 1)
        r2.addWidget(self.beat_check); r2.addWidget(self.grade_check); r2.addWidget(self.replace_check)
        form.addRow(tr('Music & Options'), r2)
        root.addLayout(form)

        gen_row = QHBoxLayout()
        self.btn_analyze = QPushButton(tr('1. Analyze Footage & Build Editable Plan'))
        self.btn_analyze.clicked.connect(self._generate_plan)
        self.btn_up = QPushButton(tr('Move Up')); self.btn_up.clicked.connect(lambda: self._move_row(-1))
        self.btn_down = QPushButton(tr('Move Down')); self.btn_down.clicked.connect(lambda: self._move_row(1))
        gen_row.addWidget(self.btn_analyze, 1)
        gen_row.addWidget(self.btn_up); gen_row.addWidget(self.btn_down)
        root.addLayout(gen_row)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            tr('Use'), tr('Source Clip'), tr('In / Dur (s)'), tr('Scale'), tr('Score'), tr('Edit Rationale'),
        ])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_toggled)
        root.addWidget(self.table, 1)

        self.report_box = QTextEdit()
        self.report_box.setReadOnly(True)
        self.report_box.setMaximumHeight(120)
        self.report_box.setPlaceholderText(tr('Click "Analyze Footage & Build Editable Plan" to preview shots before editing the timeline.'))
        root.addWidget(self.report_box)

        act_row = QHBoxLayout()
        self.btn_apply = QPushButton(tr('2. Apply Plan to Timeline (1 Undo)'))
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_plan)
        self.btn_publish = QPushButton(tr('3. Open Multi-Platform Publish Kit…'))
        self.btn_publish.clicked.connect(self._open_publish_kit)
        act_row.addWidget(self.btn_apply, 2)
        act_row.addWidget(self.btn_publish, 1)
        root.addLayout(act_row)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)
        apply_ui_layout_tokens(self)

    def _build_config(self) -> AutoMovieConfig:
        mood = str(self.mood_combo.currentData() or 'sweet')
        return AutoMovieConfig(
            mood=mood,
            target_aspect=str(self.aspect_combo.currentData() or 'keep'),
            target_duration_sec=float(self.dur_spin.value()),
            music_media_id=str(self.music_combo.currentData() or ''),
            sync_to_beats=self.beat_check.isChecked(),
            apply_mood_grade=self.grade_check.isChecked(),
            generate_voiceover=False,
            preserve_identity=True,
            emotional_confirmed=(mood == 'emotional'),
            replace_previous_auto_edit=self.replace_check.isChecked(),
        )

    def _generate_plan(self):
        cfg = self._build_config()
        try:
            self.plan = build_auto_movie_plan(self._window.project, cfg)
        except Exception as exc:
            QMessageBox.information(self, tr('Beauty & Atmosphere Auto-Edit Studio'), str(exc))
            return
        self._populate_table()
        self.btn_apply.setEnabled(bool(self.plan.enabled_shots))
        self.status_lbl.setText(tr(
            'Plan ready: {n} shots · {sec:.1f}s total. Inspect, toggle or reorder before applying.',
            n=len(self.plan.enabled_shots), sec=self.plan.total_seconds,
        ))

    def _populate_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        if self.plan is None:
            self.table.blockSignals(False)
            return
        fps = max(1.0, float(self.plan.fps_num) / max(1.0, float(self.plan.fps_den)))
        for row, s in enumerate(self.plan.shots):
            self.table.insertRow(row)
            chk = QTableWidgetItem('')
            chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if s.enabled else Qt.CheckState.Unchecked)
            self.table.setItem(row, 0, chk)
            self.table.setItem(row, 1, QTableWidgetItem(s.media_name))
            self.table.setItem(row, 2, QTableWidgetItem(f'{s.source_in_frame / fps:.1f}s / {s.duration_frames / fps:.1f}s'))
            self.table.setItem(row, 3, QTableWidgetItem(s.shot_scale))
            self.table.setItem(row, 4, QTableWidgetItem(f'{s.beauty_score:.2f}'))
            self.table.setItem(row, 5, QTableWidgetItem(s.rationale))
        self.table.blockSignals(False)
        self.report_box.setPlainText(self.plan.to_markdown_report())

    def _on_item_toggled(self, item: QTableWidgetItem):
        if self.plan is None or item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self.plan.shots):
            self.plan.shots[row].enabled = (item.checkState() == Qt.CheckState.Checked)
            self.btn_apply.setEnabled(bool(self.plan.enabled_shots))
            self.report_box.setPlainText(self.plan.to_markdown_report())

    def _move_row(self, delta: int):
        if self.plan is None:
            return
        row = self.table.currentRow()
        target = row + delta
        if 0 <= row < len(self.plan.shots) and 0 <= target < len(self.plan.shots):
            self.plan.shots[row], self.plan.shots[target] = self.plan.shots[target], self.plan.shots[row]
            self._populate_table()
            self.table.setCurrentCell(target, 1)

    def _apply_plan(self):
        if self.plan is None:
            return
        try:
            created = self._window.edit(lambda: apply_auto_movie_plan(self._window.editor, self.plan))
            n = len(created) if isinstance(created, list) else len(self.plan.enabled_shots)
            self.status_lbl.setText(tr('Applied Auto-Edit plan ({n} timeline clips, 1 Undo). Timeline remains fully editable.', n=n))
        except Exception as exc:
            QMessageBox.warning(self, tr('Beauty & Atmosphere Auto-Edit Studio'), str(exc))

    def _open_publish_kit(self):
        if hasattr(self._window, 'open_publish_kit_dialog'):
            self._window.open_publish_kit_dialog()


def open_auto_movie_studio_dialog(window) -> None:
    dlg = AutoMovieStudioDialog(window)
    dlg.exec()
