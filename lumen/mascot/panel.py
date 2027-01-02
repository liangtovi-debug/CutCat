"""Top-Right AI Workspace 3-Layer Mascot Panel (CutCat_AI_3D_DevDoc_Alang.md §4 & §6.4-6.5).

Three-layer architecture faithful to Alan's Design Sheet v2 UI Mockup:
  Layer 1 — Character Zone: Deep-purple studio header (`AI 工作区 · 智能助手`), transparent
            3D purple kitten (`MascotWidget`), live status headline & subtitle.
  Layer 2 — 5-Stage Pipeline Strip: 分析媒体 / 智能粗剪 / 美颜调色 / 配乐 / 导出
            (completed check badge, active lavender progress bar + pause button, waiting label).
  Layer 3 — Expandable Task Card: toggled by clicking the kitten; displays task title,
            overall progress, elapsed time + 120s stall warning, Pause/Resume, View Details
            (with honest error diagnostics & error acknowledgement), Hide Character, and
            persisted Reduced-Motion / Animation-Off settings.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..i18n import get_locale, tr
from .asset_loader import MascotAssetLoader
from .bridge import global_mascot_bus
from .state_machine import MASCOT_STAGES, MascotEvent, MascotStateMachine
from .widget import MascotWidget

_LOGGER = logging.getLogger(__name__)

_KEY_VISIBLE = 'mascot/visible'
_KEY_REDUCED = 'mascot/reducedMotion'
_KEY_ANIM = 'mascot/animationEnabled'

_STAGE_LABELS: dict[str, tuple[str, str, str]] = {
    'analyzing':    ('🔍', 'Analyze Media', '分析媒体'),
    'rough_cut':    ('✂',  'Smart Rough Cut', '智能粗剪'),
    'beauty_color': ('✨', 'Beauty & Color', '美颜调色'),
    'music':        ('🎵', 'Music & Audio', '配乐'),
    'exporting':    ('🚀', 'Export', '导出'),
}


def _is_zh() -> bool:
    return str(get_locale() or '').lower().startswith('zh')


def _read_bool_setting(settings, key: str, default: bool) -> bool:
    if settings is None:
        return default
    raw = settings.value(key, default)
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() not in ('0', 'false', 'no', 'off')


class _StageRow(QFrame):
    """Single row in the 5-stage AI workflow status list."""

    pause_clicked = Signal()

    def __init__(self, stage_key: str, parent=None):
        super().__init__(parent)
        self.stage_key = stage_key
        self.setObjectName(f'mascotStageRow_{stage_key}')
        self.setStyleSheet(
            'QFrame { background: rgba(43, 27, 94, 0.45); border: 1px solid rgba(139, 124, 255, 0.22); '
            'border-radius: 7px; }'
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 5, 8, 5)
        row.setSpacing(6)

        icon, en, zh = _STAGE_LABELS[stage_key]
        self._title = QLabel(f'{icon}  {zh if _is_zh() else tr(en)}')
        self._title.setStyleSheet('color: #E6E0FA; font-size: 9pt; font-weight: 600; background: transparent; border: none;')
        row.addWidget(self._title, 0)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(6)
        self._bar.setStyleSheet(
            'QProgressBar { background: rgba(20, 14, 42, 0.85); border: none; border-radius: 3px; }'
            'QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #8B7CFF, stop:1 #C9B8FF); border-radius: 3px; }'
        )
        row.addWidget(self._bar, 1)

        self._status = QLabel('等待中' if _is_zh() else tr('Waiting'))
        self._status.setStyleSheet('color: #9C92C4; font-size: 8.5pt; background: transparent; border: none;')
        self._status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._status.setMinimumWidth(42)
        row.addWidget(self._status, 0)

        self._pause_btn = QPushButton('⏸')
        self._pause_btn.setFixedSize(22, 22)
        self._pause_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pause_btn.setStyleSheet(
            'QPushButton { background: rgba(139, 124, 255, 0.28); color: #F5F1FF; border: 1px solid #8B7CFF; '
            'border-radius: 11px; font-size: 8.5pt; padding: 0px; }'
            'QPushButton:hover { background: rgba(139, 124, 255, 0.55); }'
        )
        self._pause_btn.hide()
        self._pause_btn.clicked.connect(self.pause_clicked.emit)
        row.addWidget(self._pause_btn, 0)

    def update_status(self, status: str, progress: float) -> None:
        pct = max(0, min(100, int(round(progress * 100))))
        if status == 'done':
            self._bar.setValue(100)
            self._bar.show()
            self._status.setText('✓')
            self._status.setStyleSheet(
                'color: #5CF2C8; font-size: 10pt; font-weight: 700; background: transparent; border: none;'
            )
            self._pause_btn.hide()
        elif status == 'active':
            self._bar.setValue(max(4, pct))
            self._bar.show()
            self._status.setText(f'{pct}%')
            self._status.setStyleSheet(
                'color: #E6C8F5; font-size: 8.5pt; font-weight: 700; background: transparent; border: none;'
            )
            self._pause_btn.setText('⏸')
            self._pause_btn.show()
        elif status == 'paused':
            self._bar.setValue(pct)
            self._bar.show()
            self._status.setText('已暂停' if _is_zh() else tr('Paused'))
            self._status.setStyleSheet('color: #F5C36A; font-size: 8.5pt; background: transparent; border: none;')
            self._pause_btn.setText('▶')
            self._pause_btn.show()
        elif status == 'error':
            self._bar.setValue(pct)
            self._bar.show()
            self._status.setText('失败' if _is_zh() else tr('Error'))
            self._status.setStyleSheet('color: #FF6B8B; font-size: 8.5pt; font-weight: 700; background: transparent; border: none;')
            self._pause_btn.hide()
        else:
            self._bar.setValue(0)
            self._bar.hide()
            self._status.setText('等待中' if _is_zh() else tr('Waiting'))
            self._status.setStyleSheet('color: #887EB2; font-size: 8.5pt; background: transparent; border: none;')
            self._pause_btn.hide()


class MascotWorkspacePanel(QFrame):
    """3-Layer AI Workspace Mascot Panel (Alan's Design Doc §4)."""

    pause_requested = Signal()
    resume_requested = Signal()

    def __init__(self, window=None, *, asset_root=None, parent=None):
        super().__init__(parent)
        self._window = window
        self.setObjectName('mascotWorkspacePanel')
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            'QFrame#mascotWorkspacePanel { '
            'background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #2B1B5E, stop:1 #16102E); '
            'border: 1px solid rgba(139, 124, 255, 0.35); border-radius: 12px; }'
        )

        self.machine = MascotStateMachine(stall_timeout_sec=120.0)
        self.loader = MascotAssetLoader(asset_root=asset_root)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(6)

        # Header row: AI 工作区 · 智能助手 + Settings gear
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        title_lbl = QLabel('AI 工作区' if _is_zh() else tr('AI Workspace'))
        title_lbl.setStyleSheet('color: #F4F0FF; font-size: 10pt; font-weight: 700; background: transparent; border: none;')
        hdr.addWidget(title_lbl)
        hdr.addStretch()

        badge = QLabel('● 智能助手' if _is_zh() else tr('● Assistant'))
        badge.setStyleSheet(
            'color: #C9B8FF; background: rgba(139, 124, 255, 0.22); border: 1px solid rgba(201, 184, 255, 0.32); '
            'border-radius: 9px; padding: 2px 8px; font-size: 8pt; font-weight: 600;'
        )
        hdr.addWidget(badge)

        self._menu_btn = QPushButton('⚙')
        self._menu_btn.setFixedSize(24, 22)
        self._menu_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._menu_btn.setToolTip('吉祥物设置' if _is_zh() else tr('Mascot settings'))
        self._menu_btn.setStyleSheet(
            'QPushButton { background: transparent; color: #C9B8FF; border: none; font-size: 10pt; }'
            'QPushButton:hover { color: #FFFFFF; }'
        )
        self._menu_btn.clicked.connect(self._open_settings_menu)
        hdr.addWidget(self._menu_btn)
        root.addLayout(hdr)

        # Layer 1: Character Zone (left status headline + right/center 3D kitten)
        hero = QHBoxLayout()
        hero.setContentsMargins(2, 0, 2, 0)
        hero.setSpacing(6)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 6, 0, 6)
        text_col.setSpacing(4)
        self.headline_label = QLabel('随时为您智能剪辑' if _is_zh() else tr('Ready to assist'))
        self.headline_label.setWordWrap(True)
        self.headline_label.setStyleSheet('color: #FFFFFF; font-size: 9.8pt; font-weight: 700; background: transparent; border: none;')
        self.subtitle_label = QLabel('点击小猫展开/收起任务详情' if _is_zh() else tr('Click kitten to toggle task card'))
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setStyleSheet('color: #B6A9DF; font-size: 8.2pt; background: transparent; border: none;')
        text_col.addStretch()
        text_col.addWidget(self.headline_label)
        text_col.addWidget(self.subtitle_label)
        text_col.addStretch()
        hero.addLayout(text_col, 1)

        self.mascot_widget = MascotWidget(self.loader, logical_size=96, parent=self)
        self.mascot_widget.setMinimumSize(88, 88)
        self.mascot_widget.setMaximumSize(128, 128)
        self.mascot_widget.clicked.connect(self.toggle_task_card)
        self.mascot_widget.enter_animation_finished.connect(self._on_enter_finished)
        hero.addWidget(self.mascot_widget, 0, Qt.AlignmentFlag.AlignCenter)
        root.addLayout(hero)

        # Layer 2: 5-Stage Pipeline Status List (auto-expands during active AI jobs or kitten click; compact in idle!)
        self._stages_box = QWidget()
        stages_v = QVBoxLayout(self._stages_box)
        stages_v.setContentsMargins(0, 0, 0, 0)
        stages_v.setSpacing(4)
        self._stage_rows: dict[str, _StageRow] = {}
        for st in MASCOT_STAGES:
            sr = _StageRow(st, self._stages_box)
            sr.pause_clicked.connect(self._on_pause_toggle)
            stages_v.addWidget(sr)
            self._stage_rows[st] = sr
        self._stages_box.hide()
        root.addWidget(self._stages_box)

        # Layer 3: Expandable Task Card (toggled by clicking the kitten)
        self.task_card = QFrame()
        self.task_card.setObjectName('mascotTaskCard')
        self.task_card.setStyleSheet(
            'QFrame#mascotTaskCard { background: rgba(18, 12, 38, 0.78); '
            'border: 1px solid rgba(139, 124, 255, 0.30); border-radius: 8px; }'
        )
        tc = QVBoxLayout(self.task_card)
        tc.setContentsMargins(8, 6, 8, 6)
        tc.setSpacing(5)

        tc_top = QHBoxLayout()
        tc_top.setContentsMargins(0, 0, 0, 0)
        self._card_title = QLabel('当前无运行中的 AI 任务' if _is_zh() else tr('No active AI task'))
        self._card_title.setStyleSheet('color: #EFEAFF; font-size: 8.6pt; font-weight: 600; background: transparent; border: none;')
        self._card_elapsed = QLabel('')
        self._card_elapsed.setStyleSheet('color: #9C92C4; font-size: 8pt; background: transparent; border: none;')
        tc_top.addWidget(self._card_title, 1)
        tc_top.addWidget(self._card_elapsed, 0)
        tc.addLayout(tc_top)

        self._card_bar = QProgressBar()
        self._card_bar.setRange(0, 100)
        self._card_bar.setValue(0)
        self._card_bar.setFixedHeight(6)
        self._card_bar.setTextVisible(False)
        self._card_bar.setStyleSheet(
            'QProgressBar { background: #140F28; border: none; border-radius: 3px; }'
            'QProgressBar::chunk { background: #8B7CFF; border-radius: 3px; }'
        )
        tc.addWidget(self._card_bar)

        self._card_msg = QLabel('')
        self._card_msg.setWordWrap(True)
        self._card_msg.setStyleSheet('color: #C9B8FF; font-size: 8.2pt; background: transparent; border: none;')
        tc.addWidget(self._card_msg)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)
        self._btn_pause = QPushButton('暂停' if _is_zh() else tr('Pause'))
        self._btn_details = QPushButton('查看详情' if _is_zh() else tr('Details'))
        self._btn_hide = QPushButton('隐藏角色' if _is_zh() else tr('Hide'))
        for b in (self._btn_pause, self._btn_details, self._btn_hide):
            b.setObjectName('soundCatChip')
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_row.addWidget(b, 1)
        self._btn_pause.clicked.connect(self._on_pause_toggle)
        self._btn_details.clicked.connect(self.open_details_dialog)
        self._btn_hide.clicked.connect(lambda: self.set_character_visible(False))
        tc.addLayout(btn_row)

        self.task_card.hide()
        root.addWidget(self.task_card)

        # Load persisted preferences (§6.5)
        self._load_preferences()

        # Subscribe to global AI/MCP event bus (§5.1)
        global_mascot_bus().event_received.connect(self.handle_event)

        # 1s timer to update elapsed time & honest 120s stall detection (§7.3)
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._on_clock_tick)
        self._clock.start()

        self._sync_ui()

    def _settings(self):
        return getattr(self._window, 'workspace_settings', None) if self._window is not None else None

    def _load_preferences(self) -> None:
        s = self._settings()
        vis = _read_bool_setting(s, _KEY_VISIBLE, True)
        red = _read_bool_setting(s, _KEY_REDUCED, False)
        anim = _read_bool_setting(s, _KEY_ANIM, True)
        self.mascot_widget.set_reduced_motion(red)
        self.mascot_widget.set_animation_enabled(anim)
        self.machine.set_hidden(not vis)
        self.mascot_widget.set_visible_mascot(vis)

    def _save_preferences(self) -> None:
        s = self._settings()
        if s is None:
            return
        s.setValue(_KEY_VISIBLE, not self.machine.is_hidden)
        s.setValue(_KEY_REDUCED, self.mascot_widget.is_reduced_motion)
        s.setValue(_KEY_ANIM, self.mascot_widget.is_animation_enabled)

    def set_character_visible(self, visible: bool) -> None:
        self.machine.set_hidden(not bool(visible))
        self.mascot_widget.set_visible_mascot(bool(visible))
        self._save_preferences()
        self._sync_ui()

    def set_reduced_motion(self, enabled: bool) -> None:
        self.mascot_widget.set_reduced_motion(bool(enabled))
        self._save_preferences()

    def set_animation_enabled(self, enabled: bool) -> None:
        self.mascot_widget.set_animation_enabled(bool(enabled))
        self._save_preferences()

    def toggle_task_card(self) -> None:
        show = self.task_card.isHidden()
        self.task_card.setVisible(show)
        if hasattr(self, '_stages_box'):
            self._stages_box.setVisible(show or self.machine.logical_state.startswith('working.'))

    def handle_event(self, event: MascotEvent) -> None:
        accepted, vis_state = self.machine.handle_event(event)
        if not accepted and event.kind not in ('progress',):
            return
        self.mascot_widget.set_state(vis_state)
        if event.kind in ('task_started', 'failed'):
            self.task_card.show()
            if hasattr(self, '_stages_box'):
                self._stages_box.show()
        elif event.kind == 'succeeded':
            if hasattr(self, '_stages_box'):
                self._stages_box.show()
        self._sync_ui()

    def _on_enter_finished(self, finished_state: str) -> None:
        new_state = self.machine.on_animation_finished(finished_state)
        self.mascot_widget.set_state(new_state)
        if new_state == 'idle':
            self.task_card.hide()
            if hasattr(self, '_stages_box'):
                self._stages_box.hide()
        self._sync_ui()

    def _on_pause_toggle(self) -> None:
        if self.machine.is_paused:
            self.resume_requested.emit()
            self.handle_event(MascotEvent(kind='resumed', stage=self.machine.active_stage, task_id=self.machine.active_task_id))
        elif self.machine.logical_state.startswith('working.'):
            self.pause_requested.emit()
            self.handle_event(MascotEvent(kind='paused', stage=self.machine.active_stage, task_id=self.machine.active_task_id))

    def _on_clock_tick(self) -> None:
        if self.machine.logical_state.startswith('working.') and not self.machine.is_paused:
            sec = int(self.machine.elapsed_seconds())
            self._card_elapsed.setText(f'{sec // 60:02d}:{sec % 60:02d}')
            if self.machine.is_stalled():
                self._card_msg.setText(
                    '任务可能卡住（超过 120 秒无进度），可点击“查看详情”排查'
                    if _is_zh() else tr('Task may be stalled (>120s without progress). Click Details to inspect.')
                )

    def _sync_ui(self) -> None:
        st = self.machine.logical_state
        zh = _is_zh()
        if st == 'idle':
            if self.machine.is_paused:
                self.headline_label.setText('AI 任务已暂停' if zh else tr('AI task paused'))
                self.subtitle_label.setText(self.machine.message or ('点击继续恢复执行' if zh else tr('Click resume to continue')))
            else:
                self.headline_label.setText('随时为您智能剪辑' if zh else tr('Ready to assist'))
                self.subtitle_label.setText('点击小猫展开/收起任务详情' if zh else tr('Click kitten to toggle task card'))
        elif st.startswith('working.'):
            self.headline_label.setText('正在为您智能剪辑' if zh else tr('AI editing in progress'))
            self.subtitle_label.setText(self.machine.message or st)
        elif st == 'success':
            self.headline_label.setText('任务已完成！' if zh else tr('Task complete!'))
            self.subtitle_label.setText(self.machine.message or ('已同步至时间线' if zh else tr('Synced to timeline')))
        elif st == 'error':
            self.headline_label.setText('任务遇到问题' if zh else tr('Task failed'))
            self.subtitle_label.setText(self.machine.error or ('请查看详情排查原因' if zh else tr('Click Details to inspect error')))

        for info in self.machine.stages:
            row = self._stage_rows.get(info.stage)
            if row is not None:
                row.update_status(info.status, info.progress)

        self._card_title.setText(self.machine.task_name or ('当前无运行中的 AI 任务' if zh else tr('No active AI task')))
        self._card_bar.setValue(int(round(self.machine.overall_progress * 100)))
        if st == 'error':
            self._card_msg.setText(f'错误：{self.machine.error}' if zh else f'Error: {self.machine.error}')
            self._card_msg.setStyleSheet('color: #FF87A2; font-size: 8.2pt; font-weight: 600; background: transparent; border: none;')
        else:
            self._card_msg.setText(self.machine.message or '')
            self._card_msg.setStyleSheet('color: #C9B8FF; font-size: 8.2pt; background: transparent; border: none;')
        self._btn_pause.setText(('继续' if zh else tr('Resume')) if self.machine.is_paused else ('暂停' if zh else tr('Pause')))
        self._btn_pause.setEnabled(st.startswith('working.') or self.machine.is_paused)
        self._btn_hide.setText(('显示角色' if zh else tr('Show')) if self.machine.is_hidden else ('隐藏角色' if zh else tr('Hide')))

    def open_details_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle('AI 任务详情与日志' if _is_zh() else tr('AI Task Details & Log'))
        dlg.resize(480, 320)
        lay = QVBoxLayout(dlg)
        info = QLabel(
            f"状态: {self.machine.logical_state}  ·  进度: {int(round(self.machine.overall_progress * 100))}%"
            + (f"\n错误: {self.machine.error}" if self.machine.error else '')
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        log_view = QPlainTextEdit()
        log_view.setReadOnly(True)
        log_view.setPlainText('\n'.join(self.machine.history_log) or ('暂无任务日志。' if _is_zh() else 'No task logs yet.'))
        lay.addWidget(log_view, 1)
        close_btn = QPushButton('确认并关闭' if _is_zh() else tr('Acknowledge & Close'))
        close_btn.clicked.connect(dlg.accept)
        lay.addWidget(close_btn)
        dlg.exec()
        if self.machine.logical_state == 'error':
            new_st = self.machine.acknowledge_error()
            self.mascot_widget.set_state(new_st)
            self._sync_ui()

    def _open_settings_menu(self) -> None:
        zh = _is_zh()
        menu = QMenu(self)
        act_vis = menu.addAction('显示 3D 吉祥物角色' if zh else tr('Show 3D mascot character'))
        act_vis.setCheckable(True)
        act_vis.setChecked(not self.machine.is_hidden)
        act_vis.triggered.connect(lambda checked: self.set_character_visible(checked))

        act_red = menu.addAction('减少动态效果（仅静态图）' if zh else tr('Reduced motion (static stills)'))
        act_red.setCheckable(True)
        act_red.setChecked(self.mascot_widget.is_reduced_motion)
        act_red.triggered.connect(lambda checked: self.set_reduced_motion(checked))

        act_anim = menu.addAction('启用 24fps 角色动画' if zh else tr('Enable 24fps character animation'))
        act_anim.setCheckable(True)
        act_anim.setChecked(self.mascot_widget.is_animation_enabled)
        act_anim.triggered.connect(lambda checked: self.set_animation_enabled(checked))
        menu.exec(self._menu_btn.mapToGlobal(self._menu_btn.rect().bottomLeft()))
