"""Pure-logic AI 3D Mascot State Machine (CutCat_AI_3D_DevDoc_Alang.md §3 & §5.1).

Deterministic, Qt-free, unit-testable state machine governing:
  hidden <-> idle <-> working.{analyzing, rough_cut, beauty_color, music, exporting}
             -> success -> idle
             -> error   -> idle (only after explicit user acknowledgement or new task)

Honest boundary rules:
  1. Only task events can change working/success/error states — UI never guesses.
  2. Failed tasks ALWAYS enter ``error``; never play ``success`` on failure.
  3. Rapid consecutive events coalesce cleanly; illegal/duplicate transitions are ignored & logged.
  4. Long silence (>120s without progress during working.*) flags ``is_stalled`` without faking completion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
from typing import Literal

_LOGGER = logging.getLogger(__name__)

MascotEventKind = Literal[
    'task_started',
    'stage_changed',
    'progress',
    'paused',
    'resumed',
    'succeeded',
    'failed',
]

MASCOT_STAGES: tuple[str, ...] = (
    'analyzing',
    'rough_cut',
    'beauty_color',
    'music',
    'exporting',
)

WORKING_STATES: tuple[str, ...] = tuple(f'working.{s}' for s in MASCOT_STAGES)

ALL_MASCOT_STATES: tuple[str, ...] = (
    'hidden',
    'idle',
    *WORKING_STATES,
    'success',
    'error',
)

_VALID_EVENT_KINDS = frozenset({
    'task_started', 'stage_changed', 'progress',
    'paused', 'resumed', 'succeeded', 'failed',
})


@dataclass(frozen=True)
class MascotEvent:
    """Unified event payload matching CutCat_AI_3D_DevDoc_Alang.md §5.1."""
    kind: MascotEventKind
    stage: str | None = None        # analyzing | rough_cut | beauty_color | music | exporting
    progress: float | None = None   # 0.0 .. 1.0
    message: str = ''
    error: str | None = None
    task_id: str = ''
    task_name: str = ''


@dataclass
class MascotStageStatus:
    stage: str
    status: Literal['waiting', 'active', 'done', 'paused', 'error'] = 'waiting'
    progress: float = 0.0
    message: str = ''


@dataclass(frozen=True)
class StateDefinition:
    state: str
    has_enter: bool
    has_loop: bool
    interruptible: bool
    auto_then: str | None = None


STATE_DEFINITIONS: dict[str, StateDefinition] = {
    'hidden': StateDefinition('hidden', False, False, True),
    'idle': StateDefinition('idle', False, True, True),
    'working.analyzing': StateDefinition('working.analyzing', False, True, True),
    'working.rough_cut': StateDefinition('working.rough_cut', False, True, True),
    'working.beauty_color': StateDefinition('working.beauty_color', False, True, True),
    'working.music': StateDefinition('working.music', False, True, True),
    'working.exporting': StateDefinition('working.exporting', False, True, True),
    'success': StateDefinition('success', True, False, True, auto_then='idle'),
    'error': StateDefinition('error', True, True, True),
}


def normalize_stage(stage: str | None) -> str:
    s = str(stage or '').strip().lower()
    if s in MASCOT_STAGES:
        return s
    aliases = {
        'probe': 'analyzing', 'scan': 'analyzing', 'ingest': 'analyzing', 'vision': 'analyzing',
        'analyze': 'analyzing', 'asr': 'analyzing', 'transcribe': 'analyzing', 'beat': 'analyzing',
        'cut': 'rough_cut', 'edit': 'rough_cut', 'rough': 'rough_cut', 'assemble': 'rough_cut',
        'timeline': 'rough_cut', 'script': 'rough_cut', 'agent': 'rough_cut', 'mcp': 'rough_cut',
        'color': 'beauty_color', 'grade': 'beauty_color', 'beauty': 'beauty_color', 'relight': 'beauty_color',
        'makeup': 'beauty_color', 'fx': 'beauty_color', 'mask': 'beauty_color',
        'audio': 'music', 'bgm': 'music', 'sound': 'music', 'sfx': 'music', 'voice': 'music', 'tts': 'music',
        'render': 'exporting', 'export': 'exporting', 'encode': 'exporting', 'publish': 'exporting',
    }
    for k, target in aliases.items():
        if k in s:
            return target
    return 'analyzing'


class MascotStateMachine:
    """Honest, deterministic AI mascot state machine with coalescing & 120s stall detection."""

    def __init__(self, *, stall_timeout_sec: float = 120.0):
        self._state: str = 'idle'
        self._hidden: bool = False
        self._active_task_id: str = ''
        self._task_name: str = ''
        self._active_stage: str | None = None
        self._paused: bool = False
        self._overall_progress: float = 0.0
        self._message: str = ''
        self._error: str | None = None
        self._started_at: float | None = None
        self._last_event_at: float | None = None
        self._stall_timeout_sec: float = max(5.0, float(stall_timeout_sec))
        self._stages: dict[str, MascotStageStatus] = {
            st: MascotStageStatus(stage=st) for st in MASCOT_STAGES
        }
        self._history_log: list[str] = []

    @property
    def state(self) -> str:
        return 'hidden' if self._hidden else self._state

    @property
    def logical_state(self) -> str:
        """Underlying task state even while character visibility is hidden."""
        return self._state

    @property
    def is_hidden(self) -> bool:
        return self._hidden

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def active_task_id(self) -> str:
        return self._active_task_id

    @property
    def task_name(self) -> str:
        return self._task_name

    @property
    def active_stage(self) -> str | None:
        return self._active_stage

    @property
    def overall_progress(self) -> float:
        return self._overall_progress

    @property
    def message(self) -> str:
        return self._message

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def stages(self) -> tuple[MascotStageStatus, ...]:
        return tuple(self._stages[s] for s in MASCOT_STAGES)

    @property
    def history_log(self) -> tuple[str, ...]:
        return tuple(self._history_log[-80:])

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self._started_at is None:
            return 0.0
        t = time.monotonic() if now is None else float(now)
        return max(0.0, t - self._started_at)

    def is_stalled(self, now: float | None = None) -> bool:
        if not self._state.startswith('working.') or self._paused or self._last_event_at is None:
            return False
        t = time.monotonic() if now is None else float(now)
        return (t - self._last_event_at) >= self._stall_timeout_sec

    def set_hidden(self, hidden: bool) -> str:
        """Hide/show character without affecting underlying task progression."""
        self._hidden = bool(hidden)
        return self.state

    def acknowledge_error(self) -> str:
        """Return from ``error`` to ``idle`` once the user views/acknowledges the error."""
        if self._state == 'error':
            self._state = 'idle'
            self._error = None
            self._paused = False
            self._log('User acknowledged error -> idle')
        return self.state

    def on_animation_finished(self, finished_state: str) -> str:
        """Auto-return ``success`` -> ``idle`` once the one-shot enter clip completes."""
        if finished_state == 'success' and self._state == 'success':
            self._state = 'idle'
            self._log('Success animation completed -> idle')
        return self.state

    def _reset_stages(self) -> None:
        for st in MASCOT_STAGES:
            self._stages[st] = MascotStageStatus(stage=st)

    def _mark_stage_active(self, stage: str, progress: float | None, message: str) -> None:
        idx = MASCOT_STAGES.index(stage)
        for i, st in enumerate(MASCOT_STAGES):
            item = self._stages[st]
            if i < idx:
                item.status = 'done'
                item.progress = 1.0
            elif i == idx:
                item.status = 'active'
                if progress is not None:
                    item.progress = max(0.0, min(1.0, float(progress)))
                if message:
                    item.message = message
            else:
                if item.status != 'done':
                    item.status = 'waiting'
        self._active_stage = stage
        # Compute honest overall progress across the 5 stages unless explicit progress given
        done_count = sum(1 for st in MASCOT_STAGES if self._stages[st].status == 'done')
        cur_p = self._stages[stage].progress
        self._overall_progress = max(0.0, min(1.0, (done_count + cur_p) / float(len(MASCOT_STAGES))))

    def _log(self, entry: str) -> None:
        self._history_log.append(entry)
        if len(self._history_log) > 120:
            del self._history_log[:-120]

    def handle_event(self, event: MascotEvent, *, now: float | None = None) -> tuple[bool, str]:
        """Process one ``MascotEvent``. Returns ``(accepted, current_visible_state)``."""
        if not isinstance(event, MascotEvent) or event.kind not in _VALID_EVENT_KINDS:
            _LOGGER.warning('Mascot ignored malformed event: %r', event)
            return False, self.state

        t = time.monotonic() if now is None else float(now)

        if event.kind == 'task_started':
            stage = normalize_stage(event.stage)
            self._reset_stages()
            self._active_task_id = event.task_id or f'task-{int(t * 1000)}'
            self._task_name = event.task_name or event.message or 'AI 智能剪辑任务'
            self._paused = False
            self._error = None
            self._started_at = t
            self._last_event_at = t
            self._message = event.message or f'开始阶段：{stage}'
            self._mark_stage_active(stage, event.progress if event.progress is not None else 0.05, self._message)
            self._state = f'working.{stage}'
            self._log(f'task_started [{self._active_task_id}] -> {self._state}: {self._message}')
            return True, self.state

        # Multi-task guard: follow foreground / active task only (ignore stale events from old tasks)
        if event.task_id and self._active_task_id and event.task_id != self._active_task_id:
            if event.kind not in ('task_started',):
                _LOGGER.debug('Mascot ignored background task event %s (active=%s)', event.task_id, self._active_task_id)
                return False, self.state

        if event.kind == 'stage_changed':
            if self._state in ('idle', 'success', 'error') and not self._paused:
                # Promote gracefully if a caller fires stage_changed without prior task_started
                self._reset_stages()
                self._started_at = t
                self._error = None
                if event.task_name:
                    self._task_name = event.task_name
            stage = normalize_stage(event.stage)
            self._paused = False
            self._last_event_at = t
            if event.message:
                self._message = event.message
            self._mark_stage_active(stage, event.progress, event.message)
            self._state = f'working.{stage}'
            self._log(f'stage_changed -> {self._state} ({int(self._overall_progress * 100)}%): {self._message}')
            return True, self.state

        if event.kind == 'progress':
            if not self._state.startswith('working.'):
                _LOGGER.debug('Mascot ignored out-of-order progress in state %s', self._state)
                return False, self.state
            self._last_event_at = t
            stage = normalize_stage(event.stage) if event.stage else (self._active_stage or 'analyzing')
            if event.message:
                self._message = event.message
            self._mark_stage_active(stage, event.progress, event.message)
            self._state = f'working.{stage}'
            return True, self.state

        if event.kind == 'paused':
            if not self._state.startswith('working.'):
                return False, self.state
            self._paused = True
            self._last_event_at = t
            if self._active_stage:
                self._stages[self._active_stage].status = 'paused'
            self._message = event.message or '任务已暂停'
            self._state = 'idle'
            self._log(f'paused -> idle: {self._message}')
            return True, self.state

        if event.kind == 'resumed':
            if not self._paused:
                return False, self.state
            stage = normalize_stage(event.stage) if event.stage else (self._active_stage or 'analyzing')
            self._paused = False
            self._last_event_at = t
            self._message = event.message or '任务已恢复'
            self._mark_stage_active(stage, event.progress, self._message)
            self._state = f'working.{stage}'
            self._log(f'resumed -> {self._state}')
            return True, self.state

        if event.kind == 'succeeded':
            # Prevent duplicate success enter triggers & never allow failed -> success without new task
            if self._state in ('success', 'error'):
                _LOGGER.warning('Mascot blocked illegal transition %s -> success', self._state)
                return False, self.state
            self._paused = False
            self._error = None
            self._last_event_at = t
            for st in MASCOT_STAGES:
                self._stages[st].status = 'done'
                self._stages[st].progress = 1.0
            self._overall_progress = 1.0
            self._message = event.message or 'AI 剪辑任务已完成'
            self._state = 'success'
            self._log(f'succeeded -> success: {self._message}')
            return True, self.state

        if event.kind == 'failed':
            # Honest boundary: ALWAYS enter error, never show success!
            if self._state == 'error':
                if event.error:
                    self._error = event.error
                return False, self.state
            self._paused = False
            self._last_event_at = t
            if self._active_stage:
                self._stages[self._active_stage].status = 'error'
            self._error = event.error or event.message or '未知错误'
            self._message = event.message or f'任务失败：{self._error}'
            self._state = 'error'
            self._log(f'failed -> error: {self._error}')
            return True, self.state

        return False, self.state

    def handle_events_coalesced(self, events: list[MascotEvent], *, now: float | None = None) -> str:
        """Process a rapid burst of events cleanly so only the final target state animates."""
        for ev in events:
            self.handle_event(ev, now=now)
        return self.state
