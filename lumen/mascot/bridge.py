"""Thread-safe AI / MCP Task Event Bus bridging CutCat AI pipelines to the AI 3D Mascot (§5.1)."""
from __future__ import annotations

import threading
from typing import Callable

from PySide6.QtCore import QObject, Signal

from .state_machine import MascotEvent, MascotEventKind


class MascotEventBus(QObject):
    """Cross-thread Qt signal bridge delivering ``MascotEvent`` safely onto the GUI thread."""

    event_received = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._listeners: list[Callable[[MascotEvent], None]] = []

    def subscribe(self, callback: Callable[[MascotEvent], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[MascotEvent], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def emit_event(self, event: MascotEvent) -> None:
        with self._lock:
            listeners = tuple(self._listeners)
        for fn in listeners:
            try:
                fn(event)
            except Exception:
                pass
        try:
            self.event_received.emit(event)
        except RuntimeError:
            pass


_BUS_LOCK = threading.Lock()
_GLOBAL_BUS: MascotEventBus | None = None


def global_mascot_bus() -> MascotEventBus:
    global _GLOBAL_BUS
    with _BUS_LOCK:
        if _GLOBAL_BUS is None:
            _GLOBAL_BUS = MascotEventBus()
        return _GLOBAL_BUS


def emit_mascot_event(
    kind: MascotEventKind,
    *,
    stage: str | None = None,
    progress: float | None = None,
    message: str = '',
    error: str | None = None,
    task_id: str = '',
    task_name: str = '',
) -> MascotEvent:
    """Emit one unified ``MascotEvent`` from GUI AI workflows, Background Jobs, or MCP Server."""
    ev = MascotEvent(
        kind=kind,
        stage=stage,
        progress=progress,
        message=message,
        error=error,
        task_id=task_id,
        task_name=task_name,
    )
    global_mascot_bus().emit_event(ev)
    return ev
