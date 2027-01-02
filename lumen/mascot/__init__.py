"""CutCat Studio AI 3D Mascot package (Alan / Muse Design Spec Dev 1.0)."""
from __future__ import annotations

from .state_machine import (
    ALL_MASCOT_STATES,
    MASCOT_STAGES,
    MascotEvent,
    MascotStageStatus,
    MascotStateMachine,
    WORKING_STATES,
)
from .bridge import MascotEventBus, emit_mascot_event, global_mascot_bus

__all__ = [
    'ALL_MASCOT_STATES',
    'MASCOT_STAGES',
    'MascotEvent',
    'MascotStageStatus',
    'MascotStateMachine',
    'WORKING_STATES',
    'MascotEventBus',
    'emit_mascot_event',
    'global_mascot_bus',
]
