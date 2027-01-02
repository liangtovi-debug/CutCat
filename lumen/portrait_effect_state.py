"""Vendor-neutral portrait effect lifecycle for CutCat Studio.

This is a controllable local state machine. It does not embed any third-party
closed implementation, model, asset, or resource. Renderers can bind their own
local detector/retoucher to these states and report progress deterministically.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PortraitStage(str, Enum):
    IDLE = "idle"
    DETECTING = "detecting"
    TRACKING = "tracking"
    RENDERING = "rendering"
    READY = "ready"
    CANCELLED = "cancelled"
    ERROR = "error"


_ALLOWED = {
    PortraitStage.IDLE: {PortraitStage.DETECTING},
    PortraitStage.DETECTING: {PortraitStage.TRACKING, PortraitStage.ERROR, PortraitStage.CANCELLED},
    PortraitStage.TRACKING: {PortraitStage.RENDERING, PortraitStage.ERROR, PortraitStage.CANCELLED},
    PortraitStage.RENDERING: {PortraitStage.READY, PortraitStage.ERROR, PortraitStage.CANCELLED},
    PortraitStage.READY: {PortraitStage.DETECTING, PortraitStage.IDLE},
    PortraitStage.ERROR: {PortraitStage.DETECTING, PortraitStage.IDLE},
    PortraitStage.CANCELLED: {PortraitStage.DETECTING, PortraitStage.IDLE},
}


@dataclass(frozen=True)
class PortraitEffectState:
    stage: PortraitStage = PortraitStage.IDLE
    clip_id: str = ""
    algorithm: str = "cutcat-portrait-local-v7"
    progress: float = 0.0
    error: str = ""

    def transition(
        self,
        stage: PortraitStage,
        *,
        progress: float | None = None,
        error: str = "",
    ) -> "PortraitEffectState":
        stage = PortraitStage(stage)
        if stage not in _ALLOWED[self.stage]:
            raise ValueError(f"Invalid portrait transition {self.stage.value} -> {stage.value}")
        if not self.clip_id and stage is not PortraitStage.IDLE:
            raise ValueError("Portrait effect requires a clip ID")
        if not 0.0 <= (self.progress if progress is None else float(progress)) <= 1.0:
            raise ValueError("Portrait progress must be between 0 and 1")
        if stage is PortraitStage.ERROR and not error.strip():
            raise ValueError("Portrait error state requires an error message")
        if stage is not PortraitStage.ERROR and error:
            raise ValueError("Only the error state may carry an error message")
        value = 0.0 if stage in (PortraitStage.IDLE, PortraitStage.DETECTING) else (
            1.0 if stage is PortraitStage.READY else float(self.progress if progress is None else progress)
        )
        return PortraitEffectState(stage, self.clip_id, self.algorithm, value, error)

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage.value,
            "clip_id": self.clip_id,
            "algorithm": self.algorithm,
            "progress": self.progress,
            "error": self.error,
        }


def start_portrait_effect(clip_id: str, *, algorithm: str = "cutcat-portrait-local-v7") -> PortraitEffectState:
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise ValueError("Portrait effect requires a non-empty clip ID")
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise ValueError("Portrait algorithm must be a non-empty identifier")
    return PortraitEffectState(
        stage=PortraitStage.IDLE,
        clip_id=clip_id,
        algorithm=algorithm,
    )
