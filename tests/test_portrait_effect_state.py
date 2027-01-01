"""Pure tests for the vendor-neutral portrait effect lifecycle."""
import pytest

from lumen.portrait_effect_state import PortraitStage, start_portrait_effect


def test_portrait_effect_has_bounded_progress_and_ordered_lifecycle():
    state = start_portrait_effect("clip-1")
    state = state.transition(PortraitStage.DETECTING)
    state = state.transition(PortraitStage.TRACKING, progress=0.4)
    state = state.transition(PortraitStage.RENDERING, progress=0.7)
    state = state.transition(PortraitStage.READY)
    assert state.to_dict() == {
        "stage": "ready",
        "clip_id": "clip-1",
        "algorithm": "cutcat-portrait-local-v7",
        "progress": 1.0,
        "error": "",
    }


def test_portrait_effect_rejects_skips_and_unscoped_errors():
    state = start_portrait_effect("clip-1")
    with pytest.raises(ValueError):
        state.transition(PortraitStage.RENDERING)
    with pytest.raises(ValueError):
        state.transition(PortraitStage.ERROR)
    errored = state.transition(PortraitStage.DETECTING).transition(
        PortraitStage.ERROR, error="detector unavailable"
    )
    assert errored.stage is PortraitStage.ERROR
    assert errored.error == "detector unavailable"


def test_portrait_effect_cancel_is_recoverable_without_third_party_assets():
    state = start_portrait_effect("clip-1").transition(PortraitStage.DETECTING)
    cancelled = state.transition(PortraitStage.CANCELLED, progress=0.2)
    assert cancelled.to_dict()["stage"] == "cancelled"
    assert cancelled.transition(PortraitStage.IDLE).stage is PortraitStage.IDLE
