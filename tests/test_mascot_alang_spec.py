"""Acceptance test suite for Alan's (Muse) AI 3D Mascot (CutCat_AI_3D_DevDoc_Alang.md §9)."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen.mascot.asset_loader import MascotAssetLoader, default_mascot_asset_root
from lumen.mascot.bridge import emit_mascot_event
from lumen.mascot.panel import MascotWorkspacePanel
from lumen.mascot.state_machine import ALL_MASCOT_STATES, MASCOT_STAGES, MascotEvent, MascotStateMachine
from lumen.mascot.widget import MascotWidget


def test_mascot_state_machine_transitions_and_honesty():
    sm = MascotStateMachine(stall_timeout_sec=120.0)
    assert sm.state == 'idle'
    assert set(ALL_MASCOT_STATES) >= {'hidden', 'idle', 'success', 'error', *(f'working.{s}' for s in MASCOT_STAGES)}

    # Start task -> analyzing -> rough_cut -> beauty_color -> music -> exporting -> success -> idle
    ok, st = sm.handle_event(MascotEvent(kind='task_started', stage='analyzing', progress=0.1, message='分析媒体中', task_id='t1'), now=10.0)
    assert ok and st == 'working.analyzing'

    for stage in ('rough_cut', 'beauty_color', 'music', 'exporting'):
        ok, st = sm.handle_event(MascotEvent(kind='stage_changed', stage=stage, progress=0.5, task_id='t1'), now=20.0)
        assert ok and st == f'working.{stage}'

    # Pause returns character to idle while preserving paused flag; resume restores working
    ok, st = sm.handle_event(MascotEvent(kind='paused', task_id='t1'), now=30.0)
    assert ok and st == 'idle' and sm.is_paused
    ok, st = sm.handle_event(MascotEvent(kind='resumed', task_id='t1'), now=35.0)
    assert ok and st == 'working.exporting' and not sm.is_paused

    # Stall detection after >= 120s silence
    assert not sm.is_stalled(now=100.0)
    assert sm.is_stalled(now=160.0)

    # Succeeded -> success -> auto-return to idle on animation finish
    ok, st = sm.handle_event(MascotEvent(kind='succeeded', task_id='t1'), now=165.0)
    assert ok and st == 'success' and sm.overall_progress == 1.0
    # Duplicate success cannot re-trigger
    ok_dup, _ = sm.handle_event(MascotEvent(kind='succeeded', task_id='t1'), now=166.0)
    assert not ok_dup
    assert sm.on_animation_finished('success') == 'idle'

    # Honest error boundary: failed task MUST enter error and NEVER transition directly to success
    sm.handle_event(MascotEvent(kind='task_started', stage='rough_cut', task_id='t2'), now=200.0)
    ok, st = sm.handle_event(MascotEvent(kind='failed', error='FFmpeg OOM', task_id='t2'), now=205.0)
    assert ok and st == 'error' and sm.error == 'FFmpeg OOM'
    ok_fake, st_fake = sm.handle_event(MascotEvent(kind='succeeded', task_id='t2'), now=206.0)
    assert not ok_fake and st_fake == 'error'
    # Explicit user acknowledgement returns error -> idle
    assert sm.acknowledge_error() == 'idle'

    # Hiding character does NOT stop task state progression
    sm.handle_event(MascotEvent(kind='task_started', stage='music', task_id='t3'), now=300.0)
    assert sm.set_hidden(True) == 'hidden'
    assert sm.logical_state == 'working.music'
    sm.handle_event(MascotEvent(kind='stage_changed', stage='exporting', task_id='t3'), now=305.0)
    assert sm.state == 'hidden' and sm.logical_state == 'working.exporting'
    assert sm.set_hidden(False) == 'working.exporting'

    # Coalesced rapid burst resolves to final state
    final_st = sm.handle_events_coalesced([
        MascotEvent(kind='task_started', stage='analyzing', task_id='t4'),
        MascotEvent(kind='stage_changed', stage='rough_cut', task_id='t4'),
        MascotEvent(kind='stage_changed', stage='beauty_color', task_id='t4'),
    ], now=400.0)
    assert final_st == 'working.beauty_color'


def test_mascot_asset_loader_valid_and_graceful_fallback(tmp_path):
    # 1. Verify bundled Alan mascot assets & manifest
    root = default_mascot_asset_root()
    loader = MascotAssetLoader(root)
    assert loader.valid
    assert loader.transition_ms == 250
    for st in ('idle', 'working.analyzing', 'working.rough_cut', 'working.beauty_color', 'working.music', 'working.exporting', 'success', 'error'):
        still = loader.get_still(st)
        assert still is not None and not still.isNull(), f'Missing still for {st}'
        phase = 'enter' if st in ('success', 'error') else 'loop'
        seq = loader.get_sequence(st, phase)
        assert seq is not None and len(seq.frames) >= 8, f'Expected animated sequence for {st}/{phase}'

    # 2. Missing directory degrades gracefully (never crashes)
    missing = MascotAssetLoader(tmp_path / 'does_not_exist')
    assert not missing.valid
    assert missing.get_still('idle') is None

    # 3. Corrupt manifest degrades gracefully
    bad_dir = tmp_path / 'corrupt_mascot'
    bad_dir.mkdir()
    (bad_dir / 'manifest.json').write_text('{not valid json', encoding='utf-8')
    corrupt = MascotAssetLoader(bad_dir)
    assert not corrupt.valid

    # 4. Missing webp falls back cleanly to static PNG still
    part_dir = tmp_path / 'partial_mascot'
    (part_dir / 'stills').mkdir(parents=True)
    (part_dir / 'stills' / 'mascot_idle.png').write_bytes((root / 'stills' / 'mascot_idle.png').read_bytes())
    (part_dir / 'manifest.json').write_text(json.dumps({
        'version': 1,
        'transition_ms': 250,
        'states': {'idle': {'loop': 'missing.webp', 'still': 'stills/mascot_idle.png', 'fps': 24}},
    }), encoding='utf-8')
    partial = MascotAssetLoader(part_dir)
    assert partial.valid
    fallback_seq = partial.get_sequence('idle', 'loop')
    assert fallback_seq is not None and len(fallback_seq.frames) == 1


def test_mascot_widget_panel_preferences_and_bus(tmp_path):
    app = QApplication.instance() or QApplication([])

    class _DummyWindow:
        def __init__(self, ini_path):
            self.workspace_settings = QSettings(str(ini_path), QSettings.Format.IniFormat)

    ini = tmp_path / 'prefs.ini'
    win = _DummyWindow(ini)
    panel = MascotWorkspacePanel(win)
    panel.show()
    app.processEvents()

    # Clicking mascot toggles task card
    assert panel.task_card.isHidden()
    panel.mascot_widget.clicked.emit()
    app.processEvents()
    assert not panel.task_card.isHidden()

    # Unified MCP/AI event bus updates panel state live
    emit_mascot_event('task_started', stage='rough_cut', progress=0.4, message='MCP 粗剪中', task_id='mcp-test-1')
    app.processEvents()
    assert panel.machine.logical_state == 'working.rough_cut'
    assert panel.mascot_widget.current_state == 'working.rough_cut'

    emit_mascot_event('succeeded', stage='exporting', progress=1.0, message='MCP 完成', task_id='mcp-test-1')
    app.processEvents()
    assert panel.machine.logical_state == 'success'

    # Preferences persist across restart (§6.5)
    panel.set_reduced_motion(True)
    panel.set_character_visible(False)
    win.workspace_settings.sync()
    panel.close()

    win2 = _DummyWindow(ini)
    panel2 = MascotWorkspacePanel(win2)
    assert panel2.mascot_widget.is_reduced_motion is True
    assert panel2.machine.is_hidden is True
    panel2.close()
