"""Tests for Agent & MCP optimistic revision lock, dry-run diff, idempotency, and tool-task bridge."""
import pytest

from lumen.agent_safety_protocol import (
    IdempotencyConflictError,
    IdempotencyLedger,
    OptimisticRevisionError,
    ToolTaskBridge,
    summarize_project_diff,
)
from lumen.mcp_server import CutCatMCPHandler
from lumen.model import Editor, Media, Project


def _make_handler():
    proj = Project(width=1920, height=1080)
    asset = Media(id='m1', name='clip.mp4', path='clip.mp4', duration=5.0, width=1920, height=1080, has_video=True, has_audio=True)
    proj.media.append(asset)
    ed = Editor(proj)
    return ed, CutCatMCPHandler(lambda: ed)


def test_mcp_optimistic_revision_lock_and_dry_run():
    ed, handler = _make_handler()
    state = handler.call_tool('get_project_state', {})
    rev0 = state['movie_revision']

    # Dry-run must preview the exact diff WITHOUT mutating live project or revision
    dry = handler.call_tool('add_clip', {
        'media_id': 'm1',
        'track': 0,
        'expected_revision': rev0,
        'dry_run': True,
    })
    assert dry['ok'] is True
    assert dry['dry_run'] is True
    assert dry['base_revision'] == rev0
    assert dry['diff']['changed'] is True
    assert dry['diff']['clip_count_before'] == 0
    assert dry['diff']['clip_count_after'] == 1
    assert len(dry['diff']['added_clip_ids']) == 1
    assert len(ed.project.clips) == 0
    assert ed.revision == rev0

    # Real commit succeeds with matching expected_revision
    res = handler.call_tool('add_clip', {
        'media_id': 'm1',
        'track': 0,
        'expected_revision': rev0,
        'request_id': 'req-add-1',
        'tool_call_id': 'tc-100',
    })
    assert res['ok'] is True
    assert len(ed.project.clips) == 1
    assert ed.revision == rev0 + 1
    assert res['tool_call_id'] == 'tc-100'
    assert handler.tool_tasks.get_task_id('tc-100') == res['task_id']

    # Stale expected_revision is strictly rejected
    with pytest.raises(OptimisticRevisionError) as exc_info:
        handler.call_tool('set_canvas_size', {'width': 1080, 'height': 1920, 'expected_revision': rev0})
    assert exc_info.value.expected_revision == rev0
    assert exc_info.value.actual_revision == rev0 + 1
    assert ed.project.width == 1920


def test_mcp_idempotent_request_replay_and_conflict():
    ed, handler = _make_handler()
    first = handler.call_tool('add_clip', {'media_id': 'm1', 'track': 0, 'request_id': 'req-unique-1'})
    assert first['ok'] is True
    assert len(ed.project.clips) == 1

    # Exact retry returns cached response without adding a second clip
    replay = handler.call_tool('add_clip', {'media_id': 'm1', 'track': 0, 'request_id': 'req-unique-1'})
    assert replay['idempotent_replay'] is True
    assert len(ed.project.clips) == 1

    # Reusing same request_id with different arguments fails closed
    with pytest.raises(IdempotencyConflictError):
        handler.call_tool('add_clip', {'media_id': 'm1', 'track': 1, 'request_id': 'req-unique-1'})


def test_tool_task_bridge_status_cancel_and_mcp_queries():
    _, handler = _make_handler()
    cancelled_flag = {'hit': False}
    handler.tool_tasks.bind(
        'tc-bg-1',
        'dag-task-9',
        'auto_subtitle',
        status='running',
        cancel_callback=lambda: cancelled_flag.__setitem__('hit', True),
    )
    assert handler.tool_tasks.get_tool_call_id('dag-task-9') == 'tc-bg-1'
    handler.tool_tasks.update('dag-task-9', progress=0.45)
    assert handler.tool_tasks.mark_retry('tc-bg-1') == 1

    st = handler.call_tool('get_agent_task_status', {'tool_call_id': 'tc-bg-1'})
    assert st['task']['status'] == 'running'
    assert st['task']['progress'] == 0.45
    assert st['task']['retry_count'] == 1

    cancel_res = handler.call_tool('cancel_agent_task', {'tool_call_id': 'tc-bg-1'})
    assert cancel_res['cancelled'] is True
    assert cancelled_flag['hit'] is True
    assert handler.tool_tasks.status_for_tool_call('tc-bg-1')['status'] == 'cancelled'


def test_idempotency_ledger_eviction_and_diff_helper():
    ledger = IdempotencyLedger(max_entries=8)
    for i in range(12):
        ledger.record(f'r-{i}', 't', {'v': i}, {'ok': True, 'v': i})
    assert len(ledger) == 8
    diff = summarize_project_diff({'width': 1920, 'height': 1080, 'clips': []}, {'width': 1080, 'height': 1920, 'clips': []})
    assert diff['canvas_changed'] is True
    assert diff['canvas_after'] == [1080, 1920]
