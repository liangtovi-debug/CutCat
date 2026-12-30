"""Tests for the unified AI Task DAG orchestrator, 3-tier cache, Watchdog, and ProgressSimulator."""
import threading
import time
import pytest

from lumen.agent_safety_protocol import ToolTaskBridge
from lumen.ai_task_dag import (
    AITaskDAG,
    DAGCycleError,
    ProgressSimulator,
    TaskWatchdog,
    ThreeTierTaskCache,
)


def test_dag_diamond_parallel_execution_and_three_tier_cache(tmp_path):
    calls = {'extract': 0, 'asr': 0, 'beauty': 0, 'merge': 0}

    def build_graph(tid: str) -> AITaskDAG:
        dag = AITaskDAG(task_id=tid)
        dag.add_node(
            'extract',
            lambda up, ctx: (calls.__setitem__('extract', calls['extract'] + 1) or {'frames': 120}),
            persist_global_cache=True,
        )
        dag.add_node(
            'asr',
            lambda up, ctx: (calls.__setitem__('asr', calls['asr'] + 1) or {'words': up['extract']['frames'] // 10}),
            depends_on=('extract',),
            persist_global_cache=True,
        )
        dag.add_node(
            'beauty',
            lambda up, ctx: (calls.__setitem__('beauty', calls['beauty'] + 1) or {'faces': 1}),
            depends_on=('extract',),
        )
        dag.join(
            'merge',
            ['asr', 'beauty'],
            lambda up, ctx: (calls.__setitem__('merge', calls['merge'] + 1) or {
                'words': up['asr']['words'],
                'faces': up['beauty']['faces'],
            }),
        )
        return dag

    cache = ThreeTierTaskCache(global_cache_dir=tmp_path / 'dag_cache')
    res1 = build_graph('run-1').execute(cache=cache, max_workers=2)
    assert res1.ok is True
    assert res1.outputs['merge'] == {'words': 12, 'faces': 1}
    assert calls == {'extract': 1, 'asr': 1, 'beauty': 1, 'merge': 1}

    # Second run hits in-memory node cache (0 executions)
    res2 = build_graph('run-1').execute(cache=cache, max_workers=2)
    assert res2.ok is True
    assert res2.node_results['extract'].cache_tier == 'node'
    assert calls == {'extract': 1, 'asr': 1, 'beauty': 1, 'merge': 1}

    # Fresh cache instance pointing at same disk global dir restores extract & asr from global tier!
    cache2 = ThreeTierTaskCache(global_cache_dir=tmp_path / 'dag_cache')
    res3 = build_graph('run-2').execute(cache=cache2, max_workers=2)
    assert res3.ok is True
    assert res3.node_results['extract'].cache_tier == 'global'
    assert res3.node_results['asr'].cache_tier == 'global'
    assert calls['extract'] == 1
    assert calls['asr'] == 1
    assert calls['beauty'] == 2


def test_dag_cycle_detection_and_subgraph_composition():
    cyclic = AITaskDAG('bad')
    cyclic.add_node('a', lambda u, c: 1, depends_on=('b',))
    cyclic.add_node('b', lambda u, c: 2, depends_on=('a',))
    with pytest.raises(DAGCycleError):
        cyclic.topological_order()

    sub = AITaskDAG('sub')
    sub.add_node('step1', lambda u, c: 10).then('step2', lambda u, c: u['step1'] * 2)

    parent = AITaskDAG('parent')
    parent.add_node('init', lambda u, c: 5)
    parent.include_subgraph('audio', sub, root_depends_on=('init',))
    parent.add_node('final', lambda u, c: u['init'] + u['audio.step2'], depends_on=('init', 'audio.step2'))
    res = parent.execute()
    assert res.ok is True
    assert res.outputs['final'] == 25


def test_dag_retry_undo_rollback_and_bridge_cancellation():
    attempts = {'flaky': 0}
    rolled_back = []

    dag = AITaskDAG('retry-run')
    dag.add_node('setup', lambda u, c: 'token-1', on_undo=lambda val: rolled_back.append(val))

    def flaky_node(up, ctx):
        attempts['flaky'] += 1
        if attempts['flaky'] < 2:
            raise RuntimeError('transient glitch')
        return f"{up['setup']}-ok"

    dag.then('flaky', flaky_node, max_retries=2)
    bridge = ToolTaskBridge()
    res = dag.execute(bridge=bridge, tool_call_id='tc-dag-1')
    assert res.ok is True
    assert res.outputs['flaky'] == 'token-1-ok'
    assert bridge.status_for_tool_call('tc-dag-1')['status'] == 'completed'
    assert bridge.status_for_tool_call('tc-dag-1')['retry_count'] == 1
    assert rolled_back == []

    # Now test Watchdog cancellation via ToolTaskBridge + on_undo rollback!
    started_ev = threading.Event()
    dag2 = AITaskDAG('cancel-run')
    dag2.add_node('prep', lambda u, c: 'resource-A', on_undo=lambda val: rolled_back.append(val))

    def slow_node(up, ctx):
        started_ev.set()
        for _ in range(40):
            ctx.watchdog.check_alive(ctx.node_id)
            time.sleep(0.02)
        return 'never'

    dag2.then('slow', slow_node)
    bridge2 = ToolTaskBridge()

    def canceller():
        started_ev.wait(timeout=2.0)
        bridge2.cancel_by_tool_call_id('tc-dag-cancel')

    t = threading.Thread(target=canceller, daemon=True)
    t.start()
    res2 = dag2.execute(bridge=bridge2, tool_call_id='tc-dag-cancel', max_workers=1)
    t.join(timeout=2.0)
    assert res2.ok is False
    assert res2.cancelled is True
    assert rolled_back == ['resource-A']
    assert bridge2.status_for_tool_call('tc-dag-cancel')['status'] == 'cancelled'


def test_progress_simulator_monotonic_asymptotic():
    sim = ProgressSimulator(tau_seconds=2.0, ceiling=0.90)
    p0 = sim.sample(elapsed_override=0.0)
    p1 = sim.sample(elapsed_override=1.0)
    p2 = sim.sample(elapsed_override=5.0)
    p3 = sim.sample(elapsed_override=60.0)
    assert 0.0 <= p0 < p1 < p2 < p3 <= 0.90
    # Real progress advances past simulation and never moves backward
    p_real = sim.report_real(0.95)
    assert p_real == 0.95
    assert sim.sample(elapsed_override=1.0) == 0.95
    assert sim.complete() == 1.0
