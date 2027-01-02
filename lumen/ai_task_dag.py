"""Unified AI algorithm task DAG orchestrator with 3-tier cache, Watchdog,
asymptotic progress simulator, and Agent tool-call bridge integration.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

from .agent_safety_protocol import ToolTaskBridge


class DAGCycleError(ValueError):
    """Raised when a task dependency graph contains a cycle."""


class DAGCancelledError(RuntimeError):
    """Raised when a task graph is cancelled via Watchdog."""


class DAGTimeoutError(TimeoutError):
    """Raised when a node or graph exceeds its configured Watchdog timeout."""


def fingerprint_inputs(node_id: str, params: dict[str, Any], upstream_outputs: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 cache key for a task node execution."""
    payload = {
        'node_id': str(node_id),
        'params': params,
        'upstream': upstream_outputs,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=repr)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


class ThreeTierTaskCache:
    """Node-level + Task-level + Global (optional disk-backed) result cache."""

    def __init__(self, global_cache_dir: str | Path | None = None):
        self._lock = threading.Lock()
        self._node_cache: dict[str, Any] = {}
        self._task_cache: dict[str, dict[str, Any]] = {}
        self._global_mem: dict[str, Any] = {}
        self._global_dir = Path(global_cache_dir) if global_cache_dir is not None else None
        if self._global_dir is not None:
            self._global_dir.mkdir(parents=True, exist_ok=True)
        self.hits = {'node': 0, 'task': 0, 'global': 0}
        self.misses = 0

    def get(self, key: str, *, task_id: str = '') -> tuple[bool, Any, str]:
        with self._lock:
            if key in self._node_cache:
                self.hits['node'] += 1
                return True, self._node_cache[key], 'node'
            if task_id and key in self._task_cache.get(task_id, {}):
                val = self._task_cache[task_id][key]
                self._node_cache[key] = val
                self.hits['task'] += 1
                return True, val, 'task'
            if key in self._global_mem:
                val = self._global_mem[key]
                self._node_cache[key] = val
                self.hits['global'] += 1
                return True, val, 'global'
            if self._global_dir is not None:
                path = self._global_dir / f'{key}.json'
                if path.is_file():
                    try:
                        val = json.loads(path.read_text(encoding='utf-8'))
                        self._global_mem[key] = val
                        self._node_cache[key] = val
                        self.hits['global'] += 1
                        return True, val, 'global'
                    except (OSError, ValueError):
                        pass
            self.misses += 1
            return False, None, 'miss'

    def put(self, key: str, value: Any, *, task_id: str = '', persist_global: bool = False) -> None:
        with self._lock:
            self._node_cache[key] = value
            if task_id:
                self._task_cache.setdefault(task_id, {})[key] = value
            if persist_global:
                self._global_mem[key] = value
                if self._global_dir is not None:
                    try:
                        serialized = json.dumps(value, ensure_ascii=False)
                        tmp = self._global_dir / f'{key}.tmp'
                        final = self._global_dir / f'{key}.json'
                        tmp.write_text(serialized, encoding='utf-8')
                        tmp.replace(final)
                    except (TypeError, OSError):
                        pass

    def clear_node_tier(self) -> None:
        with self._lock:
            self._node_cache.clear()

    def clear_task(self, task_id: str) -> None:
        with self._lock:
            self._task_cache.pop(task_id, None)


class ProgressSimulator:
    """Monotonic asymptotic progress estimator for indeterminate wait phases.

    During queued/upload/model-load intervals where real progress does not tick,
    approaches ``ceiling`` smoothly via ``ceiling * (1 - exp(-t / tau))``.
    Whenever real progress reports arrive, advances cleanly without ever moving backward.
    """

    def __init__(self, *, tau_seconds: float = 4.0, ceiling: float = 0.92):
        self._tau = max(0.2, float(tau_seconds))
        self._ceiling = max(0.1, min(0.99, float(ceiling)))
        self._start = time.monotonic()
        self._last_value = 0.0
        self._real_value = 0.0
        self._completed = False

    def report_real(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        self._real_value = max(self._real_value, p)
        self._last_value = max(self._last_value, self._real_value)
        if self._real_value >= 1.0:
            self._completed = True
        return self._last_value

    def sample(self, *, elapsed_override: float | None = None) -> float:
        if self._completed:
            return 1.0
        elapsed = max(0.0, float(elapsed_override)) if elapsed_override is not None else max(0.0, time.monotonic() - self._start)
        simulated = self._ceiling * (1.0 - math.exp(-elapsed / self._tau))
        self._last_value = max(self._last_value, self._real_value, min(self._ceiling, simulated))
        return self._last_value

    def complete(self) -> float:
        self._completed = True
        self._real_value = 1.0
        self._last_value = 1.0
        return 1.0


class TaskWatchdog:
    """Coordinates cancellation, timeouts, and observer callbacks across a DAG run."""

    def __init__(self, *, timeout_seconds: float | None = None):
        self.timeout_seconds = float(timeout_seconds) if timeout_seconds is not None else None
        self.cancel_event = threading.Event()
        self._started_at = time.monotonic()
        self._observers: list[Callable[[str, str, dict[str, Any]], None]] = []
        self._lock = threading.Lock()
        self.cancel_reason = ''

    def add_observer(self, callback: Callable[[str, str, dict[str, Any]], None]) -> None:
        with self._lock:
            self._observers.append(callback)

    def emit(self, event: str, node_id: str, detail: dict[str, Any] | None = None) -> None:
        with self._lock:
            obs = list(self._observers)
        payload = dict(detail or {})
        for cb in obs:
            try:
                cb(event, node_id, payload)
            except Exception:
                pass

    def cancel(self, reason: str = 'cancelled') -> None:
        self.cancel_reason = str(reason)
        self.cancel_event.set()
        self.emit('cancelled', '*', {'reason': self.cancel_reason})

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_alive(self, node_id: str = '*') -> None:
        if self.cancel_event.is_set():
            raise DAGCancelledError(self.cancel_reason or f'Task cancelled at node {node_id}')
        if self.timeout_seconds is not None and (time.monotonic() - self._started_at) > self.timeout_seconds:
            self.cancel(f'timeout after {self.timeout_seconds:.2f}s')
            raise DAGTimeoutError(f'Task DAG exceeded timeout ({self.timeout_seconds:.2f}s) at node {node_id}')


@dataclass
class TaskNode:
    node_id: str
    fn: Callable[[dict[str, Any], 'TaskNodeContext'], Any]
    depends_on: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    cacheable: bool = True
    persist_global_cache: bool = False
    max_retries: int = 0
    on_undo: Callable[[Any], None] | None = None


@dataclass
class TaskNodeContext:
    task_id: str
    node_id: str
    params: dict[str, Any]
    watchdog: TaskWatchdog
    _progress_cb: Callable[[float], None]

    @property
    def cancelled(self) -> bool:
        return self.watchdog.is_cancelled()

    def report_progress(self, progress: float) -> None:
        self.watchdog.check_alive(self.node_id)
        self._progress_cb(max(0.0, min(1.0, float(progress))))


@dataclass
class TaskNodeResult:
    node_id: str
    status: str  # completed | cached | failed | cancelled
    output: Any = None
    cache_tier: str = 'miss'
    attempts: int = 0
    elapsed_ms: float = 0.0
    error: str = ''


@dataclass
class TaskGraphResult:
    task_id: str
    ok: bool
    outputs: dict[str, Any]
    node_results: dict[str, TaskNodeResult]
    elapsed_ms: float
    cancelled: bool = False
    error: str = ''


class AITaskDAG:
    """Directed acyclic task graph for multi-stage local/hybrid AI editing pipelines."""

    def __init__(self, task_id: str = 'dag-task'):
        self.task_id = str(task_id)
        self._nodes: dict[str, TaskNode] = {}
        self._last_added: str | None = None

    def add_node(
        self,
        node_id: str,
        fn: Callable[[dict[str, Any], TaskNodeContext], Any],
        *,
        depends_on: tuple[str, ...] | list[str] = (),
        params: dict[str, Any] | None = None,
        cacheable: bool = True,
        persist_global_cache: bool = False,
        max_retries: int = 0,
        on_undo: Callable[[Any], None] | None = None,
    ) -> 'AITaskDAG':
        nid = str(node_id).strip()
        if not nid:
            raise ValueError('node_id must be non-empty')
        if nid in self._nodes:
            raise ValueError(f'Duplicate node_id: {nid}')
        self._nodes[nid] = TaskNode(
            node_id=nid,
            fn=fn,
            depends_on=tuple(str(d) for d in depends_on),
            params=dict(params or {}),
            cacheable=bool(cacheable),
            persist_global_cache=bool(persist_global_cache),
            max_retries=max(0, int(max_retries)),
            on_undo=on_undo,
        )
        self._last_added = nid
        return self

    def then(
        self,
        node_id: str,
        fn: Callable[[dict[str, Any], TaskNodeContext], Any],
        **kwargs: Any,
    ) -> 'AITaskDAG':
        deps = (self._last_added,) if self._last_added is not None else ()
        return self.add_node(node_id, fn, depends_on=deps, **kwargs)

    def join(
        self,
        node_id: str,
        depends_on: list[str] | tuple[str, ...],
        fn: Callable[[dict[str, Any], TaskNodeContext], Any],
        **kwargs: Any,
    ) -> 'AITaskDAG':
        return self.add_node(node_id, fn, depends_on=tuple(depends_on), **kwargs)

    def include_subgraph(self, prefix: str, subgraph: 'AITaskDAG', *, root_depends_on: tuple[str, ...] = ()) -> 'AITaskDAG':
        """Compose a reusable sub-DAG under a namespace prefix without mutating the source subgraph."""
        sub_nodes = subgraph._nodes
        pfx = f'{prefix}.'
        for nid, node in sub_nodes.items():
            prefixed_id = f'{pfx}{nid}'
            deps = tuple(f'{pfx}{d}' for d in node.depends_on) if node.depends_on else tuple(root_depends_on)

            def _wrapped(upstream: dict[str, Any], ctx: TaskNodeContext, _fn=node.fn, _pfx=pfx) -> Any:
                local_up = dict(upstream)
                for k, v in upstream.items():
                    if k.startswith(_pfx):
                        local_up[k[len(_pfx):]] = v
                return _fn(local_up, ctx)

            self.add_node(
                prefixed_id,
                _wrapped,
                depends_on=deps,
                params=dict(node.params),
                cacheable=node.cacheable,
                persist_global_cache=node.persist_global_cache,
                max_retries=node.max_retries,
                on_undo=node.on_undo,
            )
        return self

    def topological_order(self) -> list[str]:
        """Validate dependencies and return a deterministic topological execution order."""
        in_degree: dict[str, int] = {}
        dependents: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, node in self._nodes.items():
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise ValueError(f'Node {nid!r} depends on unknown node {dep!r}')
                dependents[dep].append(nid)
            in_degree[nid] = len(node.depends_on)

        queue = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
        order: list[str] = []
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in sorted(dependents[cur]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(self._nodes):
            raise DAGCycleError('Task dependency graph contains a cycle.')
        return order

    def execute(
        self,
        *,
        cache: ThreeTierTaskCache | None = None,
        watchdog: TaskWatchdog | None = None,
        max_workers: int = 4,
        bridge: ToolTaskBridge | None = None,
        tool_call_id: str | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> TaskGraphResult:
        order = self.topological_order()
        started = time.monotonic()
        wd = watchdog if watchdog is not None else TaskWatchdog()
        total = max(1, len(order))
        node_progress: dict[str, float] = {nid: 0.0 for nid in order}
        progress_lock = threading.Lock()
        from .mascot.bridge import emit_mascot_event
        emit_mascot_event(
            'task_started',
            stage=order[0] if order else 'analyzing',
            progress=0.05,
            message=f'AI DAG ({len(order)} steps)',
            task_id=self.task_id,
            task_name='AI 智能成片管线',
        )

        if bridge is not None and tool_call_id:
            bridge.bind(
                tool_call_id,
                self.task_id,
                'ai_task_dag',
                status='running',
                cancel_callback=lambda: wd.cancel('cancelled via ToolTaskBridge'),
            )

        def _update_overall(nid: str, p: float) -> None:
            with progress_lock:
                node_progress[nid] = max(0.0, min(1.0, float(p)))
                overall = sum(node_progress.values()) / float(total)
            if bridge is not None and tool_call_id:
                bridge.update(self.task_id, progress=overall)
            if progress_callback is not None:
                try:
                    progress_callback(overall, nid)
                except Exception:
                    pass

        outputs: dict[str, Any] = {}
        node_results: dict[str, TaskNodeResult] = {}
        completed_order: list[str] = []
        remaining_deps = {nid: set(self._nodes[nid].depends_on) for nid in order}
        dependents: dict[str, list[str]] = {nid: [] for nid in order}
        for nid in order:
            for dep in self._nodes[nid].depends_on:
                dependents[dep].append(nid)

        def _run_node(node: TaskNode, upstream: dict[str, Any]) -> TaskNodeResult:
            t0 = time.monotonic()
            wd.check_alive(node.node_id)
            wd.emit('node_started', node.node_id, {})
            emit_mascot_event('stage_changed', stage=node.node_id, progress=0.15, message=node.node_id, task_id=self.task_id)

            cache_key = fingerprint_inputs(node.node_id, node.params, upstream) if (cache is not None and node.cacheable) else ''
            if cache is not None and node.cacheable:
                hit, val, tier = cache.get(cache_key, task_id=self.task_id)
                if hit:
                    _update_overall(node.node_id, 1.0)
                    wd.emit('node_cached', node.node_id, {'tier': tier})
                    return TaskNodeResult(
                        node_id=node.node_id,
                        status='cached',
                        output=val,
                        cache_tier=tier,
                        attempts=0,
                        elapsed_ms=(time.monotonic() - t0) * 1000.0,
                    )

            attempts = 0
            last_exc: Exception | None = None
            while attempts <= node.max_retries:
                attempts += 1
                wd.check_alive(node.node_id)
                ctx = TaskNodeContext(
                    task_id=self.task_id,
                    node_id=node.node_id,
                    params=dict(node.params),
                    watchdog=wd,
                    _progress_cb=lambda p, _nid=node.node_id: _update_overall(_nid, p),
                )
                try:
                    val = node.fn(upstream, ctx)
                    wd.check_alive(node.node_id)
                    if cache is not None and node.cacheable:
                        cache.put(cache_key, val, task_id=self.task_id, persist_global=node.persist_global_cache)
                    _update_overall(node.node_id, 1.0)
                    wd.emit('node_completed', node.node_id, {'attempts': attempts})
                    return TaskNodeResult(
                        node_id=node.node_id,
                        status='completed',
                        output=val,
                        cache_tier='miss',
                        attempts=attempts,
                        elapsed_ms=(time.monotonic() - t0) * 1000.0,
                    )
                except (DAGCancelledError, DAGTimeoutError):
                    raise
                except Exception as exc:
                    last_exc = exc
                    if bridge is not None and tool_call_id and attempts <= node.max_retries:
                        bridge.mark_retry(tool_call_id)
                    if attempts > node.max_retries:
                        break
            assert last_exc is not None
            return TaskNodeResult(
                node_id=node.node_id,
                status='failed',
                output=None,
                attempts=attempts,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                error=str(last_exc),
            )

        ready = deque(nid for nid in order if not remaining_deps[nid])
        inflight: dict[Future[TaskNodeResult], str] = {}
        error_msg = ''
        cancelled = False

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix='cutcat-dag') as pool:
            try:
                while ready or inflight:
                    wd.check_alive('*')
                    while ready and len(inflight) < max(1, int(max_workers)):
                        nid = ready.popleft()
                        node = self._nodes[nid]
                        upstream = {dep: outputs[dep] for dep in node.depends_on}
                        fut = pool.submit(_run_node, node, upstream)
                        inflight[fut] = nid

                    if not inflight:
                        break

                    done, _ = wait(inflight.keys(), timeout=0.05, return_when=FIRST_COMPLETED)
                    for fut in done:
                        nid = inflight.pop(fut)
                        res = fut.result()
                        node_results[nid] = res
                        if res.status == 'failed':
                            error_msg = f'Node {nid!r} failed: {res.error}'
                            wd.cancel(error_msg)
                            raise RuntimeError(error_msg)
                        outputs[nid] = res.output
                        completed_order.append(nid)
                        for nxt in dependents[nid]:
                            remaining_deps[nxt].discard(nid)
                            if not remaining_deps[nxt]:
                                ready.append(nxt)
            except (DAGCancelledError, DAGTimeoutError) as exc:
                cancelled = True
                error_msg = str(exc)
            except Exception as exc:
                if not error_msg:
                    error_msg = str(exc)

            # Cancel pending futures and rollback completed nodes with undo hooks on failure/cancel
            if error_msg or cancelled:
                for fut in inflight:
                    fut.cancel()
                for nid in reversed(completed_order):
                    hook = self._nodes[nid].on_undo
                    if hook is not None:
                        try:
                            hook(outputs.get(nid))
                        except Exception:
                            pass

        elapsed_ms = (time.monotonic() - started) * 1000.0
        ok = (not error_msg) and (not cancelled) and len(outputs) == len(order)
        if ok:
            emit_mascot_event('succeeded', stage='exporting', progress=1.0, message='AI DAG complete', task_id=self.task_id)
        elif cancelled:
            emit_mascot_event('paused', message=error_msg or 'Task cancelled', task_id=self.task_id)
        else:
            emit_mascot_event('failed', error=error_msg or 'AI DAG failed', message='AI DAG failed', task_id=self.task_id)
        if bridge is not None and tool_call_id:
            final_status = 'completed' if ok else ('cancelled' if cancelled else 'failed')
            bridge.update(self.task_id, status=final_status, progress=1.0 if ok else None, error=error_msg)

        return TaskGraphResult(
            task_id=self.task_id,
            ok=ok,
            outputs=outputs,
            node_results=node_results,
            elapsed_ms=elapsed_ms,
            cancelled=cancelled,
            error=error_msg,
        )
