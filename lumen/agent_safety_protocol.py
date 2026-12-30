"""Agent & MCP mutation safety protocol: optimistic revision locking, dry-run diff,
idempotent request deduplication, and tool-call ↔ background-task lifecycle bridge.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import threading
import time
from typing import Any, Callable


class OptimisticRevisionError(ValueError):
    """Raised when a mutating MCP/Agent request targets a stale project revision."""

    def __init__(self, expected_revision: int, actual_revision: int, session_id: str = ''):
        self.expected_revision = int(expected_revision)
        self.actual_revision = int(actual_revision)
        self.session_id = str(session_id or '')
        super().__init__(
            f'Revision conflict: expected revision {self.expected_revision}, '
            f'but live project is at revision {self.actual_revision}. Refresh project state and retry.'
        )


class IdempotencyConflictError(ValueError):
    """Raised when the same request_id is reused with different tool or arguments."""

    def __init__(self, request_id: str):
        self.request_id = str(request_id)
        super().__init__(
            f'Idempotency conflict: request_id {self.request_id!r} was already used with different parameters.'
        )


def request_fingerprint(tool_name: str, payload: dict[str, Any]) -> str:
    """Compute a stable SHA-256 fingerprint for idempotency payload matching."""
    canonical = json.dumps({'tool': str(tool_name), 'args': payload}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


class IdempotencyLedger:
    """Thread-safe bounded LRU ledger preventing duplicate execution of retried requests."""

    def __init__(self, max_entries: int = 256):
        self._max_entries = max(8, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()

    def lookup(self, request_id: str, tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        rid = str(request_id or '').strip()
        if not rid:
            return None
        fp = request_fingerprint(tool_name, payload)
        with self._lock:
            found = self._entries.get(rid)
            if found is None:
                return None
            saved_fp, saved_result = found
            if saved_fp != fp:
                raise IdempotencyConflictError(rid)
            self._entries.move_to_end(rid)
            replayed = dict(saved_result)
            replayed['idempotent_replay'] = True
            return replayed

    def record(self, request_id: str, tool_name: str, payload: dict[str, Any], result: dict[str, Any]) -> None:
        rid = str(request_id or '').strip()
        if not rid:
            return
        fp = request_fingerprint(tool_name, payload)
        with self._lock:
            self._entries[rid] = (fp, dict(result))
            self._entries.move_to_end(rid)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def summarize_project_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute a concise, human- & LLM-readable summary of timeline mutations."""
    before_clips = {str(c.get('id', '')): c for c in (before.get('clips') or []) if isinstance(c, dict)}
    after_clips = {str(c.get('id', '')): c for c in (after.get('clips') or []) if isinstance(c, dict)}

    added_ids = sorted(cid for cid in after_clips if cid not in before_clips)
    removed_ids = sorted(cid for cid in before_clips if cid not in after_clips)
    modified_ids = sorted(
        cid for cid in after_clips
        if cid in before_clips and after_clips[cid] != before_clips[cid]
    )

    before_fx = len(before.get('effect_clips') or [])
    after_fx = len(after.get('effect_clips') or [])
    before_cap = len(before.get('captions') or [])
    after_cap = len(after.get('captions') or [])
    before_media = len(before.get('media') or [])
    after_media = len(after.get('media') or [])

    canvas_before = (before.get('width'), before.get('height'))
    canvas_after = (after.get('width'), after.get('height'))

    return {
        'changed': before != after,
        'clip_count_before': len(before_clips),
        'clip_count_after': len(after_clips),
        'added_clip_ids': added_ids,
        'removed_clip_ids': removed_ids,
        'modified_clip_ids': modified_ids,
        'fx_clip_delta': after_fx - before_fx,
        'caption_delta': after_cap - before_cap,
        'media_delta': after_media - before_media,
        'canvas_changed': canvas_before != canvas_after,
        'canvas_after': list(canvas_after),
    }


@dataclass
class ToolTaskRecord:
    tool_call_id: str
    task_id: str
    tool_name: str
    status: str = 'queued'
    progress: float = 0.0
    retry_count: int = 0
    error: str = ''
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, Any]:
        return {
            'tool_call_id': self.tool_call_id,
            'task_id': self.task_id,
            'tool_name': self.tool_name,
            'status': self.status,
            'progress': round(float(self.progress), 4),
            'retry_count': int(self.retry_count),
            'error': self.error,
        }


class ToolTaskBridge:
    """Bidirectional registry mapping Agent tool_call_id <-> background task/node ID."""

    def __init__(self, max_records: int = 512):
        self._max_records = max(16, int(max_records))
        self._lock = threading.Lock()
        self._by_tool_call: OrderedDict[str, ToolTaskRecord] = OrderedDict()
        self._task_to_tool: dict[str, str] = {}
        self._cancel_hooks: dict[str, Callable[[], None]] = {}

    def bind(
        self,
        tool_call_id: str,
        task_id: str,
        tool_name: str,
        *,
        status: str = 'running',
        cancel_callback: Callable[[], None] | None = None,
    ) -> ToolTaskRecord:
        tcid = str(tool_call_id).strip()
        tid = str(task_id).strip()
        if not tcid or not tid:
            raise ValueError('Both tool_call_id and task_id must be non-empty.')
        with self._lock:
            rec = ToolTaskRecord(tool_call_id=tcid, task_id=tid, tool_name=str(tool_name), status=status)
            self._by_tool_call[tcid] = rec
            self._by_tool_call.move_to_end(tcid)
            self._task_to_tool[tid] = tcid
            if cancel_callback is not None:
                self._cancel_hooks[tid] = cancel_callback
            while len(self._by_tool_call) > self._max_records:
                old_tcid, old_rec = self._by_tool_call.popitem(last=False)
                self._task_to_tool.pop(old_rec.task_id, None)
                self._cancel_hooks.pop(old_rec.task_id, None)
            return rec

    def get_task_id(self, tool_call_id: str) -> str | None:
        with self._lock:
            rec = self._by_tool_call.get(str(tool_call_id))
            return rec.task_id if rec is not None else None

    def get_tool_call_id(self, task_id: str) -> str | None:
        with self._lock:
            return self._task_to_tool.get(str(task_id))

    def update(self, task_id: str, *, status: str | None = None, progress: float | None = None, error: str | None = None) -> ToolTaskRecord | None:
        with self._lock:
            tcid = self._task_to_tool.get(str(task_id))
            if tcid is None:
                return None
            rec = self._by_tool_call.get(tcid)
            if rec is None:
                return None
            if status is not None:
                rec.status = str(status)
            if progress is not None:
                rec.progress = max(0.0, min(1.0, float(progress)))
            if error is not None:
                rec.error = str(error)
            rec.updated_at = time.monotonic()
            return rec

    def mark_retry(self, tool_call_id: str) -> int:
        with self._lock:
            rec = self._by_tool_call.get(str(tool_call_id))
            if rec is None:
                return 0
            rec.retry_count += 1
            rec.updated_at = time.monotonic()
            return rec.retry_count

    def cancel_by_tool_call_id(self, tool_call_id: str) -> bool:
        cb: Callable[[], None] | None = None
        with self._lock:
            rec = self._by_tool_call.get(str(tool_call_id))
            if rec is None:
                return False
            cb = self._cancel_hooks.get(rec.task_id)
            rec.status = 'cancelled'
            rec.updated_at = time.monotonic()
        if cb is not None:
            cb()
        return True

    def status_for_tool_call(self, tool_call_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._by_tool_call.get(str(tool_call_id))
            return rec.to_dict() if rec is not None else None

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_dict() for r in self._by_tool_call.values()]
