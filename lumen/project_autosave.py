"""Incremental non-blocking project autosave & LRU cache quota enforcement.

Designed for long-form timelines (2+ hours, 1,000+ clips):
- Computes a fast structural digest before touching disk, skipping redundant writes.
- Serializes JSON snapshots on a background worker thread so the Qt UI thread never stalls.
- Enforces bounded disk cache quotas via strict LRU eviction across smart render & proxy caches.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any


@dataclass(frozen=True)
class CacheEvictionReport:
    directory: Path
    quota_bytes: int
    before_bytes: int
    after_bytes: int
    evicted_files: int
    kept_files: int


def enforce_disk_cache_quota(
    cache_dir: str | Path,
    *,
    max_bytes: int = 4 * 1024 ** 3,
    protected_names: frozenset[str] = frozenset(),
    suffixes: tuple[str, ...] = ('.mp4', '.mov', '.mkv', '.wav', '.png', '.jpg', '.bin', '.cache'),
) -> CacheEvictionReport:
    """Enforce an LRU disk quota on ``cache_dir``, evicting oldest files first."""
    root = Path(cache_dir)
    quota = max(1024 * 1024, int(max_bytes))
    if not root.is_dir():
        return CacheEvictionReport(root, quota, 0, 0, 0, 0)
    entries: list[tuple[float, int, Path]] = []
    total = 0
    for child in root.rglob('*'):
        if not child.is_file() or child.is_symlink():
            continue
        if suffixes and child.suffix.lower() not in suffixes:
            continue
        try:
            st = child.stat()
        except OSError:
            continue
        total += st.st_size
        entries.append((st.st_mtime, st.st_size, child))
    before = total
    if total <= quota:
        return CacheEvictionReport(root, quota, before, total, 0, len(entries))
    entries.sort(key=lambda item: item[0])
    evicted = 0
    kept = len(entries)
    for _mtime, size, path in entries:
        if total <= quota:
            break
        if path.name in protected_names:
            continue
        try:
            path.unlink()
            total -= size
            evicted += 1
            kept -= 1
        except OSError:
            continue
    return CacheEvictionReport(root, quota, before, max(0, total), evicted, kept)


class IncrementalProjectAutosaver:
    """Delta-aware background project autosaver that never blocks the UI thread."""

    def __init__(self, target_dir: str | Path, *, max_snapshots: int = 12):
        self.target_dir = Path(target_dir)
        self.max_snapshots = max(2, int(max_snapshots))
        self._lock = threading.Lock()
        self._last_digest: str = ''
        self._last_revision: int = -1
        self._last_sections: dict[str, str] = {}
        self._writes_completed: int = 0
        self._writes_skipped: int = 0
        self._commit_lock = threading.Lock()
        self._pending_threads: set[threading.Thread] = set()
        self._request_generation = 0
        self._pending_thread: threading.Thread | None = None

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                'writes_completed': self._writes_completed,
                'writes_skipped': self._writes_skipped,
                'last_revision': self._last_revision,
            }

    @staticmethod
    def compute_section_digests(project_dict: dict[str, Any]) -> tuple[str, dict[str, str]]:
        section_hashes: dict[str, str] = {}
        overall = hashlib.sha256()
        for key in sorted(project_dict.keys()):
            blob = json.dumps(project_dict[key], sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            h = hashlib.sha256(blob).hexdigest()
            section_hashes[key] = h
            overall.update(key.encode('utf-8'))
            overall.update(b':')
            overall.update(h.encode('ascii'))
            overall.update(b'\n')
        return overall.hexdigest(), section_hashes

    def save_if_changed(
        self,
        project_dict: dict[str, Any],
        *,
        revision: int,
        project_key: str = 'active',
        async_write: bool = True,
    ) -> dict[str, Any]:
        """Persist only changed top-level project sections + compact manifest atomically."""
        digest, section_hashes = self.compute_section_digests(project_dict)
        with self._lock:
            if digest == self._last_digest and revision == self._last_revision:
                self._writes_skipped += 1
                return {'written': False, 'skipped': True, 'digest': digest, 'changed_sections': []}
            self._request_generation += 1
            generation = self._request_generation
            changed = [k for k, h in section_hashes.items() if self._last_sections.get(k) != h]
            removed = [k for k in self._last_sections if k not in section_hashes]
            payload = {k: project_dict[k] for k in changed}
            manifest = {
                'schema': 1,
                'project_key': str(project_key),
                'revision': int(revision),
                'digest': digest,
                'updated_at': time.time(),
                'sections': dict(section_hashes),
            }

        def _commit() -> None:
            try:
                # Serialize the full file transaction. A concurrent prune must
                # never remove another writer's temporary section file.
                with self._commit_lock:
                    with self._lock:
                        if generation != self._request_generation:
                            return
                    self.target_dir.mkdir(parents=True, exist_ok=True)
                    sections_dir = self.target_dir / 'sections'
                    sections_dir.mkdir(parents=True, exist_ok=True)
                    for key in changed:
                        sec_hash = section_hashes[key]
                        sec_path = sections_dir / f'{key}.{sec_hash[:16]}.json'
                        if not sec_path.is_file():
                            tmp = sec_path.with_suffix('.tmp')
                            tmp.write_text(
                                json.dumps(payload[key], ensure_ascii=False, separators=(',', ':')),
                                encoding='utf-8',
                            )
                            os.replace(tmp, sec_path)
                    manifest_path = self.target_dir / f'{project_key}.manifest.json'
                    tmp_m = manifest_path.with_suffix('.tmp')
                    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
                    os.replace(tmp_m, manifest_path)
                    # Prune unreferenced old section blobs beyond active manifest
                    active_files = {f'{k}.{h[:16]}.json' for k, h in section_hashes.items()}
                    for old in sections_dir.glob('*.json'):
                        if old.name not in active_files:
                            try:
                                old.unlink()
                            except OSError:
                                pass
                    with self._lock:
                        self._last_digest = digest
                        self._last_revision = revision
                        self._last_sections = dict(section_hashes)
                        self._writes_completed += 1
            finally:
                with self._lock:
                    self._pending_threads.discard(threading.current_thread())

        if async_write:
            t = threading.Thread(target=_commit, name='cutcat-delta-autosave', daemon=True)
            with self._lock:
                self._pending_thread = t
                self._pending_threads.add(t)
            t.start()
        else:
            _commit()
        return {
            'written': True,
            'skipped': False,
            'digest': digest,
            'changed_sections': changed,
            'removed_sections': removed,
        }

    def wait_idle(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._lock:
                threads = tuple(self._pending_threads)
            if not threads:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            for thread in threads:
                thread.join(timeout=remaining)

    def reconstruct(self, project_key: str = 'active') -> dict[str, Any]:
        """Reconstruct the full project dict from the latest incremental manifest + section blobs."""
        manifest_path = self.target_dir / f'{project_key}.manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        sections_dir = self.target_dir / 'sections'
        rebuilt: dict[str, Any] = {}
        for key, sec_hash in manifest['sections'].items():
            sec_path = sections_dir / f'{key}.{sec_hash[:16]}.json'
            rebuilt[key] = json.loads(sec_path.read_text(encoding='utf-8'))
        digest, _ = self.compute_section_digests(rebuilt)
        if digest != manifest['digest']:
            raise ValueError('Incremental autosave integrity digest mismatch')
        return rebuilt
