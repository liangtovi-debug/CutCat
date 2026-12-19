"""Persistent, source-identity-bound proxy media registry."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class ProxyRecord:
    source: str
    proxy: str
    source_size: int
    source_mtime_ns: int
    width: int
    height: int
    codec: str
    created_utc: str


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_size, info.st_mtime_ns


class ProxyMediaStore:
    """Keep proxies separate from projects and refuse stale associations."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'registry.json'
        self._records: dict[str, ProxyRecord] = {}
        self._load()

    def _load(self):
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding='utf-8'))
            rows = payload.get('records', [])
            if not isinstance(rows, list):
                return
            for row in rows:
                record = ProxyRecord(**row)
                self._records[record.source] = record
        except (OSError, ValueError, TypeError, KeyError):
            self._records = {}

    def _save(self):
        payload = {'schema': 1, 'records': [asdict(record) for record in self._records.values()]}
        fd, temporary = tempfile.mkstemp(prefix='.proxy-registry-', suffix='.tmp', dir=self.root)
        try:
            with open(fd, 'w', encoding='utf-8', closefd=True) as stream:
                json.dump(payload, stream, ensure_ascii=True, separators=(',', ':'))
                stream.write('\n')
                stream.flush()
            Path(temporary).replace(self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def register(self, source: str | Path, proxy: str | Path, *, width: int, height: int,
                 codec: str = 'h264') -> ProxyRecord:
        source_path = Path(source).expanduser().resolve()
        proxy_path = Path(proxy).expanduser().resolve()
        if not source_path.is_file() or not proxy_path.is_file():
            raise FileNotFoundError('Proxy registration requires existing source and proxy files')
        size, mtime = _identity(source_path)
        record = ProxyRecord(str(source_path), str(proxy_path), size, mtime,
                             int(width), int(height), str(codec),
                             datetime.now(timezone.utc).isoformat())
        self._records[str(source_path)] = record
        self._save()
        return record

    def resolve(self, source: str | Path) -> Path | None:
        source_path = Path(source).expanduser().resolve()
        record = self._records.get(str(source_path))
        if record is None or not source_path.is_file() or not Path(record.proxy).is_file():
            return None
        if _identity(source_path) != (record.source_size, record.source_mtime_ns):
            return None
        return Path(record.proxy)

    def forget(self, source: str | Path) -> None:
        self._records.pop(str(Path(source).expanduser().resolve()), None)
        self._save()

    def records(self) -> tuple[ProxyRecord, ...]:
        return tuple(self._records.values())

