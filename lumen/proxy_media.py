"""Persistent, source-identity-bound proxy media registry."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import hashlib
import os
import threading
import uuid
from . import media_process as subprocess
from .media import ffmpeg_binary, probe

_REGISTRY_LOCK = threading.RLock()


def proxy_root(settings):
    configured = settings.value('proxy/root', '')
    return Path(configured).expanduser() if configured else Path.home() / 'CutCat' / 'proxies'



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
    proxy_size: int
    proxy_mtime_ns: int
    source_ctime_ns: int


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
        self._records.clear()
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding='utf-8'))
            rows = payload.get('records', [])
            # Legacy files lack proxy identity and can point to overwritten data.
            if not isinstance(rows, list) or payload.get('schema') != 2:
                return
            for row in rows:
                record = ProxyRecord(**row)
                self._records[record.source] = record
        except (OSError, ValueError, TypeError, KeyError):
            self._records = {}

    def _save(self):
        payload = {'schema': 2, 'records': [asdict(record) for record in self._records.values()]}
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
        if source_path.samefile(proxy_path):
            raise ValueError('A proxy must be a separate file.')
        record = ProxyRecord(str(source_path), str(proxy_path), *_identity(source_path),
                             int(width), int(height), str(codec),
                             datetime.now(timezone.utc).isoformat(), *_identity(proxy_path),
                             source_path.stat().st_ctime_ns)
        with _REGISTRY_LOCK:
            self._load()
            if any(Path(r.proxy) == proxy_path and Path(r.source) != source_path for r in self._records.values()):
                raise ValueError('This proxy is attached to another source.')
            self._records[str(source_path)] = record
            self._save()
        return record

    def generate(self, source: str | Path, *, width: int = 1280, height: int = 720,
                 fps: str | None = None, timeout: int = 1800, cancel=None) -> ProxyRecord:
        """Build a display-aspect preserving proxy and atomically publish it."""
        def check():
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Proxy generation cancelled.')
        check()
        source_path = Path(source).expanduser().resolve(strict=True)
        initial = _identity(source_path)
        identity = (os.path.normcase(str(source_path)), initial, width, height, fps, 'h264-v2')
        token = hashlib.sha256(repr(identity).encode('utf8')).hexdigest()[:24]
        target = self.root / f'{source_path.stem[:42]}-{token}.mp4'
        temporary = self.root / f'.{uuid.uuid4().hex}.partial.mp4'
        # Fit the display aspect ratio into even dimensions before setting SAR=1.
        # FFmpeg 7.x has no scale=reset_sar option, and fitting DAR avoids baking
        # letterbox bars into portrait media while handling anamorphic sources.
        w_lim, h_lim = int(width), int(height)
        fitted_w = f"'max(2,trunc(min({w_lim},{h_lim}*dar)/2)*2)'"
        fitted_h = f"'max(2,trunc(min({h_lim},{w_lim}/dar)/2)*2)'"
        vf = f'scale=w={fitted_w}:h={fitted_h},setsar=1'
        command = [ffmpeg_binary(), '-n', '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
                   '-i', str(source_path), '-map', '0:V:0', '-map', '0:a:0?',
                   '-vf', vf, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                   '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k']
        command += ['-r', str(fps)] if fps else ['-fps_mode', 'passthrough']
        try:
            result = subprocess.run_cancellable([*command, str(temporary)], check_cancel=check,
                                                capture_output=True, timeout=timeout)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors='replace')[-1000:])
            generated = probe(temporary)
            if not generated.has_video or _identity(source_path) != initial:
                raise ValueError('Source changed while creating the proxy.')
            check()
            with _REGISTRY_LOCK:
                self._load()
                old = self._records.get(str(source_path))
                if target.exists() and not (old and Path(old.proxy) == target and self.resolve(source_path)):
                    target = self.root / f'{token}-{uuid.uuid4().hex}.mp4'
                temporary.replace(target)
                return self.register(source_path, target, width=generated.width, height=generated.height)
        finally:
            temporary.unlink(missing_ok=True)

    def resolve(self, source: str | Path) -> Path | None:
        try:
            source_path = Path(source).expanduser().resolve()
            record = self._records.get(str(source_path))
            if (record is None or _identity(source_path) != (record.source_size, record.source_mtime_ns)
                    or source_path.stat().st_ctime_ns != record.source_ctime_ns
                    or _identity(Path(record.proxy)) != (record.proxy_size, record.proxy_mtime_ns)):
                return None
            return Path(record.proxy)
        except (OSError, ValueError):
            return None

    def forget(self, source: str | Path) -> None:
        with _REGISTRY_LOCK:
            self._load()
            self._records.pop(str(Path(source).expanduser().resolve()), None)
            self._save()

    def records(self) -> tuple[ProxyRecord, ...]:
        return tuple(self._records.values())
