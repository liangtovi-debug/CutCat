"""Automated Watch-Folder Ingest & Transcode Queue Processor (Idempotent Manifest Tracking)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .batch_transcode import batch_transcode_files


WATCH_EXTENSIONS = frozenset({'.mp4', '.mov', '.mkv', '.avi', '.mxf', '.webm', '.ts', '.m2ts'})


@dataclass(frozen=True)
class WatchScanSummary:
    scanned_files: int
    newly_processed: int
    skipped_existing: int
    outputs: tuple[Path, ...]
    errors: tuple[str, ...]


def _file_signature(path: Path) -> str:
    st = path.stat()
    return f'{path.name}|{st.st_size}|{int(st.st_mtime)}'


def process_watch_folder_once(
    watch_dir: str | Path,
    output_dir: str | Path,
    *,
    preset_key: str = 'proxy_720p',
    manifest_path: str | Path | None = None,
) -> WatchScanSummary:
    """Scan ``watch_dir`` for new media files, transcode only unseen files & update persistent manifest."""
    w_dir = Path(watch_dir).expanduser()
    if not w_dir.is_dir():
        raise ValueError('Watch folder does not exist.')
    o_dir = Path(output_dir).expanduser()
    o_dir.mkdir(parents=True, exist_ok=True)
    m_path = Path(manifest_path).expanduser() if manifest_path else (o_dir / '.cutcat_watch_state.json')

    seen: dict[str, str] = {}
    if m_path.is_file():
        try:
            seen = dict(json.loads(m_path.read_text(encoding='utf-8')))
        except Exception:
            seen = {}

    candidates = sorted(
        [p for p in w_dir.iterdir() if p.is_file() and p.suffix.lower() in WATCH_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )
    to_run: list[Path] = []
    skipped = 0
    for p in candidates:
        sig = _file_signature(p)
        if seen.get(p.name) == sig:
            skipped += 1
        else:
            to_run.append(p)

    outputs: list[Path] = []
    errors: list[str] = []
    if to_run:
        results = batch_transcode_files(to_run, o_dir, preset_key, overwrite=True)
        for src, res in zip(to_run, results):
            if res.ok and res.output_path is not None:
                outputs.append(res.output_path)
                seen[src.name] = _file_signature(src)
            else:
                errors.append(f'{src.name}: {res.error}')
        m_path.write_text(json.dumps(seen, ensure_ascii=False, indent=2), encoding='utf-8')

    return WatchScanSummary(
        scanned_files=len(candidates),
        newly_processed=len(outputs),
        skipped_existing=skipped,
        outputs=tuple(outputs),
        errors=tuple(errors),
    )
