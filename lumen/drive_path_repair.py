"""Non-destructive media path repair for relocated folders and Windows drive-letter changes.

When external storage (e.g. G:\\ -> H:\\) remounts under a different drive letter
or a project directory is moved with its media folder, this utility locates exact
local replacements without ever touching UNC/network paths or modifying source files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import string
import sys
from typing import Any, Iterable

_DRIVE_PATH_RE = re.compile(r'^([A-Za-z]):([\\/].+)$')


@dataclass(frozen=True)
class RepairedMediaEntry:
    media_id: str
    media_name: str
    old_path: str
    new_path: str
    strategy: str  # drive_remap | project_relative


@dataclass
class PathRepairReport:
    checked: int = 0
    already_online: int = 0
    repaired: list[RepairedMediaEntry] = field(default_factory=list)
    still_missing: list[str] = field(default_factory=list)

    @property
    def repaired_count(self) -> int:
        return len(self.repaired)


def _is_network_or_uri(raw: str) -> bool:
    s = str(raw or '').strip()
    if not s or s.startswith(('\\\\', '//')):
        return True
    m = re.match(r'^([A-Za-z][A-Za-z0-9+.-]*):', s)
    if m and not (len(m.group(1)) == 1 and len(s) > 2 and s[2] in '/\\'):
        return True
    return False


def discover_local_drive_roots() -> tuple[Path, ...]:
    """Enumerate mounted local drive roots safely (Windows A:..Z:, POSIX /Volumes or /mnt)."""
    roots: list[Path] = []
    if sys.platform == 'win32':
        for letter in string.ascii_uppercase:
            cand = Path(f'{letter}:\\')
            try:
                if os.path.isdir(str(cand)):
                    roots.append(cand)
            except OSError:
                continue
    else:
        for base in (Path('/Volumes'), Path('/mnt'), Path('/media')):
            try:
                if base.is_dir():
                    for child in sorted(base.iterdir()):
                        if child.is_dir():
                            roots.append(child)
            except OSError:
                continue
    return tuple(roots)


def _suffix_relative_parts(raw_path: str) -> tuple[str, ...]:
    """Return normalized relative path components after drive letter or root slash."""
    normalized = str(raw_path).replace('\\', '/')
    m = _DRIVE_PATH_RE.match(str(raw_path))
    if m:
        rel = m.group(2).lstrip('\\/').replace('\\', '/')
        return tuple(p for p in rel.split('/') if p and p != '.')
    rel = normalized.lstrip('/')
    return tuple(p for p in rel.split('/') if p and p != '.')


def find_relocated_file(
    missing_path: str,
    *,
    project_path: str | Path | None = None,
    candidate_roots: Iterable[str | Path] | None = None,
) -> tuple[Path | None, str]:
    """Locate an exact relocated local file for ``missing_path`` without mutating disk."""
    raw = str(missing_path or '').strip()
    if _is_network_or_uri(raw):
        return None, ''

    parts = _suffix_relative_parts(raw)
    if not parts:
        return None, ''

    roots = tuple(Path(r) for r in candidate_roots) if candidate_roots is not None else discover_local_drive_roots()

    # Strategy 1: Exact same relative path on another mounted drive/root (e.g. G:\foo\bar.mp4 -> H:\foo\bar.mp4)
    for root in roots:
        cand = root.joinpath(*parts)
        try:
            if cand.is_file():
                return cand, 'drive_remap'
        except OSError:
            continue

    # Strategy 2: Project-relative match (same filename or trailing 2-3 path segments beside .lumen)
    if project_path is not None:
        proj_dir = Path(project_path).expanduser().parent
        if proj_dir.is_dir():
            for tail_len in (min(3, len(parts)), min(2, len(parts)), 1):
                cand = proj_dir.joinpath(*parts[-tail_len:])
                try:
                    if cand.is_file():
                        return cand, 'project_relative'
                except OSError:
                    continue
            # Also check common 'media' / 'assets' subfolders beside the project
            fname = parts[-1]
            for sub in ('media', 'Media', 'footage', 'assets'):
                cand = proj_dir / sub / fname
                try:
                    if cand.is_file():
                        return cand, 'project_relative'
                except OSError:
                    continue

    return None, ''


def repair_relocated_media_paths(
    project: Any,
    *,
    project_path: str | Path | None = None,
    candidate_roots: Iterable[str | Path] | None = None,
    dry_run: bool = False,
) -> PathRepairReport:
    """Scan ``project.media`` and repair offline local paths whose storage root moved."""
    report = PathRepairReport()
    roots = tuple(Path(r) for r in candidate_roots) if candidate_roots is not None else discover_local_drive_roots()

    for media in getattr(project, 'media', ()) or ():
        if getattr(media, 'compound_id', ''):
            continue
        raw = str(getattr(media, 'path', '') or '').strip()
        if not raw:
            continue
        report.checked += 1
        if _is_network_or_uri(raw):
            report.still_missing.append(raw)
            continue
        try:
            if Path(raw).is_file():
                report.already_online += 1
                continue
        except OSError:
            pass

        found, strategy = find_relocated_file(raw, project_path=project_path, candidate_roots=roots)
        if found is not None:
            new_str = str(found)
            if not dry_run:
                media.path = new_str
            report.repaired.append(RepairedMediaEntry(
                media_id=str(getattr(media, 'id', '')),
                media_name=str(getattr(media, 'name', '')),
                old_path=raw,
                new_path=new_str,
                strategy=strategy,
            ))
        else:
            report.still_missing.append(raw)
    return report
