"""Project Collect & Archive (portable self-contained bundle / ZIP), Unused Media Cleanup & Batch Relink."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Callable
import zipfile


@dataclass(frozen=True)
class ArchiveResult:
    output_path: Path
    project_file: Path | None
    copied_files: int
    total_bytes: int
    missing_sources: tuple[str, ...]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _unique_dest(folder: Path, src: Path, used: set[str]) -> Path:
    name = src.name
    stem, suf = src.stem, src.suffix
    idx = 1
    while name.lower() in used:
        name = f'{stem}_{idx}{suf}'
        idx += 1
    used.add(name.lower())
    return folder / name


def find_unused_media(project) -> list:
    """Return Media items not referenced by any timeline clip or nested compound clip."""
    used_ids = {c.media_id for c in project.clips}
    for comp in getattr(project, 'compounds', ()):
        sub = comp.sub_project if isinstance(comp.sub_project, dict) else {}
        for clip in sub.get('clips', ()):
            if isinstance(clip, dict) and clip.get('media_id'):
                used_ids.add(str(clip['media_id']))
    return [m for m in project.media if m.id not in used_ids and not getattr(m, 'compound_id', '')]


def remove_unused_media(editor) -> int:
    """Remove all unreferenced Media bin entries in a single Undo step."""
    unused = find_unused_media(editor.project)
    if not unused:
        return 0
    unused_ids = {m.id for m in unused}
    def change():
        before = len(editor.project.media)
        editor.project.media[:] = [m for m in editor.project.media if m.id not in unused_ids]
        return before - len(editor.project.media)
    return editor._commit(change)


def batch_relink_offline_media(editor, search_dir: str | Path) -> tuple[int, list[str]]:
    """Scan ``search_dir`` recursively and relink missing project media files by filename in 1 Undo."""
    root = Path(search_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('Relink folder does not exist.')
    missing = [
        m for m in editor.project.media
        if not getattr(m, 'compound_id', '') and not Path(m.path).expanduser().is_file()
    ]
    if not missing:
        return 0, []
    index: dict[str, Path] = {}
    for p in root.rglob('*'):
        if p.is_file():
            key = p.name.lower()
            index.setdefault(key, p)
    relinked: list[tuple[str, str]] = []
    still_missing: list[str] = []
    for m in missing:
        target = index.get(Path(m.path).name.lower()) or index.get(m.name.lower())
        if target is not None:
            relinked.append((m.id, str(target)))
        else:
            still_missing.append(m.name)
    if relinked:
        mapping = dict(relinked)
        def change():
            for m in editor.project.media:
                if m.id in mapping:
                    m.path = mapping[m.id]
            return len(mapping)
        editor._commit(change)
    return len(relinked), still_missing


def collect_and_archive_project(
    project,
    destination: str | Path,
    *,
    as_zip: bool = False,
    include_unused: bool = False,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> ArchiveResult:
    """Collect project JSON + all referenced media/LUT/sticker assets into a self-contained folder or ZIP."""
    dest = Path(destination).expanduser().absolute()
    if as_zip:
        if dest.suffix.lower() != '.zip':
            dest = dest.with_suffix('.zip')
        if dest.exists():
            raise ValueError('Output archive already exists. Choose a new filename.')
        work_dir = dest.parent / f'.cutcat-archive-{dest.stem}'
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        if dest.exists() and any(dest.iterdir()):
            raise ValueError('Choose an empty folder for project archive.')
        dest.mkdir(parents=True, exist_ok=True)
        work_dir = dest

    try:
        bundled = deepcopy(project)
        if not include_unused:
            unused_ids = {m.id for m in find_unused_media(bundled)}
            bundled.media = [m for m in bundled.media if m.id not in unused_ids]

        media_dir = work_dir / 'media'
        assets_dir = work_dir / 'assets'
        media_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)

        copied_map: dict[str, Path] = {}
        used_media_names: set[str] = set()
        used_asset_names: set[str] = set()
        manifest_files: list[dict] = []
        missing: list[str] = []
        total_bytes = 0

        def stage_file(raw_path: str, folder: Path, used_names: set[str]) -> str | None:
            nonlocal total_bytes
            if not raw_path:
                return None
            src = Path(raw_path).expanduser()
            if not src.is_file():
                missing.append(raw_path)
                return None
            key = str(src.resolve())
            if key in copied_map:
                return str(copied_map[key])
            target = _unique_dest(folder, src, used_names)
            shutil.copy2(src, target)
            size = target.stat().st_size
            total_bytes += size
            copied_map[key] = target
            manifest_files.append({
                'relative_path': target.relative_to(work_dir).as_posix(),
                'original_name': src.name,
                'bytes': size,
                'sha256': _sha256(target),
            })
            return str(target)

        total_items = max(1, len(bundled.media) + len(bundled.clips) + len(getattr(bundled, 'overlays', ())))
        done = 0
        for m in bundled.media:
            if cancel is not None and cancel.is_set():
                raise RuntimeError('Project archive cancelled.')
            if not getattr(m, 'compound_id', ''):
                new_path = stage_file(m.path, media_dir, used_media_names)
                if new_path:
                    m.path = new_path
                if getattr(m, 'proxy_path', ''):
                    m.proxy_path = ''
            done += 1
            if progress:
                progress(min(0.8, done / total_items * 0.8))

        for c in bundled.clips:
            if c.grade.lut_path:
                new_lut = stage_file(c.grade.lut_path, assets_dir, used_asset_names)
                if new_lut:
                    c.grade.lut_path = new_lut
            done += 1

        for ec in getattr(bundled, 'effect_clips', ()):
            g = getattr(ec, 'grade', None)
            if g is not None and getattr(g, 'lut_path', ''):
                new_lut = stage_file(g.lut_path, assets_dir, used_asset_names)
                if new_lut:
                    g.lut_path = new_lut

        for ov in getattr(bundled, 'overlays', ()):
            if ov.asset_path:
                new_ov = stage_file(ov.asset_path, assets_dir, used_asset_names)
                if new_ov:
                    ov.asset_path = new_ov
            done += 1

        safe_name = ''.join(ch for ch in (bundled.name or 'project') if ch.isalnum() or ch in (' ', '_', '-')).strip() or 'project'
        proj_path = work_dir / f'{safe_name}.lumen'
        proj_path.write_text(json.dumps(bundled.to_dict(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        manifest = {
            'schema': 1,
            'project_file': proj_path.name,
            'copied_files': len(manifest_files),
            'total_bytes': total_bytes,
            'missing_sources': missing,
            'files': manifest_files,
        }
        (work_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

        if as_zip:
            with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for p in sorted(work_dir.rglob('*')):
                    if p.is_file():
                        zf.write(p, p.relative_to(work_dir).as_posix())
            shutil.rmtree(work_dir, ignore_errors=True)
            if progress:
                progress(1.0)
            return ArchiveResult(dest, None, len(manifest_files), total_bytes, tuple(missing))

        if progress:
            progress(1.0)
        return ArchiveResult(work_dir, proj_path, len(manifest_files), total_bytes, tuple(missing))
    except Exception:
        if as_zip and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        raise
