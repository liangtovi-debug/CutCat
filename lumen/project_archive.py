"""Project Collect & Archive (portable self-contained bundle / ZIP), Unused Media Cleanup & Batch Relink."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
import unicodedata
from typing import Callable
import zipfile

from .archive_publish import _inventory, publish_archive
from .derived_media import managed_source
from .file_identity import is_plain_file, path_matches_descriptor, same_file_state
from .model import Project, _project_trees, _serialized_paths
from .preview_file_input import local_file
from .sticker_assets import sticker_input_paths, verify_sticker


@dataclass(frozen=True)
class ArchiveResult:
    output_path: Path
    project_file: Path | None
    copied_files: int
    total_bytes: int
    missing_sources: tuple[str, ...]


def _referenced_media(tree):
    """Back an inner clip only with *its own* source, even after a relink."""
    for sub in _project_trees(tree):
        ids = {item['media_id'] for kind in ('clips', 'source_ranges') for item in sub.get(kind, ())}
        for m in sub.get('media', ()):
            if m['id'] in ids:
                yield m['id'], m['path']


def find_unused_media(project) -> list:
    """Keep saved selections and the backing media of nested compounds."""
    used_ids = {c.media_id for c in (*project.clips, *project.source_ranges)}
    nested = {ref for comp in project.compounds for ref in _referenced_media(comp.sub_project)}
    return [m for m in project.media if m.id not in used_ids and not m.compound_id
            and (m.id, m.path) not in nested]


def remove_unused_media(editor) -> int:
    """Remove all unreferenced Media bin entries in a single Undo step."""
    unused = find_unused_media(editor.project)
    if not unused:
        return 0
    unused_ids = {m.id for m in unused}
    def change():
        before = len(editor.project.media)
        editor.project.media[:] = [m for m in editor.project.media if m.id not in unused_ids]
        for mid in unused_ids:
            editor.project.media_bin_ids.pop(mid, None)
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


_BLOCK = 1024 * 1024
_CHANGED = 'An archive source changed during collection. Check the files and try again.'
_MISSING = 'An archive source is missing or unreadable. Relink the original files first.'


def _portable(name):
    # Never silently rename a LUT, a managed media file, or an animation frame.
    if (not name or name.startswith('._') or name in ('.', '..') or name[-1] in '. '
            or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in name)
            or PureWindowsPath(name).is_reserved()):
        raise ValueError('A source filename is not portable. Rename the file and relink it.')
    return name


@dataclass
class _Input:
    source: Path
    info: os.stat_result
    relative: Path
    expected: str = ''


def _plan(project, data, include_unused, cancel, check):
    """Map detached JSON to a closed list of local inputs before writing anything."""
    files = {}
    mapped = {}
    saved = getattr(project, '_last_saved_path', None)
    for tree in _project_trees(data):
        if not include_unused:
            keep = set(_referenced_media(tree))
            tree['media'] = [m for m in tree.get('media', ())
                             if (m['id'], m['path']) in keep or m.get('compound_id')]
            if 'media_bin_ids' in tree:
                ids = {m['id'] for m in tree['media']}
                tree['media_bin_ids'] = {k: v for k, v in tree['media_bin_ids'].items() if k in ids}

        for media in tree.get('media', ()):
            if media.get('compound_id'):
                # Older recovery snapshots sometimes rebased this virtual URI.
                media['path'] = 'compound://' + media['compound_id']
            elif media['path'].startswith('compound://'):
                raise ValueError('Invalid compound media reference.')

    def add(src, relative, expected=''):
        check()
        for part in relative.parts:
            _portable(part)
        try:
            path, info = local_file(src)
        except OSError as exc:
            raise ValueError(_MISSING) from exc
        key = unicodedata.normalize('NFC', relative.as_posix()).casefold()
        record = _Input(path, info, relative, expected)
        if key in files and files[key] != record:
            raise ValueError('Conflicting files in the same archive asset.')
        files[key] = record

    for owner, field in _serialized_paths(data):
        check()
        raw = owner[field]
        src = Path(raw).expanduser()
        category = 'assets'
        expected = ''
        name = src.name
        if field == 'path':
            category = 'media'
            sound = owner.get('sound_provenance')
            if sound:
                expected = sound['output_sha256'].lower()
                name = expected + '.wav'
                src = managed_source(src, saved, 'sounds', name)
            elif owner.get('speech_provenance'):
                expected = owner['speech_provenance']['output_sha256'].lower()
            elif expected := project.derived_media_digest(raw):
                name = 'cutcat-derived-' + expected + src.suffix.lower()
                src = managed_source(src, saved, 'derived', name)
        elif field == 'asset_path':
            category = 'stickers'
        elif field == 'font_directory':
            # Select just the configured face's file, never the directory or
            # a system fallback. Leave implicit platform fonts external.
            from .caption_render import font_identity
            from .model import CaptionStyle
            identity = font_identity(CaptionStyle(**owner), check=check)
            font = Path(identity[0])
            if not font.is_relative_to(src.resolve(strict=True)):
                raise ValueError('The selected font is outside the project font folder.')
            src, name, category = font, font.name, 'fonts'

        key = (category, str(src.absolute()), expected, name)
        if key not in mapped:
            # Separate namespaces also preserve the exact name of technical LUTs.
            folder = Path(category) / f'{len(mapped) + 1:05d}'
            if field == 'asset_path':
                primary, *frames = sticker_input_paths(src, cancel)
                for member in dict.fromkeys((primary, *frames)):
                    add(member, folder / member.relative_to(primary.parent))
            else:
                add(src, folder / name, expected or '')
            mapped[key] = (folder if field == 'font_directory' else folder / name).as_posix()
        owner[field] = mapped[key]
    return list(files.values())


def _stream(source, check, output=None, limit=None):
    digest = hashlib.sha256()
    while True:
        check()
        chunk = source.read(_BLOCK)
        if not chunk:
            return digest.hexdigest()
        if limit is not None:
            limit -= len(chunk)
            if limit < 0:
                raise ValueError(_CHANGED)
        if output is not None:
            output.write(chunk)
        digest.update(chunk)


def _copy(item, root, check):
    target = root / item.relative
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    with open(item.source, 'rb', opener=lambda p, mode: os.open(p, mode | flags)) as source:
        opened = os.fstat(source.fileno())
        if not is_plain_file(opened) or not path_matches_descriptor(item.info, opened):
            raise ValueError(_CHANGED)
        with target.open('xb') as output:
            digest = _stream(source, check, output, opened.st_size)
        if (not same_file_state(opened, os.fstat(source.fileno()))
                or not same_file_state(item.info, item.source.lstat())
                or target.stat().st_size != item.info.st_size):
            raise ValueError(_CHANGED)
    if item.expected and digest != item.expected:
        raise ValueError('Generated media does not match the saved content identity.')
    return {'relative_path': item.relative.as_posix(), 'original_name': item.source.name,
            'bytes': item.info.st_size, 'sha256': digest}


def _verify_project(file, files, cancel, check):
    """Use the actual reader and reject any dependency outside the manifest."""
    from .color import load_cube
    from .sound_library import verify_sound_file
    root = file.parent.resolve()
    paths = {root / item.relative for item in files}
    for owner, key in _serialized_paths(Project.load(file).to_dict()):
        check()
        path = Path(owner[key])
        if key == 'font_directory':
            from .caption_render import font_identity
            from .model import CaptionStyle
            selected = Path(font_identity(CaptionStyle(**owner), check=check)[0])
            if selected.parent != path or selected not in paths:
                raise ValueError(_MISSING)
        elif path not in paths:
            raise ValueError(_MISSING)
        elif key == 'asset_path':
            verify_sticker(path, owner['asset_sha256'], cancel)
        elif key == 'lut_path':
            load_cube(path)
        elif key == 'path' and (sound := owner.get('sound_provenance')):
            verify_sound_file(path, sound['output_sha256'], sound['sample_rate'], sound['sample_count'], cancel)


@contextmanager
def _workspace(parent):
    # Never reuse or remove a predictable sibling based on the user's filename.
    scratch = Path(tempfile.mkdtemp(prefix='.cutcat-archive-', dir=parent))
    owner = scratch.lstat()

    def still_owned():
        return os.path.samestat(owner, scratch.lstat())

    try:
        yield scratch, still_owned
    finally:
        if os.path.lexists(scratch) and still_owned():
            def cleanup_error(function, path, exc):
                # Darwin can automatically unlink a companion ._ file between
                # directory enumeration and removal on non-Apple volumes.
                if not isinstance(exc, FileNotFoundError):
                    raise exc
            shutil.rmtree(scratch, onexc=cleanup_error)


def _pack(root, target, hashes, check):
    # Whitelist only planned inputs, never .DS_Store, AppleDouble or other files.
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in hashes:
            check()
            with (root / name).open('rb') as source, z.open(name, 'w', force_zip64=True) as output:
                if _stream(source, check, output) != hashes[name]:
                    raise ValueError(_CHANGED)
    with zipfile.ZipFile(target) as z:
        if z.namelist() != list(hashes):
            raise ValueError(_CHANGED)
        for name, digest in hashes.items():
            with z.open(name) as source:
                if _stream(source, check) != digest:
                    raise ValueError(_CHANGED)


def collect_and_archive_project(
    project,
    destination: str | Path,
    *,
    as_zip: bool = False,
    include_unused: bool = False,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> ArchiveResult:
    """Stage a complete, verified project and publish only to a fresh destination."""
    def check():
        if cancel is not None and cancel.is_set():
            raise RuntimeError('Project archive cancelled.')

    def report(value):
        if progress:
            progress(value)
        check()

    check()
    dest = Path(destination).expanduser().absolute()
    if as_zip and dest.suffix.lower() != '.zip':
        dest = dest.with_suffix('.zip')
    selected = dest.lstat() if os.path.lexists(dest) else None
    if selected is not None:
        if as_zip:
            raise ValueError('Output archive already exists. Choose a new filename.')
        if dest.is_symlink() or not dest.is_dir() or any(dest.iterdir()):
            raise ValueError('Choose an empty folder for project archive.')
    data = project.to_dict()
    files = _plan(project, data, include_unused, cancel, check)
    total = sum(item.info.st_size for item in files)
    name = ''.join(c for c in project.name if c.isalnum() or c in ' _-').strip()[:64] or 'project'
    project_name = name + '.lumen'
    if PureWindowsPath(project_name).is_reserved():
        project_name = '_' + project_name
    payload = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    dest.parent.mkdir(parents=True, exist_ok=True)
    required = (total + len(payload)) * (2 if as_zip else 1) + _BLOCK
    if shutil.disk_usage(dest.parent).free < required:
        raise ValueError('Not enough disk space for the project archive.')
    report(.02)
    with _workspace(dest.parent) as (scratch, still_owned):
        root = scratch / 'project'
        root.mkdir()
        records = []
        for i, item in enumerate(files):
            records.append(_copy(item, root, check))
            report(.02 + .63 * (i + 1) / len(files))
            if not still_owned():
                raise ValueError(_CHANGED)
        manifest = {'schema': 1, 'project_file': project_name, 'files': records,
                    'copied_files': len(files), 'total_bytes': total, 'missing_sources': []}
        hashes = {r['relative_path']: r['sha256'] for r in records}
        for filename, content in ((project_name, payload), ('manifest.json',
                (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode())):
            with (root / filename).open('xb') as out:
                out.write(content)
            hashes[filename] = hashlib.sha256(content).hexdigest()
        _verify_project(root / project_name, files, cancel, check)
        report(.95)
        if not still_owned():
            raise ValueError(_CHANGED)
        # No progress callbacks between this check and publication. A moved
        # input, new file or symlink must not get swept into the result.
        expected = {Path('.')}
        for filename in hashes:
            expected.add(Path(filename))
            expected.update(Path(filename).parents)
        if set(_inventory(root)) != expected:
            raise ValueError(_CHANGED)
        if as_zip:
            staged = scratch / 'bundle.zip'
            _pack(root, staged, hashes, check)
        else:
            staged = root
            for filename, digest in hashes.items():
                with (root / filename).open('rb') as source:
                    if _stream(source, check) != digest:
                        raise ValueError(_CHANGED)
        for item in files:
            check()
            if not same_file_state(item.info, item.source.lstat()):
                raise ValueError(_CHANGED)
        check()
        if hasattr(cancel, 'begin_publication'):
            cancel.begin_publication()
        publish_archive(staged, dest, as_zip=as_zip, check=check, selected_at_start=selected)
    if progress:
        progress(1.)
    return ArchiveResult(dest, None if as_zip else dest / project_name, len(files), total, ())
