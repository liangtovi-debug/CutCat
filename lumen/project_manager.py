"""DaVinci Resolve-style local Project Library & metadata index for CutCat.

Manages project folders, visual thumbnails, favorites, recents, creation,
renaming, duplication, and deletion outside individual .lumen project files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

from .model import CaptionStyle, Project
from .project_specs import format_fps_short, infer_aspect_label


@dataclass
class ProjectLibraryEntry:
    path: str
    name: str
    width: int = 1920
    height: int = 1080
    fps_num: int = 30
    fps_den: int = 1
    clip_count: int = 0
    media_count: int = 0
    duration_seconds: float = 0.0
    updated_at: float = 0.0
    last_opened_at: float = 0.0
    starred: bool = False
    thumbnail_path: str = ''
    auto_match_first_clip: bool = False

    @property
    def fps(self) -> float:
        return float(self.fps_num) / float(max(1, self.fps_den))

    @property
    def aspect_label(self) -> str:
        return infer_aspect_label(self.width, self.height)

    @property
    def resolution_label(self) -> str:
        fps_str = format_fps_short(self.fps_num, self.fps_den)
        if self.auto_match_first_clip and self.clip_count == 0:
            return f'Auto · {self.width}×{self.height} · {fps_str}fps'
        return f'{self.width}×{self.height} · {fps_str}fps'

    @property
    def updated_display(self) -> str:
        if self.updated_at <= 0:
            return ''
        return datetime.fromtimestamp(self.updated_at).strftime('%Y-%m-%d %H:%M')

    @property
    def duration_display(self) -> str:
        total = max(0, int(round(self.duration_seconds)))
        mins, secs = divmod(total, 60)
        hrs, mins = divmod(mins, 60)
        if hrs > 0:
            return f'{hrs:02d}:{mins:02d}:{secs:02d}'
        return f'{mins:02d}:{secs:02d}'


def default_project_library_config_dir() -> Path:
    try:
        from PySide6.QtCore import QStandardPaths
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation)
        if base:
            return Path(base)
    except Exception:
        pass
    return Path.home() / '.cutcat'


_WIN_RESERVED = frozenset({
    'con', 'prn', 'aux', 'nul',
    *(f'com{i}' for i in range(1, 10)),
    *(f'lpt{i}' for i in range(1, 10)),
})


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '_', (name or '').strip()).strip(' .')
    if not cleaned or cleaned.lower() in _WIN_RESERVED:
        cleaned = f'project_{cleaned}' if cleaned else 'Untitled'
    return cleaned


def _thumb_filename_for(project_path: Path) -> str:
    key = hashlib.sha256(str(project_path.resolve()).lower().encode('utf-8')).hexdigest()[:16]
    return f'thumb-{key}.png'


def _inspect_lumen_file(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            return None
        w = int(raw.get('width', 1280) or 1280)
        h = int(raw.get('height', 720) or 720)
        fps_num = int(raw.get('fps_num', 30) or 30)
        fps_den = max(1, int(raw.get('fps_den', 1) or 1))
        clips = raw.get('clips') if isinstance(raw.get('clips'), list) else []
        media = raw.get('media') if isinstance(raw.get('media'), list) else []
        max_end = 0
        for c in clips:
            if isinstance(c, dict):
                end = int(c.get('start', 0) or 0) + int(c.get('duration', 0) or 0)
                if end > max_end:
                    max_end = end
        fps = float(fps_num) / float(fps_den)
        name = str(raw.get('name') or '').strip()
        if not name or name.lower() == 'untitled':
            name = path.stem
        stat = path.stat()
        return {
            'name': name,
            'width': w,
            'height': h,
            'fps_num': fps_num,
            'fps_den': fps_den,
            'clip_count': len(clips),
            'media_count': len(media),
            'duration_seconds': round(max_end / max(1.0, fps), 2),
            'updated_at': stat.st_mtime,
            'auto_match_first_clip': bool(raw.get('auto_match_first_clip', False)),
        }
    except (OSError, ValueError, TypeError):
        return None


class ProjectLibraryStore:
    """Persistent local project library backed by project-library.json + thumbnail cache."""

    def __init__(self, config_dir: Path | None = None):
        self.config_dir = Path(config_dir) if config_dir is not None else default_project_library_config_dir()
        self.index_path = self.config_dir / 'project-library.json'
        self.thumbs_dir = self.config_dir / 'project-thumbs'
        self._data = self._load_raw()

    def _default_library_dir(self) -> Path:
        return self.config_dir / 'projects'

    def _load_raw(self) -> dict[str, Any]:
        if self.index_path.is_file():
            try:
                loaded = json.loads(self.index_path.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    loaded.setdefault('library_dir', str(self._default_library_dir()))
                    loaded.setdefault('show_on_launch', True)
                    loaded.setdefault('projects', {})
                    if not isinstance(loaded['projects'], dict):
                        loaded['projects'] = {}
                    return loaded
            except (OSError, ValueError):
                pass
        return {
            'version': 1,
            'library_dir': str(self._default_library_dir()),
            'show_on_launch': True,
            'projects': {},
        }

    def _save_raw(self) -> None:
        import tempfile, time
        self.config_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', prefix='.project-library-', suffix='.tmp',
                dir=self.config_dir, delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                json.dump(self._data, fh, ensure_ascii=False, indent=2)
                fh.flush()
            for attempt in range(10):
                try:
                    os.replace(tmp_path, self.index_path)
                    return
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.03)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _reload_latest(self) -> None:
        self._data = self._load_raw()

    @property
    def library_dir(self) -> Path:
        raw = str(self._data.get('library_dir') or '').strip()
        return Path(raw) if raw else self._default_library_dir()

    def set_library_dir(self, folder: Path | str) -> Path:
        target = Path(folder).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        self._data['library_dir'] = str(target)
        self._save_raw()
        return target

    @property
    def show_on_launch(self) -> bool:
        return bool(self._data.get('show_on_launch', True))

    def set_show_on_launch(self, enabled: bool) -> None:
        self._data['show_on_launch'] = bool(enabled)
        self._save_raw()

    def _norm_key(self, path: Path | str) -> str:
        return str(Path(path).expanduser().resolve())

    def _ensure_library_dir(self) -> Path:
        folder = self.library_dir
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def list_projects(self, *, rescan: bool = True) -> list[ProjectLibraryEntry]:
        """Return all valid tracked & discovered .lumen projects in the local library."""
        self._reload_latest()
        projects_map: dict[str, dict[str, Any]] = self._data.setdefault('projects', {})
        dirty = False
        if rescan and self.library_dir.is_dir():
            for lumen_file in sorted(self.library_dir.glob('*.lumen')):
                key = self._norm_key(lumen_file)
                if key not in projects_map:
                    meta = _inspect_lumen_file(lumen_file)
                    if meta is not None:
                        projects_map[key] = {'path': key, 'starred': False, 'last_opened_at': 0.0, 'thumbnail_path': '', **meta}
                        dirty = True

        entries: list[ProjectLibraryEntry] = []
        stale_keys: list[str] = []
        for key, raw in list(projects_map.items()):
            p = Path(key)
            if not p.is_file():
                stale_keys.append(key)
                continue
            meta = _inspect_lumen_file(p)
            if meta is None:
                continue
            if (raw.get('updated_at') != meta['updated_at']
                    or raw.get('clip_count') != meta['clip_count']
                    or raw.get('name') != meta['name']
                    or raw.get('width') != meta['width']
                    or raw.get('height') != meta['height']
                    or raw.get('fps_num') != meta['fps_num']
                    or raw.get('fps_den') != meta['fps_den']
                    or raw.get('auto_match_first_clip') != meta['auto_match_first_clip']):
                raw.update(meta)
                dirty = True
            thumb = str(raw.get('thumbnail_path') or '')
            if thumb and not Path(thumb).is_file():
                thumb = ''
                raw['thumbnail_path'] = ''
                dirty = True
            entries.append(ProjectLibraryEntry(
                path=key,
                name=str(raw.get('name') or p.stem),
                width=int(raw.get('width', 1920)),
                height=int(raw.get('height', 1080)),
                fps_num=int(raw.get('fps_num', 30)),
                fps_den=max(1, int(raw.get('fps_den', 1))),
                clip_count=int(raw.get('clip_count', 0)),
                media_count=int(raw.get('media_count', 0)),
                duration_seconds=float(raw.get('duration_seconds', 0.0)),
                updated_at=float(raw.get('updated_at', 0.0)),
                last_opened_at=float(raw.get('last_opened_at', 0.0)),
                starred=bool(raw.get('starred', False)),
                thumbnail_path=thumb,
                auto_match_first_clip=bool(raw.get('auto_match_first_clip', False)),
            ))

        for k in stale_keys:
            projects_map.pop(k, None)
            dirty = True
        if dirty:
            self._save_raw()
        entries.sort(key=lambda e: (e.updated_at, e.last_opened_at), reverse=True)
        return entries

    def record_project(
        self,
        path: Path | str,
        project: Project | None = None,
        *,
        mark_opened: bool = False,
        thumbnail_image=None,
    ) -> ProjectLibraryEntry | None:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            return None
        self._reload_latest()
        key = str(p)
        projects_map: dict[str, dict[str, Any]] = self._data.setdefault('projects', {})
        existing = projects_map.get(key, {})
        meta = _inspect_lumen_file(p)
        if meta is None:
            return None
        if project is not None and project.name and project.name.lower() != 'untitled':
            meta['name'] = project.name
        thumb_path = str(existing.get('thumbnail_path') or '')
        if thumbnail_image is not None:
            try:
                if hasattr(thumbnail_image, 'isNull') and not thumbnail_image.isNull():
                    self.thumbs_dir.mkdir(parents=True, exist_ok=True)
                    dest = self.thumbs_dir / _thumb_filename_for(p)
                    from PySide6.QtCore import Qt
                    scaled = thumbnail_image.scaled(
                        384, 216, Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    if scaled.save(str(dest), 'PNG'):
                        thumb_path = str(dest)
            except Exception:
                pass

        now = datetime.now().timestamp()
        record = {
            'path': key,
            'starred': bool(existing.get('starred', False)),
            'last_opened_at': now if mark_opened else float(existing.get('last_opened_at', 0.0)),
            'thumbnail_path': thumb_path,
            **meta,
        }
        projects_map[key] = record
        self._save_raw()
        return ProjectLibraryEntry(**record)

    def create_project(
        self,
        name: str,
        *,
        width: int = 1920,
        height: int = 1080,
        fps_num: int = 30,
        fps_den: int = 1,
        caption_font_family: str | None = None,
        auto_match_first_clip: bool = False,
    ) -> ProjectLibraryEntry:
        clean_name = (name or '').strip() or 'Untitled Project'
        folder = self._ensure_library_dir()
        stem = _sanitize_filename(clean_name)
        candidate = folder / f'{stem}.lumen'
        suffix = 2
        while candidate.exists():
            candidate = folder / f'{stem} ({suffix}).lumen'
            suffix += 1
        kwargs: dict[str, Any] = dict(name=clean_name, width=int(width), height=int(height),
                                      fps_num=int(fps_num), fps_den=int(fps_den),
                                      auto_match_first_clip=bool(auto_match_first_clip))
        if caption_font_family:
            kwargs['caption_style'] = CaptionStyle(font_family=caption_font_family)
        proj = Project(**kwargs)
        proj.validate()
        proj.save(candidate)
        entry = self.record_project(candidate, proj, mark_opened=True)
        assert entry is not None
        return entry

    def toggle_star(self, path: Path | str) -> bool:
        key = self._norm_key(path)
        projects_map: dict[str, dict[str, Any]] = self._data.setdefault('projects', {})
        if key not in projects_map:
            self.record_project(path)
        if key not in projects_map:
            return False
        new_val = not bool(projects_map[key].get('starred', False))
        projects_map[key]['starred'] = new_val
        self._save_raw()
        return new_val

    def rename_project(self, path: Path | str, new_name: str) -> ProjectLibraryEntry:
        clean_name = (new_name or '').strip()
        if not clean_name:
            raise ValueError('Project name cannot be empty.')
        src = Path(path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(str(src))
        stem = _sanitize_filename(clean_name)
        dst = src.with_name(f'{stem}.lumen')
        if dst != src and dst.exists():
            suffix = 2
            while dst.exists():
                dst = src.with_name(f'{stem} ({suffix}).lumen')
                suffix += 1
        proj = Project.load(src)
        proj.name = clean_name
        proj.save(dst, source_project=src)
        if dst != src:
            src.unlink(missing_ok=True)
        self._reload_latest()
        old_key = str(src)
        new_key = str(dst.resolve())
        old_meta = dict(self._data.setdefault('projects', {}).pop(old_key, {}))
        self._save_raw()
        entry = self.record_project(dst, proj)
        assert entry is not None
        projects_map = self._data.setdefault('projects', {})
        if old_meta.get('starred'):
            projects_map[new_key]['starred'] = True
            entry.starred = True
        if old_meta.get('last_opened_at'):
            projects_map[new_key]['last_opened_at'] = float(old_meta['last_opened_at'])
            entry.last_opened_at = float(old_meta['last_opened_at'])
        old_thumb = str(old_meta.get('thumbnail_path') or '')
        if old_thumb and Path(old_thumb).is_file():
            self.thumbs_dir.mkdir(parents=True, exist_ok=True)
            new_thumb = self.thumbs_dir / _thumb_filename_for(dst)
            try:
                if Path(old_thumb).resolve() != new_thumb.resolve():
                    shutil.move(old_thumb, new_thumb)
                projects_map[new_key]['thumbnail_path'] = str(new_thumb)
                entry.thumbnail_path = str(new_thumb)
            except OSError:
                projects_map[new_key]['thumbnail_path'] = old_thumb
                entry.thumbnail_path = old_thumb
        self._save_raw()
        return entry

    def duplicate_project(self, path: Path | str, *, copy_suffix: str = 'Copy') -> ProjectLibraryEntry:
        src = Path(path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(str(src))
        proj = Project.load(src)
        base_name = (proj.name or src.stem).strip() or src.stem
        new_name = f'{base_name} - {copy_suffix}'
        stem = _sanitize_filename(new_name)
        dst = src.with_name(f'{stem}.lumen')
        suffix = 2
        while dst.exists():
            dst = src.with_name(f'{stem} ({suffix}).lumen')
            suffix += 1
        proj.name = new_name
        proj.save(dst, source_project=src)
        entry = self.record_project(dst, proj)
        assert entry is not None
        old_key = str(src)
        old_thumb = str(self._data.get('projects', {}).get(old_key, {}).get('thumbnail_path') or '')
        if old_thumb and Path(old_thumb).is_file():
            self.thumbs_dir.mkdir(parents=True, exist_ok=True)
            copied_thumb = self.thumbs_dir / _thumb_filename_for(dst)
            shutil.copy2(old_thumb, copied_thumb)
            self._data['projects'][str(dst.resolve())]['thumbnail_path'] = str(copied_thumb)
            entry.thumbnail_path = str(copied_thumb)
            self._save_raw()
        return entry

    def delete_project(self, path: Path | str) -> bool:
        self._reload_latest()
        src = Path(path).expanduser().resolve()
        key = str(src)
        projects_map: dict[str, dict[str, Any]] = self._data.setdefault('projects', {})
        old_meta = projects_map.pop(key, {})
        thumb = str(old_meta.get('thumbnail_path') or '')
        if thumb:
            try:
                Path(thumb).unlink(missing_ok=True)
            except OSError:
                pass
        deleted_file = False
        if src.is_file():
            src.unlink()
            deleted_file = True
        self._save_raw()
        return deleted_file
