"""PowerGrade Stills Album: Persistent Cross-Project Grade + Optics + Reference Still Thumbnail Library."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from .cinema_optics import CinemaOpticsSettings
from .model import Grade


@dataclass(frozen=True)
class PowerGradeEntry:
    id: str
    name: str
    created_at: str
    tags: tuple[str, ...] = ()
    note: str = ''
    grade_dict: dict[str, Any] = field(default_factory=dict)
    optics_dict: dict[str, Any] = field(default_factory=dict)
    thumbnail_path: str = ''

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'name': self.name,
            'created_at': self.created_at,
            'tags': list(self.tags),
            'note': self.note,
            'grade_dict': self.grade_dict,
            'optics_dict': self.optics_dict,
            'thumbnail_path': self.thumbnail_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PowerGradeEntry:
        if not isinstance(data, dict) or not data.get('id') or not data.get('name'):
            raise ValueError('Invalid PowerGrade entry')
        return cls(
            id=str(data['id']),
            name=str(data['name']),
            created_at=str(data.get('created_at', '')),
            tags=tuple(str(t) for t in data.get('tags', []) if str(t).strip()),
            note=str(data.get('note', '')),
            grade_dict=dict(data.get('grade_dict') or {}),
            optics_dict=dict(data.get('optics_dict') or {}),
            thumbnail_path=str(data.get('thumbnail_path', '')),
        )


def default_power_grade_dir() -> Path:
    root = Path.home() / '.cutcat' / 'power_grades'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_dir(gallery_dir: str | Path | None) -> Path:
    p = Path(gallery_dir).expanduser() if gallery_dir else default_power_grade_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _grade_to_dict(grade: Grade | dict[str, Any]) -> dict[str, Any]:
    if isinstance(grade, dict):
        return dict(grade)
    if hasattr(grade, 'to_dict'):
        return dict(grade.to_dict())
    return asdict(grade)


def _optics_to_dict(optics: CinemaOpticsSettings | dict[str, Any] | None) -> dict[str, Any]:
    if optics is None:
        return {}
    if isinstance(optics, dict):
        return dict(optics)
    return optics.to_dict()


def save_power_grade(
    name: str,
    grade: Grade | dict[str, Any],
    *,
    optics: CinemaOpticsSettings | dict[str, Any] | None = None,
    preview_rgb_u8: np.ndarray | None = None,
    tags: tuple[str, ...] | list[str] = (),
    note: str = '',
    gallery_dir: str | Path | None = None,
) -> PowerGradeEntry:
    """Save a reusable PowerGrade recipe + preview frame thumbnail to the persistent user library."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError('PowerGrade name cannot be empty.')
    root = _resolve_dir(gallery_dir)
    entry_id = uuid4().hex[:12]
    thumb_path = ''
    if preview_rgb_u8 is not None and isinstance(preview_rgb_u8, np.ndarray) and preview_rgb_u8.ndim == 3:
        thumb = cv2.resize(preview_rgb_u8[:, :, :3], (320, 180), interpolation=cv2.INTER_AREA)
        t_file = root / f'{entry_id}.png'
        ok, buf = cv2.imencode('.png', cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR))
        if ok:
            t_file.write_bytes(buf.tobytes())
            thumb_path = str(t_file.resolve())

    entry = PowerGradeEntry(
        id=entry_id,
        name=clean_name,
        created_at=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        tags=tuple(str(t).strip() for t in tags if str(t).strip()),
        note=str(note).strip(),
        grade_dict=_grade_to_dict(grade),
        optics_dict=_optics_to_dict(optics),
        thumbnail_path=thumb_path,
    )
    meta_file = root / f'{entry_id}.ccgrade'
    meta_file.write_text(json.dumps(entry.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
    return entry


def list_power_grades(gallery_dir: str | Path | None = None) -> list[PowerGradeEntry]:
    """Load all saved PowerGrade stills sorted newest-first."""
    root = _resolve_dir(gallery_dir)
    items: list[PowerGradeEntry] = []
    for path in sorted(root.glob('*.ccgrade'), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            items.append(PowerGradeEntry.from_dict(data))
        except Exception:
            continue
    return items


def delete_power_grade(entry_id: str, gallery_dir: str | Path | None = None) -> bool:
    """Remove a saved PowerGrade entry and its companion thumbnail from the library."""
    root = _resolve_dir(gallery_dir)
    meta = root / f'{entry_id}.ccgrade'
    thumb = root / f'{entry_id}.png'
    removed = False
    if meta.is_file():
        meta.unlink(missing_ok=True)
        removed = True
    if thumb.is_file():
        thumb.unlink(missing_ok=True)
    return removed


def apply_power_grade_to_clip(editor, clip_id: str, entry: PowerGradeEntry) -> None:
    """Apply a saved PowerGrade (Grade + CinemaOptics) onto a timeline clip in 1 Undo."""
    updates: dict[str, Any] = {}
    if entry.grade_dict:
        # Filter to known Grade dataclass fields for forward/backward compatibility
        from dataclasses import fields as dc_fields
        valid_keys = {f.name for f in dc_fields(Grade)}
        filtered = {k: v for k, v in entry.grade_dict.items() if k in valid_keys}
        if 'qualifier' in filtered and isinstance(filtered['qualifier'], dict):
            from .qualifier import QualifierSettings
            q_keys = {f.name for f in dc_fields(QualifierSettings)}
            filtered['qualifier'] = QualifierSettings(**{k: v for k, v in filtered['qualifier'].items() if k in q_keys})
        g = Grade(**filtered)
        g.enabled = True
        updates['grade'] = g
    if entry.optics_dict:
        updates['optics'] = CinemaOpticsSettings.from_dict(entry.optics_dict)
    if not updates:
        raise ValueError('PowerGrade contains no color or optics settings.')
    editor.update_clip(clip_id, **updates)


def export_power_grade_bundle(entry: PowerGradeEntry, dest_path: str | Path) -> Path:
    out = Path(dest_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = entry.to_dict()
    payload['thumbnail_path'] = ''
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return out


def import_power_grade_bundle(src_path: str | Path, gallery_dir: str | Path | None = None) -> PowerGradeEntry:
    raw = json.loads(Path(src_path).expanduser().read_text(encoding='utf-8'))
    parsed = PowerGradeEntry.from_dict(raw)
    return save_power_grade(
        parsed.name,
        parsed.grade_dict,
        optics=parsed.optics_dict or None,
        tags=parsed.tags,
        note=parsed.note,
        gallery_dir=gallery_dir,
    )
