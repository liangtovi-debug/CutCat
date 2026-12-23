"""Portable, offline comments tied to a specific project timeline revision."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from .movie_model_plan import _object_no_duplicates
from .timeline_markers import TimelineMarker, validate_timeline_markers

LIMIT = 2 * 1024 * 1024
SCHEMA = 'cutcat-review-v1'
INVALID = 'Invalid review. Check version, reviewer, comment and frame range.'
STALE = 'This review belongs to another timeline version.'
CONFLICT = 'A matching marker was edited locally. No comments imported.'


def _digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _identity(project):
    # A portable timeline fingerprint, not a hash of the original media.
    # Exclude local paths, bin organization, and annotation-only changes so that
    # a review can be reopened after Save As, relinking or marker import.
    def content(data):
        for key in ('name', 'timeline_markers', 'media_bins', 'media_bin_ids', 'source_ranges', 'track_edit_locks'):
            data.pop(key, None)
        for media in data['media']:
            media.pop('path', None)
            media.pop('name', None)
        for clip in data['clips']:
            # A path is not portable. Retain whether a look was applied.
            clip['grade']['lut_path'] = bool(clip['grade'].get('lut_path'))
        for overlay in data['overlays']:
            overlay.pop('asset_path', None)
        data['caption_style'].pop('font_directory', None)
        for compound in data.get('compounds', ()):
            content(compound['sub_project'])
        return data
    return _digest(content(deepcopy(project).to_dict()))


def _valid_text(text, limit):
    return type(text) is str and text.isprintable() and bool(text.strip()) and len(text) <= limit


@dataclass(frozen=True)
class Note:
    frame: int
    author: str
    text: str
    resolved: bool = False

    def __post_init__(self):
        if (type(self.frame) is not int or self.frame < 0 or type(self.resolved) is not bool
                or not _valid_text(self.author, 48) or not _valid_text(self.text, 2048)):
            raise ValueError(INVALID)


@dataclass(frozen=True)
class Review:
    version: str
    timeline: str
    fps_num: int
    fps_den: int
    duration_frames: int
    notes: tuple[Note, ...]

    def __post_init__(self):
        if (not _valid_text(self.version, 48)
                or not _valid_text(self.timeline, 64) or len(self.timeline) != 64
                or any(type(n) is not int or n < 1 for n in (self.fps_num, self.fps_den, self.duration_frames))
                or type(self.notes) is not tuple or len(self.notes) > 2000
                or any(type(note) is not Note or note.frame >= self.duration_frames for note in self.notes)
                or len({(n.frame, n.author, n.text) for n in self.notes}) != len(self.notes)):
            raise ValueError(INVALID)

    @classmethod
    def capture(cls, project, version, notes=()):
        return cls(version, _identity(project), project.fps_num, project.fps_den, project.duration_frames,
                   tuple(notes))

    def check(self, project):
        if ((self.fps_num, self.fps_den, self.duration_frames) !=
                (project.fps_num, project.fps_den, project.duration_frames) or self.timeline != _identity(project)):
            raise ValueError(STALE)

    def encode(self):
        payload = json.dumps({'schema': SCHEMA, **asdict(self)}, ensure_ascii=False, indent=2) + '\n'
        if len(payload.encode('utf-8')) > LIMIT:
            raise ValueError(INVALID)
        return payload

    @classmethod
    def read(cls, path, project):
        with Path(path).open('rb') as stream:
            raw = stream.read(LIMIT + 1)
        result = cls.decode(raw)
        result.check(project)
        return result

    @classmethod
    def decode(cls, raw):
        """Strict data-only parser shared by single-file and folder reviews."""
        try:
            if len(raw) > LIMIT:
                raise ValueError
            record = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_object_no_duplicates)
            if (type(record) is not dict or record.pop('schema') != SCHEMA
                    or type(record['notes']) is not list or len(record['notes']) > 2000):
                raise ValueError
            record['notes'] = tuple(Note(**n) for n in record['notes'])
            return cls(**record)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise ValueError(INVALID) from None

    @property
    def version_id(self):
        return _digest([SCHEMA, self.version, self.timeline, self.fps_num, self.fps_den, self.duration_frames])


def merged_notes(notes):
    """Same frame, author and text identify a note. A resolution beats a stale duplicate."""
    unique = {}
    for note in notes:
        key = (note.frame, note.author, note.text)
        if key not in unique or note.resolved:
            unique[key] = note
    return tuple(unique[key] for key in sorted(unique))


def import_markers(editor, review: Review):
    """Idempotent, all-or-none marker update. Never erase other annotations."""
    review.check(editor.project)
    markers = list(editor.project.timeline_markers)
    existing = {m.id: index for index, m in enumerate(markers)}
    count = 0
    for note in review.notes:
        uid = 'review-' + _digest([review.timeline, review.version, note.author, note.frame, note.text])
        marker = TimelineMarker(uid, f'{review.version} · {note.author}', 'Review · ' + note.text,
                                'green' if note.resolved else 'orange', note.frame)
        if uid in existing:
            index = existing[uid]
            saved = markers[index]
            if saved == marker:
                continue
            if ((saved.name, saved.comment, saved.start_frame) != (marker.name, marker.comment, marker.start_frame)
                    or saved.end_frame is not None or saved.soundtrack_clip_id is not None
                    or saved.color not in ('orange', 'green')):
                raise ValueError(CONFLICT)
            markers[index] = marker
        else:
            markers.append(marker)
        count += 1
    if count:
        validate_timeline_markers(markers)
        editor._commit_timeline_markers(markers)
    return count
