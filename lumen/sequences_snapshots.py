"""Multi-Sequence Timeline Management & Named Project Version Snapshots.

Stores alternate sequences (e.g., 16:9 Master, 9:16 Vertical Cut, 15s Teaser)
and named restore checkpoints directly inside `.lumen` projects (omitted at
default for 100% backward compatibility).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

MAX_SEQUENCES = 32
MAX_VERSION_SNAPSHOTS = 64

# Keys captured per sequence/snapshot (everything timeline-specific, leaving shared Media Bin intact)
_TIMELINE_STATE_KEYS = (
    'width', 'height', 'fps_num', 'fps_den',
    'video_tracks', 'audio_tracks', 'track_edit_locks',
    'muted_tracks', 'track_clip_mutes', 'solo_track_id', 'solo_original_mutes',
    'clips', 'captions', 'caption_style', 'overlays',
    'video_transitions', 'audio_crossfades', 'effect_clips',
    'timeline_markers', 'clip_groups', 'av_links',
    'master_gain_db', 'audio_strips',
)


@dataclass
class SequenceEntry:
    id: str
    name: str
    created_at: str
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SequenceEntry:
        if not isinstance(data, dict) or not {'id', 'name', 'created_at', 'state'} <= set(data):
            raise ValueError('Invalid sequence entry')
        return cls(
            id=str(data['id']),
            name=str(data['name']),
            created_at=str(data['created_at']),
            state=deepcopy(data['state']) if isinstance(data['state'], dict) else {},
        )


@dataclass
class VersionSnapshotEntry:
    id: str
    name: str
    note: str
    created_at: str
    clip_count: int
    duration_frames: int
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VersionSnapshotEntry:
        if not isinstance(data, dict) or not {'id', 'name', 'created_at', 'state'} <= set(data):
            raise ValueError('Invalid version snapshot entry')
        return cls(
            id=str(data['id']),
            name=str(data['name']),
            note=str(data.get('note', '')),
            created_at=str(data['created_at']),
            clip_count=int(data.get('clip_count', 0)),
            duration_frames=int(data.get('duration_frames', 0)),
            state=deepcopy(data['state']) if isinstance(data['state'], dict) else {},
        )


def capture_timeline_state(project) -> dict[str, Any]:
    """Serialize all active timeline tracks/clips/captions/effects into a portable dict."""
    full = project.to_dict()
    return {k: deepcopy(full[k]) for k in _TIMELINE_STATE_KEYS if k in full}


def _apply_timeline_state(project, state: dict[str, Any]) -> None:
    """Hydrate a captured timeline state back into ``project`` preserving Media Bin & sequences."""
    from .model import Project
    full = project.to_dict()
    for k in _TIMELINE_STATE_KEYS:
        if k in state:
            full[k] = deepcopy(state[k])
        else:
            full.pop(k, None)
    # Keep media bin, sequences, snapshots, compounds, bins intact
    rebuilt = Project.from_dict(full)
    for attr in _TIMELINE_STATE_KEYS:
        if hasattr(rebuilt, attr):
            setattr(project, attr, deepcopy(getattr(rebuilt, attr)))


def save_version_snapshot(editor, name: str, note: str = '') -> VersionSnapshotEntry:
    """Save a named point-in-time checkpoint of the current timeline (1 Undo)."""
    clean_name = str(name or '').strip()
    if not clean_name:
        raise ValueError('Snapshot name cannot be empty')
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    state = capture_timeline_state(editor.project)

    def change():
        if len(editor.project.version_snapshots) >= MAX_VERSION_SNAPSHOTS:
            raise ValueError('Maximum number of project version snapshots reached')
        snap = VersionSnapshotEntry(
            id=uuid4().hex[:12],
            name=clean_name[:80],
            note=str(note or '').strip()[:240],
            created_at=now,
            clip_count=len(editor.project.clips),
            duration_frames=int(editor.project.duration_frames),
            state=state,
        )
        editor.project.version_snapshots.append(snap)
        return snap

    return editor._commit(change)


def restore_version_snapshot(editor, snapshot_id: str) -> VersionSnapshotEntry:
    """Restore timeline tracks/clips/grades from a named snapshot (1 Undo, preserving Media Bin)."""
    def change():
        snap = next((s for s in editor.project.version_snapshots if s.id == snapshot_id), None)
        if snap is None:
            raise ValueError('Unknown project version snapshot')
        _apply_timeline_state(editor.project, snap.state)
        return snap

    return editor._commit(change)


def create_sequence(
    editor,
    name: str,
    *,
    width: int | None = None,
    height: int | None = None,
    duplicate_current: bool = False,
) -> SequenceEntry:
    """Create a new timeline sequence inside the same project and switch to it (1 Undo)."""
    clean_name = str(name or '').strip()
    if not clean_name:
        raise ValueError('Sequence name cannot be empty')
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

    def change():
        if len(editor.project.sequences) >= MAX_SEQUENCES:
            raise ValueError('Maximum number of project sequences reached')
        # First time creating an extra sequence: archive the current timeline as Sequence 1
        if not editor.project.sequences:
            base_id = uuid4().hex[:12]
            editor.project.sequences.append(SequenceEntry(
                id=base_id,
                name=editor.project.name or 'Main Sequence',
                created_at=now,
                state=capture_timeline_state(editor.project),
            ))
            editor.project.active_sequence_id = base_id
        else:
            # Persist latest edits of current active sequence before switching
            cur = next((s for s in editor.project.sequences if s.id == editor.project.active_sequence_id), None)
            if cur is not None:
                cur.state = capture_timeline_state(editor.project)

        if duplicate_current:
            new_state = capture_timeline_state(editor.project)
        else:
            from .model import Project
            blank = Project(
                width=int(width or editor.project.width),
                height=int(height or editor.project.height),
                fps_num=editor.project.fps_num,
                fps_den=editor.project.fps_den,
            )
            new_state = capture_timeline_state(blank)
        if width is not None:
            new_state['width'] = int(width)
        if height is not None:
            new_state['height'] = int(height)

        seq = SequenceEntry(id=uuid4().hex[:12], name=clean_name[:80], created_at=now, state=new_state)
        editor.project.sequences.append(seq)
        editor.project.active_sequence_id = seq.id
        _apply_timeline_state(editor.project, seq.state)
        return seq

    return editor._commit(change)


def switch_sequence(editor, sequence_id: str) -> SequenceEntry:
    """Save active sequence edits and switch to ``sequence_id`` (1 Undo)."""
    def change():
        target = next((s for s in editor.project.sequences if s.id == sequence_id), None)
        if target is None:
            raise ValueError('Unknown timeline sequence')
        if editor.project.active_sequence_id == target.id:
            return target
        cur = next((s for s in editor.project.sequences if s.id == editor.project.active_sequence_id), None)
        if cur is not None:
            cur.state = capture_timeline_state(editor.project)
        editor.project.active_sequence_id = target.id
        _apply_timeline_state(editor.project, target.state)
        return target

    return editor._commit(change)
