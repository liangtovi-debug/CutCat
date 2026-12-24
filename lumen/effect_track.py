"""Timeline FX adjustment-layer clips & non-destructive nested Compound Clips.

EffectTrackClip sits on dedicated FX tracks above the main video tracks, can be
freely moved, split, and stretched/trimmed to any length, and applies its ordered
effects to the composited video underneath.

CompoundClipSpec stores a complete, validated nested sub-project inside the main
project so multi-track clips can be nested (even recursively) as a single clip,
edited in a compound tab, graded/masked/trimmed as one unit, or decomposed back
into individual clips in one undo step.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any


MAX_EFFECT_TRACK_CLIPS = 256
MAX_FX_TRACKS = 8
MAX_COMPOUNDS = 64
MAX_COMPOUND_DEPTH = 6


@dataclass
class EffectTrackClip:
    """Adjustment-layer effect clip on a dedicated FX track covering lower video."""
    id: str
    name: str
    track: int
    start: int
    duration: int
    effects: list[Any] = field(default_factory=list)
    enabled: bool = True
    color: str = '#9f75ff'
    mix_keys: list = field(default_factory=list, kw_only=True)
    is_adjustment_layer: bool = field(default=False, kw_only=True)
    grade: Any = field(default=None, kw_only=True)

    @property
    def end(self) -> int:
        return self.start + self.duration


@dataclass
class CompoundClipSpec:
    """Portable, validated nested timeline definition for Compound Clips."""
    id: str
    name: str
    duration_frames: int
    sub_project: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'name': self.name,
            'duration_frames': self.duration_frames,
            'sub_project': deepcopy(self.sub_project),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompoundClipSpec:
        if not isinstance(data, dict) or not {'id', 'name', 'duration_frames', 'sub_project'} <= set(data):
            raise ValueError('Compound clip requires id, name, duration_frames and sub_project')
        return cls(
            id=str(data['id']),
            name=str(data['name']),
            duration_frames=int(data['duration_frames']),
            sub_project=deepcopy(data['sub_project']),
        )


def validate_effect_track_clips(items: list[EffectTrackClip], validate_effects_fn, max_frame: int) -> None:
    if not isinstance(items, list) or len(items) > MAX_EFFECT_TRACK_CLIPS:
        raise ValueError('Effect track clips must be a list of at most 256 entries')
    ids = set()
    by_track: dict[int, list[EffectTrackClip]] = {}
    for item in items:
        if not isinstance(item, EffectTrackClip):
            raise ValueError('Invalid effect track clip')
        if type(item.id) is not str or not item.id.strip():
            raise ValueError('Invalid effect track clip id')
        if item.id in ids:
            raise ValueError('Duplicate effect track clip id')
        ids.add(item.id)
        if type(item.name) is not str or not item.name.strip():
            raise ValueError('Invalid effect track clip name')
        if type(item.track) is not int or not 0 <= item.track < MAX_FX_TRACKS:
            raise ValueError('Effect track index must be an integer in 0..7')
        if type(item.start) is not int or not 0 <= item.start <= max_frame:
            raise ValueError('Effect track clip start out of range')
        if type(item.duration) is not int or not 1 <= item.duration <= max_frame or item.end > max_frame:
            raise ValueError('Effect track clip duration out of range')
        if type(item.enabled) is not bool:
            raise ValueError('Effect track clip enabled must be a boolean')
        if type(item.color) is not str or not item.color:
            raise ValueError('Invalid effect track clip color')
        validate_effects_fn(item.effects, 0, is_audio=False)
        if type(item.is_adjustment_layer) is not bool:
            raise ValueError('Effect track clip is_adjustment_layer must be a boolean')
        if item.grade is not None:
            if not hasattr(item.grade, 'enabled') or not hasattr(item.grade, 'exposure'):
                raise ValueError('Invalid adjustment layer grade')
        from .clip_motion import validate_motion_keyframes
        validate_motion_keyframes(item.mix_keys)
        if item.mix_keys and any(effect.kind == 'portrait_cutout' for effect in item.effects):
            raise ValueError('Adjust portrait cutout on the source clip.')
        by_track.setdefault(item.track, []).append(item)
    for track_items in by_track.values():
        ordered = sorted(track_items, key=lambda c: c.start)
        if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
            raise ValueError('Effect clips on the same FX track may not overlap')


def validate_compounds(compounds: list[CompoundClipSpec], project_cls) -> None:
    if not isinstance(compounds, list) or len(compounds) > MAX_COMPOUNDS:
        raise ValueError('Compounds must be a list of at most 64 entries')
    ids = set()
    for spec in compounds:
        if not isinstance(spec, CompoundClipSpec):
            raise ValueError('Invalid compound clip definition')
        if type(spec.id) is not str or not spec.id.strip():
            raise ValueError('Invalid compound clip id')
        if spec.id in ids:
            raise ValueError('Duplicate compound clip id')
        ids.add(spec.id)
        if type(spec.name) is not str or not spec.name.strip():
            raise ValueError('Invalid compound clip name')
        if type(spec.duration_frames) is not int or spec.duration_frames < 1:
            raise ValueError('Compound clip duration must be at least 1 frame')
        if not isinstance(spec.sub_project, dict):
            raise ValueError('Compound clip sub_project must be a serialized project mapping')
        # Validate nested project cleanly (catches malformed sub-clips or cycles)
        sub = project_cls.from_dict(spec.sub_project)
        sub.validate()
