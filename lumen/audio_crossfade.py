"""Audio Crossfade model & validation for smooth click-free transitions between adjacent audio cuts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


AUDIO_CROSSFADE_CURVES = ('qsin', 'tri', 'log')
MAX_AUDIO_CROSSFADES = 256
MAX_CROSSFADE_FRAMES = 300


@dataclass(frozen=True)
class AudioCrossfade:
    """Equal-power, linear, or logarithmic crossfade bridging two adjacent clips on one track."""
    id: str
    track: int
    left_clip_id: str
    right_clip_id: str
    duration_frames: int = 12
    curve: str = 'qsin'

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'track': self.track,
            'left_clip_id': self.left_clip_id,
            'right_clip_id': self.right_clip_id,
            'duration_frames': self.duration_frames,
            'curve': self.curve,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioCrossfade:
        if not isinstance(data, dict):
            raise ValueError('Invalid audio crossfade entry')
        required = {'id', 'track', 'left_clip_id', 'right_clip_id', 'duration_frames'}
        if not required <= set(data):
            raise ValueError('Audio crossfade requires id, track, left_clip_id, right_clip_id and duration_frames')
        return cls(
            id=str(data['id']),
            track=int(data['track']),
            left_clip_id=str(data['left_clip_id']),
            right_clip_id=str(data['right_clip_id']),
            duration_frames=int(data['duration_frames']),
            curve=str(data.get('curve', 'qsin')),
        )


def crossfade_filter_curve(curve: str) -> str:
    if curve not in AUDIO_CROSSFADE_CURVES:
        raise ValueError('Audio crossfade curve must be qsin, tri, or log')
    return curve


def validate_audio_crossfades(project) -> None:
    items = getattr(project, 'audio_crossfades', [])
    if not isinstance(items, list) or len(items) > MAX_AUDIO_CROSSFADES:
        raise ValueError('Audio crossfades must be a list of at most 256 entries')
    clips_by_id = {c.id: c for c in project.clips}
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for xf in items:
        if not isinstance(xf, AudioCrossfade):
            raise ValueError('Invalid audio crossfade')
        if type(xf.id) is not str or not xf.id.strip() or xf.id in seen_ids:
            raise ValueError('Invalid or duplicate audio crossfade id')
        seen_ids.add(xf.id)
        if xf.curve not in AUDIO_CROSSFADE_CURVES:
            raise ValueError('Audio crossfade curve must be qsin, tri, or log')
        left = clips_by_id.get(xf.left_clip_id)
        right = clips_by_id.get(xf.right_clip_id)
        if left is None or right is None or left.id == right.id:
            raise ValueError('Audio crossfade references unknown clips')
        if left.track != xf.track or right.track != xf.track:
            raise ValueError('Audio crossfade clips must share the crossfade track')
        if left.end != right.start:
            raise ValueError('Audio crossfade requires directly adjacent clips')
        if (type(xf.duration_frames) is not int
                or not 1 <= xf.duration_frames <= min(MAX_CROSSFADE_FRAMES, left.duration, right.duration)):
            raise ValueError('Audio crossfade duration out of range for adjacent clips')
        pair = (left.id, right.id)
        if pair in seen_pairs:
            raise ValueError('Duplicate audio crossfade on the same cut')
        seen_pairs.add(pair)


def find_adjacent_audio_cut(project, frame: int, *, track: int | None = None, tolerance: int = 12):
    """Find the closest directly-adjacent pair ``(left, right)`` near ``frame``."""
    best = None
    best_dist = tolerance + 1
    by_track: dict[int, list] = {}
    for clip in project.clips:
        if track is not None and clip.track != track:
            continue
        by_track.setdefault(clip.track, []).append(clip)
    for clips in by_track.values():
        ordered = sorted(clips, key=lambda c: c.start)
        for left, right in zip(ordered, ordered[1:]):
            if left.end == right.start:
                dist = abs(left.end - frame)
                if dist < best_dist:
                    best_dist = dist
                    best = (left, right)
    return best
