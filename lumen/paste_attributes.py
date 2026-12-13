"""Selective Copy & Paste Clip Attributes engine (zero schema changes).

Safely clones color grades, ordered ClipEffects (with fresh unique IDs),
Transform + PiP Composite, proportionally rescaled Cubic-Bezier motion
keyframes, and clamped audio gain/fades across multiple target clips in a
single atomic Editor transaction.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from uuid import uuid4

from .clip_motion import ClipMotionKeyframe, validate_motion_keyframes


@dataclass(frozen=True)
class ClipAttributeSnapshot:
    source_clip_id: str
    source_name: str
    source_duration: int
    source_track: int
    source_is_video: bool
    source_has_audio: bool
    grade: object
    effects: tuple
    transform: object
    composite: object
    motion_keyframes: tuple
    gain_db: float
    fade_in: int
    fade_out: int


def capture_clip_attributes(project, clip) -> ClipAttributeSnapshot:
    media = next((m for m in project.media if m.id == clip.media_id), None)
    name = media.name if media else clip.id
    is_video = bool(project.is_video_track(clip.track) and media and media.has_video)
    return ClipAttributeSnapshot(
        source_clip_id=clip.id,
        source_name=name,
        source_duration=int(clip.duration),
        source_track=int(clip.track),
        source_is_video=is_video,
        source_has_audio=bool(media and media.has_audio),
        grade=copy.deepcopy(clip.grade),
        effects=tuple(copy.deepcopy(clip.effects)),
        transform=copy.deepcopy(clip.transform),
        composite=copy.deepcopy(clip.composite),
        motion_keyframes=tuple(copy.deepcopy(clip.motion_keyframes)),
        gain_db=float(clip.gain_db),
        fade_in=int(clip.fade_in),
        fade_out=int(clip.fade_out),
    )


def fit_motion_keyframes_to_duration(
    keyframes,
    source_duration: int,
    target_duration: int,
) -> list[ClipMotionKeyframe]:
    """Proportionally remap keyframe timestamps to fit [0, target_duration - 1]."""
    keys = list(keyframes)
    if not keys:
        return []
    src_max = max(1, int(source_duration) - 1)
    dst_max = max(0, int(target_duration) - 1)
    if dst_max == 0:
        first = keys[0]
        single = [ClipMotionKeyframe(
            frame=0, x=first.x, y=first.y, scale=first.scale,
            opacity=first.opacity, interpolation=first.interpolation,
        )]
        validate_motion_keyframes(single)
        return single

    mapped: dict[int, ClipMotionKeyframe] = {}
    for key in keys:
        ratio = min(1.0, max(0.0, float(key.frame) / float(src_max)))
        new_frame = int(round(ratio * dst_max))
        mapped[new_frame] = ClipMotionKeyframe(
            frame=new_frame,
            x=key.x,
            y=key.y,
            scale=key.scale,
            opacity=key.opacity,
            interpolation=key.interpolation,
        )
    result = [mapped[f] for f in sorted(mapped)]
    validate_motion_keyframes(result)
    return result


def build_attribute_updates(
    project,
    target_clips,
    snapshot: ClipAttributeSnapshot,
    *,
    include_grade: bool = True,
    include_effects: bool = True,
    include_transform: bool = True,
    include_motion: bool = True,
    include_audio: bool = False,
) -> dict[str, dict]:
    """Build per-clip update dictionaries ready for Editor.update_clips_batch."""
    media_by_id = {m.id: m for m in project.media}
    updates: dict[str, dict] = {}
    for clip in target_clips:
        media = media_by_id.get(clip.media_id)
        is_video = bool(project.is_video_track(clip.track) and media and media.has_video)
        props: dict[str, object] = {}
        if is_video and snapshot.source_is_video:
            if include_grade:
                props['grade'] = copy.deepcopy(snapshot.grade)
            if include_effects:
                cloned = []
                for eff in snapshot.effects:
                    item = copy.deepcopy(eff)
                    item.id = uuid4().hex
                    cloned.append(item)
                props['effects'] = cloned
            if include_transform:
                props['transform'] = copy.deepcopy(snapshot.transform)
                props['composite'] = copy.deepcopy(snapshot.composite)
            if include_motion:
                props['motion_keyframes'] = fit_motion_keyframes_to_duration(
                    snapshot.motion_keyframes, snapshot.source_duration, clip.duration,
                )
        if include_audio and snapshot.source_has_audio and media is not None and media.has_audio:
            dur = int(clip.duration)
            fi = min(dur, max(0, int(snapshot.fade_in)))
            fo = min(max(0, dur - fi), max(0, int(snapshot.fade_out)))
            props['gain_db'] = float(snapshot.gain_db)
            props['fade_in'] = fi
            props['fade_out'] = fo
        if props:
            updates[clip.id] = props
    return updates
