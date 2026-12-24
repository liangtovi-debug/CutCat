"""Selective Copy & Paste Clip Attributes engine (zero schema changes).

Safely clones color grades, ordered ClipEffects (with fresh unique IDs),
Transform + PiP Composite, proportionally rescaled Cubic-Bezier motion
keyframes, and clamped audio gain/fades across multiple target clips in a
single atomic Editor transaction.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .clip_motion import ClipMotionKeyframe, validate_motion_keyframes
from .grade_transfer import CopiedGrade, GradeLUTError, LUTIdentity, copy_grade, verify_copied_lut
from .model import Grade


def _allows_camera_lut(media, encoding):
    # Mirror the inspector's camera LUT gate even on tone-mapped Rec.709.
    return (encoding == media.input_encoding == 'rec709'
            and media.color_transfer not in ('arib-std-b67', 'smpte2084')
            and media.color_primaries not in ('bt2020', 'smpte432', 'smpte431'))


def _input_lut(grade, identity=None, *, resolve_target=False):
    """Guard pre-grade and known camera files, including legacy references."""
    if not grade.lut_path:
        return False
    if identity is not None and not isinstance(identity, LUTIdentity):
        raise ValueError('Copied grade LUT identity is missing. Copy the grade again.')
    if identity is not None and identity.declared_rec709:
        return False
    # Preserve the existing extra vetoes for ambiguous legacy snapshots.
    # These heuristics can never grant permission to load a LUT.
    if grade.lut_before_grade:
        return True
    from .camera_luts import CATALOG
    names = {item.filename.casefold() for item in CATALOG}

    def known_camera_file(path):
        name = Path(path).name.casefold()
        return name in names or name.endswith('_to_rec709_reference.cube')

    if known_camera_file(grade.lut_path):
        return True
    if identity is not None:
        # For direct downloads the catalog pins the .cube itself. A zip
        # digest is not the identity of its extracted member.
        return (known_camera_file(identity.resolved_path)
                or any(not item.member and item.sha256 == identity.sha256 for item in CATALOG))
    if not resolve_target:
        return False
    # Only at commit, check whether a local alias names a known camera LUT.
    # Do not open the target LUT or follow an explicit network path.
    path = grade.lut_path
    if path.startswith(('//', '\\')) or '://' in path or any(ord(ch) < 32 for ch in path):
        raise ValueError('Grade LUT must be a local regular .cube file.')
    try:
        return known_camera_file(Path(path).expanduser().resolve())
    except (OSError, RuntimeError) as exc:
        raise ValueError('Cannot read the grade LUT. Locate the original .cube file and copy the grade again.') from exc


@dataclass(frozen=True)
class ClipAttributeSnapshot:
    source_clip_id: str
    source_name: str
    source_duration: int
    source_track: int
    source_is_video: bool
    source_has_audio: bool
    copied_grade: CopiedGrade | None
    source_encoding: str
    source_allows_camera_lut: bool
    effects: tuple
    transform: object
    composite: object
    motion_keyframes: tuple
    gain_db: float
    fade_in: int
    fade_out: int

    @property
    def grade(self) -> Grade | None:
        """Return a detached view of the source, never a mutable clipboard grade."""
        return self.copied_grade.grade_for_input(self.source_encoding) if self.copied_grade else None


def capture_clip_attributes(project, clip) -> ClipAttributeSnapshot:
    # Rebind every field, including LUT compatibility, to a single live source.
    clip_id = clip.id
    clip = next((item for item in project.clips if item.id == clip_id), None)
    if clip is None:
        raise ValueError('The selected clip is no longer available.')
    media = next((m for m in project.media if m.id == clip.media_id), None)
    name = media.name if media else clip.id
    is_video = bool(project.is_video_track(clip.track) and media and media.has_video)
    copied_grade = None
    if is_video:
        try:
            copied_grade = copy_grade(project, clip.id)
        except GradeLUTError:
            # A missing/invalid LUT must not prevent selecting unrelated fields.
            # Never reconstruct this look from a file that appears after Copy.
            pass
    return ClipAttributeSnapshot(
        source_clip_id=clip.id,
        source_name=name,
        source_duration=int(clip.duration),
        source_track=int(clip.track),
        source_is_video=is_video,
        source_has_audio=bool(media and media.has_audio),
        copied_grade=copied_grade,
        source_encoding=clip.grade.input_encoding,
        source_allows_camera_lut=is_video and _allows_camera_lut(media, clip.grade.input_encoding),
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


def _target_grade(snapshot, clip, media, *, commit):
    copied = snapshot.copied_grade
    if copied is None:
        raise ValueError('The source LUT could not be verified. Deselect Color grade & LUT or copy again.')
    if not isinstance(copied, CopiedGrade):
        raise ValueError('Copied grade data is invalid. Copy the grade again.')
    target = clip.grade
    grade = copied.grade_for_input(target.input_encoding)
    if _input_lut(grade, copied.lut_identity) and (
            snapshot.source_encoding != target.input_encoding
            or not snapshot.source_allows_camera_lut
            or not _allows_camera_lut(media, target.input_encoding)):
        raise ValueError('Cannot transfer an input LUT between incompatible sources. Deselect Color grade & LUT.')
    if _input_lut(target, resolve_target=commit):
        # A clip has one LUT slot. Neither replace an input transform silently
        # nor turn it on/off as a side effect of copying creative controls.
        if grade.lut_path and (grade.lut_path, grade.lut_before_grade) != (
                target.lut_path, target.lut_before_grade):
            raise ValueError('The target already uses an input LUT. Deselect Color grade & LUT.')
        if not grade.lut_path:
            grade.lut_path = target.lut_path
            grade.lut_strength = target.lut_strength
            grade.lut_before_grade = target.lut_before_grade
            grade.enabled = target.enabled
    return grade


def build_attribute_updates(project, target_clips, snapshot: ClipAttributeSnapshot, **choices):
    """Build a transaction only after checking the source LUT once per batch."""
    updates = _plan_attribute_updates(project, target_clips, snapshot, commit=True, **choices)
    if any('grade' in props for props in updates.values()):
        # Check the copied file, not an input transform kept on the target.
        verify_copied_lut(snapshot.grade, snapshot.copied_grade)
    return updates


def count_attribute_targets(project, target_clips, snapshot: ClipAttributeSnapshot, **choices) -> int:
    """Preview compatibility without reading LUT files or returning usable edits."""
    return len(_plan_attribute_updates(project, target_clips, snapshot, commit=False, **choices))


def _plan_attribute_updates(
    project,
    target_clips,
    snapshot: ClipAttributeSnapshot,
    *,
    commit: bool,
    include_grade: bool = True,
    include_effects: bool = True,
    include_transform: bool = True,
    include_motion: bool = True,
    include_audio: bool = False,
) -> dict[str, dict]:
    """Build per-clip update dictionaries ready for Editor.update_clips_batch."""
    media_by_id = {m.id: m for m in project.media}
    updates: dict[str, dict] = {}
    # Target objects can predate an undo or a change of input interpretation.
    by_id = {clip.id: clip for clip in project.clips}
    for selected in target_clips:
        clip = by_id.get(selected.id)
        if clip is None:
            raise ValueError('The selected clip is no longer available.')
        media = media_by_id.get(clip.media_id)
        is_video = bool(project.is_video_track(clip.track) and media and media.has_video)
        props: dict[str, object] = {}
        if is_video and snapshot.source_is_video:
            if include_grade:
                props['grade'] = _target_grade(snapshot, clip, media, commit=commit)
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
        if props and any(value != getattr(clip, key) for key, value in props.items()):
            updates[clip.id] = props
    return updates
