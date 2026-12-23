"""Extract selected caption intervals to a detached editable timeline."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from uuid import uuid4

from .audio_gain import shift_audio_gain_keyframes
from .clip_motion import shift_clip_motion
from .model import Clip, Editor, Project
from .timing import ClipTimeMap, sample_boundary, source_position
from .window_animation import shift_window_animation


@dataclass(frozen=True)
class TranscriptPreview:
    draft: Project
    removed_frames: int
    excluded_cues: int


def clip_slice(clip: Clip, first: int, end: int, target: int, fps) -> Clip:
    """Map a half-open timeline interval back to exact source positions."""
    if not clip.start <= first < end <= clip.end or target < 0:
        raise ValueError('Invalid edit interval.')
    offset = first - clip.start
    timing = clip.timing
    mapping = ClipTimeMap(source_position(timing, offset),
                          min(timing.source_out, source_position(timing, end - clip.start)),
                          timing.speed)
    piece = shift_clip_motion(clip, offset)
    piece.id = uuid4().hex
    piece.start = target
    piece.grade = shift_window_animation(clip.grade, offset)
    piece.audio_gain_keyframes = shift_audio_gain_keyframes(
        clip.audio_gain_keyframes, sample_boundary(first, fps) - sample_boundary(clip.start, fps))
    if first != clip.start:
        piece.fade_in = 0
    if end != clip.end:
        piece.fade_out = 0
    Editor._set_clip_timing(piece, mapping)
    return piece


def transcript_preview(project: Project, selected_ids) -> TranscriptPreview:
    """Keep every intersecting picture and sound layer, in source timeline order."""
    selected = set(selected_ids)
    cues = sorted((c for c in project.captions if c.id in selected), key=lambda c: c.start)
    if not cues or len(cues) != len(selected) or len({c.layer for c in cues}) != 1:
        raise ValueError('Select one or more current captions.')
    draft = Project(name='Transcript draft', width=project.width, height=project.height,
                    fps_num=project.fps_num, fps_den=project.fps_den,
                    caption_style=deepcopy(project.caption_style), master_gain_db=project.master_gain_db,
                    video_tracks=list(project.video_tracks), audio_tracks=list(project.audio_tracks),
                    audio_strips=deepcopy(project.audio_strips), muted_tracks=list(project.muted_tracks),
                    solo_track_id=project.solo_track_id,
                    track_edit_locks=[False] * len(project.track_edit_locks))
    clips = sorted(project.clips, key=lambda c: c.start)
    # Keep the subtitles individually editable. Cut underlying media only
    # where actual time was removed, avoiding a tempo, envelope or effect
    # reset at every adjacent line of the transcript.
    intervals = []
    cursor = index = covered_end = 0
    for cue in cues:
        while index < len(clips) and clips[index].start < cue.end:
            covered_end = max(covered_end, clips[index].end)
            index += 1
        if covered_end <= cue.start:
            raise ValueError('A selected caption has no underlying media.')
        if intervals and intervals[-1][1] == cue.start:
            left, _, destination = intervals[-1]
            intervals[-1] = left, cue.end, destination
        else:
            intervals.append((cue.start, cue.end, cursor))
        draft.captions.append(replace(deepcopy(cue), id=uuid4().hex, start=cursor))
        cursor += cue.duration

    active, index = [], 0
    for left, right, destination in intervals:
        active = [c for c in active if c.end > left]
        while index < len(clips) and clips[index].start < right:
            if clips[index].end > left:
                active.append(clips[index])
            index += 1
        for clip in active:
            first, end = max(clip.start, left), min(clip.end, right)
            piece = clip_slice(clip, first, end, destination + first - left, project.fps)
            draft.clips.append(piece)
            # Mute and solo snapshots are keyed by clip ID. Never bake the
            # temporary mute into a manual one or retain a source-project ID.
            manual = project.clip_manually_muted(clip)
            if draft.solo_track_id is not None:
                draft.solo_original_mutes[piece.id] = manual
            if piece.track in draft.muted_tracks:
                draft.track_clip_mutes[piece.id] = manual
    used = {c.media_id for c in draft.clips}
    draft.media = [deepcopy(m) for m in project.media if m.id in used]
    nested = {m.compound_id for m in draft.media if m.compound_id}
    draft.compounds = [deepcopy(c) for c in project.compounds if c.id in nested]
    draft.validate()
    return TranscriptPreview(draft, project.duration_frames - cursor, len(project.captions) - len(cues))
