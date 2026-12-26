"""Professional direct timeline editing tools: Roll (N), Slip (Y), Slide (U) & 3-Point Insert/Overwrite (F9/F10).

Every operation validates bounds, track edit locks, and exact rational source maps
before committing atomically inside a single Editor Undo transaction.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from uuid import uuid4

from .clip_motion import shift_clip_motion
from .audio_gain import shift_audio_gain_keyframes
from .timing import ClipTimeMap, duration_frames, sample_boundary, source_position
from .window_animation import shift_window_animation


def roll_adjacent_cut(editor, left_clip_id: str, right_clip_id: str, delta: int):
    """Roll shared cut boundary between two adjacent clips by ``delta`` timeline frames (1 Undo).

    Positive ``delta`` moves the cut right (extends left clip, trims right clip's head).
    Negative ``delta`` moves the cut left (trims left clip's tail, extends right clip's head).
    Outer timeline boundaries and all other clips remain strictly unchanged.
    """
    if type(delta) is not int:
        raise ValueError('Roll delta must be an integer')
    if delta == 0:
        return editor._clip(left_clip_id), editor._clip(right_clip_id)

    def change():
        left = editor._clip(left_clip_id)
        right = editor._clip(right_clip_id)
        if left.id == right.id or left.track != right.track or left.end != right.start:
            raise ValueError('Roll edit requires two directly adjacent clips on the same track')
        editor.guard_track_editable(left.track)
        new_left_dur = left.duration + delta
        new_right_dur = right.duration - delta
        if new_left_dur < 1 or new_right_dur < 1:
            raise ValueError('Roll edit must leave at least 1 frame in both clips')
        left_map = left.timing
        right_map = right.timing
        new_left_map = ClipTimeMap(
            left_map.source_in,
            left_map.source_out + delta * left_map.speed,
            left_map.speed,
        )
        new_right_map = ClipTimeMap(
            right_map.source_in + delta * right_map.speed,
            right_map.source_out,
            right_map.speed,
        )
        left_src = next(m for m in editor.project.media if m.id == left.media_id)
        right_src = next(m for m in editor.project.media if m.id == right.media_id)
        if new_left_map.source_out > editor.project.media_frames(left_src):
            raise ValueError('Left clip lacks source handle for roll edit')
        if new_right_map.source_in < 0 or new_right_map.source_out > editor.project.media_frames(right_src):
            raise ValueError('Right clip lacks source handle for roll edit')
        editor._set_clip_timing(left, new_left_map)
        left.fade_in = min(left.fade_in, left.duration)
        left.fade_out = min(left.fade_out, left.duration)
        old_right_start = right.start
        right.start = old_right_start + delta
        editor._set_clip_timing(right, new_right_map)
        right.fade_in = min(right.fade_in, right.duration)
        right.fade_out = min(right.fade_out, right.duration)
        right.audio_gain_keyframes = shift_audio_gain_keyframes(
            right.audio_gain_keyframes,
            sample_boundary(right.start, editor.project.fps)
            - sample_boundary(old_right_start, editor.project.fps),
        )
        shifted = shift_clip_motion(right, delta)
        right.motion_keyframes = shifted.motion_keyframes
        right.mask = shifted.mask
        right.grade = shift_window_animation(right.grade, delta)
        return left, right

    return editor._commit(change)


def slip_clip_source(editor, clip_id: str, delta: int):
    """Slip source in/out together by ``delta`` timeline frames; clip start & duration stay fixed (1 Undo)."""
    if type(delta) is not int:
        raise ValueError('Slip delta must be an integer')
    if delta == 0:
        return editor._clip(clip_id)

    def change():
        clip = editor._clip(clip_id)
        editor.guard_track_editable(clip.track)
        mapping = clip.timing
        shift = delta * mapping.speed
        new_in = mapping.source_in + shift
        new_out = mapping.source_out + shift
        source = next(m for m in editor.project.media if m.id == clip.media_id)
        if new_in < 0 or new_out > editor.project.media_frames(source):
            raise ValueError('Slip exceeds available source media range')
        editor._set_clip_timing(clip, ClipTimeMap(new_in, new_out, mapping.speed))
        return clip

    return editor._commit(change)


def slide_clip_between_neighbors(editor, clip_id: str, delta: int):
    """Slide ``clip_id`` by ``delta`` frames, automatically trimming adjacent neighbors on its track (1 Undo).

    The slid clip's source in/out and duration stay completely untouched while the
    preceding clip's tail and succeeding clip's head absorb the movement.
    """
    if type(delta) is not int:
        raise ValueError('Slide delta must be an integer')
    if delta == 0:
        return editor._clip(clip_id)

    def change():
        clip = editor._clip(clip_id)
        editor.guard_track_editable(clip.track)
        if clip.start + delta < 0:
            raise ValueError('Slide cannot move clip before frame 0')
        same_track = sorted((c for c in editor.project.clips if c.track == clip.track), key=lambda c: c.start)
        idx = same_track.index(clip)
        prev_clip = same_track[idx - 1] if idx > 0 and same_track[idx - 1].end == clip.start else None
        next_clip = same_track[idx + 1] if idx + 1 < len(same_track) and same_track[idx + 1].start == clip.end else None
        if prev_clip is not None:
            new_prev_dur = prev_clip.duration + delta
            if new_prev_dur < 1:
                raise ValueError('Slide would shrink preceding clip below 1 frame')
            pm = prev_clip.timing
            new_pm = ClipTimeMap(pm.source_in, pm.source_out + delta * pm.speed, pm.speed)
            p_src = next(m for m in editor.project.media if m.id == prev_clip.media_id)
            if new_pm.source_out > editor.project.media_frames(p_src):
                raise ValueError('Preceding clip lacks source handle for slide edit')
            editor._set_clip_timing(prev_clip, new_pm)
            prev_clip.fade_in = min(prev_clip.fade_in, prev_clip.duration)
            prev_clip.fade_out = min(prev_clip.fade_out, prev_clip.duration)
        if next_clip is not None:
            new_next_dur = next_clip.duration - delta
            if new_next_dur < 1:
                raise ValueError('Slide would shrink following clip below 1 frame')
            nm = next_clip.timing
            new_nm = ClipTimeMap(nm.source_in + delta * nm.speed, nm.source_out, nm.speed)
            n_src = next(m for m in editor.project.media if m.id == next_clip.media_id)
            if new_nm.source_in < 0 or new_nm.source_out > editor.project.media_frames(n_src):
                raise ValueError('Following clip lacks source handle for slide edit')
            old_ns = next_clip.start
            next_clip.start = old_ns + delta
            editor._set_clip_timing(next_clip, new_nm)
            next_clip.fade_in = min(next_clip.fade_in, next_clip.duration)
            next_clip.fade_out = min(next_clip.fade_out, next_clip.duration)
            next_clip.audio_gain_keyframes = shift_audio_gain_keyframes(
                next_clip.audio_gain_keyframes,
                sample_boundary(next_clip.start, editor.project.fps)
                - sample_boundary(old_ns, editor.project.fps),
            )
            shifted = shift_clip_motion(next_clip, delta)
            next_clip.motion_keyframes = shifted.motion_keyframes
            next_clip.mask = shifted.mask
            next_clip.grade = shift_window_animation(next_clip.grade, delta)
        clip.start += delta
        return clip

    return editor._commit(change)


def three_point_insert(editor, media_id: str, track: int, playhead: int,
                       source_in: int, source_out: int):
    """3-Point Insert (F9): split/ripple track at ``playhead`` and insert exact ``[source_in, source_out)``."""
    from .model import Clip
    if playhead < 0 or source_in < 0 or source_out <= source_in:
        raise ValueError('3-point insert requires valid non-empty source range and playhead >= 0')
    dur = int(source_out - source_in)

    def change():
        editor.guard_track_editable(track)
        media = next((m for m in editor.project.media if m.id == media_id), None)
        if media is None:
            raise ValueError('Unknown media asset')
        max_f = editor.project.media_frames(media)
        if source_out > max_f:
            raise ValueError('Source range exceeds available media duration')
        # If playhead lies strictly inside an existing clip on target track, split it cleanly first
        to_split = next((c for c in editor.project.clips if c.track == track and c.start < playhead < c.end), None)
        if to_split is not None:
            left_len = playhead - to_split.start
            mapping = to_split.timing
            boundary = source_position(mapping, left_len)
            right = deepcopy(to_split)
            right.id = uuid4().hex
            right.start = playhead + dur
            editor._set_clip_timing(right, ClipTimeMap(boundary, mapping.source_out, mapping.speed))
            right.fade_in = 0
            editor._set_clip_timing(to_split, ClipTimeMap(mapping.source_in, boundary, mapping.speed))
            to_split.fade_out = 0
            for later in editor.project.clips:
                if later.track == track and later.start >= playhead and later.id != to_split.id:
                    later.start += dur
            editor.project.clips.append(right)
        else:
            for later in editor.project.clips:
                if later.track == track and later.start >= playhead:
                    later.start += dur
        new_clip = Clip(
            id=uuid4().hex,
            media_id=media.id,
            track=track,
            start=int(playhead),
            source_in=int(source_in),
            duration=dur,
        )
        editor.project.clips.append(new_clip)
        return new_clip

    return editor._commit(change)


def three_point_overwrite(editor, media_id: str, track: int, playhead: int,
                          source_in: int, source_out: int):
    """3-Point Overwrite (F10): place ``[source_in, source_out)`` at ``playhead``, carving out overlaps on ``track``."""
    from .model import Clip
    if playhead < 0 or source_in < 0 or source_out <= source_in:
        raise ValueError('3-point overwrite requires valid non-empty source range and playhead >= 0')
    dur = int(source_out - source_in)
    win_start = int(playhead)
    win_end = win_start + dur

    def change():
        editor.guard_track_editable(track)
        media = next((m for m in editor.project.media if m.id == media_id), None)
        if media is None:
            raise ValueError('Unknown media asset')
        max_f = editor.project.media_frames(media)
        if source_out > max_f:
            raise ValueError('Source range exceeds available media duration')
        updated: list[Clip] = []
        for c in editor.project.clips:
            if c.track != track or c.end <= win_start or c.start >= win_end:
                updated.append(c)
                continue
            mapping = c.timing
            # Left surviving piece before win_start
            if c.start < win_start:
                left = deepcopy(c)
                left_len = win_start - c.start
                b_left = source_position(mapping, left_len)
                editor._set_clip_timing(left, ClipTimeMap(mapping.source_in, b_left, mapping.speed))
                left.fade_out = min(left.fade_out, left.duration)
                left.fade_in = min(left.fade_in, left.duration)
                updated.append(left)
            # Right surviving piece after win_end
            if c.end > win_end:
                right = deepcopy(c)
                if c.start < win_start:
                    right.id = uuid4().hex
                cut_off = win_end - c.start
                b_right = source_position(mapping, cut_off)
                right.start = win_end
                editor._set_clip_timing(right, ClipTimeMap(b_right, mapping.source_out, mapping.speed))
                right.fade_in = min(right.fade_in, right.duration)
                right.fade_out = min(right.fade_out, right.duration)
                updated.append(right)
        new_clip = Clip(
            id=uuid4().hex,
            media_id=media.id,
            track=track,
            start=win_start,
            source_in=int(source_in),
            duration=dur,
        )
        updated.append(new_clip)
        editor.project.clips[:] = updated
        return new_clip

    return editor._commit(change)
