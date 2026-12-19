"""Convert verified face tracks into existing overlay and qualifier keyframes."""
from __future__ import annotations

from .model import Caption, OverlayKeyframe
from .qualifier import WindowKeyframe
from .face_tracking import FaceTrack


def overlay_keyframes_from_face_track(track: FaceTrack, *, start: int, duration: int,
                                      asset_width: int, asset_height: int,
                                      scale: float = 1.0, opacity: float = 1.0) -> list[OverlayKeyframe]:
    """Bake a face center into existing absolute overlay keyframes."""
    if duration < 1 or asset_width < 1 or asset_height < 1:
        raise ValueError('Overlay tracking geometry must be positive')
    rows = []
    for point in track.points:
        local = point.frame - start
        if not 0 <= local < duration:
            continue
        face = point.face
        rows.append(OverlayKeyframe(
            frame=local,
            x=face.cx - asset_width * scale * .5,
            y=face.cy - asset_height * scale * .5,
            scale=scale,
            opacity=opacity,
        ))
    if not rows:
        raise ValueError('Face track does not intersect the overlay interval')
    return _dedupe_overlay_keys(rows)


def qualifier_window_keyframes_from_face_track(track: FaceTrack, *, clip_start: int,
                                                clip_duration: int, canvas_width: int,
                                                canvas_height: int, padding: float = 1.35) -> list[WindowKeyframe]:
    """Bake a face box into a qualifier window for an existing clip."""
    if clip_duration < 1 or canvas_width < 1 or canvas_height < 1 or padding <= 0:
        raise ValueError('Face window tracking geometry is invalid')
    keys = []
    for point in track.points:
        frame = point.frame - clip_start
        if not 0 <= frame < clip_duration:
            continue
        face = point.face
        keys.append(WindowKeyframe(
            frame=frame,
            center_x=max(0.0, min(1.0, face.cx / canvas_width)),
            center_y=max(0.0, min(1.0, face.cy / canvas_height)),
            width=max(.001, min(2.0, face.w * padding / canvas_width)),
            height=max(.001, min(2.0, face.h * padding / canvas_height)),
            interpolation='linear',
        ))
    if not keys:
        raise ValueError('Face track does not intersect the clip interval')
    return _dedupe_window_keys(keys)


def caption_position_from_face_track(track: FaceTrack, *, caption: Caption,
                                     canvas_width: int, canvas_height: int) -> tuple[float, float]:
    """Choose a stable face-centered caption position for the current cue.

    Captions currently store one position per cue. This helper deliberately
    chooses the midpoint face instead of pretending to provide animated caption
    tracking. Full caption keyframes will use the same track data later.
    """
    frame = caption.start + caption.duration // 2
    point = track.point_at(frame) or (track.points[0] if track.points else None)
    if point is None:
        raise ValueError('Face track has no points')
    return (
        max(0.0, min(1.0, point.face.cx / max(1, canvas_width))),
        max(0.0, min(1.0, (point.face.y + point.face.h * 1.25) / max(1, canvas_height))),
    )


def _dedupe_overlay_keys(keys):
    result = {}
    for key in keys:
        result[key.frame] = key
    return [result[frame] for frame in sorted(result)]


def _dedupe_window_keys(keys):
    result = {}
    for key in keys:
        result[key.frame] = key
    return [result[frame] for frame in sorted(result)]

