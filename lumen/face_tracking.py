"""Deterministic local face-track association on top of YuNet detections."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

import numpy as np

from .face_detect import DetectedFace, detect_faces_rgb_u8


@dataclass(frozen=True)
class FaceTrackPoint:
    frame: int
    face: DetectedFace
    confidence: float


@dataclass(frozen=True)
class FaceTrack:
    track_id: int
    points: tuple[FaceTrackPoint, ...]
    first_frame: int
    last_frame: int

    @property
    def confidence(self) -> float:
        return (sum(point.confidence for point in self.points) / len(self.points)
                if self.points else 0.0)

    def point_at(self, frame: int) -> FaceTrackPoint | None:
        for point in reversed(self.points):
            if point.frame <= frame:
                return point
        return None


def _iou(left: DetectedFace, right: DetectedFace) -> float:
    x0 = max(left.x, right.x); y0 = max(left.y, right.y)
    x1 = min(left.x + left.w, right.x + right.w)
    y1 = min(left.y + left.h, right.y + right.h)
    overlap = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = left.w * left.h + right.w * right.h - overlap
    return overlap / area if area > 0 else 0.0


def _match_score(previous: DetectedFace, current: DetectedFace) -> float:
    scale = max(4.0, previous.iod, current.iod)
    distance = math.hypot(previous.cx - current.cx, previous.cy - current.cy) / scale
    proximity = max(0.0, 1.0 - distance / 4.0)
    return 0.68 * _iou(previous, current) + 0.32 * proximity


def associate_faces(previous: Iterable[DetectedFace], current: Iterable[DetectedFace], *, threshold: float = 0.28):
    """Greedily match two detection sets without reordering either input.

    Returns `(matches, unmatched_previous, unmatched_current)`. A match is a
    `(previous_index, current_index, score)` tuple. The bounded greedy matcher
    is intentionally deterministic and avoids a heavyweight assignment solver
    in the GUI process.
    """
    old = tuple(previous); new = tuple(current)
    candidates = sorted(
        ((score, old_index, new_index)
         for old_index, left in enumerate(old)
         for new_index, right in enumerate(new)
         if (score := _match_score(left, right)) >= threshold),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    used_old: set[int] = set(); used_new: set[int] = set(); matches = []
    for score, old_index, new_index in candidates:
        if old_index in used_old or new_index in used_new:
            continue
        used_old.add(old_index); used_new.add(new_index)
        matches.append((old_index, new_index, score))
    return (tuple(matches),
            tuple(index for index in range(len(old)) if index not in used_old),
            tuple(index for index in range(len(new)) if index not in used_new))


def track_faces(frames: Iterable[np.ndarray], *, detector: Callable = detect_faces_rgb_u8,
                max_faces: int = 8, max_gap: int = 2, cancel=None) -> tuple[FaceTrack, ...]:
    """Build local face tracks from an ordered RGB frame iterable.

    The detector is injectable for tests. Missing frames do not fabricate
    geometry. A track survives at most `max_gap` missing detections and then is
    closed, so a later reappearance receives a new identity.
    """
    if max_faces < 1 or max_gap < 0:
        raise ValueError('Face tracking limits must be positive')
    active: dict[int, tuple[DetectedFace, int]] = {}
    tracks: dict[int, list[FaceTrackPoint]] = {}
    next_id = 0
    for frame_index, image in enumerate(frames):
        if cancel is not None and cancel.is_set():
            raise RuntimeError('Face tracking cancelled')
        detections = tuple(detector(image, max_faces=max_faces))
        previous_faces = tuple(item[0] for item in active.values())
        active_ids = tuple(active)
        matches, _, unmatched = associate_faces(previous_faces, detections)
        next_active: dict[int, tuple[DetectedFace, int]] = {}
        for old_index, new_index, score in matches:
            track_id = active_ids[old_index]
            face = detections[new_index]
            point = FaceTrackPoint(frame_index, face, min(1.0, max(face.score, score)))
            tracks.setdefault(track_id, []).append(point)
            next_active[track_id] = (face, 0)
        for track_id, (face, gap) in active.items():
            if track_id not in next_active and gap < max_gap:
                next_active[track_id] = (face, gap + 1)
        for new_index in unmatched:
            track_id = next_id; next_id += 1
            face = detections[new_index]
            tracks[track_id] = [FaceTrackPoint(frame_index, face, face.score)]
            next_active[track_id] = (face, 0)
        active = next_active
    result = []
    for track_id, points in sorted(tracks.items()):
        if points:
            result.append(FaceTrack(track_id, tuple(points), points[0].frame, points[-1].frame))
    return tuple(result)

