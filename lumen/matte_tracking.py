"""Source-anchored local translation tracking for one portrait repair stroke.

A stroke identifies a small textured patch on the untransformed fitted image.
Match a fixed template in both directions from the displayed anchor. Require
local uniqueness and reverse consistency, and reject the complete edit on any
loss. No inferred rotation, scale, object identity or occlusion reconstruction.
The output uses only the existing source-clock brush schema.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import time

import cv2
import numpy as np

from . import matte_refine as brush
from .color_picker_source import _run, _source_identity
from .media import ffmpeg_binary
from .source_viewer import SAFE_INPUT_FORMATS
from .timing import source_position

_RANGE = 'Choose 2–60 frames including the loaded frame.'
_SOURCE = 'Select an original video clip without stabilization, frame interpolation or beauty reshaping.'
_LOST = 'Tracking lost near clip frame {frame}. Shorten the range or choose a clearer patch. Stroke unchanged.'
_PATCH = 'Paint a small, textured patch away from the picture edge.'
_FULL = 'Not enough room within 128 strokes. Shorten the range or remove some strokes.'
_STALE = 'Source changed. Reopen the cutout editor.'
_DECODE = 'Could not read the requested frames. Check the source or shorten the range.'
_INACTIVE = 'Select a stroke visible on the loaded frame.'


class TrackingError(ValueError):
    def __init__(self, message, frame=None):
        super().__init__(message.format(frame=frame))
        self.message, self.frame = message, frame


@dataclass(frozen=True)
class Followed:
    strokes: list
    selected: int
    confidence: float
    identity: tuple


def _check(cancel, deadline):
    if cancel.is_set():
        raise InterruptedError('Tracking cancelled.')
    if time.monotonic() >= deadline:
        raise TrackingError(_DECODE)


def _decode(project, clip, source, first, end, cancel, deadline):
    """Single-threaded grayscale reader, bounded to <= 60 fitted 720px frames."""
    factor = min(1., 720 / max(project.width, project.height))
    w, h = round(project.width * factor), round(project.height * factor)
    if min(w, h) < 24:
        raise TrackingError(_PATCH)
    rate = f'{project.fps_num}/{project.fps_den}'
    mapping = clip.timing
    legacy = (mapping.speed == 1 and mapping.source_in.denominator == 1
              and mapping.source_out - mapping.source_in == clip.duration)
    temporal = ['setpts=PTS-STARTPTS']
    if legacy:
        # Same trim phase and decimal precision as capture_grade_preview_snapshot.
        fps = float(project.fps)
        temporal.extend([f'trim=start={clip.source_in / fps:.12g}:duration={clip.duration / fps:.12g}',
                         'setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                         f'trim=start_frame={first}:end_frame={end}'])
        indices = list(range(end - first))
    else:
        numbers = [math.floor(source_position(mapping, f)) for f in range(first, end)]
        unique = sorted(set(numbers))
        indices = [unique.index(n) for n in numbers]
        expression = '+'.join(f'eq(n,{i - unique[0]})' for i in unique)
        temporal.extend([f'fps=fps={rate}:start_time=0',
                         f'trim=start_frame={unique[0]}:end_frame={unique[-1]+1}',
                         f"select='{expression}'"])
    filters = [*temporal,
               f"scale=w='max(1,min({w},round({h}*dar)))':h='max(1,min({h},round({w}/dar)))':flags=bilinear",
               'format=gray', 'setsar=1', f'pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black']
    count = max(indices) + 1
    budget = w*h*count
    args = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-threads', '1',
            '-filter_threads', '1', '-protocol_whitelist', 'file,pipe',
            '-format_whitelist', SAFE_INPUT_FORMATS, '-i', source, '-map', '0:V:0',
            '-an', '-sn', '-dn', '-vf', ','.join(filters), '-fps_mode', 'passthrough',
            '-frames:v', str(count), '-threads:v', '1', '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1']
    raw = _run(args, budget, cancel, deadline, require_clean=True)
    if len(raw) != budget:
        raise TrackingError(_DECODE)
    frames = np.frombuffer(raw, np.uint8).reshape(count, h, w)
    return [frames[i] for i in indices]


def _match(frame, template, origin, radius, index):
    """Match inside one small window and reject a second plausible location."""
    h, w = frame.shape
    th, tw = template.shape
    x, y = origin
    left, top = max(0, x-radius), max(0, y-radius)
    area = frame[top:y+th+radius, left:x+tw+radius]
    scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (dx, dy) = cv2.minMaxLoc(scores)
    margin = max(2, min(tw, th)//5)
    scores[max(0, dy-margin):dy+margin+1, max(0, dx-margin):dx+margin+1] = -1
    x1, y1 = left+dx, top+dy
    patch = frame[y1:y1+th, x1:x1+tw]
    if (not math.isfinite(best) or best < .76 or cv2.minMaxLoc(scores)[1] > best - .045
            or x1 <= 0 or y1 <= 0 or x1+tw >= w or y1+th >= h
            or max(abs(x1-x), abs(y1-y)) >= radius
            or cv2.mean(cv2.absdiff(patch, template))[0] > 38):
        raise TrackingError(_LOST, index)
    return (x1, y1), patch, best


def _follow(frames, stroke, anchor, first, cancel, deadline, progress):
    image = frames[anchor - first]
    h, w = image.shape
    points = np.array(stroke['points']) * [w-1, h-1]
    pad = max(6, round(stroke['radius'] * min(w, h) * 1.3))
    x, y = np.floor(points.min(axis=0)).astype(int) - pad
    x2, y2 = np.ceil(points.max(axis=0)).astype(int) + pad + 1
    if (x <= 0 or y <= 0 or x2 >= w or y2 >= h or
            x2-x > min(150, w*.6) or y2-y > min(150, h*.6)):
        raise TrackingError(_PATCH)
    template = image[y:y2, x:x2].copy()
    if template.std() < 6:
        raise TrackingError(_PATCH)
    radius = max(10, min(44, round(max(w, h) * .06)))
    output = {anchor: stroke['points']}
    confidence = 1.
    for direction in (1, -1):
        previous = image
        origin = (x, y)
        for i in range(anchor + direction, first+len(frames) if direction == 1 else first-1, direction):
            _check(cancel, deadline)
            frame = frames[i-first]
            found, target, score = _match(frame, template, origin, radius, i)
            back, _, reverse = _match(previous, target, found, radius, i)
            if math.dist(back, origin) > 1.5:
                raise TrackingError(_LOST, i)
            confidence = min(confidence, score, reverse)
            moved = (points + [found[0]-x, found[1]-y]) / [w-1, h-1]
            if (moved < 0).any() or (moved > 1).any():
                raise TrackingError(_LOST, i)
            output[i] = moved.tolist()
            origin, previous = found, frame
            progress(.25 + .74 * len(output) / len(frames))
    return output, confidence


def follow_stroke(project, clip_id, data, selected, anchor, first, end, *,
                  cancel, progress, expected_source=None):
    """Return an atomic proposal. Frame indices are local and end is exclusive."""
    from .beauty import _RESHAPE_FIELDS, BODY_FIELDS, has_active_beauty
    from .ui_media_bins import local_import_path
    deadline = time.monotonic() + 25
    _check(cancel, deadline)
    brush.validate(data)
    clip = next((c for c in project.clips if c.id == clip_id), None)
    media = next((m for m in project.media if clip and m.id == clip.media_id), None)
    if (not clip or not media or not media.has_video or media.compound_id
            or not project.is_video_track(clip.track) or clip.stabilization.enabled
            or clip.frame_interpolation != 'none'
            or (has_active_beauty(clip) and any(getattr(clip.beauty, key)
                                               for key in (*_RESHAPE_FIELDS, *BODY_FIELDS, 'waist_slim')))):
        raise TrackingError(_SOURCE)
    if (not all(type(n) is int for n in (anchor, first, end))
            or not 0 <= first <= anchor < end <= clip.duration
            or not 2 <= end-first <= brush.MAX_TRACK_FRAMES):
        raise TrackingError(_RANGE)
    strokes = data['strokes']
    if type(selected) is not int or not 0 <= selected < len(strokes):
        raise TrackingError(_INACTIVE)
    stroke = strokes[selected]
    lo, hi = Fraction(stroke['first']), Fraction(stroke['end'])
    if not lo <= source_position(clip.timing, anchor) < hi:
        raise TrackingError(_INACTIVE)
    begin, stop = (source_position(clip.timing, f) for f in (first, end))
    # Preserve order as well as exact fractional intervals outside the edit.
    left = [dict(stroke, end=str(begin))] if lo < begin else []
    right = [dict(stroke, first=str(stop))] if hi > stop else []
    if len(strokes)-1 + len(left) + end-first + len(right) > brush.MAX_STROKES:
        raise TrackingError(_FULL)
    try:
        path = local_import_path(media.path)
        identity = _source_identity(path)
        if expected_source is not None and expected_source != identity:
            raise TrackingError(_STALE)
        frames = _decode(project, clip, identity[0], first, end, cancel, deadline)
        progress(.25)
        positions, score = _follow(frames, stroke, anchor, first, cancel, deadline, progress)
        _check(cancel, deadline)
        if identity != _source_identity(path):
            raise TrackingError(_STALE)
    except TrackingError:
        raise
    except (ValueError, OSError, cv2.error) as exc:
        _check(cancel, deadline)
        raise TrackingError(_DECODE) from exc
    moved = [brush.make_stroke(clip, i, i+1, stroke['keep'], stroke['radius'], positions[i])
             for i in range(first, end)]
    result = strokes[:selected] + left + moved + right + strokes[selected+1:]
    brush.validate(dict(data, strokes=result))
    _check(cancel, deadline)
    progress(1.)
    return Followed(result, selected + len(left) + anchor-first, score, identity)
