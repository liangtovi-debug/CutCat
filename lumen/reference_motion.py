"""Short, explicit two-dimensional motion transfer from an independent local video.

Analyze the displayed image on the project clock, in chronological order. Fit
only translation and uniform scale around the reference center. The result
describes apparent image motion, not camera pose, parallax or object tracking.
Keep paths and source identities outside the serializable storyboard.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from threading import Event
import time

import cv2
import numpy as np

from .color_picker_source import _run, _source_identity
from .media import ffmpeg_binary, ffprobe_binary
from .motion_plan import MAX_REFERENCE_FRAMES, MAX_REFERENCE_SECONDS, MotionPoint, check_motion_target
from .source_viewer import SAFE_INPUT_FORMATS


RANGE = 'Choose a shot of 4–90 frames, up to five seconds, and start within the first minute.'
SAME = 'Choose a different reference video. The target already contains its own motion.'
SOURCE = 'Use a local video with square pixels, no rotation tag and enough frames.'
CHANGED = 'Reference or target changed. Please extract again.'
LOST = 'No reliable global motion at reference frame {frame}. Try a shorter, textured shot without cuts or rotation.'
STATIC = 'No clear pan or zoom detected. No keyframes were added.'
TIMEOUT = 'Reference analysis timed out. Choose a shorter segment or an earlier start.'
_FILE = ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS]


class ReferenceError(ValueError):
    def __init__(self, message, frame=None):
        self.message, self.frame = message, frame
        super().__init__(message.format(frame=frame))


@dataclass(frozen=True)
class Extraction:
    keys: tuple[MotionPoint, ...]
    min_points: int
    max_residual: float
    reference_identity: tuple
    target_identity: tuple

    def is_current(self):
        try:
            return all(_source_identity(s[0]) == s for s in (self.reference_identity, self.target_identity))
        except (ValueError, OSError):
            return False


def _check(cancel, deadline):
    if cancel.is_set():
        raise InterruptedError('Tracking cancelled.')
    if time.monotonic() >= deadline:
        raise ReferenceError(TIMEOUT)


def _same_content(left, right, cancel, deadline):
    if left[0] == right[0] or (left[2] and left[1:3] == right[1:3]):
        return True
    if left[3] != right[3]:
        return False
    # Identical byte copies count as the same clip, even after a rename.
    # No path or fingerprint is exported with the motion.
    with open(left[0], 'rb') as a, open(right[0], 'rb') as b:
        while True:
            _check(cancel, deadline)
            block = a.read(1024*1024)
            if block != b.read(1024*1024):
                return False
            if not block:
                return True


def _frames(path, fps, first, count, cancel, deadline):
    fields = ('stream=width,height,sample_aspect_ratio:stream_side_data=rotation')
    metadata = _run([ffprobe_binary(), '-v', 'error', *_FILE, '-select_streams', 'V:0',
                     '-show_entries', fields, '-of', 'json', path], 65536, cancel, deadline,
                    require_clean=True)
    stream, = json.loads(metadata)['streams']
    w, h = stream['width'], stream['height']
    if (not all(type(n) is int and 64 <= n <= 8192 for n in (w, h))
            or w*h > 33_554_432 or stream.get('sample_aspect_ratio') != '1:1'
            or any(v.get('rotation') for v in stream.get('side_data_list', ()))):
        raise ReferenceError(SOURCE)
    ratio = min(1., 480/max(w, h))
    w, h = round(w*ratio), round(h*ratio)
    if min(w, h) < 64:
        raise ReferenceError(SOURCE)
    filters = ['setpts=PTS-STARTPTS', f'fps=fps={fps.numerator}/{fps.denominator}:start_time=0',
               f'trim=start_frame={first}:end_frame={first+count}', f'scale={w}:{h}:flags=area',
               'format=gray']
    budget = w*h*count
    data = _run([ffmpeg_binary(), '-nostdin', '-v', 'error', '-xerror', '-filter_threads', '1',
                 '-threads', '1', *_FILE, '-i', path, '-map', '0:V:0', '-an', '-sn', '-dn',
                 '-vf', ','.join(filters), '-frames:v', str(count), '-fps_mode', 'passthrough',
                 '-f', 'rawvideo', '-threads:v', '1', '-pix_fmt', 'gray', 'pipe:1'],
                budget, cancel, deadline, require_clean=True)
    if len(data) != budget:
        raise ReferenceError(SOURCE)
    return np.frombuffer(data, np.uint8).reshape(count, h, w)


def _spread(points, w, h):
    """A cluster on a face or text banner cannot prove global movement."""
    if len(points) < 20:
        return False
    area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
    cells = np.floor(points * [3/w, 3/h]).astype(int)
    return (area > .22*w*h and np.ptp(points[:, 0]) > .52*w and np.ptp(points[:, 1]) > .5*h
            and len(np.unique(cells, axis=0)) >= 6)


def _estimate(images, first, cancel, progress, deadline):
    h, w = images[0].shape
    center = np.array([(w-1)*.5, (h-1)*.5])
    corners = cv2.goodFeaturesToTrack(images[0], maxCorners=320, qualityLevel=.018,
                                      minDistance=max(4., min(h, w)*.028), blockSize=5)
    if corners is None or not _spread(corners.reshape(-1, 2), w, h):
        raise ReferenceError(LOST, first)
    original = previous = corners.reshape(-1, 2)
    initial_count = fewest = len(original)
    keys = [MotionPoint(0, 0., 0., 1.)]
    worst = 0.
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, .01))
    for i in range(1, len(images)):
        _check(cancel, deadline)
        a, b = images[i-1], images[i]
        current, success, error = cv2.calcOpticalFlowPyrLK(a, b, previous, None, **options)
        if current is None:
            raise ReferenceError(LOST, first+i)
        returned, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, current, None, **options)
        if returned is None:
            raise ReferenceError(LOST, first+i)
        valid = ((success.ravel() == 1) & (reverse.ravel() == 1) & (error.ravel() < 19.)
                 & (np.linalg.norm(returned - previous, axis=1) < .85)
                 & (current >= 0).all(axis=1) & (current < [w, h]).all(axis=1))
        src, dst = original[valid], current[valid]
        if len(src) < max(20, .55*len(previous), .24*initial_count):
            raise ReferenceError(LOST, first+i)
        affine, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
            ransacReprojThreshold=1.5, maxIters=500, confidence=.995, refineIters=10)
        if (affine is None or mask is None or not np.isfinite(affine).all()
                or abs(math.atan2(affine[1, 0], affine[0, 0])) > math.radians(.45)):
            raise ReferenceError(LOST, first+i)
        good = mask.ravel() == 1
        original, previous = src[good], dst[good]
        if (good.mean() < .74 or len(original) < .24*initial_count
                or not _spread(original, w, h) or not _spread(previous, w, h)):
            raise ReferenceError(LOST, first+i)
        # Refit without rotation. Evaluate all surviving tracks against their
        # initial positions, never integrate a sequence of noisy scale factors.
        old, new = original.astype(np.float64), previous.astype(np.float64)
        u, v = old - old.mean(axis=0), new - new.mean(axis=0)
        scale = float(np.sum(u*v) / np.sum(u*u))
        offset = new.mean(axis=0) - center - scale*(old.mean(axis=0) - center)
        err = np.linalg.norm((old-center)*scale + center + offset - new, axis=1)
        p90 = float(np.percentile(err, 90))
        x, y = float(offset[0]/w), float(offset[1]/h)
        last = keys[-1]
        if (not np.isfinite(err).all() or p90 > 1.35 or np.median(err) > .65
                or not .75 <= scale <= 1.35 or max(abs(x), abs(y)) > .32
                or abs(scale-last.scale) > .05 or max(abs(x-last.x), abs(y-last.y)) > .075):
            raise ReferenceError(LOST, first+i)
        fewest = min(fewest, len(original))
        worst = max(worst, p90)
        keys.append(MotionPoint(i, round(x, 7), round(y, 7), round(scale, 7)))
        progress(.2 + .79*i/(len(images)-1))
    if not any(math.hypot(k.x*w, k.y*h) >= 1.8 or abs(k.scale-1.) >= .008 for k in keys):
        raise ReferenceError(STATIC)
    return tuple(keys), fewest, worst


def extract_reference_motion(project, clip, reference, first, count, *, cancel=None, progress=None):
    """Fit one independent reference interval. No mutation and no partial path."""
    from .ui_media_bins import local_import_path
    cancel = cancel if cancel is not None else Event()
    progress = progress or (lambda _: None)
    deadline = time.monotonic() + 30.
    _check(cancel, deadline)
    check_motion_target(clip)
    if (type(first) is not int or type(count) is not int or not 1 <= project.fps <= 120
            or not 0 <= first <= 60*project.fps or not 4 <= count <= MAX_REFERENCE_FRAMES
            or count > MAX_REFERENCE_SECONDS*project.fps or count > clip.duration):
        raise ReferenceError(RANGE)
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if not media or not media.has_video or media.compound_id or not project.is_video_track(clip.track):
        raise ReferenceError(SOURCE)
    try:
        target = _source_identity(local_import_path(media.path))
        path = _source_identity(local_import_path(reference))
        if _same_content(path, target, cancel, deadline):
            raise ReferenceError(SAME)
        frames = _frames(path[0], project.fps, first, count, cancel, deadline)
        progress(.2)
        result = Extraction(*_estimate(frames, first, cancel, progress, deadline), path, target)
        if not result.is_current():
            raise ReferenceError(CHANGED)
    except ReferenceError:
        raise
    except (OSError, ValueError, AttributeError, KeyError, TypeError, cv2.error) as error:
        _check(cancel, deadline)
        raise ReferenceError(SOURCE) from error
    _check(cancel, deadline)
    progress(1.)
    return result
