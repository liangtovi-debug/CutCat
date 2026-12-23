"""Bounded, local tracking on the project clock, with editable motion keys."""
from __future__ import annotations

from copy import deepcopy
import math

from .clip_motion import ClipMotionKeyframe, evaluate_clip_motion
from .timing import source_position


def position(keys, frame):
    """Evaluate the same incoming interpolation as the caption compositor."""
    if not keys:
        return None
    a = keys[0]
    for b in keys[1:]:
        if frame < b['frame']:
            duration = b['frame'] - a['frame']
            t = 0 if b['interpolation'] == 'hold' else max(0, frame - a['frame']) / duration
            return tuple(a[v] + (b[v] - a[v]) * t for v in ('x', 'y'))
        a = b
    return a['x'], a['y']


def crop_keys(keys, offset, duration):
    if not keys:
        return []
    end = offset + duration - 1
    result = {k['frame']: dict(k) for k in keys if offset <= k['frame'] <= end}
    for frame in (offset, end):
        if frame not in result:
            x, y = position(keys, frame)
            mode = next((k['interpolation'] for k in keys if k['frame'] > frame), 'hold')
            result[frame] = dict(frame=frame, x=x, y=y, interpolation=mode)
    return [dict(result[f], frame=f-offset) for f in sorted(result)]


def compress(points, *, limit=96, tolerance=.001):
    """Keep the endpoints, then the most distant point of each segment first."""
    import heapq
    if len(points) <= 2:
        return points
    chosen = {0, len(points)-1}
    queue = []
    def schedule(i, j):
        if j <= i+1:
            return
        t0, x0, y0 = points[i]
        t1, x1, y1 = points[j]
        def error(k):
            t, x, y = points[k]
            u = (t-t0)/(t1-t0)
            return math.hypot(x-x0-(x1-x0)*u, y-y0-(y1-y0)*u)
        k = max(range(i+1, j), key=error)
        distance = error(k)
        if distance > tolerance:
            heapq.heappush(queue, (-distance, i, k, j))
    schedule(0, len(points)-1)
    while queue and len(chosen) < limit:
        _, i, k, j = heapq.heappop(queue)
        chosen.add(k)
        schedule(i, k)
        schedule(k, j)
    return [points[k] for k in sorted(chosen)]


def _frames(media, clip, fps, start, duration, cancel, progress):
    """Read once in source order. Only the current image and face geometry survive."""
    import cv2
    from .ui_media_bins import local_import_path
    src = local_import_path(media.path).resolve(strict=True)
    if not src.is_file():
        raise ValueError('Video source is missing.')
    reader = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG)
    try:
        if not reader.isOpened():
            raise ValueError('Cannot open the selected video source.')
        last, img = None, None
        for i in range(duration):
            if cancel.is_set():
                raise InterruptedError('Tracking cancelled.')
            origin = source_position(clip.timing, start + i - clip.start)
            n = math.floor(origin * media.fps_num / (media.fps_den * fps))
            if n != last:
                if last is None:
                    if n:
                        reader.set(cv2.CAP_PROP_POS_FRAMES, n)
                else:
                    for _ in range(n-last-1):
                        if not reader.grab():
                            raise ValueError('The source ended during tracking.')
                ok, bgr = reader.read()
                if not ok:
                    if last is not None and i == duration-1:
                        yield img
                        break
                    raise ValueError('The source ended during tracking.')
                last = n
                h, w = bgr.shape[:2]
                if max(h, w)>720:
                    scale = 720/max(h,w)
                    bgr = cv2.resize(bgr, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
                img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            progress((i+1)/duration)
            yield img
    finally:
        reader.release()


def follow_face(media, clip, fps, start, duration, cancel, progress):
    from .face_tracking import track_faces
    if clip.start > start or start+duration > clip.end or media.compound_id:
        raise ValueError('Keep the tracking range within one video clip.')
    if duration > 18000:
        raise ValueError('Track up to 18000 frames at once.')
    stream = _frames(media, clip, fps, start, duration, cancel, progress)
    try:
        first = next(stream)
        height, width = first.shape[:2]
        from itertools import chain
        tracks = track_faces(chain((first,), stream), max_gap=4, cancel=cancel)
    finally:
        stream.close()
    if not tracks:
        raise ValueError('No stable face was detected in this caption interval.')
    track = max(tracks, key=lambda t: (len(t.points), t.confidence))
    return [(p.frame, p.face.cx/width, p.face.cy/height, p.face.h/height) for p in track.points]


def caption_keys(project, clip, media, start, samples):
    """Project the detected face through fit, mirror, rotation and clip motion."""
    w, h = project.width, project.height
    fit = min(w/media.width, h/media.height)
    st = clip.transform
    angle = math.radians(st.rotation)
    cs, sn = math.cos(angle), math.sin(angle)
    path = []
    for frame, cx, cy, fh in samples:
        tx, ty, scale = st.x, st.y, st.scale
        if clip.motion_keyframes:
            tx, ty, scale, _ = evaluate_clip_motion(clip.motion_keyframes, start+frame-clip.start)
        x = (cx-.5)*media.width*fit*scale*(-1 if st.mirror_x else 1)
        y = (cy-.5)*media.height*fit*scale*(-1 if st.mirror_y else 1)
        nx = .5+(tx+x*cs-y*sn)/w
        ny = .5+(ty+x*sn+y*cs+fh*media.height*fit*scale*.75)/h
        path.append((frame, min(1.,max(0.,nx)), min(1.,max(0.,ny))))
    return [dict(frame=f,x=x,y=y,interpolation='linear') for f,x,y in compress(path)]


def portrait_draft(project, clip_id, cancel, progress):
    """Create a new 9:16 project with a smoothed, editable face-centred crop."""
    clip = next(c for c in project.clips if c.id == clip_id)
    media = next(m for m in project.media if m.id == clip.media_id)
    if (not project.is_video_track(clip.track) or not clip.transform.is_identity()
            or clip.motion_keyframes or clip.composite.split_side or clip.stabilization.enabled):
        raise ValueError('Choose an untransformed video for automatic reframing.')
    samples = follow_face(media, clip, project.fps, clip.start, clip.duration, cancel, progress)
    w, h = 1080, 1920
    ratio = media.width/media.height
    scale = min(4.,max(ratio*h/w, w/(ratio*h)))
    fitted = min(w/media.width, h/media.height)
    fw, fh = media.width*fitted*scale, media.height*fitted*scale
    def clamp(delta, size, bound):
        extent = max(0.,(size-bound)/2)
        return max(-extent,min(extent,delta))
    points = []
    for t, x, y, _ in samples:
        dx, dy = clamp((.5-x)*fw,fw,w), clamp((.40-y)*fh,fh,h)
        if points:
            _, old_x, old_y = points[-1]
            weight = 1-math.exp(-(t-points[-1][0])/(float(project.fps)*.20))
            dx, dy = old_x+(dx-old_x)*weight, old_y+(dy-old_y)*weight
        points.append((t,dx,dy))
    draft = deepcopy(project)
    draft.width, draft.height = w,h
    subject = next(c for c in draft.clips if c.id==clip_id)
    subject.motion_keyframes = [ClipMotionKeyframe(t,x,y,scale,clip.composite.opacity)
                                for t,x,y in compress(points, limit=32, tolerance=2.5)]
    draft.validate()
    return draft
