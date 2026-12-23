"""Bounded live transition bridge for the existing RGBA8 GL compositor.

supports() checks the structure only. On the decoder worker, verify_sources()
must prove the actual H.264 Rec.709 clocks and handles before publishing any
frame. Keep the stream's existing file identity, PTS and short-read checks.
spans() extends only the video readers over the cut. The original clips and
the sample-clocked audio mix never move. For a transition, give compose()
both straight, opaque pictures in [left, right] order before device.render().

Single plain track in the transition window. No alpha, grading, speed
changes or other active layers at the join. On any rejection use the
normal rendered path. Masks are evaluated on the preview grid. Whips use two
integer translations, and dissolves and flashes use GPU source-over opacity.
Glitch channel selection and bicubic zoom sampling run on the CPU before GL.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math
from pathlib import Path

import numpy as np

from .beauty import has_active_beauty
from .model import Grade
from .video_transition import plan_video_transitions

KINDS = frozenset((
    'cross_dissolve', 'dip_to_black', 'dip_to_white', 'flash_cut', 'glitch_cut',
    'whip_left', 'whip_right', 'whip_up', 'whip_down',
    'wipe_left', 'wipe_right', 'wipe_up', 'wipe_down',
    'iris_open', 'iris_close', 'barn_door_open',
    'zoom_in', 'zoom_out', 'flash_zoom',
))
_ZOOM = frozenset(('zoom_in', 'zoom_out', 'flash_zoom'))
# The reference bicubic scaler uses a signed intermediate. It clips only
# upper overshoot in studio-range YUV after the horizontal pass. Reproduce
# that arithmetic internally without changing the Rec.709 source assignment.
_Y = np.array([.299, .587, .114])
_U = (np.array([0., 0., 1.]) - _Y) / (2 * (1 - _Y[2]))
_V = (np.array([1., 0., 0.]) - _Y) / (2 * (1 - _Y[0]))
_TO_INTERMEDIATE = (np.stack([219*_Y, 224*_U, 224*_V]) / 255.).astype(np.float32)
_FROM_INTERMEDIATE = np.linalg.inv(_TO_INTERMEDIATE)
_MAX_INTERMEDIATE = 255. - np.array([4096, 32768, 32768], np.float32) / 257.
_TAGS = dict(color_space='bt709', color_transfer='bt709', color_primaries='bt709',
             color_range='tv')
_PROBE_FIELDS = ('frame=best_effort_timestamp,width,height,color_space,color_transfer,'
                 'color_primaries,color_range,pix_fmt,interlaced_frame:stream=codec_name,'
                 'width,height,sample_aspect_ratio,field_order,start_time,pix_fmt,'
                 'color_space,color_transfer,color_primaries,color_range,avg_frame_rate,'
                 'r_frame_rate,time_base,nb_frames:stream_side_data=rotation')


def _plans(project):
    if not project.video_transitions:
        return ()
    media = {m.id: m for m in project.media}
    plans = plan_video_transitions(project)
    for plan in plans:
        if plan.transition.kind not in KINDS:
            raise ValueError('Unsupported video transition kind')
        for clip in (plan.left, plan.right):
            m = media[clip.media_id]
            if (clip.time_map is not None or clip.speed != 1 or Fraction(clip.source_in).denominator != 1
                    or clip.grade != Grade() or clip.restoration.enabled or not clip.transform.is_identity()
                    or has_active_beauty(clip) or any(e.enabled and e.amount for e in clip.effects)
                    or m.compound_id or m.input_encoding != 'rec709'
                    or Fraction(m.fps_num, m.fps_den) != project.fps
                    or any(getattr(m, key) != value for key, value in _TAGS.items())):
                raise ValueError('Unsupported transition picture or input format')
        if any(project.is_video_track(c.track) and c.id not in
               (plan.left.id, plan.right.id) and c.start < plan.end and c.end > plan.start
               for c in project.clips):
            raise ValueError('Multiple pictures at transition')
        if any(getattr(e, 'enabled', True) and e.start < plan.end and e.end > plan.start
               for e in (*project.effect_clips, *project.captions, *project.overlays)):
            raise ValueError('Active overlay at transition')
    return tuple(sorted(plans, key=lambda plan: plan.start))


def supports(project):
    """Cheap planning check. Real stream validation belongs on the worker."""
    try:
        _plans(project)
        return True
    except (ValueError, TypeError, AttributeError, KeyError, ZeroDivisionError):
        return False


def verify_sources(project, guard):
    """Probe each participating source once with the exporter's bounded reader."""
    from .color_picker_source import _source_identity
    from .video_transition_sources import _probe, _decoded_count

    checked = {}
    media = {m.id: m for m in project.media}
    for plan in _plans(project):
        for clip, origin in ((plan.left, plan.left_source_start), (plan.right, plan.right_source_start)):
            guard.check()
            m = media[clip.media_id]
            before = _source_identity(m.path)
            key = (before, m.width, m.height)
            if key not in checked:
                data = _probe(Path(m.path), guard.deadline, guard, entries=_PROBE_FIELDS)
                count = _decoded_count(data, project.fps, guard.deadline, guard)
                stream = data['streams'][0]
                tags = dict(_TAGS, width=m.width, height=m.height, pix_fmt='yuv420p')
                if (stream.get('codec_name') != 'h264' or stream.get('sample_aspect_ratio') != '1:1'
                        or stream.get('field_order') != 'progressive' or float(stream['start_time']) != 0
                        or any(s.get('rotation') for s in stream.get('side_data_list', ()))
                        or any(stream.get(k) != v for k, v in tags.items())
                        or Fraction(stream['avg_frame_rate']) != project.fps
                        or Fraction(stream['r_frame_rate']) != project.fps
                        or ('nb_frames' in stream and int(stream['nb_frames']) != count)
                        or data['frames'][0]['best_effort_timestamp'] != 0):
                    raise ValueError('Unsupported transition clock or format')
                for i, frame in enumerate(data['frames']):
                    if i % 1024 == 0:
                        guard.check()
                    if frame.get('interlaced_frame') or any(frame.get(k) != v for k, v in tags.items()):
                        raise ValueError('Transition source format changed during decoding')
                if before != _source_identity(m.path):
                    raise ValueError('Transition source changed during verification')
                checked[key] = count
            if origin < 0 or origin + plan.duration > checked[key]:
                raise ValueError('Video transition is missing decoded source handles')
    guard.check()


def spans(project, start):
    """Yield the same reader tuples as live_stream.spans, including handles.

    Preserve both original clip start and source_in. The reader at output F
    samples source_in + F - clip.start on each side, even if F is outside
    that side's ordinary clip body. Seeking inside a transition is supported.
    """
    plans = _plans(project)
    videos = [c for c in project.clips if project.is_video_track(c.track)]
    points = {project.duration_frames}
    points.update(f for c in videos for f in (c.start, c.end))
    points.update(f for p in plans for f in (p.start, p.end))
    points.difference_update(p.cut for p in plans)
    bounds = [start] + sorted(f for f in points if f > start)
    order = {track: i for i, track in enumerate(project.video_tracks)}
    for left, right in zip(bounds, bounds[1:]):
        plan = next((p for p in plans if p.start <= left < p.end), None)
        if plan is not None:
            yield left, right, [plan.left, plan.right]
        else:
            yield left, right, sorted((c for c in videos if c.start <= left < c.end),
                                      key=lambda c: order[c.track])


def _resize_axis(image, target):
    """Resample rows, evaluating only the center crop of an enlarged picture.

    Match the exporter's scale=flags=bicubic with the default B=0, C=0.6
    kernel, half-pixel centers and rounded 16.16 sampling step. Downsampling
    widens the filter support. Do not quantize the horizontal intermediate.
    """
    source, width, channels = image.shape
    if target == source:
        return image
    step = ((source * 65536 + target // 2) // target) / 65536.
    count = min(source, target)
    start = (target - count) // 2
    centers = (np.arange(start, start + count) + .5) * step - .5
    support = max(1., source / target)
    radius = math.ceil(2 * support)
    indices = np.floor(centers).astype(np.intp)[:, None] + np.arange(1-radius, radius+1)
    d = np.abs(centers[:, None] - indices) / support
    weights = np.where(d < 1, 1 - 2.4*d*d + 1.4*d*d*d,
                       np.where(d < 2, .6 * (4 - 8*d + 5*d*d - d*d*d), 0.))
    weights = (weights / weights.sum(axis=1)[:, None]).astype(np.float32)
    np.clip(indices, 0, source-1, out=indices)
    out = np.empty((count, width*channels), np.float32)
    # Bound the gather buffer to eight output rows, not the expanded canvas.
    for i in range(0, count, 8):
        coeff = weights[i:i+8]
        rows = image[indices[i:i+8]].reshape(len(coeff), coeff.shape[1], -1)
        np.einsum('ij,ijk->ik', coeff, rows, out=out[i:i+8])
    return out.reshape(count, width, channels)


def _zoom_picture(pixels, peak, phase):
    import cv2
    h, w = pixels.shape[:2]
    ratio = 1 + peak * phase * phase
    sw, sh = max(4, int(w * ratio / 2)*2), max(4, int(h * ratio / 2)*2)
    rgb = cv2.cvtColor(pixels, cv2.COLOR_RGBA2RGB)
    horizontal = _resize_axis(cv2.transpose(rgb), sw)
    if sw != w:
        intermediate = cv2.transform(horizontal, _TO_INTERMEDIATE)
        np.minimum(intermediate, _MAX_INTERMEDIATE, out=intermediate)
        horizontal = cv2.transform(intermediate, _FROM_INTERMEDIATE)
    image = _resize_axis(cv2.transpose(horizontal), sh)
    return np.clip(image, 0, 255, out=image)


def _zoom_frame(kind, a, b, t):
    """Blend at floating precision and quantize only the final proxy surface."""
    import cv2
    if kind == 'flash_zoom':
        # The white flash hides one side completely. Avoid resampling a second
        # bicubic surface that contributes no pixels in this half.
        phase = min(t, 1-t)
        weight = (2 * phase) ** 3
        picture = _zoom_picture(a if t <= .5 else b, .95, phase)
        rgb = cv2.convertScaleAbs(picture, alpha=1-weight, beta=255*weight)
    elif kind == 'zoom_in':
        left = _zoom_picture(a, .85, t)
        right = _zoom_picture(b, .85, 1-t)
        rgb = cv2.addWeighted(left, 1-t, right, t, 0., dtype=cv2.CV_8U)
    else:
        left = _zoom_picture(a, -.46, t)
        right = _zoom_picture(b, .45, 1-t)
        # The padded left picture is visible only inside the exporter's
        # two-pixel inset; everywhere else the right picture passes through.
        h, w = right.shape[:2]
        x0, y0 = (w-left.shape[1])//2, (h-left.shape[0])//2
        def bounds(length):
            half = length / 2
            span = max(0., half*(1 - .46*t*t) - 2)
            return math.ceil(half-span), math.floor(half+span)+1
        x1, x2 = bounds(w)
        y1, y2 = bounds(h)
        rgb = cv2.convertScaleAbs(right)
        rgb[y1:y2, x1:x2] = cv2.addWeighted(
            left[y1-y0:y2-y0, x1-x0:x2-x0], 1-t*t, right[y1:y2, x1:x2], t*t, 0., dtype=cv2.CV_8U)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)


class TransitionStage:
    def __init__(self, project, width, height):
        self.plans = _plans(project)
        if (min(width, height) < 4 or width % 2 or height % 2) and any(
                plan.transition.kind in _ZOOM for plan in self.plans):
            raise ValueError('Invalid transition frame dimensions.')
        self.w, self.h = width, height
        self._solid = {}
        self._dist = None

    def compose(self, frame, layers, batch):
        """Prepare a GL batch without mutating the project or decoded pictures."""
        plan = next((p for p in self.plans if p.start <= frame < p.end), None)
        if plan is None:
            return batch
        if (len(batch) != 2 or [c.id for c in layers] != [plan.left.id, plan.right.id]
                or any(pixels.shape != (self.h, self.w, 4) or pixels.dtype != np.uint8
                       or not pixels.flags.c_contiguous or pixels[..., 3].min() != 255
                       or not transform.is_identity() or opacity != 1 or mask.is_active()
                       for pixels, transform, opacity, mask, _ in batch)):
            raise ValueError('Expected two opaque transition pictures')
        a, b = batch
        index = frame - plan.start
        last = plan.duration - 1
        if index == 0 or index == last:
            return [a if index == 0 else b]
        t = index / last
        kind = plan.transition.kind
        if kind in _ZOOM:
            return [(_zoom_frame(kind, a[0], b[0], t), *a[1:])]
        if kind == 'cross_dissolve':
            return [a, (b[0], b[1], t, b[3], b[4])]
        if kind in ('dip_to_black', 'dip_to_white', 'flash_cut'):
            base = a if t <= .5 else b
            amount = 2 * min(t, 1-t)
            if kind == 'flash_cut':
                amount = amount ** 3
            value = 0 if kind == 'dip_to_black' else 255
            if value not in self._solid:
                color = np.full_like(a[0], value)
                color[..., 3] = 255
                self._solid[value] = color
            return [base, (self._solid[value], base[1], amount, base[3], False)]
        if kind.startswith('whip_'):
            horizontal = kind in ('whip_left', 'whip_right')
            length = self.w if horizontal else self.h
            reverse = kind in ('whip_right', 'whip_down')
            p = 10*t*t*t - 15*t*t*t*t + 6*t*t*t*t*t
            offset = max(0, min(length, int(length * (1-p if reverse else p) + .5)))
            def shift(layer, shift):
                transform = replace(layer[1], x=shift if horizontal else 0,
                                    y=0 if horizontal else shift)
                return layer[0], transform, 1., layer[3], True
            return [shift(a, length-offset if reverse else -offset),
                    shift(b, -offset if reverse else length-offset)]
        if kind == 'glitch_cut':
            # FFmpeg blend numbers frames from 1 and uses planar G,B,R.
            n = index + 1
            rows = np.floor(np.arange(self.h) / max(2., self.h/18))
            pixels = (a[0] if t <= .5 else b[0]).copy()
            if t <= .5:
                for channel, which in ((1, (rows+n*5) % 7 >= 4), (2, (rows+n*3+2) % 7 >= 3)):
                    pixels[which, :, channel] = b[0][which, :, channel]
            else:
                which = (rows+n*7+4) % 7 >= 4
                pixels[which, :, 0] = a[0][which, :, 0]
            return [(pixels, *a[1:])]
        x = np.arange(self.w)[None, :] / self.w
        y = np.arange(self.h)[:, None] / self.h
        if kind == 'wipe_left':
            mask = x >= 1-t
        elif kind == 'wipe_right':
            mask = x <= t
        elif kind == 'wipe_up':
            mask = y >= 1-t
        elif kind == 'wipe_down':
            mask = y <= t
        elif kind == 'barn_door_open':
            mask = np.abs(np.arange(self.w) - self.w/2) / (self.w/2) <= t
        elif kind in ('iris_open', 'iris_close'):
            if self._dist is None:
                self._dist = np.hypot((np.arange(self.w)[None, :] - self.w/2)/(self.w/2),
                                      (np.arange(self.h)[:, None] - self.h/2)/(self.h/2))
            mask = self._dist <= 1.42*index/last if kind == 'iris_open' else self._dist >= 1.42*(1-t)
        else:
            raise ValueError('Unsupported video transition kind')
        pixels = b[0].copy()
        pixels[..., 3] = mask * 255
        return [a, (pixels, *b[1:])]
