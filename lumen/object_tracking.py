"""Track a single video clip in canvas coordinates, independent of the UI preview.

Use the editor's RGB grade, temporal sampling and transform path, including
the original clip's local animation clock. Never follow another video layer,
a proxy, a caption or an overlaid sticker. No result certifies redaction.
"""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import chain
import hashlib
import os
import shutil
import sys

import numpy as np

from .object_binding import bind_track_to_caption, bind_track_to_mask, bind_track_to_overlay
from .object_match import TrackPoint, track_arbitrary_region

__all__ = ['ObjectTrackResult', 'TrackPoint', 'track_arbitrary_region', 'track_clip_object',
           'tracking_reference', 'verify_tracking_source', 'bind_track_to_caption',
           'bind_track_to_mask', 'bind_track_to_overlay']

_SELECT = 'Select a local video clip containing the playhead to track an object.'
_CHANGED = 'The source changed during tracking. Try again.'
_UNSUPPORTED = ('Track a single video without transitions, split screen, stabilization, beauty, '
                'masks, keying, interpolation, blend modes or unsupported effects.')
_SPACE = 'Not enough space for the RGB render cache. Shorten the range or free space on the temporary disk.'


@dataclass(frozen=True)
class _Reference:
    frame: int
    source: tuple
    pixels: bytes


@dataclass(frozen=True)
class ObjectTrackResult:
    clip_id: str
    start_frame: int
    points: tuple[TrackPoint, ...]
    lost_frames: int = 0
    source_token: _Reference | None = None


def _selected(project, clip_id):
    clip = next((c for c in project.clips if c.id == clip_id), None)
    if clip is None or not project.is_video_track(clip.track):
        raise ValueError(_SELECT)
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None or not media.has_video or media.compound_id:
        raise ValueError(_SELECT)
    if project.is_track_edit_locked(clip.track):
        raise ValueError('Track is edit-locked. Unlock the track before editing it.')
    return clip, media


def _identity(project, clip_id):
    from .color_picker_source import _source_identity
    from .final_frame_preview import project_signature
    from .ui_media_bins import local_import_path

    clip, media = _selected(project, clip_id)
    grade = clip.grade
    lut = None
    if grade.enabled and grade.lut_path and grade.lut_strength > 0:
        lut = _source_identity(local_import_path(grade.lut_path))
    return (clip_id, project_signature(project), _source_identity(local_import_path(media.path)), lut)


def verify_tracking_source(project, clip_id, token):
    """Quick pre-apply check, including the file identity and current grade LUT."""
    try:
        if not isinstance(token, _Reference) or token.source != _identity(project, clip_id):
            raise ValueError(_CHANGED)
    except (ValueError, OSError) as exc:
        raise ValueError(_CHANGED) from exc


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Object tracking cancelled.')


def _batch_size(directory, width, height):
    # Keep one private, bounded FFV1 segment. Re-check free space between
    # batches and reserve headroom on the Mac startup disk.
    startup = sys.platform == 'darwin' and os.stat(directory).st_dev == os.stat('/private/tmp').st_dev
    free = shutil.disk_usage(directory).free - (8192 if startup else 256) * 1024**2
    count = min(free, 1024**3) // (width * height * 10 + 8192)
    if count < 1:
        raise ValueError(_SPACE)
    return min(count, 240)


def _rgb(frame, width, height, check):
    import cv2

    planes = np.frombuffer(frame, '<u2').reshape(3, height, width)
    rgb = np.empty((height, width, 3), np.uint8)
    for i, channel in enumerate((2, 0, 1)):
        check()
        rgb[..., i] = (planes[channel].astype(np.uint32) + 128) // 257
    # Resize only AFTER rendering on the real canvas. The selection dialog
    # uses exactly this same raster, including any fit bars.
    ratio = 960 / max(width, height)
    if ratio < 1:
        rgb = cv2.resize(rgb, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                         interpolation=cv2.INTER_AREA)
    return rgb


def _frames(project, clip, media, start, stop, cancel, progress):
    from . import png_sequence as rgb
    from .render import RenderCancelled, RenderError, _cancel_check
    from .video_transition import plan_video_transitions

    check = _cancel_check(cancel)
    view = replace(project, clips=[clip], captions=[], overlays=[], effect_clips=[], video_transitions=[])
    # FX-track distortions are applied after video compositing but before
    # screen-space captions and stickers. Never bind across such a layer.
    unsafe_fx = any(layer.enabled and layer.start < clip.end and layer.end > start
                    and any(fx.enabled and fx.amount and fx.kind not in rgb.RGB16_EFFECTS
                            for fx in layer.effects)
                    for layer in project.effect_clips)
    if (unsafe_fx or clip.composite.split_side or rgb.has_active_beauty(clip)
            or any(clip.id in (p.left.id, p.right.id) and p.end > start and p.start < clip.end
                   for p in plan_video_transitions(project))):
        raise ValueError(_UNSUPPORTED)
    try:
        rgb._validate(view, [])
    except RenderError as exc:
        raise ValueError(_UNSUPPORTED) from exc
    w, h = view.width, view.height
    if w*h > 16_777_216 or max(w, h) > 7680:
        raise ValueError('Tracking supports up to 16,777,216 pixels and 7680 pixels per side.')
    first, count = start, stop - start
    try:
        while first < stop:
            check()
            engine = rgb._PictureEngine()
            try:
                end = min(first + _batch_size(engine._cache_dir.name, w, h), stop)

                def prepared(fraction):
                    progress(.98 * ((first - start) + fraction * (end - first)) / count)

                command = rgb._prepare(engine, project, view, [], first, end, {media.id: media},
                                       cancel, check, prepared)
                with closing(rgb._read_frames(command, w, h, end-first, engine.timeout, check)) as reader:
                    for i, (frame, guard) in enumerate(reader):
                        yield _rgb(frame, w, h, guard)
                        prepared(.55 + .45 * (i + 1) / (end - first))
                        check()
            finally:
                engine.close()
            first = end
    except RenderCancelled as exc:
        raise InterruptedError('Object tracking cancelled.') from exc


def _run(original, clip_id, start, box, cancel, progress, expected):
    _cancelled(cancel)
    project = deepcopy(original)
    project.validate()
    clip, media = _selected(project, clip_id)
    if type(start) is not int or not clip.start <= start < clip.end:
        raise ValueError(_SELECT)
    if clip.end - start > 18000:
        raise ValueError('Track up to 18000 frames at once.')
    source = _identity(project, clip_id)
    if expected is not None:
        verify_tracking_source(project, clip_id, expected)
        if expected.frame != start:
            raise ValueError(_CHANGED)
    # A local playlist can change its children while its own stat stays
    # unchanged. Admit the same self-contained formats as final-frame preview.
    from .final_frame_preview import _self_contained_source, _Guard, _deadline, FinalFramePreviewError
    deadline = _deadline(30)
    try:
        _self_contained_source(source[2][0], _Guard(cancel, deadline), deadline)
    except FinalFramePreviewError as exc:
        _cancelled(cancel)
        raise ValueError('Tracking requires a supported self-contained local video.') from exc
    notify = progress if progress is not None else lambda _: None
    notify(0.)
    stop = start + 1 if box is None else clip.end
    with closing(_frames(project, clip, media, start, stop, cancel, notify)) as frames:
        image = next(frames)
        token = _Reference(start, source, hashlib.sha256(image).digest())
        if expected is not None and token != expected:
            raise ValueError(_CHANGED)
        if box is None:
            # Exhaust the decoder and verify its exit status even for a single frame.
            if next(frames, None) is not None:
                raise ValueError(_CHANGED)
            result = image, token
        else:
            points, lost = track_arbitrary_region(chain((image,), frames), box, cancel=cancel)
            if len(points) != stop - start:
                raise ValueError(_CHANGED)
            samples = tuple(replace(p, frame=p.frame + start - clip.start) for p in points)
            result = ObjectTrackResult(clip_id, start, samples, lost, token)
    _cancelled(cancel)
    verify_tracking_source(original, clip_id, token)
    notify(1.)
    _cancelled(cancel)
    if progress is not None:
        verify_tracking_source(original, clip_id, token)
    return result


def tracking_reference(project, clip_id, start_frame, cancel=None, progress=None):
    """Return the selected picture and its identity at the timeline playhead."""
    return _run(project, clip_id, start_frame, None, cancel, progress, None)


def track_clip_object(project, clip_id, start_frame, init_box_norm, cancel=None, progress=None,
                      *, expected_source=None) -> ObjectTrackResult:
    """Track from a timeline frame to clip end. Sample indices are clip-local."""
    if init_box_norm is None:
        raise ValueError('Select an object region.')
    return _run(project, clip_id, start_frame, init_box_norm, cancel, progress, expected_source)
