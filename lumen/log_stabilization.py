"""Qualified Apple Log 1 stabilization. Never resample encoded Log or a proxy.

The UI validates the original; the renderer independently proves the owned
snapshot, including the decoded frame clock, before motion analysis/cache use.
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from .color_source import APPLE_LOG_ENCODING, validate_input_assignment
from .log_axis import quarter_turn
from .file_identity import is_plain_file, same_file_state
from .media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA, ffprobe_binary

LIMIT = ('Apple Log stabilization requires tagged Apple Log 1 ProRes 422 or HQ MOV, 10-bit limited BT.2020, '
         'square pixels and no rotation or a pure 90°/270° display rotation. Match the frame rate and use '
         'normal speed without extra effects. Neither canvas dimension may exceed the displayed source. '
         'The fitted image and motion proxy must each be at least 64 px on each side.')
SPACE = 'Not enough temporary disk space for Apple Log stabilization.'
CHANGED = 'Source changed while preparing stabilization.'
MAX_BYTES = 1024**3
MAX_FRAMES = 1800
ALGORITHM = 'apple-log1-linear-bt2020-display-linear-fit-v2'


def active_log(clip):
    return (clip.grade.input_encoding == APPLE_LOG_ENCODING and
            clip.stabilization.enabled and clip.stabilization.strength > 0)


def active_size(media, project):
    """Use the identical even display grid as the motion analysis, without upscaling."""
    from .stabilization_analysis import _fit_even
    w, h = media.width, media.height
    if (not all(type(d) is int and d > 0 and not d % 2
                for d in (w, h, project.width, project.height))
            or max(w, h) > 3840 or min(w, h) > 2160
            or project.width > w or project.height > h):
        raise ValueError(LIMIT)
    size = _fit_even(w, h, project.width, project.height)
    proxy = _fit_even(*size, 640, 480, upscale=False)
    if min(size + proxy) < 64:
        raise ValueError(LIMIT)
    return size


def validate_log_stabilization(project, clip, media):
    """Cheap UI check. This alone never qualifies a file for rendering."""
    if not clip.stabilization.enabled or clip.stabilization.strength <= 0:
        return
    if APPLE_LOG_ENCODING not in (clip.grade.input_encoding, media.input_encoding):
        return
    validate_input_assignment(media, clip.grade.input_encoding)
    active_size(media, project)
    if (not media.has_video or media.compound_id or clip.media_id != media.id
            or media.color_space != 'bt2020nc' or media.color_range != 'tv'
            or media.color_transfer != 'unknown' or media.color_primaries != 'bt2020'
            or Fraction(media.fps_num, media.fps_den) != project.fps
            or clip.timing.speed != 1 or clip.timing.source_in.denominator != 1
            or clip.timing.source_out - clip.timing.source_in != clip.duration
            or clip.frame_interpolation != 'none' or clip.motion_keyframes
            or not clip.transform.is_identity() or not clip.composite.is_legacy()
            or clip.mask.is_active() or clip.spatial_key.is_active()
            or clip.beauty.enabled or clip.restoration.enabled
            or any(e.enabled for e in clip.effects) or clip.grade.qualifier.enabled
            or any(layer.enabled and layer.start < clip.end and layer.end > clip.start
                   for layer in project.effect_clips)
            or any(c.id != clip.id and project.is_video_track(c.track)
                   and c.start < clip.end and c.end > clip.start for c in project.clips)):
        raise ValueError(LIMIT)


def _size(path):
    info = Path(path).expanduser().stat()
    if not is_plain_file(info) or not 0 < info.st_size <= MAX_BYTES:
        raise ValueError(LIMIT)
    return info.st_size


def _require_space(source_bytes, project, count, cache_dir=None):
    # Snapshot plus cache, RGB16 FFV1 working space and a reserve. The range
    # engine also enforces its own independent 1 GiB limit during preparation.
    need = 2 * source_bytes + project.width * project.height * count * 8
    if shutil.disk_usage(cache_dir or tempfile.gettempdir()).free < need + 1024**3:
        raise ValueError(SPACE)


def check_space(path, project, clip, count=None, *, cache_dir=None):
    _require_space(_size(path), project, clip.duration if count is None else count, cache_dir)


def preflight(project, frame_window=None, *, cache_dir=None):
    """Bound all selected Log segments together, including repeated cuts."""
    from .render import RenderError
    sizes, count = {}, 0
    media = {m.id: m for m in project.media}
    try:
        for clip in project.clips:
            if not project.is_video_track(clip.track) or not clip.stabilization.enabled:
                continue
            frames = (clip.duration if frame_window is None else
                      min(clip.end, frame_window[1]) - max(clip.start, frame_window[0]))
            if frames <= 0:
                continue
            item = media[clip.media_id]
            validate_log_stabilization(project, clip, item)
            if active_log(clip):
                if item.id not in sizes:
                    sizes[item.id] = _size(item.path)
                count += frames
        if count:
            _require_space(sum(sizes.values()), project, count, cache_dir)
    except (OSError, ValueError) as exc:
        raise RenderError(str(exc)) from exc


def _check_picture(item, picture, *, angle, frame=False):
    coded = (picture.height, picture.width) if angle else (picture.width, picture.height)
    if ((item['width'], item['height']) != coded or quarter_turn(item, frame=frame) != angle
            or item['sample_aspect_ratio'] != '1:1' or item['pix_fmt'] != 'yuv422p10le'
            or item['color_space'] != 'bt2020nc' or item['color_primaries'] != 'bt2020'
            or item.get('color_transfer', 'unknown') != 'unknown'):
        raise ValueError(LIMIT)


def _check_stream(data, project, clip, *, picture=None):
    fmt = data['format']
    stream, = data['streams']
    if ('mov' not in fmt['format_name'].split(',') or fmt['tags']['major_brand'] != 'qt  '
            or fmt['tags'][APPLE_CUSTOM_GAMMA_TAG] != APPLE_LOG1_GAMMA
            or stream.get('tags', {}).get(APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA) != APPLE_LOG1_GAMMA
            or stream['codec_name'] != 'prores' or stream['codec_tag_string'] not in ('apcn', 'apch')
            or stream['disposition']['attached_pic'] != 0 or 'rotate' in stream.get('tags', {})
            or stream['field_order'] != 'progressive' or stream['start_pts'] != 0
            or stream.get('color_range', 'unknown') not in ('unknown', 'tv')):
        raise ValueError(LIMIT)
    _check_picture(stream, picture or project, angle=quarter_turn(stream))
    count = int(stream['nb_frames'])
    step = 1 / (Fraction(stream['time_base']) * project.fps)
    if (not 2 <= count <= MAX_FRAMES or count / project.fps > 60 or step <= 0
            or step.denominator != 1 or stream['duration_ts'] != count * step
            or clip.timing.source_out > count):
        raise ValueError(LIMIT)
    return count, int(step)


def _check_frames(frames, count, step, project, *, angle=0):
    # ProRes nclc may omit the stream range. Require actual limited-range
    # frames throughout, even when the declared stream range looks correct.
    if len(frames) != count:
        raise ValueError(LIMIT)
    for i, frame in enumerate(frames):
        _check_picture(frame, project, angle=angle, frame=True)
        if (frame['color_range'] != 'tv' or frame['pts'] != i * step
                or frame['duration'] != step or frame['repeat_pict'] or frame['interlaced_frame']
                or any(frame.get('crop_' + edge, 0) for edge in ('top', 'bottom', 'left', 'right'))):
            raise ValueError(LIMIT)


def verify_log_source(path, project, clip, media, *, cancel=None, timeout=20):
    """Use a bounded header check before decoding any frames; never assume CFR."""
    from .color_picker_source import _run
    validate_log_stabilization(project, clip, media)
    source = Path(path).expanduser().resolve(strict=True)
    deadline = time.monotonic() + min(timeout, 60)
    before = source.stat()
    if not is_plain_file(before) or not 0 < before.st_size <= MAX_BYTES:
        raise ValueError(LIMIT)
    common = 'width,height,pix_fmt,sample_aspect_ratio,color_space,color_transfer,color_range,color_primaries'

    def read(entries):
        command = [ffprobe_binary(), '-v', 'error', '-threads', '1', '-select_streams', 'v',
                   '-show_entries', entries, '-of', 'json', '-protocol_whitelist', 'file',
                   '-format_whitelist', 'mov', str(source)]
        return json.loads(_run(command, 2 * 1024**2, cancel, deadline, require_clean=True))

    try:
        header = read(f'format=format_name:format_tags=major_brand,{APPLE_CUSTOM_GAMMA_TAG}:'
                      f'stream={common},codec_name,codec_tag_string,field_order,start_pts,nb_frames,'
                      f'time_base,duration_ts:stream_disposition=attached_pic:stream_tags=rotate,{APPLE_CUSTOM_GAMMA_TAG}:'
                      'stream_side_data=side_data_type,displaymatrix,rotation')
        count, step = _check_stream(header, project, clip, picture=media)
        frames = read(f'frame={common},pts,duration,repeat_pict,interlaced_frame,crop_top,crop_bottom,'
                      'crop_left,crop_right:frame_side_data=side_data_type,displaymatrix,rotation')
        _check_frames(frames['frames'], count, step, media,
                      angle=quarter_turn(header['streams'][0]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ValueError(LIMIT) from exc
    if not same_file_state(before, source.stat()):
        raise ValueError(CHANGED)
    return count


def linear_picture_transform(prepared, project, clip, cancel=None):
    """Warp scene-linear BT.2020, then apply the original SDR look exactly once."""
    from .apple_log import apple_log_to_linear, apple_log_to_rec709, linear_bt2020_to_rec709
    from .render import RenderError, RenderCancelled
    from .stabilization_math import resample_float_rgb
    from .log_fit import fit_linear, centered_canvas

    canvas = project.width, project.height
    geometry = getattr(prepared, 'geometry', None)
    display = (int(geometry.displayed_width), int(geometry.displayed_height)) if geometry else canvas
    active = (geometry.active_width, geometry.active_height) if geometry else canvas
    width, height = display
    rows = max(1, 65536 // width)

    def check():
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')

    def transform(rgb, index):
        check()
        if (rgb.shape != (height, width, 3)
                or not 0 <= index < len(prepared.inverse_matrices)):
            raise RenderError(LIMIT)
        # Keep the float64 transfer/gamut scratch bounded even for UHD.
        matrix = prepared.inverse_matrices[index]
        identity = np.array_equal(matrix, np.eye(3))
        if identity and display == active == canvas:
            # Preserve the original float64 transfer on untouched pictures.
            output = np.empty_like(rgb)
            for y in range(0, project.height, rows):
                check()
                output[y:y + rows] = apple_log_to_rec709(rgb[y:y + rows])
            return output
        linear = np.empty_like(rgb)
        for y in range(0, height, rows):
            check()
            linear[y:y + rows] = apple_log_to_linear(rgb[y:y + rows])
        # Resample the display raster in scene light. The analysis matrices
        # operate on the active grid, excluding any later letterbox bars.
        if active != display:
            linear = fit_linear(linear, *active, cancel_check=check)
        stable = linear if identity else resample_float_rgb(
            linear, matrix, border=clip.stabilization.border, cancel_check=check)
        if active != canvas:
            stable = centered_canvas(stable, *canvas)
        output = np.empty_like(stable)
        for y in range(0, project.height, rows):
            check()
            output[y:y + rows] = linear_bt2020_to_rec709(stable[y:y + rows])
        return output
    return transform


def preserve_fit_bars(rgb, *, active):
    """Creative lift or a LUT must not tint the padding outside the source."""
    h, w = rgb.shape[:2]
    aw, ah = active
    x, y = (w - aw) // 2, (h - ah) // 2
    # The grade may return its input or a read-only view. Keep it untouched.
    result = np.zeros_like(rgb)
    result[y:y + ah, x:x + aw] = rgb[y:y + ah, x:x + aw]
    return result


def publication_guard(project, *, frame_window=None):
    """Fence the separate preview-key and render passes against source edits."""
    from .color_picker_source import _source_identity
    from .render import RenderError
    ids = {c.media_id for c in project.clips if active_log(c) and
           (frame_window is None or c.start < frame_window[1] and c.end > frame_window[0])}
    paths = tuple(m.path for m in project.media if m.id in ids)

    def identities():
        try:
            return tuple(_source_identity(p) for p in paths)
        except (ValueError, OSError) as exc:
            raise RenderError(CHANGED) from exc

    before = identities()

    def check():
        if identities() != before:
            raise RenderError(CHANGED)
    return check
