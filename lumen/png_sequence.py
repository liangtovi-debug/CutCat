"""Opaque Rec.709 SDR stills, using the editor's grade/retime and transition bridges.

Movie overlay filters operate on subsampled YUV. Here a separate picture sink
keeps full-chroma RGB16 from the graded segments to the final PNG quantizer.
The filter graph cannot negotiate a hidden conversion. All files feeding it
are private, owned RGB or RGBA FFV1 caches, never the user's source directly.
"""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from itertools import groupby
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import threading
import time
import zlib

import numpy as np

from . import media_process as subprocess
from .audio_mix import ordered_clips
from .beauty import has_active_beauty
from .caption_render import caption_filters, CaptionRenderError
from .clip_composite import rgb_geometry_expressions
from .clip_mask import has_active_mask, has_active_spatial_key
from .clip_motion_render import motion_expression
from .clip_transform import transform_filters
from .color_media import active_picture_size, fitted_picture_filters
from .export_timing import frame_bounds
from .file_identity import same_file_state
from .highbit_effects import (ensure_highbit_effects, highbit_effect_filters,
                              highbit_effect_input_options, RGB16_EFFECTS)
from .media import ffmpeg_available, ffmpeg_binary, probe
from .overlay_render import render_overlay_segment, OverlayRenderError
from .png_publish import png_destination, png_required_bytes
from .render import (RenderEngine, RenderError, RenderCancelled, _cancel_check,
                     _lut_fingerprint, active_lut_paths)
from .render_command import render_command, _filter_filename
from .video_transition import plan_video_transitions
from .video_transition_render import prepare_video_transitions

_INVALID = 'PNG sequence frame data or count is invalid.'
_EFFECT = ('RGB PNG supports blur, vignette, negative, monochrome, saturation and sepia. '
           'Disable unsupported effects, masks, keys, interpolation or blend modes.')
_SPACE = 'Not enough space for the RGB render cache. Shorten the range or free space on the temporary disk.'
_SOURCE = 'A picture source or LUT changed during PNG export.'
_COLOR = 'PNG export requires supported SDR input or explicitly interpreted Apple Log 1. Convert other sources first.'
_FILTER = 'The RGB16 composite failed. Check the source frames and FFmpeg filter support.'
_RGB = 'format=gbrp16le'
_FULL = 'setparams=range=full:color_primaries=bt709:color_trc=bt709:colorspace=gbr'


def precise_rgb_filters(info, original):
    """Keep the movie decoder unchanged; avoid the approximate packed RGB8→RGB48 scaler."""
    if info.input_encoding == 'apple_log_bt2020':
        return original
    if (info.needs_tonemap or info.primaries_zscale != '709'
            or info.color_transfer not in ('bt709', 'unknown', 'unspecified', 'reserved',
                                            'iec61966-2-1', 'linear')):
        raise RenderError(_COLOR)
    # sRGB / linear inputs are interpreted by the grade itself. Do not also
    # request an implicit transfer conversion from zscale.
    if info.is_rgb and info.range == 'full':
        if info.pixel_format in ('rgb24', 'bgr24', 'bgr0', 'rgb0', '0bgr', '0rgb', 'gbrp'):
            return ['format=gbrp', 'zscale=min=gbr:m=gbr:rin=full:r=full:dither=none',
                    _RGB, 'format=rgb48le']
        if info.pixel_format not in ('gbrp16le', 'gbrp16be', 'rgb48le', 'rgb48be'):
            raise RenderError(_COLOR)
        return ['format=rgb48le']
    if not info.is_rgb:
        if not info.pixel_format.startswith(('yuv4', 'yuvj4', 'p01', 'p21', 'nv12')):
            raise RenderError(_COLOR)
        return [f'zscale=matrixin={info.matrix}:matrix=gbr:rangein={info.range}:range=full:dither=none',
                _RGB, 'format=rgb48le']
    return original


def _chunk(tag, data):
    return (struct.pack('>I', len(data)) + tag + data
            + struct.pack('>I', zlib.crc32(data, zlib.crc32(tag))))


def _png(planar, width, height, bits, check):
    """GBR planar little endian → RGB network byte order. Quantize once for RGB8."""
    if len(planar) != width * height * 6:
        raise RenderError(_INVALID)
    src = np.frombuffer(planar, '<u2').reshape(3, height, width)
    compressor = zlib.compressobj(3)
    payload = bytearray()
    for y in range(0, height, 64):
        check()
        rows = min(height - y, 64)
        # The leading zero in each scanline is PNG filter type None.
        packed = np.zeros((rows, 1 + width * 3 * (bits // 8)), np.uint8)
        rgb = packed[:, 1:].view('>u2' if bits == 16 else 'u1').reshape(rows, width, 3)
        for c, plane in enumerate((2, 0, 1)):
            codes = src[plane, y:y + rows]
            rgb[..., c] = codes if bits == 16 else (codes.astype(np.uint32) + 128) // 257
        payload.extend(compressor.compress(packed))
    payload.extend(compressor.flush())
    ihdr = struct.pack('>IIBBBBB', width, height, bits, 2, 0, 0, 0)
    return b''.join((b'\x89PNG\r\n\x1a\n', _chunk(b'IHDR', ihdr),
                     _chunk(b'cICP', bytes((1, 1, 0, 1))), _chunk(b'IDAT', payload),
                     _chunk(b'IEND', b'')))


class _PictureEngine(RenderEngine):
    def _graded_segment(self, *args, **kwargs):
        # Also applies to the two virtual handles created by prepare_video_transitions.
        return super()._graded_segment(*args, **kwargs, sequence_rgb=True)


def _view(project, first, stop):
    def active(c):
        return c.start < stop and c.end > first

    joins = [p for p in plan_video_transitions(project) if active(p)]
    handles = {c.id for p in joins for c in (p.left, p.right)}
    clips = [c for c in ordered_clips(project) if project.is_video_track(c.track)
             and (active(c) or c.id in handles)]
    # Preserve the original frame coordinates and source metadata. This view
    # selects dependencies only and is never saved or treated as a new edit.
    return replace(project, clips=clips,
                   captions=[c for c in project.captions if active(c)],
                   overlays=[o for o in project.overlays if o.enabled and active(o)],
                   effect_clips=[c for c in project.effect_clips if c.enabled and active(c)],
                   video_transitions=[p.transition for p in joins]), joins


def _validate(view, joins):
    compound_ids = {m.id for m in view.media if m.compound_id}
    if any(c.media_id in compound_ids for c in view.clips):
        raise RenderError('Expand compound clips before exporting an RGB PNG sequence.')
    if any(c.stabilization.enabled and c.stabilization.strength > 0 for c in view.clips):
        raise RenderError('Disable stabilization before exporting an RGB PNG sequence.')
    if any(has_active_beauty(c) for p in joins for c in (p.left, p.right)):
        raise RenderError('A video transition with tracked beauty cannot be rendered as an RGB PNG sequence.')
    for clip in view.clips:
        side = clip.composite.split_side
        if side:
            extent = view.width if side in ('left', 'right') else view.height
            if extent < 2 or extent % 2:
                raise RenderError('Split-screen PNG requires an even number of pixels along the split axis.')
        if (has_active_mask(clip) or has_active_spatial_key(clip) or clip.composite.blend_mode != 'normal'
                or clip.frame_interpolation != 'none'):
            raise RenderError(_EFFECT)
    for item in (*view.clips, *view.effect_clips):
        if any(e.enabled and e.amount and e.kind not in RGB16_EFFECTS for e in item.effects):
            raise RenderError(_EFFECT)


def _budget(directory, dest, view, joins, media, first, stop, bits):
    """Account for private RGB16 segments, transition handles, sticker alpha and staging."""
    count = stop - first
    n = sum(max(0, min(c.end, stop) - max(c.start, first if not has_active_beauty(c) else 0))
            for c in view.clips)
    n += 3 * sum(p.duration for p in joins)
    snapshots = {c.media_id for p in joins for c in (p.left, p.right)}
    size = sum(Path(media[i].path).expanduser().stat().st_size for i in snapshots)
    size += (n + (count if view.overlays else 0)) * (view.width * view.height * 10 + 8192)
    device = os.stat(directory).st_dev
    if device == os.stat(dest).st_dev:
        size += png_required_bytes(dest, count, view.width, view.height, bits)
    else:
        startup = sys.platform == 'darwin' and device == os.stat('/private/tmp').st_dev
        size += (8192 if startup else 256) * 1024**2
    if shutil.disk_usage(directory).free < size:
        raise RenderError(_SPACE)


def _identity(media, luts):
    return ({key: Path(m.path).expanduser().resolve(strict=True).stat() for key, m in media.items()},
            tuple(_lut_fingerprint(path) for path in luts))


def _ensure_unchanged(media, luts, snapshot):
    before, looks = snapshot
    after, now = _identity(media, luts)
    if looks != now or any(not same_file_state(before[key], after[key]) for key in before):
        raise RenderError(_SOURCE)


def _clock(view):
    return f'settb=expr={view.fps_den}/{view.fps_num},setpts=N'


class _Graph:
    """A frame-indexed RGB graph. Local animation clocks precede timeline placement."""

    def __init__(self, view, first, stop):
        self.view = view
        self.first = first
        self.stop = stop
        self.count = stop - first
        self.inputs = highbit_effect_input_options(view)
        self.video = 'canvas'
        self.lines = [f'color=c=black:s={view.width}x{view.height}:r={view.fps_num}/{view.fps_den},'
                      f'{_RGB},trim=end_frame={self.count},{_clock(view)},setsar=1,{_FULL}[canvas]']

    def source(self, path):
        index = self.inputs.count('-i')
        self.inputs += ['-protocol_whitelist', 'file,pipe', '-i', str(path)]
        return f'[{index}:V:0]'

    def mix(self, name, source, start, end, *, mask=None):
        first = start - self.first
        gate = f"enable='gte(n,{first})*lt(n,{end - self.first})'"
        # framesync may extrapolate the secondary stream before its first PTS.
        # Pad its clock from zero, *then* enable exactly the requested interval.
        pad = f'tpad=start={first}:start_mode=clone,' if first else ''
        self.lines.append(f'{source}{pad}{_clock(self.view)}[{name}rgb]')
        streams = f'[{self.video}][{name}rgb]'
        if mask:
            self.lines.append(f'{mask}{pad}{_clock(self.view)}[{name}mask]')
            op = f'[{name}mask]maskedmerge={gate}'
        else:
            op = f'blend=all_expr=B:{gate}'
        self.lines.append(f'{streams}{op}[{name}]')
        self.video = name

    def clip(self, name, clip, segment, start, end, skip, active_size):
        view, w, h = self.view, self.view.width, self.view.height
        parts = [f'trim=start_frame={skip}', _clock(view), _RGB, 'setsar=1', _FULL,
                 *highbit_effect_filters(clip.effects)]
        source = self.source(segment) + ','.join(parts) + ','
        if clip.composite.is_legacy() and not clip.motion_keyframes:
            filters = transform_filters(clip.transform, w, h)
            self.mix(name, source + (','.join(filters) + ',' if filters else ''), start, end)
            return
        planes, alpha = rgb_geometry_expressions(
            clip.composite, clip.transform, w, h, motion_keys=clip.motion_keyframes,
            motion_frame_offset=start - clip.start, active_size=active_size)
        self.lines.append(f'{source}split[{name}src][{name}a]')
        rgb = (f'[{name}src]pad={w + 1}:{h + 1}:0:0:color=black,geq='
               + ':'.join(planes) + f':interpolation=bilinear,crop={w}:{h}:0:0,')
        # An RGB16 plane per coverage channel preserves the full 0..65535
        # scale. There is no luminance/green-screen assumption for black pixels.
        mask = f'[{name}a]geq=' + ':'.join(f"{p}='{alpha}'" for p in 'rgb') + ','
        self.mix(name, rgb, start, end, mask=mask)

    def transition(self, name, item):
        plan = item.plan
        start, end = max(self.first, plan.start), min(self.stop, plan.end)
        source = self.source(item.path) + f'trim=start_frame={start-plan.start}:end_frame={end-plan.start},'
        self.mix(name, source, start, end)

    def adjustments(self, engine):
        for i, ec in enumerate(sorted(self.view.effect_clips, key=lambda c: (c.track, c.start))):
            effects = []
            if ec.grade and ec.grade.enabled:
                path = engine._bake_adjustment_grade_cube(ec.grade)
                effects.append(f'lut3d=file={_filter_filename(path)}:interp=trilinear')
            effects.extend(highbit_effect_filters(ec.effects))
            if not effects:
                continue
            start = ec.start - self.first
            gate = f"enable='gte(n,{start})*lt(n,{ec.end-self.first})'"
            expr = 'B'
            if ec.mix_keys:
                weight = motion_expression(ec.mix_keys, 'opacity').replace('N', f'(N-1-({start}))')
                expr = f'A+(B-A)*({weight})'
            self.lines.extend((f'[{self.video}]split[keep{i}][fx{i}]',
                               f'[fx{i}]' + ','.join(effects) + f',{_RGB}[adjust{i}]',
                               f"[keep{i}][adjust{i}]blend=all_expr='{expr}':{gate}[layer{i}]"))
            self.video = f'layer{i}'

    def stickers(self, segment):
        self.lines.append(self.source(segment) + 'split[art][coverage]')
        self.mix('stickers', '[art]mergeplanes=format=gbrp16le:map0p=0:map1p=1:map2p=2,',
                 self.first, self.stop,
                 mask='[coverage]mergeplanes=format=gbrp16le:map0p=3:map1p=3:map2p=3,')

    def command(self, engine, check):
        path = engine._cache_dir.name
        captions = caption_filters(self.view, path, check=check, frame_offset=self.first)
        self.lines.append(f'[{self.video}]' + ','.join([*captions, _RGB, _FULL]) + '[rgb]')
        prefix = [ffmpeg_binary(), '-nostdin', '-v', 'error', '-xerror', '-filter_complex_threads', '1',
                  '-noauto_conversion_filters']
        suffix = ['-map', '[rgb]', '-an', '-fps_mode', 'passthrough', '-threads:v', '1',
                  '-c:v', 'rawvideo', '-pix_fmt', 'gbrp16le', '-f', 'rawvideo', 'pipe:1']
        return render_command(prefix, self.inputs, ';'.join(self.lines), suffix, path, engine._cache_lock)


def _prepare(engine, project, view, joins, first, stop, media, cancel, check, progress):
    assets = engine._verify_overlay_sources(view, cancel)
    ensure_highbit_effects(view, engine.timeout, cancel, RenderError, RenderCancelled)
    verified = {}
    for key, m in media.items():
        check()
        verified[key] = replace(probe(m.path, input_encoding=m.input_encoding,
                                      **engine._probe_options(cancel, None)), id=key)
    replace(project, media=[verified.get(m.id, m) for m in project.media]).validate()
    transitions, snapshots = prepare_video_transitions(engine, view, True, cancel) if joins else ([], {})
    graph = _Graph(view, first, stop)
    for track, group in groupby(enumerate(view.clips), key=lambda pair: pair[1].track):
        for i, clip in group:
            check()
            start, end = max(first, clip.start), min(stop, clip.end)
            if start >= end:
                continue
            m = verified[clip.media_id]
            if clip.media_id in snapshots:
                m = replace(m, path=str(snapshots[clip.media_id]))
            # Stateful face tracking must warm up at the original clip start.
            offset = 0 if has_active_beauty(clip) else start - clip.start
            segment = engine._graded_segment(m, clip, view, cancel,
                                             frame_window=(offset, end - clip.start))
            active_size = None
            if clip.composite.split_side:
                active_size = active_picture_size(
                    m.path, ['format=rgb48le', *fitted_picture_filters(view.width, view.height)],
                    view.width, view.height, engine.timeout, cancel, RenderError, RenderCancelled)
            graph.clip(f'picture{i}', clip, segment, start, end, start - clip.start - offset, active_size)
            progress(.45 * (i + 1) / len(view.clips))
        # A transition replaces the opaque picture on that track, never higher tracks.
        for i, item in enumerate(transitions):
            if item.plan.track == track:
                graph.transition(f'join{i}', item)
    graph.adjustments(engine)
    if assets:
        segment = Path(engine._cache_dir.name) / 'stickers.mkv'
        options = dict(frame_window=(first, stop), rgb16=True)
        notify_overlay = lambda n: progress(.45 + n * .1)
        if engine.workspace is None:
            render_overlay_segment(view, assets, segment, engine.timeout, cancel, notify_overlay, **options)
        else:
            with engine._segment(segment, None, 'stickers') as (path, fd):
                render_overlay_segment(view, assets, path, engine.timeout, cancel, notify_overlay,
                                       output_fd=fd, **options)
        graph.stickers(segment)
    check()
    progress(.55)
    return graph.command(engine, check)


def _stream(command, width, height, bits, count, timeout, check, emit):
    with closing(_read_frames(command, width, height, count, timeout, check)) as frames:
        for frame, guard in frames:
            emit(_png(frame, width, height, bits, guard))


def _read_frames(command, width, height, count, timeout, check):
    """Bound memory to the current frame. Interrupt a blocked read on timeout or cancel."""
    deadline = time.monotonic() + timeout
    done = threading.Event()
    failures = []
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)

        def guard():
            check()
            if time.monotonic() >= deadline:
                raise RenderError('Render timed out.')
            if os.fstat(errors.fileno()).st_size > 65536:
                raise RenderError(_FILTER)

        def watch():
            while not done.wait(.05):
                try:
                    guard()
                except Exception as exc:
                    failures.append(exc)
                    if process.poll() is None:
                        process.kill()
                    return

        monitor = threading.Thread(target=watch, daemon=True)
        try:
            monitor.start()
            for _ in range(count):
                guard()
                frame = process.stdout.read(width * height * 6)
                guard()
                if len(frame) != width * height * 6:
                    raise RenderError(_FILTER)
                yield frame, guard
            if process.stdout.read(1):
                raise RenderError(_INVALID)
            if process.wait() or os.fstat(errors.fileno()).st_size:
                raise RenderError(_FILTER)
            guard()
        except BaseException as exc:
            if failures:
                raise failures[0] from exc
            check()
            raise
        finally:
            done.set()
            if monitor.ident is not None:
                monitor.join()
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()


def export_sequence(project, output_dir, prefix, frame_window, bit_depth, cancel, progress):
    check = _cancel_check(cancel)
    check()
    if type(bit_depth) is not int or bit_depth not in (8, 16):
        raise RenderError('Choose 8 or 16 bits per channel for PNG export.')
    project = deepcopy(project)
    try:
        project.validate()
        first, stop = frame_bounds(project, frame_window)
        if stop <= first:
            raise RenderError('The timeline is empty.')
        if project.width * project.height > 16_777_216 or max(project.width, project.height) > 7680:
            raise RenderError('RGB PNG supports canvases up to 16,777,216 pixels and 7680 pixels per side.')
        view, joins = _view(project, first, stop)
        _validate(view, joins)
        if not ffmpeg_available():
            raise RenderError('Check FFmpeg and ffprobe in Help → FFmpeg Environment & Guided Setup.')
        count = stop - first
        notify = progress if progress is not None else lambda value: None
        ids = {c.media_id for c in view.clips}
        media = {m.id: m for m in project.media if m.id in ids}
        luts = active_lut_paths(view)
        snapshot = _identity(media, luts)
        with png_destination(output_dir, prefix, count, project.width, project.height, bit_depth,
                             cancel, lambda value: notify(.55 + value * .45)) as (dest, emit):
            engine = _PictureEngine()
            try:
                _budget(engine._cache_dir.name, dest, view, joins, media, first, stop, bit_depth)
                command = _prepare(engine, project, view, joins, first, stop, media, cancel, check, notify)
                _stream(command, project.width, project.height, bit_depth, count, engine.timeout, check, emit)
                engine._check_cache(contents=True)
                _ensure_unchanged(media, luts, snapshot)
                engine._verify_overlay_sources(view, cancel)
                check()
            finally:
                engine.close()
        return dest, count
    except (ValueError, OSError, CaptionRenderError, OverlayRenderError) as exc:
        check()
        raise RenderError(str(exc)) from exc
