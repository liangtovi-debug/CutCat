"""One FFmpeg timeline compiler for playback, still previews, and delivery."""
from __future__ import annotations
from .audio_components import clip_emits_source_audio
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from functools import partial
import errno
import hashlib
import json
import logging
import math
import os
import platform
from pathlib import Path
from . import media_process as subprocess
import sys
import tempfile
import threading
import time
import numpy as np
from . import log_stabilization as log_stab, render_work
from .work_cache import WorkCacheError
from .media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from .render_command import render_command

_LOGGER = logging.getLogger(__name__)


def _remove_render_temporary(path, role):
    target = Path(path)
    last_exc = None
    # On Windows, killed/exited FFmpeg processes can keep file handles open for
    # ~20–200ms after wait(); retry briefly so canceled/failed exports leave no temp files.
    for attempt in range(75):
        try:
            target.unlink(missing_ok=True)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.04)
        except OSError as exc:
            last_exc = exc
            break
    if last_exc is not None:
        # Secondary cleanup must not turn a published movie into an error
        # or hide an earlier render failure. Do not log the user's path.
        _LOGGER.warning('Could not remove export %s file (%s).', role, type(last_exc).__name__)


class RenderError(RuntimeError):
    pass

class RenderCancelled(RenderError):
    pass


def verify_generated_sources(project, cancel=None):
    """Check original audio identity, including when returning a cached preview."""
    used = {clip.media_id for clip in project.clips}
    digests = {}
    for media in project.media:
        provenance = media.sound_provenance or media.speech_provenance
        if media.id not in used or provenance is None:
            continue
        if media.sound_provenance is not None:
            from .sound_library import verify_sound_file
            try:
                verify_sound_file(media.path, provenance.output_sha256,
                                  provenance.sample_rate, provenance.sample_count, cancel)
            except InterruptedError as exc:
                raise RenderCancelled('Render cancelled.') from exc
            except (ValueError, OSError) as exc:
                raise RenderError(str(exc)) from exc
            continue
        try:
            source = Path(media.path).expanduser().resolve(strict=True)
            if source not in digests:
                digest = hashlib.sha256()
                with source.open('rb') as stream:
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise RenderCancelled('Render cancelled.')
                        block = stream.read(1024 * 1024)
                        if not block:
                            break
                        digest.update(block)
                digests[source] = digest.hexdigest()
        except OSError as exc:
            raise RenderError(f'Cannot verify sound source: {media.name}' if media.sound_provenance else f'Cannot verify generated speech source: {media.name}') from exc
        if digests[source] != provenance.output_sha256.lower():
            if media.sound_provenance is not None:
                raise RenderError(f'Sound source has changed: {media.name}. Restore the original WAV or import it again.')
            raise RenderError(f'Generated speech source has changed: {media.name}. '
                              'Restore the original audio or generate speech again.')


def _preflight_mac_export(directory):
    # Use the same operation as final publication, without reserving or
    # touching the user's filename. Creating the real output is still atomic.
    with tempfile.TemporaryDirectory(prefix='.cutcat-export-check-', dir=directory) as check:
        staged = Path(check) / 'staged'
        staged.touch()
        try:
            os.link(staged, Path(check) / 'published')
        except OSError as exc:
            if exc.errno in {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
                raise RenderError('This drive does not support safe video export. Choose an APFS drive or another location.') from exc
            raise


class ExportCancellation(threading.Event):
    """Order a cancel request against the start of final file publication."""

    def __init__(self):
        super().__init__()
        self._publication_lock = threading.Lock()
        self._publishing = False

    def set(self):
        with self._publication_lock:
            if not self._publishing:
                super().set()

    def begin_publication(self):
        # No filesystem I/O while holding this lock; the UI stays responsive
        # even if a destination volume is slow. A failed publication is
        # still a failure, not a canceled job.
        with self._publication_lock:
            if self.is_set():
                raise RenderCancelled('Render cancelled.')
            self._publishing = True


def _cancel_check(cancel):
    def check():
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')
    return check

def _n(value):
    value = float(value)
    if not math.isfinite(value):
        raise RenderError('Non-finite timeline or grade value.')
    return format(value, '.12g')


def _aac_output_clock(project, frame_window, duration, *, delivery_rate=None):
    # MP4/MOV edit lists use movie ticks. Milliseconds can discard valid
    # AAC tail samples even at integer rates (e.g. 16 frames at 24 fps).
    # 48 kHz alone rounds the video edit list at 29.97/59.94 fps.
    # Use the smallest clock covering each frame and PCM sample. Limit
    # the change to standard clocks, keeping legacy custom rates bounded.
    rate = project.fps if delivery_rate is None else delivery_rate
    timescale = (math.lcm(48000, rate.numerator)
                 if rate in (Fraction(30000, 1001), Fraction(60000, 1001)) else 48000)
    clock = ['-movie_timescale', str(timescale)]
    if duration is None:
        return clock
    # The graph trims PCM at absolute project sample boundaries. The global
    # stop must cover both streams: rounding just the local video duration
    # can cut one more sample, e.g. [4, 6) at 30000/1001 spans 3204, not 3203.
    from .export_timing import audio_bounds
    first, end = audio_bounds(project, frame_window)
    return ['-t', _n(max(duration, (end - first) / 48000)), *clock]


def _composite_filter_threads(project):
    """Bound only the verified animated graph; complex/legacy paths stay scalar.

    This is a per-render value, never mutable engine state. Effects and extra
    layers retain their established filter scheduling until independently
    verified. Decoder/encoder threading is deliberately unchanged.
    """
    clips = [clip for clip in project.clips if project.is_video_track(clip.track)]
    if (not any(clip.motion_keyframes for clip in clips)
            or project.captions or project.overlays or getattr(project, 'video_transitions', [])
            or any(clip.effects or clip.grade.qualifier.window_keyframes for clip in clips)):
        return 1
    available = os.cpu_count() or 1
    return 4 if available >= 4 else 2 if available >= 2 else 1


def _active_grade_lut(grade):
    return bool(grade.enabled and grade.lut_path and grade.lut_strength > 0)


def active_lut_paths(project, *, frame_window=None) -> tuple[str, ...]:
    """List active look dependencies without touching the filesystem.

    A referenced compound is materialized in full even for a bounded parent
    render. Ignore library-only compounds and disabled or zero-strength looks.
    """
    from .effect_track import MAX_COMPOUND_DEPTH
    from .lut_contract import active_layer_lut
    from .model import Project

    paths = {}

    def visit(timeline, window, depth):
        def participates(item):
            return window is None or (item.start < window[1] and item.end > window[0])

        nested = {m.id: m.compound_id for m in timeline.media if m.compound_id}
        visited = set()
        for clip in timeline.clips:
            if not participates(clip):
                continue
            if timeline.is_video_track(clip.track) and _active_grade_lut(clip.grade):
                paths[clip.grade.lut_path] = None
            cid = nested.get(clip.media_id)
            if cid and cid not in visited:
                if depth >= MAX_COMPOUND_DEPTH:
                    raise RenderError('Compound clip nesting depth limit reached.')
                spec = timeline.compound_by_id(cid)
                if spec is None:
                    raise RenderError('Compound clip definition is missing.')
                visited.add(cid)
                visit(Project.from_dict(spec.sub_project), None, depth + 1)
        for layer in timeline.effect_clips:
            if participates(layer) and active_layer_lut(layer):
                paths[layer.grade.lut_path] = None

    visit(project, frame_window, 0)
    return tuple(paths)


def _lut_fingerprint(path):
    """Validate exactly the bytes being hashed, including on a warm cache hit."""
    from .color import _load_cube, cube_snapshot, require_look
    try:
        path, stat, payload = cube_snapshot(path)
        require_look(_load_cube(payload))
    except (OSError, RuntimeError) as exc:
        raise RenderError('Cannot read creative LUT file.') from exc
    except ValueError as exc:
        raise RenderError(str(exc)) from exc
    return (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, hashlib.sha256(payload).hexdigest())


class RenderEngine:
    def __init__(self, timeout=3600, *, workspace=None):
        self.timeout = timeout
        self.workspace = render_work.current() if workspace is None else workspace
        self._cache_dir = render_work.temporary('lumen-preview-', render_work.engine_entry,
                                                root=self.workspace)
        self._preview_files = {}
        self._closed = False
        self._segments = {}
        self._cache_lock = threading.RLock()

    def _check_cache(self, *, contents=False):
        if self.workspace is not None:
            render_work.check(self._cache_dir, contents=contents)

    def _cached_segment(self, target):
        if self.workspace is None:
            return target.exists()
        self._cache_dir.check()
        if not os.path.lexists(target) and target not in self._segments:
            return False
        try:
            if render_work.identity(target.lstat()) != self._segments[target]:
                raise WorkCacheError('changed')
        except (KeyError, OSError) as error:
            self._cache_dir.abandon()
            raise WorkCacheError('changed') from error
        return True

    @contextmanager
    def _segment(self, target, temporary, role):
        # In the private session a segment becomes reusable only after a
        # successful writer exit. Avoid a replace() race on removable media.
        if self.workspace is not None:
            with render_work.PrivateVideo(self._cache_dir, target) as private:
                yield target, private.fd
                stamp = private.finish()
            self._segments[target] = stamp
        else:
            try:
                yield temporary, None
                temporary.replace(target)
            finally:
                _remove_render_temporary(temporary, role)

    def _check_preview(self, path):
        try:
            if render_work.identity(path.lstat()) != self._preview_files[path]:
                raise WorkCacheError('changed')
        except (KeyError, OSError) as error:
            self._cache_dir.abandon()
            raise WorkCacheError('changed') from error

    def close(self):
        if self.workspace is not None:
            if self._closed:
                return
            self._closed = True
            if self._cache_dir.closed:
                return
            try:
                self._cache_dir.check(contents=True)
                for path in Path(self._cache_dir.name).iterdir():
                    if path.name.startswith('._'):
                        continue
                    if path.suffix == '.mp4':
                        self._check_preview(path)
                    elif path.suffix in ('.mkv', '.cube'):
                        self._cached_segment(path)
                for path in self._preview_files:
                    if path.parent == Path(self._cache_dir.name):
                        self._check_preview(path)
            except OSError:
                self._cache_dir.abandon()
                raise
            self._preview_files.clear()
        for attempt in range(25):
            try:
                self._cache_dir.cleanup()
                return
            except PermissionError:
                if attempt == 24:
                    raise
                time.sleep(0.04)

    def _probe_options(self, cancel, frame_window):
        if frame_window is not None and hasattr(self, '_range_run_process'):
            return {'run_process': self._range_run_process}
        if cancel is not None:
            return {'run_process': partial(subprocess.run_cancellable, check_cancel=_cancel_check(cancel))}
        return {}

    def _graded_segment(self, media, clip, project, cancel, prepared_stabilization=None, *, exact_video_frames=False,
                        frame_window=None, sequence_rgb=False):
        from .color_media import fitted_picture_filters, grade_segment, source_rgb_filters, read_source_color
        from .color_source import validate_input_assignment
        from .restoration import RESTORATION_ALGORITHM
        restoration_active = (clip.restoration.enabled and any((clip.restoration.deblock,
                              clip.restoration.denoise, clip.restoration.sharpen)))
        if clip.grade.input_encoding == 'apple_log_bt2020' or media.input_encoding == 'apple_log_bt2020':
            try:
                validate_input_assignment(media, clip.grade.input_encoding)
            except ValueError as exc:
                raise RenderError(str(exc)) from exc
        source = Path(media.path).expanduser().resolve(strict=True)
        stat = source.stat()
        stabilization = prepared_stabilization
        log_active = log_stab.active_log(clip)
        if clip.stabilization.enabled and clip.stabilization.strength > 0:
            if stabilization is None:
                from .stabilization_render import prepare_stabilization
                stabilization = prepare_stabilization(self, source, clip, project, cancel,
                    window_frames=frame_window[1] - frame_window[0] if frame_window is not None else None)
            if log_active and not stabilization.report['algorithm'].endswith('+' + log_stab.ALGORITHM):
                raise RenderError(log_stab.LIMIT)
            source = stabilization.source
        probe_options = self._probe_options(cancel, frame_window)
        if clip.grade.input_encoding == 'apple_log_bt2020':
            probe_options['input_encoding'] = clip.grade.input_encoding
        color_info = read_source_color(source, self.timeout, RenderError, **probe_options)
        if log_active:
            geometry = stabilization.geometry
            try:
                active = log_stab.active_size(media, project)
            except ValueError as exc:
                raise RenderError(str(exc)) from exc
            if (color_info.log_turn != geometry.rotation
                    or (geometry.displayed_width, geometry.displayed_height) != (media.width, media.height)
                    or (geometry.active_width, geometry.active_height) != active):
                raise RenderError(log_stab.LIMIT)
        try:
            validate_input_assignment(color_info, clip.grade.input_encoding)
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        fingerprint = [str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                       clip.timing.to_dict(), clip.duration, project.fps_num, project.fps_den, project.width, project.height,
                       asdict(clip.grade), asdict(color_info), 'sdr-input-retime-window-planar-fit-v3',
                       RESTORATION_ALGORITHM, asdict(clip.restoration)]
        if sequence_rgb:
            fingerprint.append('native-rgb-sequence-v1')
        if exact_video_frames:
            from .color_media import decoder_identity
            fingerprint.append(('strict-transition-decoded-frame-index-v1',
                                decoder_identity(cancel, RenderError, RenderCancelled)))
        first, end = frame_window if frame_window is not None else (0, clip.duration)
        if frame_window is not None:
            if (type(first) is not int or type(end) is not int
                    or not 0 <= first < end <= clip.duration
                    or exact_video_frames or (stabilization is not None and not log_active)):
                raise RenderError('Unsupported bounded grade frame window.')
            fingerprint.append(('bounded-original-local-clock-v3', first, end))
        restoration_decoder = None
        if restoration_active:
            from .color_media import decoder_identity
            restoration_decoder = decoder_identity(cancel, RenderError, RenderCancelled)
            fingerprint.append(restoration_decoder)
        if stabilization is not None:
            fingerprint.append(stabilization.fingerprint)
        if _active_grade_lut(clip.grade):
            fingerprint += list(_lut_fingerprint(clip.grade.lut_path))
        from .beauty import BEAUTY_ALGORITHM, apply_beauty_rgb, has_active_beauty
        beauty_active = has_active_beauty(clip)
        from .cinema_optics import apply_cinema_optics_rgb, CinemaOpticsSettings
        optics_spec = getattr(clip, 'optics', None)
        optics_spatial = isinstance(optics_spec, CinemaOpticsSettings) and optics_spec.has_spatial_effect()
        from .live_fx_stack import LiveFxStack, apply_live_fx_stack_rgb
        live_fx_spec = getattr(clip, 'live_fx_stack', None)
        live_fx_active = isinstance(live_fx_spec, LiveFxStack) and live_fx_spec.has_active_nodes()
        from .clip_creative_configs import (
            CanvasBackgroundConfig, ClipAnimationConfig,
            render_canvas_background_rgb, apply_clip_animation_rgb,
        )
        cbg_spec = getattr(project, 'canvas_background', None)
        cbg_active = isinstance(cbg_spec, CanvasBackgroundConfig) and not cbg_spec.is_default()
        anim_spec = getattr(clip, 'clip_animation', None)
        anim_active = isinstance(anim_spec, ClipAnimationConfig) and not anim_spec.is_default()
        curve_speed_pts = tuple(getattr(clip, 'curve_speed_points', ()) or ())
        is_reversed = bool(getattr(clip, 'reversed', False))
        from .foreground_matting import cutout_spans
        cutouts = cutout_spans(project, clip)
        if beauty_active:
            fingerprint.append((BEAUTY_ALGORITHM, clip.beauty.to_dict()))
        if optics_spatial:
            fingerprint.append(('cinema-optics-v1', optics_spec.to_dict()))
        if live_fx_active:
            fingerprint.append(('live-fx-stack-v1', live_fx_spec.to_dict()))
        if cbg_active:
            fingerprint.append(('canvas-bg-v1', cbg_spec.to_dict(), media.width, media.height))
        if anim_active:
            fingerprint.append(('clip-anim-v1', anim_spec.to_dict()))
        if curve_speed_pts:
            fingerprint.append(('curve-speed-rust-v1', list(curve_speed_pts)))
        if is_reversed:
            fingerprint.append(('clip-reversed-v1', True))
        if cutouts:
            from .foreground_matting import model_path
            model = model_path()
            fingerprint.append(('modnet-straight-alpha-v2', cutouts, str(model),
                                model.stat().st_mtime_ns if model else None))
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        target = Path(self._cache_dir.name) / (digest + '.mkv')
        with self._cache_lock:
            if not self._cached_segment(target):
                # Keep an interrupted encoder output outside the playable
                # ``*.mkv`` namespace. Windows may hold the path briefly after
                # FFmpeg exits, so the cleanup retry remains best effort.
                temporary = target.with_suffix('.rendering')
                fps = project.fps_num / project.fps_den
                rate = f'{project.fps_num}/{project.fps_den}'
                mapping = clip.timing
                legacy = (stabilization is None and mapping.speed == 1 and mapping.source_in.denominator == 1
                          and mapping.source_out - mapping.source_in == clip.duration
                          and not curve_speed_pts and not is_reversed)
                sample_indices = None
                bridge_options = {'preserve_decoded_frames': True} if exact_video_frames else {}
                if exact_video_frames and legacy:
                    temporal = [f'trim=start_frame={int(mapping.source_in)}:end_frame={int(mapping.source_out)}',
                                f'settb=expr={project.fps_den}/{project.fps_num}', 'setpts=N']
                elif exact_video_frames:
                    # CFR transition sources are proven by decoded frame index.
                    # Trim to the needed span, then repeat/skip input pictures
                    # on the original rational grid, never a rounded seek.
                    origin = math.floor(mapping.source_in)
                    last = math.floor(mapping.source_in + (end - 1) * mapping.speed)
                    temporal = [f'trim=start_frame={origin}:end_frame={last + 1}',
                                f'settb=expr={project.fps_den}/{project.fps_num}', 'setpts=N']
                    sample_indices = (math.floor(mapping.source_in + k * mapping.speed) - origin
                                      for k in range(end))
                elif legacy:
                    start_sec = clip.source_in / fps
                    if start_sec >= 5.0:
                        # Seek to the full movie's origin even for range previews.
                        # Seeking directly to the window restarts fps conversion
                        # on a different source tick (e.g. 60 -> 24 or VFR).
                        # Trim *after* resampling. Only the requested pictures
                        # enter the RGB grade/cache; preview history is bounded
                        # separately by validate_range and its deadline.
                        bridge_options['input_seek_seconds'] = start_sec
                        bridge_options['input_duration_seconds'] = clip.duration / fps + 1.0
                        temporal = ['setpts=PTS-STARTPTS', f'trim=duration={_n(clip.duration / fps)}',
                                    'setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0']
                        if frame_window is not None:
                            temporal += [f'trim=start_frame={first}:end_frame={end}', 'setpts=PTS-STARTPTS']
                    else:
                        temporal = ['setpts=PTS-STARTPTS',
                                    f'trim=start={_n(start_sec)}:duration={_n(clip.duration / fps)}',
                                    'setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0']
                        if frame_window is not None:
                            temporal += [f'trim=start_frame={first}:end_frame={end}', 'setpts=PTS-STARTPTS']
                elif curve_speed_pts and len(curve_speed_pts) >= 2:
                    from .rust_core import rust_curve_speed_map_times
                    src_in_f = float(mapping.source_in)
                    src_out_f = float(mapping.source_out)
                    src_span_f = max(1.0, src_out_f - src_in_f)
                    q_times = np.arange(first, end, dtype=np.float64) / fps
                    _, src_sec_arr, _ = rust_curve_speed_map_times(curve_speed_pts, src_span_f / fps, q_times)
                    raw_idx = [
                        max(0, int(math.floor(src_in_f + min(src_span_f - 1e-4, float(s) * fps))))
                        for s in src_sec_arr
                    ]
                    if is_reversed:
                        hi_src = max(1, int(math.ceil(src_out_f)))
                        temporal = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                                    f'trim=end_frame={hi_src}', 'reverse', 'setpts=PTS-STARTPTS']
                        sample_indices = (max(0, hi_src - 1 - i) for i in raw_idx)
                    else:
                        last = max(raw_idx, default=0)
                        temporal = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                                    f'trim=end_frame={last + 1}']
                        sample_indices = iter(raw_idx)
                elif is_reversed:
                    origin = max(0, int(math.floor(mapping.source_in)))
                    last = max(origin + 1, int(math.ceil(mapping.source_out)))
                    temporal = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                                f'trim=start_frame={origin}:end_frame={last}', 'reverse', 'setpts=PTS-STARTPTS']
                    if frame_window is not None or mapping.speed != 1:
                        rev_len = max(1, last - origin)
                        sample_indices = (min(rev_len - 1, int(math.floor(k * float(mapping.speed))))
                                          for k in range(first, end))
                else:
                    # Normalize once from the source origin, then sample exact
                    # floor(O+kR). Decode bounded streaming context, no full clip
                    # array, no timestamp-phase reset at fractional trim/split.
                    last = (mapping.source_in + (end - 1) * mapping.speed).__floor__()
                    sample_indices = ((mapping.source_in + k * mapping.speed).__floor__()
                                      for k in range(first, end))
                    temporal = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                                f'trim=end_frame={last + 1}']
                rgb = source_rgb_filters(source, self.timeout, RenderError, color_info)
                if sequence_rgb:
                    from .png_sequence import precise_rgb_filters
                    rgb = precise_rgb_filters(color_info, rgb)
                    bridge_options['preserve_decoded_frames'] = True
                    bridge_options['expected_frames'] = end - first
                spatial = [*rgb,
                           *fitted_picture_filters(project.width, project.height, color_info)]
                filters = [*temporal, *spatial,
                           f'pad={project.width}:{project.height}:(ow-iw)/2:(oh-ih)/2:color=black', 'setsar=1']
                if frame_window is not None:
                    # The fps filter already sampled the project clock. After
                    # the window trim, rawvideo can default to 25 fps and
                    # duplicate/drop pictures before the RGB16 grade bridge.
                    bridge_options['bounded_preview'] = True
                    bridge_options['preserve_decoded_frames'] = True
                if first:
                    bridge_options['output_frame_offset'] = first
                grade = clip.grade
                if log_active:
                    # A quarter-turn is a permutation on decoded RGB16.
                    # Fit, warp and padding only operate on linear light.
                    filters = [*temporal, *rgb, 'setsar=1']
                    bridge_options.update(
                        decode_size=(media.width, media.height),
                        preserve_decoded_frames=True,
                        pre_grade_transform=log_stab.linear_picture_transform(
                            stabilization, project, clip, cancel))
                    if active != (project.width, project.height):
                        bridge_options['post_grade_transform'] = partial(
                            log_stab.preserve_fit_bars, active=active)
                    # The linear picture transform already rendered SDR. Only
                    # the local creative evaluator takes this Rec.709 copy.
                    grade = replace(grade, input_encoding='rec709')
                elif stabilization is not None:
                    from .stabilization_render import float_picture_transform
                    geometry = stabilization.geometry
                    filters = [*temporal,
                               *rgb,
                               f'scale={geometry.active_width}:{geometry.active_height}',
                               'format=rgb48le', 'setsar=1']
                    bridge_options = {
                        'decode_size': (geometry.active_width, geometry.active_height),
                        'pre_grade_transform': float_picture_transform(
                            stabilization, project.width, project.height, cancel),
                    }
                if restoration_active:
                    from .color_media import active_picture_size, normalized_restoration
                    if stabilization is not None:
                        active_size = (geometry.active_width, geometry.active_height)
                    else:
                        # Probe the actual existing FFmpeg chain once per source
                        # identity/canvas. Never infer padding from black pixels,
                        # metadata-only aspect guesses, or stabilization proxies.
                        sizes = getattr(self, '_active_picture_sizes', None)
                        if sizes is None:
                            sizes = self._active_picture_sizes = {}
                        geometry_key = (str(source), stat.st_size, stat.st_mtime_ns,
                                        stat.st_ctime_ns, tuple(spatial), restoration_decoder)
                        active_size = sizes.get(geometry_key)
                        if active_size is None:
                            active_size = active_picture_size(
                                source, spatial, project.width, project.height,
                                self.timeout, cancel, RenderError, RenderCancelled)
                            if len(sizes) >= 64:
                                sizes.pop(next(iter(sizes)))
                            sizes[geometry_key] = active_size
                    bridge_options['normalized_transform'] = normalized_restoration(
                        clip.restoration, active_size, project.width, project.height,
                        cancel, RenderCancelled)
                if beauty_active:
                    from .face_detect import FaceTrackSmoother
                    beauty_spec = deepcopy(clip.beauty)
                    beauty_tracker = FaceTrackSmoother(alpha=0.60, hold_frames=3)
                    bridge_options['post_grade_transform'] = partial(
                        apply_beauty_rgb, settings=beauty_spec, tracker=beauty_tracker)
                if optics_spatial:
                    prev_post = bridge_options.get('post_grade_transform')
                    opt_copy = deepcopy(optics_spec)
                    def _with_optics(frame_rgb, _prev=prev_post, _opt=opt_copy):
                        res = _prev(frame_rgb) if _prev is not None else frame_rgb
                        return apply_cinema_optics_rgb(res, _opt)
                    bridge_options['post_grade_transform'] = _with_optics
                if live_fx_active:
                    prev_post2 = bridge_options.get('post_grade_transform')
                    fx_copy = deepcopy(live_fx_spec)
                    fx_fps = float(project.fps_num / max(1, project.fps_den))
                    fx_tot = max(1, int(clip.duration))
                    fx_counter = [0]
                    def _with_live_fx(frame_rgb, _prev=prev_post2, _stk=fx_copy, _fps=fx_fps, _tot=fx_tot, _cnt=fx_counter):
                        import numpy as _np
                        res = _prev(frame_rgb) if _prev is not None else frame_rgb
                        idx = _cnt[0]
                        _cnt[0] = idx + 1
                        if res.dtype != _np.uint8:
                            u8 = _np.clip(_np.rint(res * _np.float32(255.0)), 0.0, 255.0).astype(_np.uint8)
                            out_u8 = apply_live_fx_stack_rgb(u8, _stk, frame_idx=idx, fps=_fps, total_frames=_tot)
                            return out_u8.astype(_np.float32) * _np.float32(1.0 / 255.0)
                        return apply_live_fx_stack_rgb(res, _stk, frame_idx=idx, fps=_fps, total_frames=_tot)
                    bridge_options['post_grade_transform'] = _with_live_fx
                if cbg_active or anim_active:
                    prev_post3 = bridge_options.get('post_grade_transform')
                    _cbg = cbg_spec if cbg_active else None
                    _anim = anim_spec if anim_active else None
                    _fps_ca = float(project.fps_num / max(1, project.fps_den))
                    _tot_ca = max(1, int(clip.duration))
                    _mw = max(1, int(media.width or project.width))
                    _mh = max(1, int(media.height or project.height))
                    _pw, _ph = int(project.width), int(project.height)
                    _fit_scale = min(_pw / _mw, _ph / _mh)
                    _fw = max(2, min(_pw, int(round(_mw * _fit_scale))))
                    _fh = max(2, min(_ph, int(round(_mh * _fit_scale))))
                    _ox = max(0, (_pw - _fw) // 2)
                    _oy = max(0, (_ph - _fh) // 2)
                    _ca_cnt = [int(first)]

                    def _with_canvas_and_anim(
                        frame_rgb,
                        _prev=prev_post3, _bg_cfg=_cbg, _an_cfg=_anim,
                        _f_fps=_fps_ca, _f_tot=_tot_ca, _cnt=_ca_cnt,
                        _ox=_ox, _oy=_oy, _fw=_fw, _fh=_fh, _pw=_pw, _ph=_ph,
                    ):
                        import numpy as _np
                        res = _prev(frame_rgb) if _prev is not None else frame_rgb
                        idx = _cnt[0]
                        _cnt[0] = idx + 1
                        was_float = res.dtype != _np.uint8
                        u8 = _np.clip(_np.rint(res * _np.float32(255.0)), 0.0, 255.0).astype(_np.uint8) if was_float else res
                        bg_img = None
                        if _bg_cfg is not None:
                            active_pic = u8[_oy:_oy + _fh, _ox:_ox + _fw]
                            bg_img = render_canvas_background_rgb(active_pic, _pw, _ph, _bg_cfg)
                            merged = bg_img.copy()
                            merged[_oy:_oy + _fh, _ox:_ox + _fw] = active_pic
                            u8 = merged
                        if _an_cfg is not None:
                            u8 = apply_clip_animation_rgb(
                                u8, _an_cfg,
                                local_frame=idx, total_frames=_f_tot, fps=_f_fps,
                                backdrop_rgb_u8=bg_img,
                            )
                        return (u8.astype(_np.float32) * _np.float32(1.0 / 255.0)) if was_float else u8

                    bridge_options['post_grade_transform'] = _with_canvas_and_anim
                if cutouts:
                    from .foreground_matting import portrait_alpha_transform
                    bridge_options['alpha_transform'] = portrait_alpha_transform(cutouts, cancel)
                with self._segment(target, temporary, 'graded segment') as (temporary, descriptor):
                    if descriptor is not None:
                        bridge_options['output_fd'] = descriptor
                    grade_segment(source, temporary, grade, project.width, project.height,
                                  filters, rate, self.timeout, cancel, RenderError, RenderCancelled,
                                  sample_indices=sample_indices, **bridge_options)
                    if exact_video_frames:
                        from .video_transition_sources import decoded_frame_count
                        if decoded_frame_count(temporary, project.fps, timeout=self.timeout, cancel=cancel) != clip.duration:
                            raise RenderError('Video transition output has an unexpected frame count.')
        return target

    def _verify_overlay_sources(self, project, cancel=None):
        """Hash the manifest and every PNG, including before cached playback."""
        overlays = [o for o in getattr(project, 'overlays', []) if o.enabled]
        if not overlays:
            return {}
        from .sticker_assets import verify_sticker
        from .overlay_render import validate_canvas, OverlayRenderError
        try:
            validate_canvas(project)
        except OverlayRenderError as exc:
            raise RenderError(str(exc)) from exc
        verified, assets = {}, {}
        for overlay in overlays:
            if cancel is not None and cancel.is_set():
                raise RenderCancelled('Render cancelled.')
            identity = (overlay.asset_path, overlay.asset_sha256.lower())
            try:
                if identity not in verified:
                    verified[identity] = verify_sticker(overlay.asset_path, overlay.asset_sha256, cancel=cancel)
                assets[overlay.id] = verified[identity]
            except Exception as exc:
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled('Render cancelled.') from exc
                raise RenderError(f'Cannot verify sticker asset: {exc}') from exc
        return assets

    def _overlay_segment(self, project, assets, cancel=None, progress=None, *, frame_window=None, high_bit=False):
        from .overlay_render import render_overlay_segment, OverlayRenderError, OverlayRenderCancelled
        fingerprint = {
            'compositor_version': 2 if high_bit else 1,
            'width': project.width, 'height': project.height,
            'fps_num': project.fps_num, 'fps_den': project.fps_den,
            'duration_frames': project.duration_frames,
            'overlays': [asdict(overlay) for overlay in project.overlays],
        }
        if frame_window is not None:
            fingerprint['frame_window'] = frame_window
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        target = Path(self._cache_dir.name) / ('stickers-' + digest + '.mkv')
        with self._cache_lock:
            if not self._cached_segment(target):
                temporary = None
                if self.workspace is None:
                    fd, name = tempfile.mkstemp(prefix='stickers-', suffix='.partial.mkv', dir=self._cache_dir.name)
                    os.close(fd)
                    temporary = Path(name)
                try:
                    options = {'frame_window': frame_window} if frame_window is not None else {}
                    if high_bit:
                        options['high_bit'] = True
                    with self._segment(target, temporary, 'stickers') as (path, descriptor):
                        if descriptor is not None:
                            options['output_fd'] = descriptor
                        render_overlay_segment(project, assets, path, self.timeout, cancel, progress, **options)
                        self._verify_overlay_sources(project, cancel)
                except OverlayRenderCancelled as exc:
                    raise RenderCancelled(str(exc)) from exc
                except OverlayRenderError as exc:
                    raise RenderError(str(exc)) from exc
        return target

    _verify_generated_sources = staticmethod(verify_generated_sources)

    def _compound_media_fingerprint(self, project, compound_id: str, seen=None) -> list:
        from .model import Project
        seen = set() if seen is None else seen
        if compound_id in seen:
            return []
        seen.add(compound_id)
        spec = project.compound_by_id(compound_id)
        if spec is None:
            return []
        sub = Project.from_dict(spec.sub_project)
        if any(log_stab.active_log(c) for c in sub.clips):
            raise RenderError(log_stab.LIMIT)
        out = []
        for sm in sub.media:
            if getattr(sm, 'compound_id', ''):
                out.extend(self._compound_media_fingerprint(sub, sm.compound_id, seen))
            else:
                sp = Path(sm.path)
                st = sp.stat()
                out.append((str(sp.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        return out

    def _materialize_compound(self, project, compound_id: str, cancel=None, *, _depth: int = 0) -> Path:
        """Render a nested Compound Clip sub-project once into the lossless cache."""
        from .effect_track import MAX_COMPOUND_DEPTH
        from .model import Project
        check_cancel = _cancel_check(cancel)
        check_cancel()
        if _depth >= MAX_COMPOUND_DEPTH:
            raise RenderError('Compound clip nesting depth limit reached.')
        spec = project.compound_by_id(compound_id)
        if spec is None:
            raise RenderError('Compound clip definition is missing.')
        sub = Project.from_dict(spec.sub_project)
        inner_stats = self._compound_media_fingerprint(project, compound_id)
        inner_stats.extend(_lut_fingerprint(path) for path in active_lut_paths(sub))
        payload = json.dumps({'sub': spec.sub_project, 'stats': inner_stats},
                             sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')
        digest = hashlib.sha256(payload).hexdigest()[:20]
        target = Path(self._cache_dir.name) / f'compound-{digest}.mkv'
        with self._cache_lock:
            if self._cached_segment(target) and target.is_file() and target.stat().st_size > 0:
                return target
        inputs, graph, duration = self._compile(sub, cancel=cancel, export_profile='h264_8bit',
                                                _compound_depth=_depth + 1)
        tmp_out = Path(self._cache_dir.name) / f'compound-{digest}-{os.getpid()}-{id(sub)}.tmp.mkv'
        cmd = [
            ffmpeg_binary(), '-y', '-v', 'error', '-nostdin',
            *inputs,
            '-filter_complex', graph,
            '-map', '[vout]', '-map', '[aout]',
            '-c:v', 'ffv1', '-level', '3', '-g', '1',
            '-pix_fmt', 'yuv420p',
            '-color_primaries', 'bt709', '-color_trc', 'bt709',
            '-colorspace', 'bt709', '-color_range', 'tv',
            '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2',
            '-t', _n(duration),
            str(tmp_out),
        ]
        try:
            with self._cache_lock, self._segment(target, tmp_out, 'compound') as (_, descriptor):
                options = {}
                if descriptor is not None:
                    cmd[-1:] = ['-f', 'matroska', f'/dev/fd/{descriptor}']
                    options['pass_fds'] = (descriptor,)
                proc = subprocess.run_cancellable(cmd, check_cancel=check_cancel, capture_output=True,
                                                  timeout=max(60, self.timeout), **options)
                if proc.returncode != 0:
                    msg = proc.stderr.decode(errors='replace').strip()
                    raise RenderError(f'Compound clip render failed: {msg[:300]}')
        except subprocess.TimeoutExpired as exc:
            raise RenderError('Compound clip render timed out.') from exc
        return target

    def _bake_adjustment_grade_cube(self, grade, *, size: int = 33) -> Path:
        """Bake an Adjustment Layer's Grade (including wheels, curves & 3D LUT) into a cached .cube LUT."""
        from .color import apply_grade
        identity = {'grade': asdict(grade), 'size': size}
        if _active_grade_lut(grade):
            identity['lut'] = _lut_fingerprint(grade.lut_path)
        payload = json.dumps(identity, sort_keys=True, default=str).encode('utf-8')
        digest = hashlib.sha256(payload).hexdigest()[:20]
        target = Path(self._cache_dir.name) / f'adj-grade-{digest}.cube'
        with self._cache_lock:
            if self._cached_segment(target) and target.is_file():
                return target
            axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
            # Standard .cube layout: R varies fastest, then G, then B.
            b_grid, g_grid, r_grid = np.meshgrid(axis, axis, axis, indexing='ij')
            cube_in = np.stack([r_grid, g_grid, b_grid], axis=-1).reshape(size, size * size, 3)
            try:
                graded = apply_grade(cube_in, grade, bypass=False)
            except ValueError as exc:
                raise RenderError(str(exc)) from exc
            except OSError as exc:
                raise RenderError('Cannot read creative LUT file.') from exc
            flat = np.clip(graded, 0.0, 1.0).reshape(-1, 3)
            lines = [f'TITLE "CutCat Adjustment Layer {digest}"', f'LUT_3D_SIZE {size}']
            lines.extend(f'{r:.6f} {g:.6f} {b:.6f}' for r, g, b in flat.tolist())
            if self.workspace is None:
                target.write_text('\n'.join(lines) + '\n', encoding='ascii')
            else:
                try:
                    self._cache_dir.check(render_work.RESERVE)
                    with target.open('x', encoding='ascii') as output:
                        output.write('\n'.join(lines) + '\n')
                        output.flush()
                        self._segments[target] = render_work.identity(os.fstat(output.fileno()))
                    self._cached_segment(target)
                except OSError:
                    self._cache_dir.abandon()
                    raise
        return target

    def _compile(self, project, cancel=None, progress=None, export_profile='h264_8bit', *,
                 filter_complex_threads=1, frame_window=None, delivery_filters="", overlay_flow_timing=None,
                 delivery_window=None, _compound_depth: int = 0, _monitor_still=False,
                 serial_segments=None):
        check_cancel = _cancel_check(cancel)
        check_cancel()
        self._check_cache(contents=not _compound_depth)
        if type(filter_complex_threads) is not int or filter_complex_threads not in (1, 2, 4):
            raise ValueError('Composite filter threads must be 1, 2, or 4')
        project.validate()
        from .color_output import MAIN10_PROFILES, PRORES_10BIT, validate_export_profile
        try:
            profile = validate_export_profile(project, export_profile)
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        # Composite all high-depth deliveries in 4:2:2. HEVC subsamples only at the sink.
        pix_fmt = 'yuv422p10le' if profile.high_bit else profile.pixel_format
        family = 'HEVC Main 10' if profile in MAIN10_PROFILES else 'ProRes 10-bit'
        if profile in MAIN10_PROFILES and delivery_filters:
            delivery_filters += 'format=yuv422p10le,'
        # frame_window is the bounded preview compiler. Delivery needs the
        # whole edit graph (including both sides of transitions and audio
        # history), then an exact cut of its output before rate conversion.
        cut = ''
        if delivery_window is not None:
            from .color_output import PRORES_RANGE_ERROR
            from .export_timing import frame_bounds
            if profile is PRORES_10BIT:
                raise RenderError(PRORES_RANGE_ERROR)
            if frame_window is not None:
                raise RenderError('Choose a nonempty existing integer frame range.')
            first, stop = frame_bounds(project, delivery_window)
            cut = f'trim=start_frame={first}:end_frame={stop},setpts=PTS-STARTPTS,'
        # Range rendering keeps the original project/clip records and clocks.
        # This view selects dependencies only; it is never saved or validated
        # as an edited/cropped timeline (linked records may be outside it).
        participating = project
        range_start = 0
        if frame_window is not None:
            from .range_preview import validate_range
            validate_range(project, *frame_window, monitor_still=_monitor_still)
            if profile.high_bit:
                raise RenderError('Range playback supports Rec.709 SDR H.264 only.')
            from .range_audio_mix import RangeAudioMixBuilder
            audio_mix = RangeAudioMixBuilder(project, *frame_window)
            range_start, range_end = frame_window
            participating = replace(project, clips=list(audio_mix.clips),
                overlays=[o for o in project.overlays if o.enabled and o.start < range_end and o.end > range_start],
                captions=[c for c in project.captions if c.start < range_end and c.end > range_start],
                effect_clips=[ec for ec in project.effect_clips if ec.enabled and ec.start < range_end and ec.end > range_start])
        else:
            from .audio_mix import AudioMixBuilder
            audio_mix = AudioMixBuilder(project)
        self._verify_generated_sources(participating, cancel)
        sound_only = set()
        if frame_window is not None:
            sound_only = {c.id for c in audio_mix.clips if c.end <= range_start or c.start >= range_end}
            participating = replace(participating, clips=[c for c in participating.clips if c.id not in sound_only])
        log_stab.preflight(project, frame_window, cache_dir=self._cache_dir.name if self.workspace else None)
        assets = self._verify_overlay_sources(participating, cancel)
        if project.width % 2 or project.height % 2:
            raise RenderError('SDR export requires even width and height.' if profile.high_bit else 'H.264 4:2:0 export requires even width and height.')
        if project.duration_frames <= 0:
            raise RenderError('The timeline is empty.')
        if profile.high_bit:
            from .highbit_effects import ensure_highbit_effects
            with self._cache_lock:
                ensure_highbit_effects(project, self.timeout, cancel, RenderError, RenderCancelled)
        # Only opted-in clips probe the new path; default projects retain the
        # exact legacy transform and overlay graph without this capability cost.
        if any(project.is_video_track(c.track) and (c.motion_keyframes or not c.composite.is_legacy()) for c in participating.clips):
            from .clip_composite import verify_clip_composite_support
            with self._cache_lock:
                try:
                    verify_clip_composite_support(profile.high_bit, self.timeout, cancel,
                                                  RenderError, RenderCancelled, filter_complex_threads=filter_complex_threads)
                except RenderError as exc:
                    from .clip_composite import CLIP_COMPOSITE_ERROR, CLIP_MOTION_ERROR
                    if str(exc) == CLIP_COMPOSITE_ERROR and any(c.motion_keyframes for c in participating.clips):
                        raise RenderError(CLIP_MOTION_ERROR) from exc
                    raise
                if any(project.is_video_track(c.track) and c.motion_keyframes for c in participating.clips):
                    from .clip_composite import verify_clip_motion_support
                    verify_clip_motion_support(profile.high_bit, self.timeout, cancel,
                                               RenderError, RenderCancelled, filter_complex_threads=filter_complex_threads)
                if not profile.high_bit and any(
                        project.is_video_track(c.track) and (c.motion_keyframes or not c.composite.is_legacy()) and
                        any(e.enabled and e.kind == 'blur' and e.amount > 0 for e in c.effects)
                        for c in participating.clips):
                    from .clip_composite import ensure_composite_rgb8_blur_support
                    ensure_composite_rgb8_blur_support(self.timeout, cancel, RenderError, RenderCancelled)
        highbit_stickers = None
        if profile.high_bit and assets:
            from .highbit_stickers import highbit_sticker_filters
            with self._cache_lock:
                highbit_stickers = highbit_sticker_filters(
                    project, assets, self.timeout, cancel, RenderError, RenderCancelled)
        highbit_captions = None
        if profile.high_bit and getattr(project, 'captions', []):
            from .highbit_captions import highbit_caption_filters
            from .caption_render import CaptionRenderError
            try:
                with self._cache_lock:
                    highbit_captions = highbit_caption_filters(
                        project, self._cache_dir.name, self.timeout, cancel, RenderError, RenderCancelled)
            except CaptionRenderError as exc:
                raise RenderError(str(exc)) from exc
        from .audio_timing import ensure_retime_audio_capability, project_audio_offset
        fps = project.fps_num / project.fps_den
        rate = f'{project.fps_num}/{project.fps_den}'
        duration = ((range_end - range_start) if frame_window is not None else project.duration_frames) / fps
        media = {m.id: m for m in project.media}
        clips = audio_mix.clips
        inputs, graph = [], []
        if profile.high_bit:
            from .highbit_effects import highbit_effect_input_options
            inputs += highbit_effect_input_options(project)
        elif (any(project.is_video_track(c.track) and (c.motion_keyframes or not c.composite.is_legacy()) and
                  any(e.enabled and e.kind == 'blur' and e.amount > 0 for e in c.effects)
                  for c in (project.clips if frame_window is not None else clips))
              or any(ec.enabled and any(e.enabled and e.kind == 'blur' and e.amount > 0 for e in ec.effects)
                     for ec in getattr(participating, 'effect_clips', []))):
            # Optimized gblur corrupts narrow RGB8 as well as RGB16 frames.
            # New opt-in compositing keeps explicit RGB8 effects and uses the
            # verified scalar implementation; legacy default flags stay exact.
            inputs += ['-cpuflags', '0']
        checked = {}
        stabilized_clips, source_snapshots = {}, {}
        for clip in clips:
            check_cancel()
            m_item = media[clip.media_id]
            if getattr(m_item, 'compound_id', '') and m_item.id not in source_snapshots:
                source_snapshots[m_item.id] = self._materialize_compound(
                    project, m_item.compound_id, cancel, _depth=_compound_depth)
        prepared_transitions = []
        if frame_window is None and getattr(project, 'video_transitions', []):
            from .video_transition_render import prepare_video_transitions
            prepared_transitions, trans_snapshots = prepare_video_transitions(
                self, project, profile.high_bit, cancel)
            source_snapshots.update(trans_snapshots)
        stabilized_source_snapshots = {}
        for clip in clips:
            check_cancel()
            if clip.id in sound_only:
                continue
            if project.is_video_track(clip.track) and clip.stabilization.enabled and clip.stabilization.strength > 0:
                from .stabilization_render import prepare_stabilization
                count = (None if frame_window is None else
                         min(clip.end, range_end) - max(clip.start, range_start))
                prepared = prepare_stabilization(
                    self, source_snapshots.get(clip.media_id, Path(media[clip.media_id].path)),
                    clip, project, cancel, window_frames=count)
                previous = stabilized_source_snapshots.get(clip.media_id)
                if previous is not None and previous != prepared.source:
                    raise RenderError('Source changed while preparing stabilization.')
                stabilized_source_snapshots[clip.media_id] = prepared.source
                source_snapshots.setdefault(clip.media_id, prepared.source)
                stabilized_clips[clip.id] = prepared
        for clip in clips:
            check_cancel()
            m = media[clip.media_id]
            source_path = source_snapshots[m.id] if m.id in source_snapshots else Path(m.path).expanduser().resolve(strict=True)
            if m.id not in checked:
                probe_options = self._probe_options(cancel, frame_window)
                if m.input_encoding == 'apple_log_bt2020':
                    probe_options['input_encoding'] = m.input_encoding
                fresh = probe(source_path, **probe_options)
                if not m.has_video and m.has_audio and (fresh.has_video or not fresh.has_audio):
                    raise RenderError('An audio source no longer matches its recorded stream types.')
                offset = project_audio_offset(m, has_video=fresh.has_video, has_audio=fresh.has_audio,
                                              measured=fresh.audio_offset)
                checked[m.id] = fresh if offset == fresh.audio_offset else replace(fresh, audio_offset=offset)
                check_cancel()
            inputs += ['-protocol_whitelist', 'file,pipe', '-i', str(source_path)]
        refreshed = replace(project, media=[
            replace(checked[m.id], id=m.id, speech_provenance=m.speech_provenance, sound_provenance=m.sound_provenance,
                    compound_id=m.compound_id,
                    # The original duration was validated against the recorded
                    # PCM count and source hash. ffprobe rounds its display
                    # duration to six decimals, losing exact sample boundaries.
                    duration=(m.duration if m.compound_id or m.sound_provenance is not None
                              or (m.speech_provenance is not None and m.speech_provenance.sample_count is not None)
                              else checked[m.id].duration))
            if m.id in checked else m for m in project.media
        ])
        refreshed.validate()
        if frame_window is not None:
            # Reject known audio history bounds before expensive video grading.
            for index, clip in enumerate(clips):
                audio_mix.clip_fragment(index, checked[clip.media_id])
        if project.audio_crossfades:
            from .audio_crossfade import verify_overlap_sources
            try:
                verify_overlap_sources(project, checked, clips=clips,
                                       check_cancel=getattr(self, '_range_check', check_cancel))
            except ValueError as exc:
                raise RenderError(str(exc)) from exc
        if any(c.speed != 1 and clip_emits_source_audio(c, checked[c.media_id]) for c in clips):
            try:
                if frame_window is not None and hasattr(self, '_range_audio_capability'):
                    self._range_audio_capability()
                else:
                    ensure_retime_audio_capability(ffmpeg_binary(), min(self.timeout, 30))
            except ValueError as exc:
                raise RenderError(str(exc)) from exc
        graph += [f'color=c=black:s={project.width}x{project.height}:r={rate}:d={_n(duration)},setsar=1,format={pix_fmt}[base]',
                  audio_mix.silence_fragment]
        graded_inputs = {}
        for index, clip in enumerate(clips):
            check_cancel()
            m = checked[clip.media_id]
            if getattr(clip, 'enabled', True) and clip.id not in sound_only and project.is_video_track(clip.track) and m.has_video:
                graded_inputs[index] = len(clips) + len(graded_inputs)
                prepared = stabilized_clips.get(clip.id)
                segment = (self._graded_segment(m, clip, project, cancel,
                               frame_window=(max(0, range_start - clip.start), min(clip.duration, range_end - clip.start)),
                               **({'prepared_stabilization': prepared} if prepared is not None else {}))
                           if frame_window is not None else
                           self._graded_segment(m, clip, project, cancel, prepared_stabilization=prepared)
                           if prepared is not None else self._graded_segment(m, clip, project, cancel))
                inputs += ['-protocol_whitelist', 'file,pipe', '-i', str(segment)]
                if serial_segments is not None:
                    serial_segments.add(str(segment))
            if progress:
                progress((.4 if assets else .6) * (index + 1) / len(clips))
        transition_inputs = {}
        for prepared in prepared_transitions:
            transition_inputs[prepared.plan.transition.id] = len(clips) + len(graded_inputs) + len(transition_inputs)
            inputs += ['-protocol_whitelist', 'file,pipe', '-i', str(prepared.path)]
        bezier_mask_inputs = {}
        if not profile.high_bit:
            for index, clip in enumerate(clips):
                m = checked[clip.media_id]
                if (getattr(clip, 'enabled', True) and clip.id not in sound_only
                        and project.is_video_track(clip.track) and m.has_video
                        and clip.mask.is_active() and clip.mask.shape == 'bezier'):
                    check_cancel()
                    local_start = max(0, range_start - clip.start) if frame_window is not None else 0
                    local_end = min(clip.duration, range_end - clip.start) if frame_window is not None else clip.duration
                    mask_args = self._prepare_bezier_mask_input(
                        clip.mask, project.width, project.height, local_start, max(local_start + 1, local_end), rate, cancel)
                    bezier_mask_inputs[index] = (
                        len(clips) + len(graded_inputs) + len(prepared_transitions) + len(bezier_mask_inputs)
                    )
                    inputs += mask_args
        from .rust_audio_export import clip_needs_rust_audio, materialize_rust_audio_wav
        rust_audio_inputs: dict[int, int] = {}
        for index, clip in enumerate(clips):
            m = checked[clip.media_id]
            if (getattr(clip, 'enabled', True)
                    and clip_emits_source_audio(clip, m)
                    and clip_needs_rust_audio(clip)):
                check_cancel()
                wav_path = materialize_rust_audio_wav(
                    source_snapshots.get(clip.media_id, m.path),
                    clip,
                    project.fps,
                    Path(self._cache_dir.name),
                    audio_offset=m.audio_offset,
                    timeout=self.timeout,
                )
                rust_audio_inputs[index] = (
                    len(clips) + len(graded_inputs) + len(prepared_transitions)
                    + len(bezier_mask_inputs) + len(rust_audio_inputs)
                )
                inputs += ['-protocol_whitelist', 'file,pipe', '-vn', '-sn', '-dn', '-i', str(wav_path)]
        video = 'base'
        audio = []
        split_source_sizes = {}
        for index, clip in enumerate(clips):
            check_cancel()
            m = checked[clip.media_id]
            start, source, length = clip.start / fps, clip.source_in / fps, clip.duration / fps
            if getattr(clip, 'enabled', True) and clip.id not in sound_only and project.is_video_track(clip.track) and m.has_video:
                gate = f'gte(n,{clip.start - range_start})*lt(n,{clip.start + clip.duration - range_start})'
                local_start = max(0, range_start - clip.start)
                placement = max(clip.start, range_start) - range_start
                for prepared in prepared_transitions:
                    plan = prepared.plan
                    if clip.id in (plan.left.id, plan.right.id):
                        gate += f'*not(gte(n,{plan.start})*lt(n,{plan.end}))'
                from .vignette_shape import has_active_shaped_vignette
                from .overlay_render import has_active_alpha_effect, has_active_rgb8_effect
                from .beauty import has_active_beauty
                from .clip_mask import (
                    has_active_mask, has_active_spatial_key, mask_alpha_filters, spatial_key_filters,
                )
                beauty_active = has_active_beauty(clip)
                from .foreground_matting import cutout_spans
                cutout = bool(cutout_spans(project, clip))
                mask_active = has_active_mask(clip)
                skey_active = has_active_spatial_key(clip)
                blend_mode = getattr(clip.composite, 'blend_mode', 'normal') or 'normal'
                interp_mode = getattr(clip, 'frame_interpolation', 'none') or 'none'
                shaped_rgb8 = not profile.high_bit and (
                    has_active_shaped_vignette(getattr(clip, 'effects', []))
                    or has_active_rgb8_effect(getattr(clip, 'effects', []))
                    or mask_active or cutout
                    or skey_active
                    or blend_mode != 'normal'
                )
                alpha_rgb8 = not profile.high_bit and (
                    has_active_alpha_effect(getattr(clip, 'effects', []))
                    or mask_active or cutout
                    or skey_active
                )
                composite_active = bool(clip.motion_keyframes) or not clip.composite.is_legacy()
                use_composite = (composite_active and blend_mode == 'normal') or (alpha_rgb8 and not clip.transform.is_identity() and blend_mode == 'normal')
                # Portrait beauty runs directly in float32 inside _graded_segment RGB16,
                # so ProRes 10-bit SDR export supports portrait beauty natively!
                if profile.high_bit and (cutout or mask_active or skey_active or blend_mode != 'normal'):
                    raise RenderError(f'{family} SDR export does not support masks, spatial keying or blend modes yet. Choose H.264 8-bit.')
                if profile.high_bit and interp_mode != 'none':
                    raise RenderError(f'{family} SDR export does not support per-clip frame interpolation yet. Choose H.264 8-bit.')
                if profile.high_bit or (composite_active and not alpha_rgb8 and not any(
                        e.enabled and e.amount > 0 for e in getattr(clip, 'effects', []))):
                    # _graded_segment already fits/pads the project canvas in RGB16.
                    # Do not round-trip through the legacy 8-bit YUV composition path.
                    vf = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                          'format=gbrp16le', 'setsar=1']
                elif shaped_rgb8 or alpha_rgb8 or composite_active:
                    # The grade cache already fits/pads the full project canvas
                    # in RGB16. Reusing the legacy YUV matrix/range scale while
                    # it negotiates RGB output changes saturated colors. Cross
                    # only the intended explicit RGB16 -> RGB8 precision boundary.
                    vf = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                          'format=gbrap' if cutout else 'format=gbrp', 'setsar=1']
                else:
                    vf = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                          f'scale={project.width}:{project.height}:force_original_aspect_ratio=decrease:in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv',
                          f'pad={project.width}:{project.height}:(ow-iw)/2:(oh-ih)/2:color=black', 'setsar=1']
                if interp_mode == 'blend':
                    vf.append(f'minterpolate=fps={rate}:mi_mode=blend')
                elif interp_mode == 'optical_flow':
                    vf.append(f'minterpolate=fps={rate}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1')
                shutter_angle = float(getattr(clip, 'motion_blur_shutter', 0.0) or 0.0)
                if shutter_angle >= 5.0 and not profile.high_bit:
                    from .motion_blur import motion_blur_filters
                    vf += motion_blur_filters(shutter_angle)
                if not profile.high_bit and getattr(clip, 'optics', None) is not None:
                    from .cinema_optics import deflicker_filters
                    vf += deflicker_filters(clip.optics)
                render_effects = [e for e in getattr(clip, 'effects', []) if e.kind != 'portrait_cutout']
                # Keep the straight matte independent of RGB-only filters.
                # Spatial and chroma keys may replace alpha, so multiply their
                # coverage by the portrait matte before geometry and overlay.
                preserve_matte = cutout and (render_effects or skey_active)
                if preserve_matte:
                    vf.append(f'split[rgba{index}][cut{index}];[cut{index}]alphaextract[matte{index}];'
                              f'[rgba{index}]format=gbrp')
                if render_effects:
                    from .overlay_render import effect_filters, OverlayRenderError
                    try:
                        if profile.high_bit:
                            from .highbit_effects import highbit_effect_filters
                            vf += highbit_effect_filters(render_effects)
                        else:
                            filters = effect_filters(render_effects, pad_prefix=f'c{index}_')
                            if composite_active and not shaped_rgb8 and not alpha_rgb8:
                                # The new H.264 source-over helper consumes RGB16.
                                # Keep H.264 effects explicitly RGB8 first: letting
                                # gblur negotiate RGB16 here can hit SIMD defects.
                                # Legacy vignette accepts packed, not planar RGB.
                                ordered = []
                                for item in filters:
                                    ordered.extend(['format=rgb24', item, 'format=gbrp']
                                                   if item.startswith('vignette=') else [item])
                                filters = ordered
                            vf += filters
                    except OverlayRenderError as exc:
                        raise RenderError(str(exc)) from exc
                if skey_active and not profile.high_bit:
                    vf += spatial_key_filters(clip.spatial_key, has_alpha=alpha_rgb8)
                if preserve_matte:
                    if skey_active or has_active_alpha_effect(render_effects):
                        vf.append(f'format=gbrap,split[fg{index}][cov{index}];'
                                  f'[cov{index}]alphaextract[key{index}];'
                                  f'[key{index}][matte{index}]blend=all_mode=multiply[coverage{index}];'
                                  f'[fg{index}][coverage{index}]alphamerge')
                    else:
                        vf.append(f'format=gbrp[rgb{index}];[rgb{index}][matte{index}]alphamerge')
                if mask_active and not profile.high_bit:
                    if clip.mask.shape == 'bezier' and index in bezier_mask_inputs:
                        bidx = bezier_mask_inputs[index]
                        bcount = max(1, (min(clip.duration, range_end - clip.start) - local_start)
                                     if frame_window is not None else clip.duration)
                        has_prev_alpha = cutout or skey_active or has_active_alpha_effect(render_effects)
                        if has_prev_alpha:
                            vf.append(
                                f'format=gbrap,split[bm_fg{index}][bm_a{index}];'
                                f'[bm_a{index}]alphaextract[bm_cov{index}];'
                                f'[{bidx}:v:0]trim=end_frame={bcount},setpts=PTS-STARTPTS,format=gray[bm_m{index}];'
                                f'[bm_cov{index}][bm_m{index}]blend=all_mode=multiply:shortest=1[bm_out{index}];'
                                f'[bm_fg{index}][bm_out{index}]alphamerge'
                            )
                        else:
                            vf.append(
                                f'format=gbrp[bm_rgb{index}];'
                                f'[{bidx}:v:0]trim=end_frame={bcount},setpts=PTS-STARTPTS,format=gray[bm_m{index}];'
                                f'[bm_rgb{index}][bm_m{index}]alphamerge'
                            )
                    else:
                        vf += mask_alpha_filters(clip.mask, project.width, project.height, frame_offset=local_start)
                next_video = f'over{index}'
                if blend_mode != 'normal' and not profile.high_bit:
                    from .clip_transform import transform_filters
                    vf += transform_filters(clip.transform, project.width, project.height)
                    # Convert foreground to RGBA with clip opacity baked into alpha, then blend RGB & alpha-composite
                    op = float(clip.composite.opacity)
                    vf += ['format=rgba']
                    if op < 0.9999:
                        vf += [f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*{op:.4f}'"]
                    vf += [f'setpts=PTS+{placement}']
                    graph += [
                        f'[{graded_inputs[index]}:V:0]' + ','.join(vf) + f',format=gbrap,split[fg_rgb{index}][fg_a{index}]',
                        f'[{video}]split[bl_keep{index}][bl_base{index}]',
                        f'[bl_base{index}]format=gbrp[bl_bg{index}]',
                        f'[fg_rgb{index}]format=gbrp[bl_fg{index}]',
                        f'[bl_bg{index}][bl_fg{index}]blend=all_mode={blend_mode}:shortest=0:eof_action=pass[bl_mix{index}]',
                        f'[fg_a{index}]alphaextract[bl_mask{index}]',
                        f'[bl_mix{index}][bl_mask{index}]alphamerge,scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv,format=yuva420p[bl_over{index}]',
                        f"[bl_keep{index}][bl_over{index}]overlay=eof_action=pass:repeatlast=0:shortest=0:enable='{gate}'[{next_video}]",
                    ]
                elif use_composite:
                    from .clip_composite import clip_composite_filters
                    active_size = None
                    if clip.composite.split_side:
                        stabilization = stabilized_clips.get(clip.id)
                        if stabilization:
                            geometry = stabilization.geometry
                            active_size = (geometry.active_width, geometry.active_height)
                        else:
                            if clip.media_id not in split_source_sizes:
                                from .color_media import active_picture_size, fitted_picture_filters
                                spatial = ['format=rgb48le', *fitted_picture_filters(project.width, project.height)]
                                split_source_sizes[clip.media_id] = active_picture_size(
                                    source_snapshots.get(clip.media_id, m.path), spatial, project.width, project.height,
                                    self.timeout, cancel, RenderError, RenderCancelled)
                            active_size = split_source_sizes[clip.media_id]
                    main_filter, layer_filter, over_filter = clip_composite_filters(
                        clip.composite, clip.transform, project.width, project.height,
                        high_bit=profile.high_bit, motion_keys=clip.motion_keyframes,
                        preserve_source_alpha=alpha_rgb8, active_size=active_size,
                        **({'motion_frame_offset': local_start} if frame_window is not None else {}))
                    # Source timing is unchanged. Geometry and alpha operate on
                    # the already fitted, graded/effected canvas together.
                    vf += [layer_filter, f'setpts=PTS+{placement}']
                    graph += [f'[{graded_inputs[index]}:V:0]' + ','.join(vf) + f'[v{index}]',
                              f'[{video}]{main_filter}[compositebase{index}]']
                    over, comma, tail = over_filter.partition(',')
                    over += f":enable='{gate}'"
                    graph += [f'[compositebase{index}][v{index}]' + over + comma + tail + f'[{next_video}]']
                else:
                    from .clip_transform import transform_filters
                    vf += transform_filters(clip.transform, project.width, project.height)
                    if profile.high_bit:
                        vf += ['format=gbrp16le',
                               'zscale=matrixin=gbr:rangein=full:matrix=709:range=limited:dither=none']
                        vf += [f'format={pix_fmt}', f'setpts=PTS+{placement}']
                    elif alpha_rgb8:
                        vf += ['scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv',
                               'format=yuva420p', f'setpts=PTS+{placement}']
                    else:
                        if shaped_rgb8:
                            # Pin Rec.709/full RGB -> limited YUV explicitly after
                            # effects and geometry. A bare format request may silently
                            # use a 601 conversion despite the final 709 output tags.
                            vf += ['scale=out_color_matrix=bt709:in_range=full:out_range=tv']
                        vf += [f'format={pix_fmt}', f'setpts=PTS+{placement}']
                    graph += [f'[{graded_inputs[index]}:V:0]' + ','.join(vf) + f'[v{index}]']
                    next_video = f'over{index}'
                    # Zero-based integer frame gates avoid fractional-time rounding at cuts.
                    overlay_format = 'format=yuv422p10:' if profile.high_bit else ''
                    graph += [f'[{video}][v{index}]overlay={overlay_format}eof_action=pass:repeatlast=0:shortest=0:enable=\'{gate}\'[{next_video}]']
                video = next_video
            if index in rust_audio_inputs:
                from .audio_timing import SAMPLE_RATE as _A_SR
                from .timing import sample_boundary as _sbound
                in_idx = rust_audio_inputs[index]
                a_start_s = _sbound(clip.start, project.fps, _A_SR)
                a_end_s = _sbound(clip.end, project.fps, _A_SR)
                a_count = max(1, int(a_end_s - a_start_s))
                af = [
                    'asetpts=PTS-STARTPTS',
                    'aformat=sample_fmts=fltp:channel_layouts=stereo',
                    f'atrim=start_sample=0:end_sample={a_count}',
                    'asetpts=N/SR/TB',
                    f'volume={_n(clip.gain_db)}dB',
                ]
                if getattr(clip, 'audio_preset', ''):
                    from .audio_presets import audio_preset_filters
                    af += list(audio_preset_filters(getattr(clip, 'audio_preset')))
                rack = getattr(clip, 'audio_fx_rack', None)
                if rack is not None and not rack.is_default():
                    from .audio_fx_rack import compile_audio_fx_rack
                    af += compile_audio_fx_rack(rack)
                tdsp = (getattr(project, 'track_audio_dsp', None) or {}).get(clip.track)
                if tdsp:
                    from .realtime_audio_dsp import compile_realtime_dsp_ffmpeg_filters
                    af += compile_realtime_dsp_ffmpeg_filters(tdsp)
                if clip.fade_in:
                    f_ns = max(1, _sbound(clip.start + clip.fade_in, project.fps, _A_SR) - a_start_s)
                    af += [f'afade=t=in:ss=0:ns={f_ns}']
                if clip.fade_out:
                    f_ss = max(0, _sbound(clip.end - clip.fade_out, project.fps, _A_SR) - a_start_s)
                    af += [f'afade=t=out:ss={f_ss}:ns={max(1, a_count - f_ss)}']
                af += [f'adelay={a_start_s}S:all=1']
                lbl = f'a{index}'
                graph += [f'[{in_idx}:a:0]' + ','.join(af) + f'[{lbl}]']
                audio += [lbl]
            else:
                fragment = audio_mix.clip_fragment(index, m)
                if fragment is not None:
                    graph += [fragment.fragment]
                    audio += [fragment.label]
            # Finish this track before higher tracks, stickers and captions.
            if prepared_transitions and (index + 1 == len(clips) or clips[index + 1].track != clip.track):
                from .video_transition_render import transition_overlay_graph
                for transition_index, prepared in enumerate(prepared_transitions):
                    if prepared.plan.track == clip.track:
                        name = f'transition{transition_index}'
                        graph += transition_overlay_graph(prepared, transition_inputs[prepared.plan.transition.id],
                                                          video, name, project, profile.high_bit)
                        video = name
        # Dedicated FX Track & Color/LUT Adjustment Layers: apply ordered grade + effects over all lower video tracks
        fx_clips = sorted(
            (ec for ec in getattr(project, 'effect_clips', [])
             if ec.enabled and (ec.effects or (getattr(ec, 'grade', None) is not None and ec.grade.enabled))),
            key=lambda c: (c.track, c.start),
        )
        if fx_clips:
            total_span_frames = (range_end - range_start) if frame_window is not None else project.duration_frames
            from .overlay_render import effect_filters, OverlayRenderError
            for fx_idx, ec in enumerate(fx_clips):
                s_local = max(0, ec.start - range_start)
                e_local = min(total_span_frames, ec.end - range_start)
                remaining_fx = [effect for effect in ec.effects if effect.kind != 'portrait_cutout']
                adj_grade = getattr(ec, 'grade', None)
                has_adj_grade = adj_grade is not None and bool(getattr(adj_grade, 'enabled', False))
                if e_local <= s_local or (not remaining_fx and not has_adj_grade):
                    continue
                fx_chain = []
                if has_adj_grade:
                    cube_path = self._bake_adjustment_grade_cube(adj_grade)
                    escaped_cube = str(cube_path).replace('\\', '/').replace(':', r'\:').replace("'", r"\'")
                    fx_chain.append(f"lut3d=file='{escaped_cube}':interp=trilinear")
                if remaining_fx:
                    try:
                        if profile.high_bit:
                            from .highbit_effects import highbit_effect_filters
                            fx_chain.extend(highbit_effect_filters(remaining_fx))
                        else:
                            raw_fx = effect_filters(remaining_fx, pad_prefix=f'fxt{fx_idx}_')
                            for item in raw_fx:
                                fx_chain.extend(['format=rgb24', item, 'format=gbrp']
                                                if item.startswith('vignette=') else [item])
                    except OverlayRenderError as exc:
                        raise RenderError(str(exc)) from exc
                if not fx_chain:
                    continue
                fx_gate = f'gte(n,{s_local})*lt(n,{e_local})'
                fx_next = f'fxtrack_{fx_idx}'
                if profile.high_bit:
                    conv_in = 'zscale=matrixin=709:rangein=limited:matrix=gbr:range=full:dither=none,format=gbrp16le'
                    conv_out = f'format=gbrp16le,zscale=matrixin=gbr:rangein=full:matrix=709:range=limited:dither=none,format={pix_fmt}'
                    ov_fmt = 'format=yuv422p10:'
                else:
                    conv_in = 'format=gbrp'
                    conv_out = f'scale=out_color_matrix=bt709:in_range=full:out_range=tv,format={pix_fmt}'
                    ov_fmt = ''
                graph += [
                    f'[{video}]split[fxb_{fx_idx}][fxs_{fx_idx}]',
                    f'[fxs_{fx_idx}]{conv_in},' + ','.join(fx_chain) + f',{conv_out}[fxe_{fx_idx}]',
                    f"[fxb_{fx_idx}][fxe_{fx_idx}]overlay={ov_fmt}eof_action=pass:repeatlast=0:shortest=0:enable='{fx_gate}'[{fx_next}]",
                ]
                if ec.mix_keys:
                    from .clip_motion_render import motion_expression
                    # Both inputs retain program PTS. Resolve clip-local time
                    # from T, including a range preview that starts mid-effect.
                    clock = f'(round(T*{project.fps_num}/{project.fps_den})+({range_start-ec.start}))'
                    weight = motion_expression(ec.mix_keys, 'opacity').replace('N', clock)
                    graph[-1] = (f"[fxb_{fx_idx}][fxe_{fx_idx}]blend=all_expr='A+(B-A)*({weight})':"
                                 f"enable='{fx_gate}'[{fx_next}]")
                video = fx_next
        if overlay_flow_timing is not None:
            # Interpolate the picture only. Screen-space layers are applied
            # on delivery ticks, at the same canvas size and stack order.
            graph += [f'[{video}]{cut}format={pix_fmt}[beforeflow]']
            graph += [overlay_flow_timing.filter_fragment(
                project, input_label='beforeflow', output_label='afterflow',
                frame_window=delivery_window)]
            video = 'afterflow'
        if assets:
            sticker_index = len(clips) + len(graded_inputs) + len(prepared_transitions) + len(bezier_mask_inputs) + len(rust_audio_inputs)
            sticker_progress = (lambda value: progress(.4 + .2 * value)) if progress else None
            sticker_window = delivery_window if overlay_flow_timing is not None else frame_window
            sticker_options = {'frame_window': sticker_window} if sticker_window is not None else {}
            if profile.high_bit:
                sticker_options['high_bit'] = True
            sticker_video = self._overlay_segment(participating, assets, cancel, sticker_progress, **sticker_options)
            if progress:
                progress(.6)
            inputs += ['-protocol_whitelist', 'file,pipe', '-i', str(sticker_video)]
            if highbit_stickers is not None:
                main_filter, layer_filter, overlay_filter = highbit_stickers
                graph += [f'[{video}]{main_filter}[stickerbase]',
                          f'[{sticker_index}:V:0]setpts=PTS-STARTPTS,fps=fps={rate}:start_time=0,'
                          f'{layer_filter}[stickers]',
                          f'[stickerbase][stickers]{overlay_filter}[stickered]']
            else:
                if overlay_flow_timing is None:
                    sticker_clock = f'setpts=PTS-STARTPTS,fps=fps={rate}:start_time=0,'
                else:
                    delivery_rate = overlay_flow_timing.rate(project)
                    # The lossless sticker stream has exactly one frame per
                    # project tick. Rebase its container timestamps before
                    # holding each frame to the next exact delivery boundary.
                    delivery_count = overlay_flow_timing.frame_count(project, frame_window=delivery_window)
                    sticker_clock = (
                        f'settb=expr={project.fps_den}/{project.fps_num},setpts=N,'
                        f'tpad=stop=2:stop_mode=clone,'
                        f'fps=fps={delivery_rate}:start_time=0:round=up,'
                        f'trim=end_frame={delivery_count},setpts=N,')
                graph += [f'[{sticker_index}:V:0]{sticker_clock}'
                          'format=rgba,scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv,'
                          'format=yuva420p[stickers]',
                          f'[{video}][stickers]overlay=eof_action=pass:repeatlast=0:shortest=0:alpha=straight[stickered]']
            video = 'stickered'
        if getattr(participating, 'captions', []):
            from .caption_render import caption_filters, CaptionRenderError
            caption_rate = ({'output_rate': overlay_flow_timing.rate(project)}
                            if overlay_flow_timing is not None else {})
            if overlay_flow_timing is not None and delivery_window is not None:
                caption_rate['frame_offset'] = delivery_window[0]
            try:
                with self._cache_lock:
                    filters = (highbit_captions if highbit_captions is not None else
                               caption_filters(participating, self._cache_dir.name, **caption_rate,
                                   **({'frame_offset': range_start, 'check': self._range_check,
                                       'run_process': self._range_run_process}
                                      if frame_window is not None and hasattr(self, '_range_check') else
                                      {'frame_offset': range_start, 'check': _cancel_check(cancel)}
                                      if frame_window is not None and cancel is not None else
                                      {'frame_offset': range_start} if frame_window is not None else {})))
            except CaptionRenderError as exc:
                raise RenderError(str(exc)) from exc
            graph += [f'[{video}]' + ','.join(filters) + '[captioned]']
            video = 'captioned'
        source_bound = ''
        if overlay_flow_timing is None:
            source_bound = cut or f'trim=duration={_n(duration)},setpts=PTS-STARTPTS,'
        graph += [f'[{video}]{source_bound}format={pix_fmt},'
                  f'{delivery_filters}setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vout]',
                  audio_mix.final_fragment(audio)]
        if delivery_window is not None:
            from .export_timing import audio_bounds
            start_sample, stop_sample = audio_bounds(project, delivery_window)
            graph.append(f'[aout]atrim=start_sample={start_sample}:end_sample={stop_sample},'
                         'asetpts=PTS-STARTPTS[arange]')
            duration = (delivery_window[1] - delivery_window[0]) / fps
        return inputs, ';'.join(graph), duration

    def _prepare_bezier_mask_input(self, mask, width: int, height: int,
                                   local_start: int, local_end: int, rate: str, cancel) -> list[str]:
        """Materialize a static PNG or animated lossless gray video for Bezier Pen Masks."""
        import cv2
        from .bezier_mask import rasterize_bezier_mask
        animated = bool(getattr(mask, 'bezier_keys', ()))
        payload = json.dumps({
            'mask': mask.to_dict(), 'w': int(width), 'h': int(height),
            'start': int(local_start) if animated else 0,
            'end': int(local_end) if animated else 1,
            'rate': rate if animated else 'static',
        }, sort_keys=True).encode('utf-8')
        digest = hashlib.sha256(payload).hexdigest()[:20]
        ext = '.mkv' if animated else '.png'
        with self._cache_lock:
            target = Path(self._cache_dir.name) / f'bmask_{digest}{ext}'
            if not target.exists():
                tmp = Path(self._cache_dir.name) / f'bmask_{digest}_{os.getpid()}.tmp{ext}'
                if not animated:
                    alpha = rasterize_bezier_mask(mask, width, height, local_frame=0)
                    gray = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
                    ok, encoded = cv2.imencode('.png', gray)
                    if not ok:
                        raise RenderError('Failed to encode Bezier mask image.')
                    encoded.tofile(str(tmp))
                    os.replace(tmp, target)
                else:
                    cmd = [
                        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                        '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{width}x{height}',
                        '-r', rate, '-i', 'pipe:0',
                        '-c:v', 'ffv1', '-level', '1', str(tmp),
                    ]
                    check_cancel = _cancel_check(cancel)
                    check_cancel()
                    try:
                        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                        try:
                            with subprocess.EncoderJob() as job:
                                job.watch(proc)
                                assert proc.stdin is not None
                                for frame_idx in range(local_start, local_end):
                                    check_cancel()
                                    alpha = rasterize_bezier_mask(mask, width, height, local_frame=frame_idx)
                                    check_cancel()
                                    gray = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
                                    proc.stdin.write(gray.tobytes())
                                _, err = proc.communicate(timeout=max(30, self.timeout))
                                check_cancel()
                                if proc.returncode != 0:
                                    raise RenderError(f'Failed to encode animated Bezier mask: {err.decode("utf-8", "replace")[:200]}')
                        finally:
                            # On cancellation the job has reaped FFmpeg. Do not let a
                            # pending buffered write mask the original exception.
                            if proc.stderr is not None:
                                proc.stderr.close()
                            if proc.stdin is not None and not proc.stdin.closed:
                                with suppress(BrokenPipeError):
                                    proc.stdin.close()
                        os.replace(tmp, target)
                    finally:
                        if tmp.exists():
                            tmp.unlink(missing_ok=True)
        if animated:
            return ['-protocol_whitelist', 'file,pipe', '-i', str(target)]
        return ['-loop', '1', '-framerate', rate, '-protocol_whitelist', 'file,pipe', '-i', str(target)]

    def render(self, project, output_path, progress=None, cancel=None, preview=False,
               export_profile='h264_8bit', *, output_size=None, output_rate=None,
               optical_flow=False, video_bitrate_kbps=None, frame_window=None, preview_session=None) -> Path:
        if preview_session is not None:
            if not preview or self.workspace is None or preview_session.root != self.workspace:
                raise WorkCacheError('unsafe')
            preview_session.check(render_work.RESERVE, contents=True)
        from .color_output import (PRORES_RANGE_ERROR, PRORES_10BIT, UHD8_LANDSCAPE, delivery_fit_filters,
                                   MAIN10_PROFILES, MAIN10_UNAVAILABLE, MAIN10_CPU_UNAVAILABLE,
                                   HEVC_MAIN10_SW, detect_main10_encoder, validate_main10_rate,
                                   validate_8k_timing, validate_export_profile, validate_video_bitrate)
        from .export_timing import ExportTiming, check_optical_flow, frame_bounds
        try:
            timing = ExportTiming(output_rate, optical_flow)
            if preview and optical_flow:
                raise ValueError('Optical flow is only available for export.')
            delivery = delivery_fit_filters(project, output_size, preview=preview)
            profile = validate_export_profile(project, export_profile, output_size=output_size)
            main10 = profile in MAIN10_PROFILES
            if main10:
                validate_main10_rate(timing.rate(project))
                if preview:
                    raise ValueError('HEVC Main 10 is for export only. Preview uses H.264 8-bit.')
            validate_8k_timing(project, output_size, timing, video_bitrate_kbps)
            timing.validate_optical_flow(project, profile.key, output_size)
            validate_video_bitrate(profile.key, video_bitrate_kbps, preview=preview)
            if frame_window is not None:
                frame_bounds(project, frame_window)
                if profile is PRORES_10BIT:
                    raise ValueError(PRORES_RANGE_ERROR)
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        if preview and output_rate is not None:
            raise RenderError('Output frame rate can only be selected for export.')
        if preview and profile.high_bit:
            raise RenderError('Preview is an H.264 8-bit proxy; ProRes 10-bit is an export profile only.')
        output = Path(output_path).expanduser().absolute()
        software_mp4 = profile.software_mp4
        target = None if video_bitrate_kbps is None else ('-b:v', f'{video_bitrate_kbps}k')
        if preview and software_mp4 is not None:
            raise RenderError(f'{software_mp4.label} is for export only; timeline preview stays H.264.')
        if output.suffix.lower() not in profile.suffixes:
            if main10:
                raise RenderError('HEVC Main 10 export filename must end in .mp4.')
            if software_mp4 is not None:
                raise RenderError(f'{software_mp4.label} export filename must end in .mp4.')
            raise RenderError('ProRes 10-bit SDR export filename must end in .mov.' if profile.high_bit
                              else 'Export filename must end in .mp4 or .mov.')
        if output.exists() or output.is_symlink():
            if preview_session is not None and output not in self._preview_files:
                preview_session.abandon()
            raise RenderError('Output already exists. Choose a new filename; overwriting is disabled.')
        if any(not getattr(m, 'compound_id', '') and output.resolve() == Path(m.path).expanduser().resolve() for m in project.media):
            raise RenderError('An input media file cannot be replaced.')
        if any(c.grade.lut_path and output.resolve() == Path(c.grade.lut_path).expanduser().resolve() for c in project.clips):
            raise RenderError('A LUT input file cannot be replaced.')
        for overlay in getattr(project, 'overlays', []):
            if output.resolve() == Path(overlay.asset_path).expanduser().resolve():
                raise RenderError('A sticker input file cannot be replaced.')
        if not output.parent.is_dir():
            raise RenderError('Output folder does not exist.')
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')
        self._check_cache(contents=True)
        if not preview and sys.platform == 'darwin':
            _preflight_mac_export(output.parent)
            _cancel_check(cancel)()
        if not ffmpeg_available():
            raise RenderError('Check FFmpeg and ffprobe in Help → FFmpeg Environment & Guided Setup.')
        is_8k = output_size == UHD8_LANDSCAPE
        filter_complex_threads = 1 if is_8k else _composite_filter_threads(project)
        if timing.optical_flow:
            try:
                check_optical_flow(ffmpeg_binary())
            except ValueError as exc:
                raise RenderError(str(exc)) from exc
            if cancel is not None and cancel.is_set():
                raise RenderCancelled('Render cancelled.')
        from .audio_crossfade import publication_guard
        check_log = log_stab.publication_guard(project, frame_window=frame_window if preview else None)
        try:
            verify_publication = publication_guard(project, frame_window=frame_window if preview else None)
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        from .render_command import needs_serial_ffv1
        delivery_args = {'delivery_filters': delivery} if delivery else {}
        serial_segments = None
        if needs_serial_ffv1(profile.key) and video_bitrate_kbps is None and not preview:
            serial_segments = set()
            delivery_args['serial_segments'] = serial_segments
        delivery_window = None if preview else frame_window
        if frame_window is not None:
            delivery_args['frame_window' if preview else 'delivery_window'] = frame_window
        flow_before_overlays = timing.optical_flow and (
            bool(getattr(project, 'captions', [])) or any(o.enabled for o in getattr(project, 'overlays', [])))
        if flow_before_overlays:
            delivery_args['overlay_flow_timing'] = timing
        if software_mp4 is not None:
            self._ensure_software_encoder(software_mp4)
            if cancel is not None and cancel.is_set():
                raise RenderCancelled('Render cancelled.')
        if profile.high_bit:
            if main10:
                from .main10 import codec_args, output_filters, verified
                software = profile is HEVC_MAIN10_SW
                size = output_size or (project.width, project.height)
                encoder = detect_main10_encoder(ffmpeg_binary(), software=software, check_cancel=_cancel_check(cancel))
                if encoder != ('libx265' if software else 'hevc_videotoolbox'):
                    _cancel_check(cancel)()
                    raise RenderError(MAIN10_CPU_UNAVAILABLE if software else MAIN10_UNAVAILABLE)
            else:
                self._ensure_highbit_encoder()
            if cancel is not None and cancel.is_set():
                raise RenderCancelled('Render cancelled.')
            inputs, graph, duration = self._compile(project, cancel=cancel, progress=progress,
                                                   export_profile=profile.key, filter_complex_threads=filter_complex_threads,
                                                   **delivery_args)
        else:
            inputs, graph, duration = self._compile(project, cancel=cancel, progress=progress,
                                                   filter_complex_threads=filter_complex_threads,
                                                   **delivery_args)
        _cancel_check(cancel)()
        if getattr(project, 'overlays', []):
            from .sticker_assets import sticker_input_paths, StickerAssetError
            try:
                for overlay in project.overlays:
                    if overlay.enabled and any(output.resolve() == Path(path).resolve()
                                               for path in sticker_input_paths(overlay.asset_path, cancel=cancel)):
                        raise RenderError('A sticker input file cannot be replaced.')
            except StickerAssetError as exc:
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled('Render cancelled.') from exc
                raise RenderError(f'Cannot verify sticker input paths: {exc}') from exc
        rate = timing.rate(project)
        change_rate = rate != project.fps
        video_map = '[vout]'
        if change_rate and not flow_before_overlays:
            graph += timing.filter_graph(project, frame_window=delivery_window)
            video_map = '[vrate]'
        # A global stop can clip tails or suppress the last CFR bin on
        # rate conversions and deliveries already bounded by the graph.
        limit = None if change_rate or main10 or is_8k or delivery_window is not None else duration
        stop = _aac_output_clock(project, frame_window, limit, delivery_rate=rate)
        if main10:
            graph += f';{video_map}{output_filters(software)}[vmain10]'
            video_map = '[vmain10]'
        file_graph = ((timing.optical_flow and len(graph) > 12_000)
                      or bool(getattr(project, 'captions', []))
                      or any(c.motion_keyframes or c.audio_gain_keyframes for c in project.clips))
        self._check_cache(contents=True)
        stage = None
        if preview_session is not None:
            if output.parent != Path(preview_session.name):
                raise WorkCacheError('unsafe')
            import re
            if not re.fullmatch(r'[0-9a-f]{32}(?:[0-9a-f]{32})?\.mp4', output.name):
                raise WorkCacheError('unsafe')
            stage = render_work.PrivateVideo(preview_session, output)
            stage.__enter__()
            temporary = str(output)
        else:
            fd, temporary = tempfile.mkstemp(prefix='.lumen-render-', suffix=output.suffix, dir=output.parent)
            os.close(fd)
        try:
            with tempfile.NamedTemporaryFile(mode='w+b', delete=False) as pf:
                progress_path = pf.name
            try:
                with tempfile.TemporaryFile(mode='w+b') as log, subprocess.EncoderJob() as job:
                    if main10:
                        video_codec = codec_args(software, size, rate)
                    elif profile is PRORES_10BIT:
                        video_codec = ['-c:v', 'prores_ks', '-profile:v', '3', '-vendor', 'apl0',
                                       '-pix_fmt', 'yuv422p10le']
                    elif profile.hardware:
                        from .color_output import (
                            build_hardware_encoder_args, detect_hardware_h264_encoder,
                            detect_hardware_hevc_encoder,
                        )
                        if profile.key == 'hevc_hw_8bit':
                            hw_enc = detect_hardware_hevc_encoder(ffmpeg_binary())
                            if hw_enc is None:
                                raise RenderError('No working GPU H.265 encoder was detected on this machine. Choose H.265 (CPU).')
                            video_codec = build_hardware_encoder_args(hw_enc, target_args=target, is_hevc=True)
                        else:
                            hw_enc = detect_hardware_h264_encoder(ffmpeg_binary())
                            if hw_enc is None:
                                raise RenderError('No working GPU H.264 encoder was detected on this machine. Choose H.264 8-bit (CPU).')
                            video_codec = build_hardware_encoder_args(hw_enc, target_args=target, is_hevc=False)
                    elif is_8k:
                        # Limit frame buffering and worker concurrency at 8K.
                        video_codec = ['-c:v', 'libx265', '-preset', 'ultrafast', '-tune', 'zerolatency',
                                       '-threads:v', '2', '-profile:v', 'main', '-crf', '22', '-x265-params',
                                       'pools=2:frame-threads=1:log-level=error', '-tag:v', 'hvc1',
                                       '-pix_fmt', 'yuv420p']
                    elif software_mp4 is not None:
                        video_codec = ['-c:v', software_mp4.encoder, *software_mp4.options,
                                       *(software_mp4.auto_quality if target is None else (*target, *software_mp4.target_options)),
                                       '-tag:v', software_mp4.sample_entry, '-pix_fmt', profile.pixel_format]
                    else:
                        video_codec = ['-c:v', 'libx264', '-preset', 'ultrafast' if preview else 'medium',
                                       *(target or ('-crf', '20' if preview else '18')), '-pix_fmt', 'yuv420p']
                        if (not preview and target is None and sys.platform == 'darwin'
                                and platform.machine().lower() in ('arm64', 'aarch64')):
                            # One finer chroma QP step limits colour bleed in composited
                            # edges without changing CRF, 4:2:0 sampling or preset.
                            video_codec.extend(['-chromaoffset', '-1'])
                        elif sys.platform == 'win32' and not preview:
                            # Keep x264's reproducible path: its accelerated defaults
                            # can encode identical composite pixels differently.
                            video_codec.extend(['-x264-params', 'cpu-independent=1'])
                    prefix = [ffmpeg_binary(), '-hide_banner', '-nostdin', '-y',
                              '-filter_complex_threads', str(filter_complex_threads)]
                    audio_map = '[arange]' if delivery_window is not None else '[aout]'
                    suffix = ['-map', video_map, '-map', audio_map,
                               '-r', f'{rate.numerator}/{rate.denominator}', '-fps_mode', 'cfr', *video_codec, '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
                               '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', *stop,
                               '-progress', progress_path, '-nostats',
                               '-movflags', '+faststart+write_colr' if main10 else '+faststart', temporary]
                    command = render_command(prefix, inputs, graph, suffix, self._cache_dir.name,
                                             self._cache_lock, force_file=file_graph,
                                             serial_segments=serial_segments)
                    _cancel_check(cancel)()
                    options = {}
                    if stage is not None:
                        command = stage.command(command)
                        options['pass_fds'] = (stage.fd,)
                    process = job.watch(subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log, **options))
                    began = time.monotonic()
                    while process.poll() is None:
                        self._check_cache()
                        if stage is not None:
                            preview_session.check(render_work.RESERVE)
                        if cancel is not None and cancel.is_set():
                            raise RenderCancelled('Render cancelled.')
                        if time.monotonic() - began > self.timeout:
                            raise RenderError('Render timed out.')
                        if progress:
                            lines = Path(progress_path).read_text(errors='replace').splitlines()
                            stamps = [x.split('=', 1)[1] for x in lines if x.startswith('out_time_us=')]
                            if stamps and stamps[-1].isdigit():
                                progress(min(.99, .6 + .39 * int(stamps[-1]) / 1e6 / duration))
                        time.sleep(.05)
                    if process.returncode:
                        log.seek(0)
                        raise RenderError(log.read().decode(errors='replace')[-6000:])
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled('Render cancelled.')
                if main10:
                    count = timing.frame_count(project, frame_window=delivery_window)
                    try:
                        if not verified(temporary, size, count, audio=True, check_cancel=_cancel_check(cancel),
                                        timeout=min(12, self.timeout)):
                            raise ValueError
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        raise RenderError('HEVC Main 10 output verification failed. No export was published.') from exc
                elif profile is PRORES_10BIT:
                    self._verify_highbit_output(temporary)
                elif software_mp4 is not None:
                    size = (project.width, project.height) if output_size is None else output_size
                    self._verify_software_mp4(temporary, size, timing.frame_count(
                        project, frame_window=delivery_window), profile)
                check_delivery = _cancel_check(cancel) if main10 else None
                if output_size is not None:
                    self._verify_delivery_size(temporary, output_size, check_cancel=check_delivery)
                if main10 or change_rate or is_8k or delivery_window is not None:
                    self._verify_delivery_timing(temporary, project, timing, frame_window=delivery_window,
                                                 exact=main10, check_cancel=check_delivery)
                check_log()
                if verify_publication:
                    try:
                        verify_publication()
                    except ValueError as exc:
                        raise RenderError(str(exc)) from exc
                self._check_cache(contents=True)
                if stage is not None:
                    stamp = stage.finish()
                if stage is None and isinstance(cancel, ExportCancellation):
                    cancel.begin_publication()
                else:
                    _cancel_check(cancel)()
                # Public output always requires atomic no-clobber semantics.
                try:
                    if stage is not None:
                        self._preview_files[output] = stamp
                    elif os.name == 'nt':
                        # Same-directory rename on Windows never replaces a
                        # destination and does not require hard-link support.
                        os.rename(temporary, output)
                    else:
                        os.link(temporary, output)
                except FileExistsError as exc:
                    raise RenderError('Output already exists. Choose a new filename; overwriting is disabled.') from exc
                if progress:
                    progress(1.0)
                return output
            finally:
                # The encoder job has reaped FFmpeg and its launcher before unlink.
                _remove_render_temporary(progress_path, 'progress')
        finally:
            if stage is not None:
                stage.__exit__(*sys.exc_info())
            else:
                _remove_render_temporary(temporary, 'staged')

    def _delivery_probe(self, args, check_cancel):
        options = dict(capture_output=True, check=True, timeout=min(self.timeout, 10))
        if check_cancel is None:
            return subprocess.run(args, **options)
        result = subprocess.run_cancellable(args, check_cancel=check_cancel, **options)
        if result.stderr:
            raise ValueError
        return result

    def _verify_delivery_size(self, path, size, *, check_cancel=None):
        try:
            result = self._delivery_probe([
                ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
                '-select_streams', 'v:0', '-show_entries', 'stream=width,height,sample_aspect_ratio',
                '-of', 'json', str(path)], check_cancel)
            video, = json.loads(result.stdout)['streams']
            if (video['width'], video['height']) != size or video.get('sample_aspect_ratio') != '1:1':
                raise ValueError
        except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
            raise RenderError('Could not verify the selected export size and square pixels.') from exc

    def _verify_delivery_timing(self, path, project, timing, *, frame_window=None, exact=False, check_cancel=None):
        from .export_timing import audio_bounds
        try:
            result = self._delivery_probe([
                ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
                '-show_entries', 'stream=codec_type,nb_frames,avg_frame_rate,start_pts,duration_ts,time_base,sample_rate',
                '-of', 'json', str(path)], check_cancel)
            video, audio = json.loads(result.stdout)['streams']
            count, rate = timing.frame_count(project, frame_window=frame_window), timing.rate(project)
            video_tick, audio_tick = Fraction(video['time_base']), Fraction(audio['time_base'])
            first, stop = audio_bounds(project, frame_window)
            expected_audio = Fraction(stop - first, 48000)
            # Delivery windows use a 48 kHz movie timebase even at integer
            # frame rates. A one-sample discrepancy must fail before publication.
            audio_error = abs(int(audio['duration_ts']) * audio_tick - expected_audio)
            if (video['codec_type'] != 'video' or audio['codec_type'] != 'audio'
                    or int(video['nb_frames']) != count or Fraction(video['avg_frame_rate']) != rate
                    or int(video['start_pts']) != 0 or int(audio['start_pts']) != 0
                    or abs(int(video['duration_ts']) * video_tick - count / rate) > (0 if exact else video_tick)
                    or int(audio['sample_rate']) != 48000
                    or audio_error > (0 if exact or frame_window is not None else audio_tick)):
                raise ValueError
        except (ValueError, TypeError, KeyError, OSError, ZeroDivisionError, subprocess.SubprocessError) as exc:
            raise RenderError('Could not verify the selected frame rate and audio duration.') from exc

    def _ensure_software_encoder(self, codec):
        try:
            proc = subprocess.run([ffmpeg_binary(), '-hide_banner', '-encoders'],
                                  capture_output=True, text=True, timeout=min(self.timeout, 5))
            rows = (line.split() for line in proc.stdout.splitlines())
            present = not proc.returncode and any(
                len(r) >= 2 and len(r[0]) == 6 and r[0].startswith('V') and r[1] == codec.encoder
                for r in rows)
        except (OSError, subprocess.SubprocessError):
            present = False
        if not present:
            raise RenderError(f'{codec.label} export needs FFmpeg with {codec.encoder}. '
                              'Choose H.264 or use a compatible FFmpeg build.')

    def _verify_software_mp4(self, path, size, frames, profile):
        # Check the staged MP4 headers, not a second full decode of long exports.
        try:
            proc = subprocess.run([
                ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
                '-show_entries', 'stream=codec_type,codec_name,codec_tag_string,profile,pix_fmt,width,height,'
                'nb_frames,color_range,color_space,color_primaries,color_transfer,sample_rate',
                '-of', 'json', str(path)],
                capture_output=True, text=True, timeout=min(self.timeout, 10))
            streams = json.loads(proc.stdout)['streams']
            video, audio = streams
            width, height = size
            codec = profile.software_mp4
            expected = dict(codec_type='video', codec_name=codec.stream_codec,
                            codec_tag_string=codec.sample_entry, profile='Main',
                            pix_fmt=profile.pixel_format, width=width, height=height, nb_frames=str(frames),
                            color_range='tv', color_space='bt709', color_primaries='bt709', color_transfer='bt709')
            if (proc.returncode or any(video.get(k) != v for k, v in expected.items())
                    or audio.get('codec_type') != 'audio' or audio.get('codec_name') != 'aac'
                    or audio.get('sample_rate') != '48000'):
                raise ValueError
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RenderError(f'{profile.software_mp4.label} output verification failed. No export was published.') from exc

    def _ensure_highbit_encoder(self):
        """Check the explicit encoder; never silently choose an 8-bit alternative."""
        try:
            result = subprocess.run([ffmpeg_binary(), '-hide_banner', '-h', 'encoder=prores_ks'],
                                    capture_output=True, text=True, timeout=min(self.timeout, 30))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RenderError('Cannot check the ProRes 10-bit encoder. Install an FFmpeg build with prores_ks and zscale support.') from exc
        if result.returncode or 'yuv422p10le' not in result.stdout or 'prores_ks' not in result.stdout:
            raise RenderError('This FFmpeg build lacks the required prores_ks 10-bit encoder. Choose H.264 8-bit or install a compatible FFmpeg build.')

    def _verify_highbit_output(self, path):
        """Fail before publication if an external encoder violates the delivery contract."""
        try:
            result = subprocess.run([ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0',
                                     '-read_intervals', '%+#1', '-show_frames',
                                     '-show_entries', 'stream=codec_name,profile,pix_fmt,color_space,color_transfer,color_primaries:frame=pix_fmt,color_range',
                                     '-of', 'json', '-protocol_whitelist', 'file,pipe', str(path)],
                                    capture_output=True, text=True, timeout=min(self.timeout, 30))
            data = json.loads(result.stdout)
            stream = data['streams'][0]
            expected = {'codec_name': 'prores', 'profile': 'HQ', 'pix_fmt': 'yuv422p10le',
                        'color_space': 'bt709',
                        'color_transfer': 'bt709', 'color_primaries': 'bt709'}
            # MOV's nclc does not encode range. ProRes decoding defines video
            # range; verify a real decoded frame rather than inventing a tag.
            frames = data.get('frames', [])
            if (result.returncode or not isinstance(stream, dict)
                    or any(stream.get(k) != v for k, v in expected.items())
                    or not isinstance(frames, list) or not frames or not isinstance(frames[0], dict)
                    or frames[0].get('color_range') != 'tv'
                    or frames[0].get('pix_fmt') != 'yuv422p10le'):
                raise ValueError('Unexpected encoded pixel format, codec profile or SDR color tags')
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, IndexError, TypeError) as exc:
            raise RenderError(f'ProRes 10-bit SDR output verification failed; no export was published: {exc}') from exc

    def preview(self, project, progress=None, cancel=None) -> Path:
        """Cached timeline playback, using precisely the export compiler."""
        project.validate()
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')
        self._check_cache(contents=True)
        log_stab.preflight(project, cache_dir=self._cache_dir.name if self.workspace else None)
        check_log = log_stab.publication_guard(project)
        # Stat metadata is insufficient for imported assets: always re-hash the
        # manifest and its PNG dependencies before returning even a cache hit.
        self._verify_overlay_sources(project, cancel)
        from .audio_timing import AUDIO_TIMING_ALGORITHM, PROJECT_OFFSET_POLICY
        from .audio_gain import AUDIO_GAIN_ALGORITHM_ID
        from .restoration import RESTORATION_ALGORITHM
        from .clip_composite import COMPOSITE_ALGORITHM
        fingerprint = {'project': project.to_dict(), 'retime_sampler': 'project-grid-floor-v1',
                       'audio_retime': AUDIO_TIMING_ALGORITHM,
                       'audio_origin': PROJECT_OFFSET_POLICY,
                       'audio_gain': AUDIO_GAIN_ALGORITHM_ID,
                       'restoration': RESTORATION_ALGORITHM, 'sources': []}
        if getattr(project, 'video_transitions', []):
            from .video_transition_render import TRANSITION_ALGORITHM
            from .video_transition_sources import prepare_transition_sources
            try:
                proofs = prepare_transition_sources(project, Path(self._cache_dir.name) / 'video-transitions',
                                                    timeout=self.timeout, cancel=cancel)
            except Exception as exc:
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled('Render cancelled.') from exc
                raise RenderError(str(exc)) from exc
            from .color_media import decoder_identity
            fingerprint['video_transition'] = (TRANSITION_ALGORITHM,
                {key: proof.sha256 for key, proof in proofs.items()},
                decoder_identity(cancel, RenderError, RenderCancelled))
        if any(c.motion_keyframes or not c.composite.is_legacy() for c in project.clips):
            fingerprint['clip_composite'] = COMPOSITE_ALGORITHM
        if any(c.motion_keyframes for c in project.clips):
            from .clip_motion_render import MOTION_ALGORITHM
            fingerprint['clip_motion'] = MOTION_ALGORITHM
        from .color_media import read_source_color, decoder_identity
        if any(project.is_video_track(c.track) and c.restoration.enabled and
               any((c.restoration.deblock, c.restoration.denoise, c.restoration.sharpen)) for c in project.clips):
            fingerprint['restoration_decoder'] = decoder_identity(cancel, RenderError, RenderCancelled)
        from .color_source import validate_input_assignment
        used_video = {c.media_id for c in project.clips if project.is_video_track(c.track)}
        color_sources = {}
        for m in project.media:
            if getattr(m, 'compound_id', ''):
                fingerprint['sources'].extend(self._compound_media_fingerprint(project, m.compound_id))
                continue
            p = Path(m.path)
            stat = p.stat()
            fingerprint['sources'].append((str(p.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
            if m.id in used_video:
                # Re-probe using the persisted explicit import interpretation.
                # Each clip must agree below; no per-file camera guessing.
                color_sources[m.id] = (read_source_color(p, self.timeout, RenderError,
                    input_encoding=m.input_encoding) if m.input_encoding == 'apple_log_bt2020'
                    else read_source_color(p, self.timeout, RenderError))
        fingerprint['source_color'] = {key: asdict(value) for key, value in color_sources.items()}
        for c in project.clips:
            if project.is_video_track(c.track) and c.stabilization.enabled and c.stabilization.strength > 0:
                from .stabilization_render import prepare_stabilization
                media = next(m for m in project.media if m.id == c.media_id)
                prepared = prepare_stabilization(self, Path(media.path), c, project, cancel)
                fingerprint.setdefault('stabilization', []).append((c.id, prepared.fingerprint))
            if c.media_id in color_sources and project.is_video_track(c.track):
                try:
                    validate_input_assignment(color_sources[c.media_id], c.grade.input_encoding)
                except ValueError as exc:
                    raise RenderError(str(exc)) from exc
        fingerprint['sources'].extend(_lut_fingerprint(path) for path in active_lut_paths(project))
        if getattr(project, 'captions', []):
            from .caption_render import font_identity, CaptionRenderError
            try:
                fingerprint['caption_font'] = font_identity(project.caption_style)
            except CaptionRenderError as exc:
                raise RenderError(str(exc)) from exc
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True, default=str).encode()).hexdigest()
        target = Path(self._cache_dir.name) / (digest + '.mp4')
        with self._cache_lock:
            if self.workspace is not None and (target in self._preview_files or os.path.lexists(target)):
                self._check_preview(target)
            if not target.exists():
                options = {'preview_session': self._cache_dir} if self.workspace is not None else {}
                self.render(project, target, progress=progress, cancel=cancel, preview=True, **options)
                try:
                    check_log()
                except RenderError:
                    if self.workspace is not None:
                        self._check_preview(target)
                        self._preview_files.pop(target)
                    _remove_render_temporary(target, 'stale preview')
                    raise
            else:
                self._verify_generated_sources(project, cancel)
                check_log()
        return target

    def frame(self, project, frame_index, width=640) -> bytes:
        if not 0 <= frame_index < project.duration_frames:
            raise RenderError('Frame is outside the timeline.')
        if width < 2:
            raise RenderError('Preview width must be at least 2 pixels.')
        path = self.preview(project)
        result = subprocess.run([ffmpeg_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe', '-i', str(path), '-vf',
                                 f'select=eq(n\\,{int(frame_index)}),scale={int(width)}:-1',
                                 '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1'],
                                capture_output=True, timeout=self.timeout)
        if result.returncode or not result.stdout:
            raise RenderError(result.stderr.decode(errors='replace') or 'No preview frame.')
        return result.stdout
