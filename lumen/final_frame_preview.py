"""Bounded final H.264/preview-composition SDR still, before video encoding.

The direct path handles ordinary clips. Masks, keys, blends and FX layers
reuse the range compiler on a detached picture-only window. Neither path
publishes a playback cache or decodes timeline audio. A decoder may still
traverse earlier source frames to preserve the renderer's timestamp phase.

The legacy renderer remains the independent reference. Its final 8-bit YUV420
composition order/precision is reproduced here, not replaced by an RGB blend.
Input normalization and full-canvas grading use the existing one-frame ingress;
its float output crosses the SAME round/clamp RGB16 boundary as grade_segment.
Stabilized Apple Log uses the native-grid final graph for a single frame.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from .log_stabilization import active_log, validate_log_stabilization
from .color_picker_source import (
    _grade_lut_identity, _source_identity, _run, PickerSourceError,
    PickerSourceCancelled,
)
from .frame_grade_preview import capture_grade_preview_snapshot
from .lut_contract import active_layer_lut
from .media import ffmpeg_binary, ffprobe_binary

MAX_LONG_EDGE = 1920
MAX_SHORT_EDGE = 1080
MAX_TIMEOUT = 120.0
FALLBACK = 'Use the existing Build preview for this project/frame.'
SELF_CONTAINED_ERROR = ('Final-frame preview requires verified self-contained sources; '
                        'manifests and external-reference formats are unsupported.')


class FinalFramePreviewError(ValueError):
    pass


class FinalFramePreviewCancelled(FinalFramePreviewError):
    pass


@dataclass(frozen=True)
class FinalFrameIdentity:
    project_signature: str
    timeline_frame: int
    dependencies: tuple


@dataclass(frozen=True)
class FinalFrameWork:
    """Emitted picture work, NOT a claim of random-access source decoding."""
    active_clip_ids: tuple[str, ...]
    source_frames: tuple[int, ...]
    graded_frames: int
    sticker_frames: int
    composite_frames: int
    intermediate_bytes: int
    source_decode_may_traverse_earlier_frames: bool = True


@dataclass(frozen=True)
class FinalFrameSnapshot:
    width: int
    height: int
    rgb_bytes: bytes
    yuv420p: bytes
    identity: FinalFrameIdentity
    work: FinalFrameWork
    stage: str = 'final_composite_sdr'


def project_signature(project):
    """Pure in-memory identity; safe for UI generation guards (no filesystem)."""
    return hashlib.sha256(json.dumps(asdict(project), sort_keys=True,
                                    default=str).encode()).hexdigest()


def _check(cancel, deadline):
    if cancel is not None and cancel.is_set():
        raise FinalFramePreviewCancelled('Final-frame preview cancelled.')
    if time.monotonic() >= deadline:
        raise FinalFramePreviewError('Final-frame preview timed out. ' + FALLBACK)


class _Guard:
    def __init__(self, cancel, deadline):
        self.cancel, self.deadline = cancel, deadline

    def is_set(self):
        _check(self.cancel, self.deadline)
        return False


def _deadline(timeout):
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise FinalFramePreviewError('Final-frame timeout must be positive and finite.')
    return time.monotonic() + min(timeout, MAX_TIMEOUT)


def _plan(project, frame, *, monitor=False):
    # validate may canonicalize master gain; callers supply a detached project.
    project.validate()
    short_edge, long_edge = sorted((project.width, project.height))
    # The main monitor already supports native UHD stills. Keep the separate
    # final-frame inspector's published 1080p budget unchanged.
    scale = 2 if monitor else 1
    if (long_edge > MAX_LONG_EDGE * scale or short_edge > MAX_SHORT_EDGE * scale
            or project.width % 2 or project.height % 2):
        raise FinalFramePreviewError('Final-frame preview requires an even SDR canvas '
                                     'with short edge at most 1080 and long edge at most 1920. ' + FALLBACK)
    if type(frame) is not int or not 0 <= frame < project.duration_frames:
        raise FinalFramePreviewError('Choose an existing integer timeline frame. ' + FALLBACK)
    from .video_transition import plan_video_transitions
    if any(p.start <= frame < p.end for p in plan_video_transitions(project)):
        raise FinalFramePreviewError('Final-frame preview does not support an active '
                                     'video transition. ' + FALLBACK)
    v_order = {tid: idx for idx, tid in enumerate(project.video_tracks)}
    clips = tuple(sorted((c for c in project.clips if project.is_video_track(c.track) and c.start <= frame < c.end),
                         key=lambda c: (v_order.get(c.track, c.track), c.start, c.id)))
    media = {m.id: m for m in project.media}
    for clip in clips:
        if active_log(clip):
            try:
                validate_log_stabilization(project, clip, media[clip.media_id])
            except ValueError as exc:
                raise FinalFramePreviewError(str(exc)) from exc
        elif clip.stabilization.enabled and clip.stabilization.strength > 0:
            raise FinalFramePreviewError('Final-frame preview does not support active '
                                         'stabilization. ' + FALLBACK)
        elif (clip.grade.input_encoding == 'apple_log_bt2020'
              or media[clip.media_id].input_encoding == 'apple_log_bt2020'):
            raise FinalFramePreviewError('Final-frame preview currently supports original '
                                         'SDR input, not Apple Log. ' + FALLBACK)
    overlays = tuple(o for o in project.overlays if o.enabled and o.start <= frame < o.end)
    captions = tuple(c for c in project.captions if c.start <= frame < c.end)
    return clips, overlays, captions


def _dependencies(project, frame, guard, deadline, *, monitor=False):
    """Worker-only content verification of active LUTs/assets and source identity.

    Media stat identities follow the existing strict one-frame ingress; LUTs,
    sticker manifests and ALL pack frames are content-verified on every pass.
    No audio file is opened. Unrelated tail media/assets are not inspected.
    """
    clips, overlays, captions = _plan(project, frame, monitor=monitor)
    media = {m.id: m for m in project.media}
    dependencies, assets, checked_formats = [], {}, {}
    for clip in clips:
        guard.is_set()
        identity = _source_identity(media[clip.media_id].path)
        if identity not in checked_formats:
            checked_formats[identity] = _self_contained_source(identity[0], guard, deadline)
        dependencies.append(('source', clip.id, identity, checked_formats[identity]))
        dependencies.append(('lut', clip.id, _grade_lut_identity(clip.grade, guard, deadline)))
    for layer in project.effect_clips:
        if layer.start <= frame < layer.end and active_layer_lut(layer):
            dependencies.append(('layer_lut', layer.id, _grade_lut_identity(layer.grade, guard, deadline)))
    from .sticker_assets import verify_sticker
    for overlay in overlays:
        guard.is_set()
        asset = verify_sticker(overlay.asset_path, overlay.asset_sha256, cancel=guard)
        assets[overlay.id] = asset
        dependencies.append(('sticker', overlay.id, _source_identity(overlay.asset_path),
                             asset.digest, tuple(asset.frame_sha256),
                             tuple(_source_identity(p) for p in asset.frames)))
    if captions:
        from .caption_render import font_identity
        # font selection and stat checks happen off the GUI thread; copied font
        # bytes are immutable for this capture and rechecked before publication.
        identity = font_identity(project.caption_style, check=guard.is_set)
        dependencies.append(('font', identity, _source_identity(identity[0])))
    guard.is_set()
    return tuple(dependencies), assets


def _self_contained_source(path, guard, deadline):
    """Reject indirect demuxers BEFORE they can follow untracked media inputs.

    The shared source-viewer allowlist admits plain containers/images, never
    concat/HLS/DASH/image sequences. Protocol limits alone would still permit
    local playlists whose children can change without touching the manifest.
    This is metadata inspection only; no audio stream is decoded or processed.
    """
    from .source_viewer import SAFE_INPUT_FORMATS
    try:
        raw = _run([ffprobe_binary(), '-v', 'error', '-show_entries', 'format=format_name',
                    '-of', 'json', '-protocol_whitelist', 'file,pipe',
                    '-format_whitelist', SAFE_INPUT_FORMATS, str(path)], 65536, guard, deadline)
        data = json.loads(raw)
        formats = tuple(sorted(set(data.get('format', {}).get('format_name', '').split(','))))
        if not formats or not set(formats) <= set(SAFE_INPUT_FORMATS.split(',')):
            raise ValueError('Unsupported source container')
        guard.is_set()
        return formats
    except (PickerSourceError, ValueError, TypeError, AttributeError) as exc:
        guard.is_set()
        raise FinalFramePreviewError(SELF_CONTAINED_ERROR + ' ' + FALLBACK) from exc


def verify_final_frame_preview(snapshot, project, timeline_frame, cancel=None, timeout=30):
    """Worker-only revalidation. Never call on the GUI thread."""
    deadline = _deadline(timeout)
    guard = _Guard(cancel, deadline)
    try:
        guard.is_set()
        if (not isinstance(snapshot, FinalFrameSnapshot)
                or timeline_frame != snapshot.identity.timeline_frame
                or project_signature(project) != snapshot.identity.project_signature):
            return False
        detached = deepcopy(project)
        if project_signature(detached) != snapshot.identity.project_signature:
            return False
        dependencies, _ = _dependencies(detached, timeline_frame, guard, deadline)
        return (dependencies == snapshot.identity.dependencies
                and project_signature(project) == snapshot.identity.project_signature)
    except FinalFramePreviewCancelled:
        raise
    except Exception:
        guard.is_set()
        return False


def _raw_input(path, project, pixel_format):
    return ['-f', 'rawvideo', '-pixel_format', pixel_format,
            '-video_size', f'{project.width}x{project.height}',
            '-framerate', f'{project.fps_num}/{project.fps_den}',
            '-color_range', 'pc', '-color_primaries', 'bt709',
            '-color_trc', 'bt709', '-colorspace', 'rgb',
            '-protocol_whitelist', 'file,pipe', '-i', str(path)]


def _picture_graph(project, frame, clips, inputs, directory, guard, source_frames):
    """Mirror only the frozen renderer's H.264 visual branches, at one frame."""
    rate = f'{project.fps_num}/{project.fps_den}'
    width, height = project.width, project.height
    graph = [f'color=c=black:s={width}x{height}:r={rate},trim=end_frame=1,'
             'setsar=1,format=yuv420p[base]']
    video = 'base'
    written = 0
    from .beauty import apply_beauty_rgb, has_active_beauty
    from .overlay_render import effect_filters, has_active_alpha_effect, has_active_rgb8_effect
    from .vignette_shape import has_active_shaped_vignette
    from .clip_transform import transform_filters
    from .clip_composite import clip_composite_filters
    for index, clip in enumerate(clips):
        guard.is_set()
        snapshot = capture_grade_preview_snapshot(project, clip.id, frame, guard,
                                                 max(.001, guard.deadline - time.monotonic()))
        source_frames.append(snapshot.source_frame)
        active_size = snapshot.active_rect[2:] if clip.composite.split_side else None
        # EXACT grade_segment boundary, including full HWC animation/restoration & portrait beauty.
        graded_frame = apply_beauty_rgb(snapshot.frame, clip.beauty) if has_active_beauty(clip) else snapshot.frame
        encoded = np.rint(np.clip(graded_frame, 0, 1) * np.float32(65535)).astype('<u2')
        # FFV1 grade caches expose planar GBR16. Feeding the identical planar
        # bytes pins the same input format negotiation without an encoder/cache.
        raw = encoded[..., [1, 2, 0]].transpose(2, 0, 1).tobytes()
        path = directory / f'grade-{index}.gbrp16'
        path.write_bytes(raw)
        written += len(raw)
        del snapshot, encoded, raw
        inputs += _raw_input(path, project, 'gbrp16le')
        shaped = has_active_shaped_vignette(clip.effects) or has_active_rgb8_effect(clip.effects)
        alpha_rgb8 = has_active_alpha_effect(clip.effects)
        composite = bool(clip.motion_keyframes) or not clip.composite.is_legacy()
        use_composite = composite or (alpha_rgb8 and not clip.transform.is_identity())
        if composite and not any(e.enabled and e.amount > 0 for e in clip.effects):
            vf = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0', 'format=gbrp16le', 'setsar=1']
        elif shaped or alpha_rgb8 or composite:
            vf = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0', 'format=gbrp', 'setsar=1']
        else:
            vf = ['setpts=PTS-STARTPTS', f'fps=fps={rate}:start_time=0',
                  f'scale={width}:{height}:force_original_aspect_ratio=decrease:in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv',
                  f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black', 'setsar=1']
        # Active portrait mattes use _range_picture_graph. Disabled mattes
        # must not reach FFmpeg's colour-only effect vocabulary.
        filters = effect_filters([e for e in clip.effects if e.kind != 'portrait_cutout'],
                                 pad_prefix=f'c{index}_')
        if composite and not shaped and not alpha_rgb8:
            ordered = []
            for item in filters:
                ordered.extend(['format=rgb24', item, 'format=gbrp']
                               if item.startswith('vignette=') else [item])
            filters = ordered
        vf += filters
        next_video = f'over{index}'
        if use_composite:
            main, layer, over = clip_composite_filters(clip.composite, clip.transform, width, height,
                                                      high_bit=False, motion_keys=clip.motion_keyframes,
                                                      preserve_source_alpha=alpha_rgb8, active_size=active_size)
            # Keep the actual expression and its floating arithmetic. Replacing
            # only the trusted N token preserves clip-local time at arbitrary
            # seeks without generating all preceding compositor frames.
            layer = re.sub(r'\bN\b', str(frame - clip.start), layer)
            vf += [layer, 'setpts=PTS+0']
            graph += [f'[{index}:V:0]' + ','.join(vf) + f'[v{index}]',
                      f'[{video}]{main}[compositebase{index}]']
            first, comma, tail = over.partition(',')
            graph += [f'[compositebase{index}][v{index}]' + first + ":enable='1'" + comma + tail + f'[{next_video}]']
        else:
            vf += transform_filters(clip.transform, width, height)
            if alpha_rgb8:
                vf += ['scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv',
                       'format=yuva420p', 'setpts=PTS+0']
            else:
                if shaped:
                    vf += ['scale=out_color_matrix=bt709:in_range=full:out_range=tv']
                vf += ['format=yuv420p', 'setpts=PTS+0']
            graph += [f'[{index}:V:0]' + ','.join(vf) + f'[v{index}]',
                      f"[{video}][v{index}]overlay=eof_action=pass:repeatlast=0:shortest=0:enable='1'[{next_video}]"]
        video = next_video
    return graph, video, written


def _needs_range_graph(project, frame, clips):
    from .clip_mask import has_active_mask, has_active_spatial_key
    return (any(active_log(c) for c in clips)
            or any(ec.enabled and ec.start <= frame < ec.end
                and (active_layer_lut(ec) or any(e.enabled and e.amount > 0 for e in ec.effects))
                for ec in project.effect_clips)
            or any(has_active_mask(c) or has_active_spatial_key(c)
                   or c.composite.blend_mode != 'normal'
                   or any(e.enabled and e.kind in ('portrait_cutout', 'ghost_trail')
                          and e.amount > 0 for e in c.effects)
                   for c in clips))


def _range_picture_graph(project, frame, clips, inputs, guard, source_frames, cleanup):
    """Use the actual SDR composition graph for picture layers prior to titles.

    Preserve original clip clocks. Detach audio-only sources and editorial
    links so a still never needs audio history or opens a missing soundtrack.
    Keep temporary FFV1 inputs alive until the outer graph has been evaluated.
    """
    from .range_preview import _RangeEngine, _guard, _size
    active_fx = [ec for ec in project.effect_clips if ec.enabled and ec.start <= frame < ec.end]
    pictures = replace(project, clips=[replace(c, muted=True) for c in clips],
                       av_links=[], clip_groups=[], timeline_markers=[], video_transitions=[], audio_crossfades=[],
                       solo_track_id=None, solo_original_mutes={}, effect_clips=active_fx,
                       muted_tracks=[], track_clip_mutes={}, audio_strips={},
                       overlays=[], captions=[])
    for c in clips:
        source_frames.append(math.floor(c.timing.source_in + (frame - c.start) * c.speed))
    # Motion trails need a short history. Never cross a clip boundary or
    # touch dependencies outside the active frame's verified source set.
    echo = any(e.kind == 'ghost_trail' and e.enabled and e.amount > 0
               for item in (*clips, *active_fx) for e in item.effects)
    history = min([9, int(project.fps * 10) - 1, *(frame - c.start for c in clips)]) if echo else 0
    start = frame - max(0, history)
    range_guard = _guard(guard.cancel, max(.001, guard.deadline - time.monotonic()))
    engine = _RangeEngine(range_guard, None)
    cleanup.callback(engine.close)
    video_inputs, graph, _ = engine._compile(pictures, cancel=range_guard,
                                             frame_window=(start, frame + 1),
                                             filter_complex_threads=1, _monitor_still=True)
    guard.is_set()
    inputs.extend(video_inputs)
    # Only the mixer's own generated silence remains. Consume it locally,
    # then append the normal single-frame sticker and title pipeline.
    selected = f'[vout]trim=start_frame={frame-start}:end_frame={frame-start+1},setpts=PTS-STARTPTS[composed]'
    return [graph, '[aout]anullsink', selected], 'composed', _size(engine._cache_dir.name)


def capture_final_frame_preview(project, timeline_frame, cancel=None, timeout=120, *, _monitor=False):
    """Return one immutable original-canvas final SDR/no-audio snapshot.

    Uses active picture layers and one sticker composite; no MP4 or full
    clip/timeline intermediates. All temporary data is request-owned and removed
    on success, cancellation, deadline or failure. UI publication needs its own
    generation guard and worker revalidation, because edits can follow capture.
    """
    deadline = _deadline(timeout)
    guard = _Guard(cancel, deadline)
    guard.is_set()
    try:
        signature = project_signature(project)
        project = deepcopy(project)
        if project_signature(project) != signature:
            raise FinalFramePreviewError('The project changed while detaching the requested frame. Refresh again.')
        clips, overlays, captions = _plan(project, timeline_frame, monitor=_monitor)
        dependencies, assets = _dependencies(project, timeline_frame, guard, deadline, monitor=_monitor)
        from .clip_composite import (verify_clip_composite_support,
                                     verify_clip_motion_support,
                                     ensure_composite_rgb8_blur_support)
        composite = any(c.motion_keyframes or not c.composite.is_legacy() for c in clips)
        if composite:
            verify_clip_composite_support(False, max(.001, deadline-time.monotonic()), guard,
                                          FinalFramePreviewError, FinalFramePreviewCancelled)
            if any(c.motion_keyframes for c in clips):
                verify_clip_motion_support(False, max(.001, deadline-time.monotonic()), guard,
                                           FinalFramePreviewError, FinalFramePreviewCancelled)
        # The full compiler pins this process-global SIMD choice from the
        # whole project's metadata. Keep it even for an inactive tail clip:
        # otherwise RGB sticker conversion can differ by one chroma code.
        scalar_blur = any((c.motion_keyframes or not c.composite.is_legacy())
                          and any(e.enabled and e.kind == 'blur' and e.amount > 0 for e in c.effects)
                          for c in project.clips if project.is_video_track(c.track))
        if scalar_blur:
            ensure_composite_rgb8_blur_support(max(.001, deadline-time.monotonic()), guard,
                                               FinalFramePreviewError, FinalFramePreviewCancelled)
        from . import render_work
        scratch = render_work.temporary('cutcat-final-frame-', render_work.still_entry)
        with scratch as name, ExitStack() as cleanup:
            directory = Path(name)
            inputs, source_frames = [], []
            if _needs_range_graph(project, timeline_frame, clips):
                graph, video, written = _range_picture_graph(
                    project, timeline_frame, clips, inputs, guard, source_frames, cleanup)
            else:
                graph, video, written = _picture_graph(project, timeline_frame, clips, inputs,
                                                       directory, guard, source_frames)
            if overlays:
                from .overlay_render import compose_frame, FrameImageCache
                limited = deepcopy(project)
                limited.overlays = list(overlays)
                image = compose_frame(limited, timeline_frame, assets, FrameImageCache(cancel=guard))
                path = directory / 'stickers.rgba'
                raw = bytes(image.constBits())
                path.write_bytes(raw)
                written += len(raw)
                del image, raw
                inputs += _raw_input(path, project, 'rgba')
                rate = f'{project.fps_num}/{project.fps_den}'
                sticker_index = inputs.count('-i') - 1
                graph += [f'[{sticker_index}:V:0]setpts=PTS-STARTPTS,fps=fps={rate}:start_time=0,'
                          'format=rgba,scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv,'
                          'format=yuva420p[stickers]',
                          f'[{video}][stickers]overlay=eof_action=pass:repeatlast=0:shortest=0:alpha=straight[stickered]']
                video = 'stickered'
            if captions:
                from .caption_render import caption_filters
                limited = deepcopy(project)
                limited.captions = list(captions)
                # The one-frame graph sees n=0. Rebase the cue clock itself
                # so position, highlight and enable all use the same frame.
                filters = caption_filters(limited, directory, check=guard.is_set,
                                          frame_offset=timeline_frame)
                graph += [f'[{video}]' + ','.join(filters) + '[captioned]']
                video = 'captioned'
            graph += [f'[{video}]trim=end_frame=1,setpts=PTS-STARTPTS,format=yuv420p,'
                      'setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vout]']
            graph_path = directory / 'frame.ffgraph'
            graph_path.write_text(';'.join(graph), encoding='utf-8')
            guard.is_set()
            yuv_size = project.width * project.height * 3 // 2
            yuv = _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                        '-filter_complex_threads', '1', *(['-cpuflags', '0'] if scalar_blur else []),
                        *inputs, '-/filter_complex', str(graph_path), '-map', '[vout]', '-an',
                        '-frames:v', '1', '-threads', '1', '-pix_fmt', 'yuv420p',
                        '-f', 'rawvideo', 'pipe:1'], yuv_size, guard, deadline)
            if len(yuv) != yuv_size:
                raise FinalFramePreviewError('Final composition returned an incomplete frame. ' + FALLBACK)
            # Display conversion is explicitly after the authoritative final
            # pre-encoding YUV boundary, so it cannot change graph negotiation.
            display_path = directory / 'final.yuv'
            display_path.write_bytes(yuv)
            written += len(yuv)
            rgb = _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                        '-f', 'rawvideo', '-pixel_format', 'yuv420p',
                        '-video_size', f'{project.width}x{project.height}',
                        '-color_range', 'tv', '-colorspace', 'bt709',
                        '-protocol_whitelist', 'file,pipe', '-i', str(display_path), '-an',
                        '-vf', 'scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24',
                        '-frames:v', '1', '-threads', '1', '-pix_fmt', 'rgb24',
                        '-f', 'rawvideo', 'pipe:1'], project.width * project.height * 3, guard, deadline)
            if len(rgb) != project.width * project.height * 3:
                raise FinalFramePreviewError('Final display conversion returned an incomplete frame.')
            render_work.check(scratch, contents=True)
            after, _ = _dependencies(project, timeline_frame, guard, deadline, monitor=_monitor)
            if after != dependencies:
                raise FinalFramePreviewError('A final-frame dependency changed during capture. Refresh again.')
            guard.is_set()
            return FinalFrameSnapshot(project.width, project.height, rgb, yuv,
                FinalFrameIdentity(signature, timeline_frame, dependencies),
                FinalFrameWork(tuple(c.id for c in clips), tuple(source_frames), len(clips),
                               int(bool(overlays)), 1, written))
    except FinalFramePreviewError:
        raise
    except PickerSourceCancelled as exc:
        raise FinalFramePreviewCancelled('Final-frame preview cancelled.') from exc
    except Exception as exc:
        guard.is_set()
        raise FinalFramePreviewError(f'Cannot prepare final-frame preview: {exc} {FALLBACK}') from exc


capture_final_frame_snapshot = capture_final_frame_preview
