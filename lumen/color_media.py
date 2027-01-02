"""Bounded-memory 16-bit media bridge to the owned float32 grading evaluator.

Only this codec boundary quantizes/clamps. Arithmetic inside apply_grade stays float.
"""
from __future__ import annotations
from . import media_process as subprocess
import json
import re
import hashlib
import os
import shutil
import tempfile
import threading
import time
import numpy as np
from . import color
from .media import (
    APPLE_CUSTOM_GAMMA_TAG, apple_log_stream_with_range, ffmpeg_binary, ffprobe_binary,
)
from .log_axis import decoder_options, rgb_permutation
from .color_source import APPLE_LOG_ENCODING, source_color_from_stream


def read_source_color(source, timeout, error_type, input_encoding="rec709", *, run_process=None):
    """Re-read and validate actual source metadata, including cached renders."""
    entries = 'stream=pix_fmt,color_range,color_space,color_transfer,color_primaries:stream_side_data'
    if input_encoding == APPLE_LOG_ENCODING:
        # Include only the relevant MOV tag; ordinary SDR probes are unchanged.
        entries += f':stream=codec_name,codec_tag_string:stream_tags=rotate:format_tags={APPLE_CUSTOM_GAMMA_TAG}'
    try:
        result = (run_process or subprocess.run)([
            ffprobe_binary(), '-v', 'error', '-select_streams', 'V:0',
            '-show_entries', entries,
            '-of', 'json', '-protocol_whitelist', 'file,pipe', str(source)],
            capture_output=True, text=True, timeout=min(timeout, 30))
    except subprocess.TimeoutExpired as exc:
        raise error_type('Render timed out inspecting source color format.') from exc
    if result.returncode:
        raise error_type(result.stderr or 'Cannot inspect source color format.')
    try:
        data = json.loads(result.stdout)
        if not isinstance(data, dict) or not isinstance(data.get('streams'), list) or len(data['streams']) != 1:
            raise ValueError('Expected one video stream')
        if input_encoding == APPLE_LOG_ENCODING:
            stream = data['streams'][0]
            if not isinstance(stream, dict):
                raise ValueError('Malformed video color metadata')
            stream = apple_log_stream_with_range(source, stream, data.get('format'), 'V:0',
                                                 timeout=timeout, run_process=run_process)
            return source_color_from_stream(stream, input_encoding=input_encoding)
        return source_color_from_stream(data['streams'][0])
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise error_type(f'Cannot interpret source color metadata: {exc}') from exc


def _expand_rgb16():
    """Expand 16..235 studio code values on each G/B/R plane exactly once.

    zscale can leave RGB-to-RGB range conversions untouched. Map each plane
    to an independent 16-bit luma plane instead, with no matrix conversion.
    Only luma is kept. The two dummy chroma planes never reach the result.
    """
    channels = [
        f'[in{plane}]mergeplanes=format=yuv444p16le:map0p={plane},'
        'zscale=matrixin=709:matrix=709:rangein=limited:range=full:dither=none,'
        f'format=yuv444p16le[out{plane}]'
        for plane in range(3)]
    return [
        'format=gbrp16le',
        'split=3[in0][in1][in2];' + ';'.join(channels) +
        ';[out0][out1][out2]mergeplanes=format=gbrp16le:map1s=1:map2s=2',
        'setparams=range=full:colorspace=gbr',
        'format=rgb48le',
    ]


def source_rgb_filters(source, timeout, error_type, source_color=None):
    """Normalize SDR, HDR (HLG/PQ) and Wide-Gamut (BT.2020/P3) inputs to Rec.709 RGB16."""
    info = source_color or read_source_color(source, timeout, error_type)
    if info.needs_tonemap:
        # DaVinci-style HDR (HLG / PQ / Dolby Vision) -> Linear -> Hable tone-map -> Rec.709 RGB16
        p = info.primaries_zscale
        return [
            f'zscale=t=linear:npl=100:pin={p}:tin={info.transfer_zscale}:min={info.matrix}:rin={info.range}:p={p}:m=gbr:r=full',
            'format=gbrpf32le',
            'tonemap=tonemap=hable:desat=0.0',
            f'zscale=pin={p}:tin=linear:min=gbr:rin=full:p=709:t=709:m=gbr:r=full',
            'format=rgb48le',
        ]
    if info.primaries_zscale != '709' or info.transfer_zscale != '709':
        # Wide-gamut SDR (BT.2020 / Display P3 / DCI-P3 / BT.601 primaries) -> Rec.709 RGB16
        return [
            f'zscale=pin={info.primaries_zscale}:tin={info.transfer_zscale}:min={info.matrix}:rin={info.range}:p=709:t=709:m=gbr:r=full',
            'format=gbrp16le',
            'format=rgb48le',
        ]
    if info.is_rgb:
        if info.range == 'limited':
            return _expand_rgb16()
        return ['format=rgb48le']
    return [f'zscale=matrixin={info.matrix}:matrix=gbr:rangein={info.range}:range=full',
            'format=gbrp16le', *rgb_permutation(info.log_turn), 'format=rgb48le']


def fitted_picture_filters(width, height, source_color=None):
    """Fit the decoder's display-oriented source to the canvas before padding."""
    # source_rgb_filters has already applied matrix and range conversion.
    # swscale can internally go through YUV when resizing packed RGB48,
    # changing even solid colours. Stay planar for both RGB16 resizes.
    w, h = int(width), int(height)
    if w < 1 or h < 1:
        raise ValueError('Invalid picture dimensions')
    return [
        'format=gbrp16le', "zscale=w='max(1,trunc(iw*sar))':h=ih", 'setsar=1',
        f"zscale=w='max(1,min({w},round({h}*iw/ih)))':h='max(1,min({h},round({w}*ih/iw)))'",
        'format=gbrp16le', 'format=rgb48le',
    ]


def split_picture_filters(width, height, split_side):
    """Fit a split-screen source to its panel with a centered cover crop."""
    if split_side not in ('left', 'right', 'top', 'bottom'):
        raise ValueError('Invalid split-screen side')
    w, h = int(width), int(height)
    panel_w = w // 2 if split_side in ('left', 'right') else w
    panel_h = h if split_side in ('left', 'right') else h // 2
    return [
        'format=gbrp16le', "zscale=w='max(1,trunc(iw*sar))':h=ih", 'setsar=1',
        f"zscale=w='max({panel_w},round({panel_h}*iw/ih))':"
        f"h='max({panel_h},round({panel_w}*ih/iw))'",
        f'crop={panel_w}:{panel_h}:(iw-{panel_w})/2:(ih-{panel_h})/2',
        'format=gbrp16le', 'format=rgb48le',
    ]


def decoder_identity(cancel, error_type, cancelled_type):
    """Content identity for geometry/render caches when the external binary changes."""
    executable = shutil.which(ffmpeg_binary())
    if executable is None:
        raise error_type('Cannot locate the external FFmpeg executable.')
    from pathlib import Path
    path = Path(executable).resolve(strict=True)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            if cancel is not None and cancel.is_set():
                raise cancelled_type('Render cancelled.')
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise error_type('FFmpeg changed while its restoration cache identity was being checked.')
    return str(path), digest.hexdigest()


def active_picture_size(source, spatial_filters, width, height, timeout, cancel,
                        error_type, cancelled_type, *, bounded_input=False):
    """Measure the actual unpadded decoder geometry without guessing SAR/rotation.

    FFmpeg resolves its own autorotation, scale-expression truncation and aspect
    fit rounding. A one-frame framecrc header exposes those exact dimensions;
    its pixel payload is discarded and is never used as a restoration input.
    Both the probe and the delivered decoder use the identical spatial chain.
    """
    restrictions = []
    if bounded_input:
        from .source_viewer import MAX_SOURCE_PIXELS, SAFE_INPUT_FORMATS
        restrictions = ['-format_whitelist', SAFE_INPUT_FORMATS, '-max_pixels', str(MAX_SOURCE_PIXELS),
                        '-filter_threads', '1']
    began = time.monotonic()
    process = None
    with tempfile.TemporaryFile() as result, tempfile.TemporaryFile() as log:
        try:
            if cancel is not None and cancel.is_set():
                raise cancelled_type('Render cancelled.')
            process = subprocess.Popen([
                ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                '-protocol_whitelist', 'file,pipe',
                *restrictions, *decoder_options(spatial_filters), '-i', str(source), '-map', '0:V:0', '-an',
                '-vf', ','.join(spatial_filters), '-frames:v', '1', '-c:v', 'rawvideo',
                '-threads', '1', '-pix_fmt', 'rgb48le', '-f', 'framecrc', 'pipe:1'],
                stdout=result, stderr=log)
            while process.poll() is None:
                if max(os.fstat(result.fileno()).st_size, os.fstat(log.fileno()).st_size) > 65536:
                    raise error_type('Active picture probe exceeded its output budget.')
                if cancel is not None and cancel.is_set():
                    raise cancelled_type('Render cancelled.')
                if time.monotonic() - began > timeout:
                    raise error_type('Render timed out inspecting active picture geometry.')
                time.sleep(.025)
            if cancel is not None and cancel.is_set():
                raise cancelled_type('Render cancelled.')
            if max(os.fstat(result.fileno()).st_size, os.fstat(log.fileno()).st_size) > 65536:
                raise error_type('Active picture probe exceeded its output budget.')
            if process.returncode:
                log.seek(0)
                raise error_type(log.read(65536)[-6000:].decode(errors='replace')
                                 or 'Cannot inspect active picture geometry.')
            result.seek(0)
            header = result.read(16384).decode(errors='replace')
            matches = re.findall(r'^#dimensions 0: (\d+)x(\d+)\s*$', header, re.MULTILINE)
            if len(matches) != 1:
                raise error_type('Decoder did not report active picture dimensions.')
            active_width, active_height = map(int, matches[0])
            if not (1 <= active_width <= width and 1 <= active_height <= height):
                raise error_type('Active picture geometry exceeds the project canvas.')
            return active_width, active_height
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()


def normalized_restoration(settings, active_size, width, height, cancel, cancelled_type):
    """Restore active picture only; synthetic letterbox pixels never enter kernels."""
    from .restoration import apply_restoration
    active_width, active_height = active_size
    left, top = (width - active_width) // 2, (height - active_height) // 2
    if min(active_width, active_height) < 1 or min(left, top) < 0:
        raise ValueError('Invalid restoration active picture geometry')

    def check():
        if cancel is not None and cancel.is_set():
            raise cancelled_type('Render cancelled.')

    def transform(rgb):
        check()
        picture = rgb[top:top + active_height, left:left + active_width]
        restored = apply_restoration(picture, settings, cancel=check)
        check()
        if (not isinstance(restored, np.ndarray) or restored.shape != picture.shape
                or restored.dtype != np.float32 or not np.isfinite(restored).all()):
            raise ValueError('Invalid float restoration output')
        if (active_width, active_height) == (width, height):
            return restored
        canvas = rgb.copy()
        canvas[top:top + active_height, left:left + active_width] = restored
        return canvas
    return transform


def grade_segment(source, target, grade, width, height, trim_filters, rate,
                  timeout, cancel, error_type, cancelled_type, sample_indices=None,
                  decode_size=None, pre_grade_transform=None, normalized_transform=None,
                  post_grade_transform=None,
                  preserve_decoded_frames=False, output_frame_offset=0, bounded_preview=False,
                  input_seek_seconds=None, input_duration_seconds=None, alpha_transform=None,
                  expected_frames=None, output_fd=None):
    """Preserve compiler frame selection, grading one RGB48 frame at a time."""
    processes = []
    finished = threading.Event()
    failures = []
    began = time.monotonic()

    def stop():
        for process in processes:
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

    def check_grade():
        # Spatial matte processing checks this between bounded tiles rather
        # than waiting for the entire frame after the watcher stops FFmpeg.
        if cancel is not None and cancel.is_set():
            raise cancelled_type('Render cancelled.')
        if failures:
            raise failures[0]
        if time.monotonic() - began > timeout:
            raise error_type('Render timed out during float grading.')

    def watch():
        while not finished.wait(.025):
            if cancel is not None and cancel.is_set():
                failures.append(cancelled_type('Render cancelled.'))
                stop()
                return
            if time.monotonic() - began > timeout:
                failures.append(error_type('Render timed out during float grading.'))
                stop()
                return

    with tempfile.TemporaryFile() as decode_log, tempfile.TemporaryFile() as encode_log:
        watcher = None
        try:
            # Bounded playback still decodes from source origin to preserve the
            # original frame grid. Cap decoder parallelism without touching the
            # grade, FFV1 bridge, export, or strict transition decode path.
            decode_threads = '4' if (bounded_preview or input_seek_seconds) else '1'
            seek_args = []
            if input_seek_seconds is not None and input_seek_seconds > 0:
                seek_args += ['-ss', format(float(input_seek_seconds), '.12g')]
            if input_duration_seconds is not None and input_duration_seconds > 0:
                seek_args += ['-t', format(float(input_duration_seconds), '.12g')]
            decoder = subprocess.Popen([
                ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', decode_threads,
                '-protocol_whitelist', 'file,pipe', *seek_args, *decoder_options(trim_filters), '-i', str(source),
                '-map', '0:V:0', '-an', '-vf', ','.join(trim_filters + ['format=rgb48le']),
                '-threads', '1', *(['-fps_mode', 'passthrough'] if preserve_decoded_frames else []),
                '-f', 'rawvideo', '-pix_fmt', 'rgb48le', 'pipe:1'],
                stdout=subprocess.PIPE, stderr=decode_log)
            processes.append(decoder)
            encoder = subprocess.Popen([
                ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-threads', '1',
                '-f', 'rawvideo', '-pix_fmt', 'rgba64le' if alpha_transform else 'rgb48le', '-s', f'{width}x{height}',
                '-r', rate, '-color_range', 'pc', '-color_primaries', 'bt709',
                '-color_trc', 'bt709', '-colorspace', 'rgb',
                '-protocol_whitelist', 'file,pipe', '-i', 'pipe:0', '-an', '-c:v', 'ffv1', '-level', '3',
                '-pix_fmt', 'gbrap16le' if alpha_transform else 'gbrp16le', '-threads', '1', '-color_range', 'pc',
                '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'rgb',
                '-f', 'matroska', str(target) if output_fd is None else f'/dev/fd/{output_fd}'],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encode_log,
                **({'pass_fds': (output_fd,)} if output_fd is not None else {}))
            processes.append(encoder)
            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            decode_width, decode_height = decode_size or (width, height)
            frame_bytes = decode_width * decode_height * 6
            # Retime samples a globally normalized source-frame grid. Never
            # restart the sampling phase at a split or fractional source trim.
            requested = iter(sample_indices) if sample_indices is not None else None
            wanted = next(requested, None) if requested is not None else None
            decoded_index = 0
            emitted = 0
            while True:
                if cancel is not None and cancel.is_set():
                    raise cancelled_type('Render cancelled.')
                data = decoder.stdout.read(frame_bytes)
                if not data:
                    break
                if len(data) != frame_bytes:
                    raise error_type('Incomplete RGB48 frame from decoder.')
                source_frame_index = decoded_index
                decoded_index += 1
                repeats = 1
                if requested is not None:
                    repeats = 0
                    while wanted == source_frame_index:
                        repeats += 1
                        wanted = next(requested, None)
                    if not repeats:
                        continue
                rgb = np.frombuffer(data, dtype='<u2').reshape(decode_height, decode_width, 3).astype(np.float32)
                rgb /= np.float32(65535)
                if pre_grade_transform is not None:
                    rgb = pre_grade_transform(rgb, source_frame_index)
                    if rgb.shape != (height, width, 3) or rgb.dtype != np.float32 or not np.isfinite(rgb).all():
                        raise error_type('Invalid float picture transform output.')
                options = {}
                if normalized_transform is not None:
                    options['normalized_transform'] = normalized_transform
                if grade.qualifier.enabled and (grade.qualifier.matte_smoothing
                                                or grade.qualifier.matte_morphology):
                    options['cancel'] = check_grade
                # Animation belongs to each OUTPUT timeline frame, not the
                # decoded source frame. Slow motion may repeat one source
                # picture but must evaluate a different window on every repeat.
                # Preserve the historical grade-once path exactly for static
                # settings, including disabled creative corrections.
                animated = bool(grade.qualifier.window_keyframes)
                if not animated:
                    graded = color.apply_grade(rgb, grade, **options)
                    if post_grade_transform is not None:
                        graded = post_grade_transform(graded)
                        if graded.shape != (height, width, 3) or graded.dtype != np.float32 or not np.isfinite(graded).all():
                            raise error_type('Invalid float picture transform output.')
                    if cancel is not None and cancel.is_set():
                        raise cancelled_type('Render cancelled.')
                    encoded = np.rint(np.clip(graded, 0, 1) * np.float32(65535)).astype('<u2')
                for _ in range(repeats):
                    if animated:
                        from .window_animation import evaluate_grade
                        check_grade()
                        frame_grade = evaluate_grade(grade, emitted + output_frame_offset)
                        graded = color.apply_grade(rgb, frame_grade, **options)
                        if post_grade_transform is not None:
                            graded = post_grade_transform(graded)
                            if graded.shape != (height, width, 3) or graded.dtype != np.float32 or not np.isfinite(graded).all():
                                raise error_type('Invalid float picture transform output.')
                        check_grade()
                        # The sole post-restoration/grade clamp remains the
                        # SDR intermediate boundary, never a working clamp.
                        encoded = np.rint(np.clip(graded, 0, 1) * np.float32(65535)).astype('<u2')
                    if alpha_transform is not None:
                        check_grade()
                        frame = np.empty((height, width, 4), dtype='<u2')
                        frame[:, :, :3] = encoded
                        # A despill pass may edit this frame's straight RGB.
                        # Never contaminate other repetitions of a slow clip.
                        frame[:, :, 3] = alpha_transform(frame[:, :, :3], emitted + output_frame_offset)
                        check_grade()
                    else:
                        frame = encoded
                    encoder.stdin.write(frame.tobytes())
                    emitted += 1
            if requested is not None and wanted is not None:
                raise error_type('Source ended before the requested retime frame.')
            if expected_frames is not None and emitted != expected_frames:
                raise error_type('PNG sequence frame data or count is invalid.')
            if emitted == 0:
                raise error_type('No picture frames were decoded for this clip.')
            encoder.stdin.close()
            decoder.wait()
            encoder.wait()
            if failures:
                raise failures[0]
            if decoder.returncode or encoder.returncode:
                decode_log.seek(0); encode_log.seek(0)
                detail = (decode_log.read() + encode_log.read()).decode(errors='replace')[-6000:]
                if 'No such filter' in detail and 'zscale' in detail:
                    detail = 'This FFmpeg build needs the zscale (libzimg) filter for precise SDR color conversion. ' + detail
                raise error_type(detail)
        except Exception as exc:
            if failures:
                raise failures[0] from exc
            # The watcher may kill FFmpeg between the cancellation check and
            # the next pipe write. Preserve cancellation semantics instead of
            # leaking a platform-specific BrokenPipe.
            if cancel is not None and cancel.is_set():
                raise cancelled_type('Render cancelled.') from exc
            if isinstance(exc, error_type):
                raise
            raise error_type(f'Float grading failed: {exc}') from exc
        finally:
            finished.set()
            stop()
            if watcher is not None:
                watcher.join(timeout=2)
            for process in processes:
                process.wait()
                if process.stdout:
                    process.stdout.close()
                if process.stdin and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
