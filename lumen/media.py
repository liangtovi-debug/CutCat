"""Local media inspection for the explicitly assigned SDR Rec.709 timeline."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import shutil
from . import media_process as subprocess
import threading
import uuid
import tempfile
from collections import OrderedDict
from fractions import Fraction
from .model import Media
from .color_source import APPLE_LOG_ENCODING, UNKNOWN_TAGS, source_color_from_stream

_PROBE_CACHE_LOCK = threading.RLock()
_PROBE_MEM_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_MAX_PROBE_MEM_CACHE = 512
_PROBE_DISK_LOADED = False
_PROBE_DISK_CACHE: OrderedDict[str, dict] = OrderedDict()
_MAX_PROBE_DISK_CACHE = 1024
_PROBE_DISK_PATH = Path.home() / '.cutcat' / 'media_probe_cache.json'


def _load_disk_probe_cache_locked() -> None:
    global _PROBE_DISK_LOADED
    if _PROBE_DISK_LOADED:
        return
    _PROBE_DISK_LOADED = True
    try:
        if _PROBE_DISK_PATH.is_file() and _PROBE_DISK_PATH.stat().st_size <= 4 * 1024 * 1024:
            raw = json.loads(_PROBE_DISK_PATH.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                for k, v in list(raw.items())[-_MAX_PROBE_DISK_CACHE:]:
                    if isinstance(k, str) and isinstance(v, dict):
                        _PROBE_DISK_CACHE[k] = v
    except Exception:
        pass


def _save_disk_probe_cache_locked() -> None:
    try:
        _PROBE_DISK_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _PROBE_DISK_PATH.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(_PROBE_DISK_CACHE), ensure_ascii=False), encoding='utf-8')
        tmp.replace(_PROBE_DISK_PATH)
    except Exception:
        pass


def _probe_cache_lookup(path: Path, input_encoding: str, fast: bool) -> Media | None:
    try:
        st = path.stat()
    except OSError:
        return None
    canonical = str(path)
    mem_key = (canonical, st.st_size, st.st_mtime_ns, input_encoding, bool(fast))
    disk_key = f'{canonical}|{st.st_size}|{st.st_mtime_ns}|{input_encoding}|{int(bool(fast))}'
    with _PROBE_CACHE_LOCK:
        entry = _PROBE_MEM_CACHE.get(mem_key)
        if entry is None and not fast:
            entry = None
        if entry is None and fast:
            # A full (fast=False) cached probe is strictly richer and satisfies fast=True.
            entry = _PROBE_MEM_CACHE.get((canonical, st.st_size, st.st_mtime_ns, input_encoding, False))
        if entry is None:
            _load_disk_probe_cache_locked()
            entry = _PROBE_DISK_CACHE.get(disk_key)
            if entry is None and fast:
                full_disk_key = f'{canonical}|{st.st_size}|{st.st_mtime_ns}|{input_encoding}|0'
                entry = _PROBE_DISK_CACHE.get(full_disk_key)
            if entry is not None:
                _PROBE_MEM_CACHE[mem_key] = entry
        if entry is None:
            return None
        _PROBE_MEM_CACHE.move_to_end(mem_key, last=True)
        data = dict(entry)
    try:
        return Media(
            id=uuid.uuid4().hex,
            path=canonical,
            name=path.name,
            duration=float(data['duration']),
            width=int(data['width']),
            height=int(data['height']),
            has_video=bool(data['has_video']),
            has_audio=bool(data['has_audio']),
            fps_num=int(data['fps_num']),
            fps_den=int(data['fps_den']),
            decoded_video_end_num=data.get('decoded_video_end_num'),
            decoded_video_end_den=data.get('decoded_video_end_den'),
            color_space=str(data.get('color_space', 'unknown')),
            audio_offset=float(data.get('audio_offset', 0.0)),
            color_transfer=str(data.get('color_transfer', 'unknown')),
            color_primaries=str(data.get('color_primaries', 'unknown')),
            color_range=str(data.get('color_range', 'unknown')),
            input_encoding=str(data.get('input_encoding', input_encoding)),
        )
    except Exception:
        return None


def _probe_cache_store(path: Path, input_encoding: str, fast: bool, media: Media) -> None:
    try:
        st = path.stat()
    except OSError:
        return
    canonical = str(path)
    entry = {
        'duration': float(media.duration),
        'width': int(media.width),
        'height': int(media.height),
        'has_video': bool(media.has_video),
        'has_audio': bool(media.has_audio),
        'fps_num': int(media.fps_num),
        'fps_den': int(media.fps_den),
        'decoded_video_end_num': media.decoded_video_end_num,
        'decoded_video_end_den': media.decoded_video_end_den,
        'color_space': media.color_space,
        'audio_offset': float(media.audio_offset),
        'color_transfer': media.color_transfer,
        'color_primaries': media.color_primaries,
        'color_range': media.color_range,
        'input_encoding': media.input_encoding,
    }
    mem_key = (canonical, st.st_size, st.st_mtime_ns, input_encoding, bool(fast))
    disk_key = f'{canonical}|{st.st_size}|{st.st_mtime_ns}|{input_encoding}|{int(bool(fast))}'
    with _PROBE_CACHE_LOCK:
        _PROBE_MEM_CACHE[mem_key] = entry
        _PROBE_MEM_CACHE.move_to_end(mem_key)
        while len(_PROBE_MEM_CACHE) > _MAX_PROBE_MEM_CACHE:
            _PROBE_MEM_CACHE.popitem(last=False)
        _load_disk_probe_cache_locked()
        _PROBE_DISK_CACHE[disk_key] = entry
        _PROBE_DISK_CACHE.move_to_end(disk_key)
        while len(_PROBE_DISK_CACHE) > _MAX_PROBE_DISK_CACHE:
            _PROBE_DISK_CACHE.popitem(last=False)
        _save_disk_probe_cache_locked()

APPLE_CUSTOM_GAMMA_TAG = "com.apple.proapps.customgamma"
APPLE_LOG1_GAMMA = "com.apple.rec2020.apple-log"
APPLE_LOG2_GAMMA = "com.apple.apple-wide-gamut.apple-log"


def _apple_container_gamma(format_metadata):
    tags = format_metadata.get("tags") if isinstance(format_metadata, dict) else None
    return tags.get(APPLE_CUSTOM_GAMMA_TAG) if isinstance(tags, dict) else None


def apple_log_stream_with_range(path, stream, format_metadata, selector, *, timeout=10, run_process=None,
                                read_output=None, format_whitelist=None):
    """Recover ProRes 422 range only from decoded frames of explicitly tagged Log 1."""
    gamma = _apple_container_gamma(format_metadata)
    if gamma == APPLE_LOG2_GAMMA:
        raise ValueError("Experimental Apple Log 1 cannot read a source tagged as Apple Log 2.")
    if (gamma != APPLE_LOG1_GAMMA or stream.get("codec_name") != "prores"
            or stream.get("codec_tag_string") not in ("apco", "apcs", "apcn", "apch")
            or stream.get("pix_fmt") != "yuv422p10le"
            or stream.get("color_primaries") != "bt2020" or stream.get("color_space") != "bt2020nc"
            or stream.get("color_transfer", "unknown") not in UNKNOWN_TAGS
            or stream.get("color_range", "unknown") not in UNKNOWN_TAGS):
        return stream

    # Older ffprobe versions leave QuickTime nclc range off the stream,
    # even when the software decoder has explicit limited-range samples.
    args = [
        ffprobe_binary(), "-v", "error", "-threads", "1", "-select_streams", str(selector),
        "-read_intervals", "%+#3", "-show_entries",
        "frame=pix_fmt,color_range,color_space,color_transfer,color_primaries:frame_side_data=side_data_type",
        "-of", "json", "-protocol_whitelist", "file,pipe",
        *(["-format_whitelist", format_whitelist] if format_whitelist is not None else []), str(path),
    ]
    if read_output is not None:
        # The picker and viewer own cancellation and timeout errors; let them propagate.
        raw = read_output(args)
    else:
        try:
            with tempfile.TemporaryFile(mode="w+b") as output:
                result = (run_process or subprocess.run)(args, stdout=output, stderr=subprocess.PIPE,
                                                         timeout=min(timeout, 10))
                if result.returncode or result.stderr or output.tell() > 65536:
                    return stream
                output.seek(0)
                raw = output.read(65537)
        except (OSError, subprocess.SubprocessError):
            return stream
    if len(raw) > 65536:
        return stream
    try:
        frames = json.loads(raw).get("frames")
        if not isinstance(frames, list) or not 1 <= len(frames) <= 3:
            return stream
        for frame in frames:
            if (not isinstance(frame, dict) or frame.get("pix_fmt") != "yuv422p10le"
                    or frame.get("color_range") != "tv" or frame.get("color_space") != "bt2020nc"
                    or frame.get("color_primaries") != "bt2020"):
                return stream
            source_color_from_stream(frame, input_encoding=APPLE_LOG_ENCODING)
    except (ValueError, TypeError, KeyError, AttributeError):
        return stream
    return dict(stream, color_range="tv")


class MediaError(ValueError):
    pass

def ffmpeg_binary() -> str:
    from .ffmpeg_setup import media_tool
    return media_tool('ffmpeg')


def ffprobe_binary() -> str:
    from .ffmpeg_setup import media_tool
    return media_tool('ffprobe')


def ffmpeg_available() -> bool:
    return bool(shutil.which(ffmpeg_binary()) and shutil.which(ffprobe_binary()))

def ffmpeg_report() -> str:
    if not ffmpeg_available():
        return 'Check FFmpeg and ffprobe in Help → FFmpeg Environment & Guided Setup.'
    return subprocess.run([ffmpeg_binary(), '-version'], capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()[0]

def _video_duration_hint(stream, time_base, origin):
    """An optional picture-stream clock for spotting incomplete reads, never proof of frames."""
    for field, unit in (('duration_ts', time_base), ('duration', 1)):
        try:
            span = Fraction(str(stream[field])) * unit
        except (KeyError, ValueError, ZeroDivisionError):
            continue
        if span > 0:
            return span
    # Matroska commonly exposes a stream-specific end timestamp as HH:MM:SS.ns.
    # Some writers use a duration instead. Use the smaller interpretation so a
    # positive stream start cannot invalidate an otherwise complete short video.
    tag = (stream.get('tags') or {}).get('DURATION')
    if not isinstance(tag, str) or len(tag) > 32 or tag.count(':') != 2:
        return None
    try:
        hours, minutes, seconds = tag.split(':')
        span = int(hours) * 3600 + int(minutes) * 60 + Fraction(seconds) - max(0, origin)
    except (ValueError, ZeroDivisionError):
        return None
    return span if span > 0 else None


def _decoded_video_end(path, stream, anchor, duration, *, run_process=None):
    """Best-effort tail evidence, never a metadata-only duration ceiling.

    Read short files sequentially; seek near EOF only for longer files
    (keyframe preroll is decoder-dependent). Cap wall time and
    parsed output. Unsupported seeks, corrupt tails and incomplete timestamps
    preserve legacy sizing. No extra work for audio-only imports.
    """
    try:
        time_base = Fraction(stream['time_base'])
        if time_base <= 0:
            return None
        origin = Fraction(stream['start_pts']) * time_base if 'start_pts' in stream else Fraction(str(anchor))
        hint = _video_duration_hint(stream, time_base, origin)
        scan_duration = float(hint) if hint is not None else duration
        start = max(0.0, float(origin) + scan_duration - 2.0)
        # Even a seek to zero invokes demuxer seeking, which is unnecessary
        # when the whole file fits in the tail window. Preserve the initial
        # demux/decode state for short files, including nonzero stream origins.
        # This is one probe, not a retry or a metadata-only endpoint estimate.
        # Keep the established seek path for shifted origins reported by long
        # containers, but choose the seek point from the picture's own clock.
        seek_tail = scan_duration > 2.0 or (origin > 0 and duration > 2.0)
        interval = ['-read_intervals', f'{start:.9f}%'] if seek_tail else []
        with tempfile.TemporaryFile(mode='w+b') as output:
            result = (run_process or subprocess.run)([
                # Parallel frame decoding can terminate this bounded read early
                # with exit status 0 and empty stderr on FFV1 inputs.
                ffprobe_binary(), '-v', 'error', '-threads', '1', '-select_streams', str(stream['index']),
                *interval, '-show_frames',
                '-show_entries', 'frame=best_effort_timestamp,duration,pkt_duration',
                '-of', 'json', '-protocol_whitelist', 'file,pipe', str(path),
            ], stdout=output, stderr=subprocess.PIPE, timeout=10)
            if result.returncode or result.stderr or output.tell() > 1024 * 1024:
                return None
            output.seek(0)
            frames = json.load(output).get('frames', [])
        if not frames:
            return None
        timestamps = [int(frame['best_effort_timestamp']) for frame in frames]
        if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            return None
        last = frames[-1]
        ticks = int(last.get('duration', last.get('pkt_duration', 0)))
        if ticks <= 0:
            return None
        nominal = 1 / Fraction(stream['avg_frame_rate'])
        # FFmpeg extrapolates VFR EOF from observed timing, not necessarily
        # the final packet's nominal duration. This bounded repair accepts
        # only a decoded CFR tail, allowing container timestamp quantization.
        if (nominal <= 0 or abs(ticks * time_base - nominal) > time_base
                or any(abs((b - a) * time_base - nominal) > time_base
                       for a, b in zip(timestamps, timestamps[1:]))):
            return None
        end = (timestamps[-1] + ticks) * time_base - origin
        if hint is not None and end + nominal + time_base < hint:
            return None  # A prefix does not establish EOF. Never promote the hint itself to evidence.
        # Do not repair severely inconsistent/missing duration metadata. This
        # correction addresses sub-frame rounding, not arbitrary damaged files.
        if end <= 0 or end > Fraction(str(duration)) + 1:
            return None
        return end
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError, OSError, subprocess.SubprocessError):
        return None


def _stream_rotation_degrees(stream: dict) -> int:
    """Read Display Matrix or legacy rotate tag so vertical phone/camera footage reports display size."""
    for item in stream.get('side_data_list') or ():
        if isinstance(item, dict) and 'rotation' in item:
            try:
                return int(round(float(item['rotation'])))
            except (TypeError, ValueError):
                pass
    tags = stream.get('tags') or {}
    if isinstance(tags, dict) and 'rotate' in tags:
        try:
            return int(round(float(tags['rotate'])))
        except (TypeError, ValueError):
            pass
    return 0


def _safe_float_tag(mapping: dict, key: str, default: float = 0.0) -> float:
    raw = mapping.get(key)
    if raw in (None, '', 'N/A'):
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except (TypeError, ValueError):
        return default


def _probe(path, input_encoding="rec709", *, run_process=None, fast: bool = False) -> Media:
    if input_encoding not in ("rec709", "apple_log_bt2020"):
        raise MediaError("Unsupported media input encoding")
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise MediaError('Select a media file.')
    if run_process is None:
        cached = _probe_cache_lookup(path, input_encoding, fast)
        if cached is not None:
            return cached
    if not ffmpeg_available():
        raise MediaError(ffmpeg_report())
    p = (run_process or subprocess.run)([ffprobe_binary(), '-v', 'error', '-show_streams', '-show_format', '-of', 'json', '-protocol_whitelist', 'file,pipe', str(path)], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30)
    if p.returncode:
        raise MediaError((p.stderr or '').strip() or 'Cannot inspect media.')
    if not p.stdout:
        raise MediaError('Cannot inspect media: empty ffprobe output.')
    data = json.loads(p.stdout)
    videos = [s for s in data.get('streams', []) if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')]
    audios = [s for s in data.get('streams', []) if s.get('codec_type') == 'audio']
    if not videos and not audios:
        raise MediaError('No supported audio or video streams.')
    v = videos[0] if videos else {}
    if input_encoding == "apple_log_bt2020" and not videos:
        raise MediaError("Apple Log input requires video")
    fmt = data.get('format', {})
    if videos:
        if input_encoding == "rec709":
            gamma = _apple_container_gamma(fmt)
            if gamma == APPLE_LOG1_GAMMA:
                raise MediaError("Apple Log 1 metadata detected. Use Import Apple Log 1 (experimental) in the media bin.")
            if gamma == APPLE_LOG2_GAMMA:
                raise MediaError("Apple Log 2 metadata detected. Convert Apple Log 2 to SDR Rec.709 before importing.")
            source_color_from_stream(v)
        else:
            v = apple_log_stream_with_range(path, v, fmt, v.get("index", "V:0"), run_process=run_process)
            source_color_from_stream(v, input_encoding=input_encoding)
    audio_start = _safe_float_tag(audios[0], 'start_time', 0.0) if audios else 0.0
    anchor = _safe_float_tag(v, 'start_time', audio_start)
    durations = [_safe_float_tag(s, 'duration', 0.0) + _safe_float_tag(s, 'start_time', anchor) - anchor
                 for s in videos[:1] + audios[:1] if s.get('duration') not in (None, '', 'N/A')]
    fmt_dur = fmt.get('duration')
    if fmt_dur not in (None, '', 'N/A'):
        default_dur = _safe_float_tag(fmt, 'duration', 0.0) + _safe_float_tag(fmt, 'start_time', anchor) - anchor
    else:
        hint = _video_duration_hint(v, Fraction(v['time_base']), Fraction(str(anchor))) if videos and 'time_base' in v else None
        default_dur = float(hint) if hint is not None else 0.0
    duration = max(durations, default=default_dur)
    if not math.isfinite(duration) or duration <= 0:
        raise MediaError('Media must have a finite, positive duration.')
    fps = Fraction(30)
    for rate_key in ('avg_frame_rate', 'r_frame_rate'):
        try:
            cand = Fraction(v.get(rate_key, '0/1'))
            if cand > 0:
                fps = cand
                break
        except (ValueError, ZeroDivisionError):
            continue
    audio_offset = (_safe_float_tag(audios[0], 'start_time', anchor) - anchor) if audios else 0.0
    if not math.isfinite(audio_offset):
        raise MediaError('Invalid audio timestamp offset.')
    video_end = (
        None if (fast and duration > 0) else
        (_decoded_video_end(path, v, anchor, duration,
         **({'run_process': run_process} if run_process is not None else {})) if videos else None)
    )
    if video_end is not None and not audios:
        # Some containers report an absolute EOF in format.duration for shifted
        # timestamps. A verified video-only endpoint is relative to its origin.
        duration = float(video_end)
    raw_w = int(v.get('width', 0) or 0)
    raw_h = int(v.get('height', 0) or 0)
    if videos and (raw_w <= 0 or raw_h <= 0):
        raise MediaError('Video stream has invalid dimensions.')
    if videos and abs(_stream_rotation_degrees(v)) % 180 == 90:
        raw_w, raw_h = raw_h, raw_w
    result = Media(id=uuid.uuid4().hex, path=str(path), name=path.name, duration=duration,
                 width=raw_w, height=raw_h, has_video=bool(videos),
                 has_audio=bool(audios), fps_num=fps.numerator, fps_den=fps.denominator,
                 decoded_video_end_num=video_end.numerator if video_end is not None else None,
                 decoded_video_end_den=video_end.denominator if video_end is not None else None,
                 color_space=v.get('color_space', 'unknown'),
                 audio_offset=audio_offset,
                 color_transfer=v.get('color_transfer', 'unknown'),
                 color_primaries=v.get('color_primaries', 'unknown'),
                 color_range=v.get('color_range', 'unknown'),
                 input_encoding=input_encoding)
    if run_process is None:
        _probe_cache_store(path, input_encoding, fast, result)
    return result


def probe(path, input_encoding="rec709", *, run_process=None, fast: bool = False) -> Media:
    try:
        if run_process is not None:
            return _probe(path, input_encoding=input_encoding, run_process=run_process, fast=fast)
        return _probe(path, input_encoding=input_encoding, fast=fast)
    except MediaError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, OSError, subprocess.SubprocessError) as exc:
        raise MediaError(f'Cannot inspect media: {exc}') from exc
