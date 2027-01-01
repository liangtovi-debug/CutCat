"""Worker-only, offline behavior checks on an already approved pair of local tools.

No discovery or trust decision here. The caller checks file identity and consent
before probes and again before committing settings. No path, stderr or arbitrary
version/build text is copied into diagnostics.
"""
from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import re
from . import media_process as subprocess
import time
from typing import TYPE_CHECKING

from . import audio_analysis as aa
from .render_runtime import _FILTER_ROW, _ENCODER_ROW

if TYPE_CHECKING:
    from .ffmpeg_setup import FFmpegStatus

RELEASE = 'Choose matching ffmpeg and ffprobe releases (6 through 9).'
COMPONENTS = 'Required FFmpeg components are missing.'
ROUNDTRIP = 'The local H.264 encode, probe or decode check failed.'
TIMEOUT = 'The media tool check timed out.'
INVENTORY = 'Could not read the local FFmpeg capability inventory.'
_FILTERS = ('zscale', 'scale', 'fps', 'format', 'drawtext')
_CODECS = ('libx264', 'aac', 'ffv1', 'rawvideo', 'pcm_f32le')
_LIMIT_SECONDS = 15
# Release line and packaging forms supported by this application. Reject git
# snapshots, nightlies and unknown suffixes, without pinning future patch levels.
_RELEASE = re.compile(
    rb'n?([6-9]\.[01](?:\.[1-9][0-9]?)?)'
    rb'(?:-(?:(?:full|essentials)_build-www\.gyan\.dev|[0-9]{1,3}\+deb[0-9]{1,2}u[0-9]{1,2}))?'
)
_LIBRARY = re.compile(rb'(lib[a-z]+)\s+(\d{1,3}(?:\.\s*\d{1,3}){2})\s*/\s*(\d{1,3}(?:\.\s*\d{1,3}){2})')


def _release(data, role):
    lines = data.splitlines()
    head = lines[0].split(maxsplit=3) if lines else []
    if (len(head) < 3 or head[:2] != [role, b'version']
            or (len(head) == 4 and not head[3].startswith(b'Copyright (c) '))):
        return None
    match = _RELEASE.fullmatch(head[2])
    if not match:
        return None
    # Compare both build and loaded library versions between the two tools.
    # Keep configuration (which can include build paths) private.
    configs = [line for line in lines if line.startswith(b'configuration:')]
    libraries = {}
    for line in lines[1:]:
        if row := _LIBRARY.fullmatch(line.strip()):
            if row[1] in libraries:
                return None
            libraries[row[1]] = (row[2], row[3])
    if len(configs) != 1 or not {b'libavutil', b'libavcodec', b'libavformat', b'libavfilter'} <= libraries.keys():
        return None
    # FFmpeg 6–9 release series have these stable ABI major versions.
    # See https://ffmpeg.org/download.html#releases
    major = int(match[1][:1])
    for name, expected in ((b'libavutil', major + 52), (b'libavcodec', major + 54),
                           (b'libavformat', major + 54), (b'libavfilter', major + 3)):
        if any(int(version.split(b'.')[0]) != expected for version in libraries[name]):
            return None
    return match[1].decode('ascii'), head[2], configs[0], libraries


class _Rejected(Exception):
    """An unavailable tool or invalid response."""


class _Interrupted(Exception):
    """Carry an InterruptedError through the shared runner's OSError handler."""


class _Budget:
    def __init__(self, check):
        self.guard = check
        self.deadline = time.monotonic() + _LIMIT_SECONDS

    def check(self):
        try:
            self.guard()
        except InterruptedError as error:
            raise _Interrupted(error) from None
        if time.monotonic() >= self.deadline:
            raise _Rejected(TIMEOUT)

    def run(self, command, *, data=None, limit=1024 * 1024):
        # In particular do not inherit FFREPORT, injection variables or API keys.
        # This restricts exposure but does not sandbox third-party software.
        env = {'LC_ALL': 'C', 'LANG': 'C'}
        if os.name == 'nt':
            root = os.environ.get('SystemRoot')
            if not root:
                raise _Rejected()
            env['SystemRoot'] = root
        self.check()
        try:
            out, err = aa._run(command, self, limit, 65536, input_data=data, env=env)
        finally:
            self.check()
        if err.strip() or not out or len(out) > limit:
            raise _Rejected()
        return out


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError
    return fields


def _probe_ok(data):
    # One silent stream. A short valid prefix is insufficient. Check each PTS.
    try:
        report = json.loads(data, object_pairs_hook=_unique)
        if not isinstance(report, dict) or 'error' in report:
            return False
        stream, = report['streams']
        pts = [frame['pts'] for frame in report['frames']]
    except (ValueError, KeyError, TypeError, RecursionError):
        return False
    expected = dict(codec_type='video', codec_name='h264', width=48, height=32, pix_fmt='yuv420p',
                    color_range='tv', color_space='bt709', color_transfer='bt709', color_primaries='bt709',
                    time_base='1/24000', avg_frame_rate='24/1', nb_read_frames='3')
    return (isinstance(stream, dict)
            and all(type(stream.get(k)) is type(v) and stream[k] == v for k, v in expected.items())
            and all(type(v) is int for v in pts) and pts == [0, 1000, 2000])


def _roundtrip(ffmpeg, ffprobe, run):
    # Three distinct flat-color 4:2:0 frames. A fragmented MP4 stays in bounded
    # pipes from start to finish. No temporary user file, source media or audio.
    raw = b''.join(bytes([y])*1536 + bytes([cb])*384 + bytes([cr])*384
                   for y, cb, cr in ((32, 128, 128), (199, 111, 140), (95, 205, 141)))
    base = ['-hide_banner', '-v', 'error', '-threads', '1', '-protocol_whitelist', 'pipe']
    video = [ffmpeg, '-nostdin', '-xerror', *base]
    color = ['-colorspace', 'bt709', '-color_trc', 'bt709', '-color_primaries', 'bt709', '-color_range', 'tv']
    film = run([*video, '-f', 'rawvideo', '-pixel_format', 'yuv420p', '-video_size', '48x32', *color,
                '-framerate', '24', '-i', 'pipe:0', '-an', '-filter_threads', '1',
                '-vf', 'fps=24,scale=96:64,zscale=48:32,format=yuv420p', '-frames:v', '3',
                '-c:v', 'libx264', '-threads', '1', '-profile:v', 'high', '-pix_fmt', 'yuv420p', *color,
                '-qp', '15', '-bf', '0', '-video_track_timescale', '24000', '-movflags',
                '+frag_keyframe+empty_moov+default_base_moof', '-f', 'mp4', 'pipe:1'],
               data=raw, limit=256 * 1024)
    if film[4:8] != b'ftyp':
        return False
    source = ['-f', 'mov', '-i', 'pipe:0']
    report = run([ffprobe, *base, '-show_entries',
                  'stream=codec_type,codec_name,width,height,pix_fmt,color_range,color_space,color_primaries,'
                  'color_transfer,time_base,avg_frame_rate,nb_read_frames:frame=pts',
                  '-count_frames', '-of', 'json', *source], data=film, limit=65536)
    if not _probe_ok(report):
        return False
    decoded = run([*video, *source, '-map', '0:v:0', '-fps_mode', 'passthrough', '-threads', '1',
                   '-pix_fmt', 'yuv420p', '-f', 'rawvideo', 'pipe:1'], data=film, limit=len(raw))
    # Allow one code of luma or chroma rounding in this lossy H.264 check.
    return len(raw) == len(decoded) and all(abs(a-b) <= 1 for a, b in zip(raw, decoded))


def check_pair(ffmpeg: str, ffprobe: str, *, check: Callable[[], None]) -> FFmpegStatus:
    """Test this pair only, without changing saved paths or the environment."""
    from .ffmpeg_setup import FFmpegStatus

    version = ''
    filters, codecs = set(), set()
    missing = ()

    def status(reason=''):
        return FFmpegStatus(not reason, ffmpeg, ffprobe, f'ffmpeg version {version}' if version else '',
                            int(version[0]) if version else 0, 'libx264' in codecs, 'libx265' in codecs,
                            'prores_ks' in codecs, 'rubberband' in filters,
                            {'vidstabdetect', 'vidstabtransform'} <= filters, missing=missing, reason=reason)

    if not all(Path(path).is_absolute() for path in (ffmpeg, ffprobe)) or ffmpeg == ffprobe:
        return status(RELEASE)
    budget = _Budget(check)
    reason = INVENTORY
    try:
        encoder = _release(budget.run([ffmpeg, '-hide_banner', '-version'], limit=65536), b'ffmpeg')
        if not encoder or encoder != _release(
                budget.run([ffprobe, '-hide_banner', '-version'], limit=65536), b'ffprobe'):
            return status(RELEASE)
        version = encoder[0]
        rows = budget.run([ffmpeg, '-hide_banner', '-filters']).decode('utf-8', 'replace')
        filters = {m[1] for line in rows.splitlines() if (m := _FILTER_ROW.match(line))
                   and line.split()[2] == ('A->A' if m[1] == 'rubberband' else 'V->V')}
        rows = budget.run([ffmpeg, '-hide_banner', '-encoders']).decode('utf-8', 'replace')
        codecs = {m[1] for line in rows.splitlines() if (m := _ENCODER_ROW.match(line))
                  and line.lstrip()[0] == ('A' if m[1] in ('aac', 'pcm_f32le') else 'V')}
        missing = tuple(k for k in _FILTERS if k not in filters) + tuple(k for k in _CODECS if k not in codecs)
        if missing:
            return status(COMPONENTS)
        reason = ROUNDTRIP
        result = _roundtrip(ffmpeg, ffprobe, budget.run)
        budget.check()
        return status('' if result else ROUNDTRIP)
    except _Interrupted as exc:
        raise exc.args[0] from None
    except _Rejected as exc:
        return status(TIMEOUT if exc.args else reason)
    except (aa.AudioAnalysisError, OSError, subprocess.SubprocessError):
        return status(reason)
