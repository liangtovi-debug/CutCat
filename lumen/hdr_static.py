"""Strict static HDR metadata proofs for unmodified HEVC hard cuts.

A stream tag alone is not enough. Validate every decoded frame twice, once
with its container and once as an isolated HEVC stream. For our own MOV,
also read the actual sample-description boxes after encoding.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time

from . import media_process
from .media import ffmpeg_binary, ffprobe_binary
from .render import RenderError
from .video_transition_sources import CONTAINERS, MAX_PROBE_BYTES

FIELDS = ('side_data_type,red_x,red_y,green_x,green_y,blue_x,blue_y,white_point_x,white_point_y,'
          'min_luminance,max_luminance,max_content,max_average')
INVALID = 'HDR mastering and content-light metadata must be complete, valid and identical on all source frames and clips.'
RESTRICTED = 'Static HDR metadata requires unrotated HEVC Main 10 source cuts without subtitles or an output trim.'
DYNAMIC = 'Dolby Vision, dynamic HDR and unrecognized HDR metadata cannot be preserved by this export.'
UNVERIFIED = 'Cannot independently verify static HDR metadata in the HEVC stream and MOV file. No output was saved.'
_MASTER = 'Mastering display metadata'
_LIGHT = 'Content light level metadata'
_PLAIN = {'Display Matrix', 'H.26[45] User Data Unregistered SEI message'}


@dataclass(frozen=True)
class StaticHDR:
    # HEVC and MOV both store chromaticities in G, B, R, W order.
    points: tuple[tuple[int, int], ...]
    maximum: int
    minimum: int
    max_cll: int
    max_fall: int

    def x265(self):
        display = ''.join(f'{label}({x},{y})' for label, (x, y) in zip(('G', 'B', 'R', 'WP'), self.points))
        return (f':master-display={display}L({self.maximum},{self.minimum})'
                f':max-cll={self.max_cll},{self.max_fall}')

    def boxes(self):
        coordinates = [n for point in self.points for n in point]
        return {b'mdcv': struct.pack('>8H2I', *coordinates, self.maximum, self.minimum),
                b'clli': struct.pack('>2H', self.max_cll, self.max_fall)}


def _units(value, scale, maximum):
    # Require exact integer quantization. No float parsing, rounding or
    # unvalidated metadata text may enter the encoder options.
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,10}/[1-9][0-9]{0,9}', value):
        raise RenderError(INVALID)
    units = Fraction(value) * scale
    if units.denominator != 1 or not 0 <= units <= maximum:
        raise RenderError(INVALID)
    return units.numerator


def _parse(master, light):
    points = tuple((_units(master.get(key+'_x'), 50000, 50000),
                    _units(master.get(key+'_y'), 50000, 50000))
                   for key in ('green', 'blue', 'red', 'white_point'))
    if any(min(x, y) == 0 or x+y > 50000 for x, y in points):
        raise RenderError(INVALID)
    # Require a non-degenerate set of primaries containing the white point.
    wx, wy = points[3]
    sides = []
    for i, (x, y) in enumerate(points[:3]):
        nx, ny = points[(i+1) % 3]
        sides.append((nx-x)*(wy-y) - (ny-y)*(wx-x))
    if min(sides) <= 0 <= max(sides):
        raise RenderError(INVALID)
    high = _units(master.get('max_luminance'), 10000, 100000000)
    low = _units(master.get('min_luminance'), 10000, 100000000)
    cll, fall = light.get('max_content'), light.get('max_average')
    if (low >= high or type(cll) is not int or type(fall) is not int or not 0 < fall <= cll <= 10000):
        raise RenderError(INVALID)
    return StaticHDR(points, high, low, cll, fall)


def read_metadata(item, *, strict=False):
    blocks = {}
    unknown = False
    entries = item.get('side_data_list', [])
    if not isinstance(entries, list):
        raise RenderError(INVALID)
    for entry in entries:
        if not isinstance(entry, dict):
            raise RenderError(INVALID)
        kind = entry.get('side_data_type')
        if not isinstance(kind, str):
            raise RenderError(INVALID)
        if kind in (_MASTER, _LIGHT):
            if kind in blocks:
                raise RenderError(INVALID)
            blocks[kind] = entry
        elif any(tag in kind.lower() for tag in (
                'mastering', 'light level', 'dovi', 'dolby', 'hdr', '2094', 'cuva',
                'ambient viewing', 'alternative transfer', 'dynamic metadata')):
            raise RenderError(DYNAMIC)
        elif kind not in _PLAIN:
            unknown = True
    if unknown and (strict or blocks):
        raise RenderError(DYNAMIC)
    if not blocks:
        return None
    if len(blocks) != 2:
        raise RenderError(INVALID)
    return _parse(blocks[_MASTER], blocks[_LIGHT])


def verify_elementary(path, expected, count, project, transfer, check):
    """Demux by pipe to avoid a second full-size copy on disk.

    Container values must not conceal missing or conflicting HEVC SEI. Use
    bounded diagnostic files, watch both children and never keep video bytes.
    """
    check()
    source = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-threads', '1',
              '-protocol_whitelist', 'file', '-format_whitelist', CONTAINERS, '-i', str(path),
              '-map', '0:V:0', '-c:v', 'copy', '-bsf:v', 'hevc_mp4toannexb', '-f', 'hevc', 'pipe:1']
    probe = [ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'pipe', '-threads', '1',
             '-f', 'hevc', '-select_streams', 'V:0', '-show_frames', '-show_entries',
             'frame=width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer:'
             'frame_side_data=' + FIELDS, '-of', 'json', 'pipe:0']
    deadline = time.monotonic() + 3600
    try:
        with (tempfile.TemporaryFile() as report, tempfile.TemporaryFile() as log,
              media_process.EncoderJob() as a, media_process.EncoderJob() as b):
            reader = a.watch(media_process.Popen(source, stdin=media_process.DEVNULL,
                                                  stdout=media_process.PIPE, stderr=log))
            try:
                decoder = b.watch(media_process.Popen(probe, stdin=reader.stdout, stdout=report, stderr=log))
            finally:
                reader.stdout.close()
            while True:
                check()
                if (time.monotonic() > deadline or os.fstat(report.fileno()).st_size > MAX_PROBE_BYTES
                        or os.fstat(log.fileno()).st_size or reader.poll() or decoder.poll()):
                    raise RenderError(UNVERIFIED)
                if reader.returncode is not None and decoder.returncode is not None:
                    break
                time.sleep(.025)
            report.seek(0)
            payload = report.read(MAX_PROBE_BYTES+1)
            if len(payload) > MAX_PROBE_BYTES or os.fstat(log.fileno()).st_size:
                raise RenderError(UNVERIFIED)
        frames = json.loads(payload)['frames']
        if len(frames) != count:
            raise RenderError(UNVERIFIED)
        for frame in frames:
            check()
            if (read_metadata(frame, strict=True) != expected
                    or (frame['width'], frame['height']) != (project.width, project.height)
                    or (frame['pix_fmt'], frame['color_range'], frame['color_space'],
                        frame['color_primaries'], frame['color_transfer']) !=
                       ('yuv420p10le', 'tv', 'bt2020nc', 'bt2020', transfer)):
                raise RenderError(UNVERIFIED)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RenderError(UNVERIFIED) from exc


def _boxes(stream, start, end):
    while start < end:
        if start+8 > end:
            raise RenderError(UNVERIFIED)
        stream.seek(start)
        size, name = struct.unpack('>I4s', stream.read(8))
        head = 8
        if size == 1:
            size, = struct.unpack('>Q', stream.read(8))
            head += 8
        if size < head or start+size > end:
            raise RenderError(UNVERIFIED)
        yield name, start+head, start+size
        start += size


def verify_mov(path: Path, expected: StaticHDR):
    """Check the exact mdcv and clli payloads in the generated hvc1 sample entry."""
    try:
        with path.open('rb') as stream:
            parents = [(0, path.stat().st_size)]
            for wanted in (b'moov', b'trak', b'mdia', b'minf', b'stbl', b'stsd', b'hvc1'):
                shift = 8 if wanted == b'hvc1' else 0
                parents = [(p, q) for a, b in parents for name, p, q in _boxes(stream, a+shift, b)
                           if name == wanted]
            if len(parents) != 1:
                raise RenderError(UNVERIFIED)
            start, end = parents[0]
            wanted_boxes = expected.boxes()
            for name, p, q in _boxes(stream, start+78, end):
                if name in (b'mdcv', b'clli'):
                    payload = wanted_boxes.pop(name, None)
                    stream.seek(p)
                    if payload is None or q-p != len(payload) or stream.read(len(payload)) != payload:
                        raise RenderError(UNVERIFIED)
            if wanted_boxes:
                raise RenderError(UNVERIFIED)
    except (OSError, struct.error) as exc:
        raise RenderError(UNVERIFIED) from exc
