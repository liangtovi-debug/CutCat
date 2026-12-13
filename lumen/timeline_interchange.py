"""Timeline interchange: CMX 3600 EDL and FCPXML 1.9 cuts export."""
from __future__ import annotations

import errno
import os
import tempfile
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
import xml.etree.ElementTree as ET


def frames_to_smpte(frames: int, fps: float | Fraction) -> str:
    """Format nonnegative frame count as non-drop-frame SMPTE HH:MM:SS:FF."""
    fps_int = max(1, int(round(float(fps))))
    total = max(0, int(frames))
    ff = total % fps_int
    total_s = total // fps_int
    ss = total_s % 60
    total_m = total_s // 60
    mm = total_m % 60
    hh = total_m // 60
    return f'{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}'


def format_cmx3600_edl(project, *, title: str | None = None) -> str:
    """Serialize at most one occupied picture and one occupied audio track."""
    fps = project.fps
    media_map = {m.id: m for m in project.media}
    safe_title = (title or project.name or 'CUTCAT_TIMELINE').replace('\n', ' ').strip()[:64]
    lines = [
        f'TITLE: {safe_title}',
        'FCM: NON-DROP FRAME',
        '',
    ]
    if project.video_transitions:
        raise ValueError('EDL cuts export does not support timeline transitions. Keep the original project.')
    if any(clip.speed != 1 or Fraction(clip.source_in).denominator != 1
           or Fraction(clip.source_out).denominator != 1 for clip in project.clips):
        raise ValueError('EDL cuts export requires normal speed and whole-frame source trims. Keep the original project.')

    video_tracks, audio_tracks = set(project.video_tracks), set(project.audio_tracks)
    occupied = {clip.track for clip in project.clips}
    if len(occupied & video_tracks) > 1 or len(occupied & audio_tracks) > 1:
        raise ValueError('EDL export supports one video track and one audio track with clips. Try FCPXML for multiple tracks.')
    if occupied - (video_tracks | audio_tracks):
        raise ValueError('EDL found a clip on an unknown track.')

    ordered = sorted(project.clips, key=lambda c: (project.track_row_index(c.track), c.start, c.id))
    end_by_track: dict[int, int] = {}
    for clip in ordered:
        if not end_by_track.get(clip.track, 0) <= clip.start < clip.end:
            raise ValueError('EDL export cannot represent overlapping or invalid cuts on the same track.')
        end_by_track[clip.track] = clip.end
    for idx, clip in enumerate(ordered, 1):
        m = media_map.get(clip.media_id)
        if m is None:
            continue
        is_vid = project.is_video_track(clip.track)
        channel = 'V' if is_vid else 'AA'
        src_in = int(clip.source_in)
        src_out = int(clip.source_out)
        rec_in = int(clip.start)
        rec_out = int(clip.end)
        reel = f'AX{idx:03d}'[:8].ljust(8)
        lines.append(
            f'{idx:03d}  {reel} {channel:<4s}  C        '
            f'{frames_to_smpte(src_in, fps)} {frames_to_smpte(src_out, fps)} '
            f'{frames_to_smpte(rec_in, fps)} {frames_to_smpte(rec_out, fps)}'
        )
        lines.append(f'* FROM CLIP NAME: {m.name}')
        lines.append(f'* SOURCE FILE: {m.path}')
        lines.append('')
    return '\n'.join(lines)


def _fcpx_time(frames: int | Fraction, fps: Fraction) -> str:
    num = Fraction(frames) * fps.denominator
    den = fps.numerator
    frac = Fraction(num, den)
    if not -(1 << 63) <= frac.numerator < (1 << 63) or not 1 <= frac.denominator < (1 << 31):
        raise ValueError('A timeline time cannot be represented exactly in FCPXML.')
    return f'{frac.numerator}/{frac.denominator}s'


def _xml_literal(value: str) -> str:
    for c in value:
        point = ord(c)
        if point not in (9, 10, 13) and not (32 <= point <= 0xd7ff or 0xe000 <= point <= 0xfffd
                                            or 0x10000 <= point <= 0x10ffff):
            raise ValueError('A name or marker note contains a character that FCPXML cannot store.')
    return value


def _fcpxml_local_uri(value: str) -> str:
    """Build a file URI lexically, without opening files or resolving links."""
    if not isinstance(value, str) or not value or value.startswith(('//', chr(92))) or any(ord(c) < 32 for c in value):
        raise ValueError('FCPXML requires an absolute local source-media path.')
    windows_path = PureWindowsPath(value)
    if windows_path.is_absolute():
        return windows_path.as_uri()
    posix_path = PurePosixPath(value)
    if posix_path.is_absolute():
        return posix_path.as_uri()
    raise ValueError('FCPXML requires an absolute local source-media path.')


def format_fcpxml(project) -> str:
    """Serialize ordinary cuts and point markers to FCPXML 1.9."""
    fps = project.fps
    media_map = {m.id: m for m in project.media}

    root = ET.Element('fcpxml', {'version': '1.9'})
    resources = ET.SubElement(root, 'resources')
    ET.SubElement(resources, 'format', {
        'id': 'r1',
        # Explicit custom format: no guessed preset name or rounded fps.
        'frameDuration': _fcpx_time(1, fps),
        'width': str(project.width),
        'height': str(project.height),
    })

    asset_ids: dict[str, str] = {}
    for idx, m in enumerate(project.media, 2):
        rid = f'r{idx}'
        asset_ids[m.id] = rid
        uri = _fcpxml_local_uri(m.path)
        asset = ET.SubElement(resources, 'asset', {
            'id': rid,
            'name': _xml_literal(m.name),
            'start': '0s',
            'duration': _fcpx_time(max(1, project.media_frames(m)), fps),
            'hasVideo': '1' if m.has_video else '0',
            'hasAudio': '1' if m.has_audio else '0',
        })
        ET.SubElement(asset, 'media-rep', {'kind': 'original-media', 'src': uri})

    lib = ET.SubElement(root, 'library')
    event = ET.SubElement(lib, 'event', {'name': _xml_literal(project.name or 'CutCat Event')})
    proj_el = ET.SubElement(event, 'project', {'name': _xml_literal(project.name or 'CutCat Project')})
    seq = ET.SubElement(proj_el, 'sequence', {
        'format': 'r1',
        'duration': _fcpx_time(max(1, project.duration_frames), fps),
        'tcStart': '0s',
        'tcFormat': 'NDF',
    })
    spine = ET.SubElement(seq, 'spine')

    _populate_fcpxml_story(spine, project, media_map, asset_ids)

    ET.indent(root, space='  ')
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'


def _populate_fcpxml_story(spine, project, media_map, asset_ids):
    fps = project.fps
    extent = project.duration_frames
    duration = max(1, extent)
    if project.video_transitions:
        raise ValueError('FCPXML cuts export does not support timeline transitions.')
    v_lanes = {track: index for index, track in enumerate(project.video_tracks)}
    a_lanes = {track: -index - 1 for index, track in enumerate(project.audio_tracks)}
    clips = sorted(project.clips, key=lambda c: (c.start, project.track_row_index(c.track), c.id))
    if any(c.speed != 1 or Fraction(c.source_in).denominator != 1 or Fraction(c.source_out).denominator != 1
           for c in clips):
        raise ValueError('FCPXML cuts export requires whole-frame source trims at normal speed.')
    if any(c.media_id not in asset_ids or c.track not in v_lanes and c.track not in a_lanes for c in clips):
        raise ValueError('FCPXML found a cut without a known media asset or track.')
    if any(m.end_frame is not None or not 0 <= m.start_frame < extent
           for m in project.timeline_markers):
        raise ValueError('FCPXML cuts export needs in-bounds point markers. Keep range or out-of-bounds markers in the project.')

    def asset(parent, clip, offset, lane):
        media = media_map[clip.media_id]
        props = {
            'name': _xml_literal(media.name),
            'ref': asset_ids[clip.media_id],
            'offset': _fcpx_time(offset, fps),
            'start': _fcpx_time(clip.source_in, fps),
            'duration': _fcpx_time(clip.duration, fps),
        }
        if lane:
            props['lane'] = str(lane)
        audio_disabled = clip.muted or not clip.source_audio_enabled
        if project.is_audio_track(clip.track):
            props['srcEnable'] = 'audio'
            if audio_disabled:
                props['enabled'] = '0'
        elif audio_disabled:
            # CutCat mutes source audio, not the video component.
            props['srcEnable'] = 'video'
        return ET.SubElement(parent, 'asset-clip', props)

    starts, story = [], []
    def retain(first, last, local_start, element):
        starts.append(first)
        story.append((last, local_start, element))

    def gap(first, last):
        element = ET.SubElement(spine, 'gap', {'name': 'Gap', 'offset': _fcpx_time(first, fps),
            'start': '0s', 'duration': _fcpx_time(last - first, fps)})
        retain(first, last, 0, element)

    cursor = 0
    for clip in (c for c in clips if v_lanes.get(c.track) == 0):
        if not cursor <= clip.start < clip.end <= duration:
            raise ValueError('FCPXML found overlapping or invalid primary-story cuts.')
        if cursor < clip.start:
            gap(cursor, clip.start)
        retain(clip.start, clip.end, clip.source_in, asset(spine, clip, clip.start, 0))
        cursor = clip.end
    if cursor < duration:
        gap(cursor, duration)

    def owner(frame):
        index = bisect_right(starts, frame) - 1
        if index < 0 or frame >= story[index][0]:
            raise ValueError('FCPXML could not find a primary-story anchor at a timeline frame.')
        _, local_start, element = story[index]
        return element, local_start + (frame - starts[index])

    # Connected items use their parent element's local clock. Markers must
    # follow connected items in the XML and never occur directly under spine.
    for clip in clips:
        lane = v_lanes.get(clip.track, a_lanes.get(clip.track, 0))
        if not lane:
            continue
        parent, offset = owner(clip.start)
        asset(parent, clip, offset, lane)
    for marker in sorted(project.timeline_markers, key=lambda m: (m.start_frame, m.id)):
        parent, point = owner(marker.start_frame)
        ET.SubElement(parent, 'marker', {'start': _fcpx_time(point, fps), 'duration': _fcpx_time(1, fps),
            'value': _xml_literal(marker.name), 'note': _xml_literal(marker.comment)})


def export_timeline_interchange(project, output_path: str | Path) -> Path:
    """Export project timeline as `.fcpxml` or `.edl` based on file suffix."""
    requested = Path(output_path).expanduser()
    parent = requested.parent.resolve(strict=True)
    if not parent.is_dir():
        raise ValueError('Output folder does not exist.')
    # Never resolve the final component: a dangling symlink is already occupied.
    dest = parent / requested.name
    collision = 'Output already exists. Choose a new filename; overwriting is disabled.'
    try:
        dest.lstat()
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(collision)
    payload = format_cmx3600_edl(project) if dest.suffix.lower() == '.edl' else format_fcpxml(project)
    with tempfile.TemporaryDirectory(prefix='.cutcat-interchange-', dir=parent) as output:
        stage = Path(output) / 'complete'
        # Retain the original UTF-8/newline behavior on all platforms.
        with stage.open('x', encoding='utf-8') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            if os.name == 'nt':
                os.rename(stage, dest)  # A Windows rename never replaces a destination.
            else:
                os.link(stage, dest, follow_symlinks=False)
        except FileExistsError as exc:
            raise FileExistsError(collision) from exc
        except OSError as exc:
            if exc.errno in {errno.EXDEV, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
                raise ValueError('This disk cannot safely publish a new interchange file. Choose a different destination.') from exc
            raise
    return dest
