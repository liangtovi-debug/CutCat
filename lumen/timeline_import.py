"""Bidirectional Timeline Interchange: FCPXML (v1.8–v1.11), CMX 3600 EDL & OpenTimelineIO (.otio) Import & Export."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlparse
from uuid import uuid4
import xml.etree.ElementTree as ET

from .model import Clip, Media, Project
from .timeline_markers import TimelineMarker


@dataclass(frozen=True)
class ImportedTimelineSummary:
    format_name: str
    project: Project
    clip_count: int
    marker_count: int
    missing_media: tuple[str, ...]


def _parse_fcpxml_time(raw: str | None) -> Fraction:
    if not raw:
        return Fraction(0)
    s = str(raw).strip()
    if s.endswith('s'):
        s = s[:-1]
    if '/' in s:
        a, b = s.split('/', 1)
        return Fraction(int(a), int(b))
    return Fraction(str(float(s)))


def _uri_to_local_path(src: str) -> str:
    if not src:
        return ''
    if src.startswith('file://'):
        parsed = urlparse(src)
        p = unquote(parsed.path or '')
        if len(p) >= 3 and p[0] == '/' and p[2] == ':':
            p = p[1:]
        return p
    return src


def _smpte_to_frames(tc: str, fps_int: int) -> int:
    parts = re.split(r'[:;]', tc.strip())
    if len(parts) != 4:
        raise ValueError(f'Invalid SMPTE timecode: {tc}')
    hh, mm, ss, ff = (int(x) for x in parts)
    return ((hh * 3600 + mm * 60 + ss) * fps_int) + ff


def import_fcpxml(path: str | Path) -> ImportedTimelineSummary:
    """Import an FCPXML (1.8–1.11) timeline into a validated CutCat Project."""
    p = Path(path).expanduser().resolve()
    tree = ET.parse(str(p))
    root = tree.getroot()
    if root.tag != 'fcpxml':
        raise ValueError('File is not a valid FCPXML document.')

    width, height, fps_num, fps_den = 1920, 1080, 24, 1
    resources = root.find('resources')
    assets_by_id: dict[str, dict] = {}
    if resources is not None:
        fmt = resources.find('format')
        if fmt is not None:
            width = int(fmt.attrib.get('width', width))
            height = int(fmt.attrib.get('height', height))
            fd = _parse_fcpxml_time(fmt.attrib.get('frameDuration'))
            if fd > 0:
                fps_frac = Fraction(1, 1) / fd
                fps_num, fps_den = fps_frac.numerator, fps_frac.denominator
        for asset in resources.findall('asset'):
            aid = asset.attrib.get('id', '')
            media_rep = asset.find('media-rep')
            src_raw = asset.attrib.get('src') or (media_rep.attrib.get('src') if media_rep is not None else '')
            assets_by_id[aid] = {
                'name': asset.attrib.get('name') or Path(_uri_to_local_path(src_raw)).name or f'asset_{aid}',
                'path': _uri_to_local_path(src_raw),
                'duration': float(_parse_fcpxml_time(asset.attrib.get('duration')) or Fraction(60)),
                'has_video': asset.attrib.get('hasVideo', '1') != '0',
                'has_audio': asset.attrib.get('hasAudio', '1') != '0',
            }

    fps = Fraction(fps_num, fps_den)
    project = Project(name=p.stem, width=width, height=height, fps_num=fps_num, fps_den=fps_den)
    media_id_map: dict[str, str] = {}
    missing: list[str] = []

    def ensure_media(ref_id: str, fallback_name: str, min_dur_s: float) -> Media:
        if ref_id in media_id_map:
            mid = media_id_map[ref_id]
            return next(m for m in project.media if m.id == mid)
        info = assets_by_id.get(ref_id, {'name': fallback_name, 'path': fallback_name, 'duration': min_dur_s, 'has_video': True, 'has_audio': True})
        local = info['path'] or info['name']
        if not Path(local).is_file():
            missing.append(local)
        mid = f'imp-{uuid4().hex[:8]}'
        m = Media(
            id=mid, path=local, name=info['name'],
            duration=max(float(info['duration']), float(min_dur_s) + 1.0),
            width=width, height=height,
            has_video=bool(info['has_video']), has_audio=bool(info['has_audio']),
            fps_num=fps_num, fps_den=fps_den,
        )
        project.media.append(m)
        media_id_map[ref_id] = mid
        return m

    spine = root.find('.//sequence/spine')
    cursor = 0
    if spine is not None:
        for elem in list(spine):
            dur_s = _parse_fcpxml_time(elem.attrib.get('duration'))
            dur_f = max(1, int(round(dur_s * fps)))
            if elem.tag == 'gap':
                cursor += dur_f
                continue
            if elem.tag in ('asset-clip', 'clip', 'video'):
                ref = elem.attrib.get('ref', '')
                off = elem.attrib.get('offset')
                start_f = int(round(_parse_fcpxml_time(off) * fps)) if off is not None else cursor
                start_f = max(cursor, start_f)
                src_in_s = _parse_fcpxml_time(elem.attrib.get('start'))
                src_in_f = max(0, int(round(src_in_s * fps)))
                m = ensure_media(ref, elem.attrib.get('name', 'clip'), float(src_in_s + dur_s))
                clip = Clip(
                    id=uuid4().hex, media_id=m.id, track=0,
                    start=start_f, source_in=src_in_f, duration=dur_f,
                )
                project.clips.append(clip)
                for mk in elem.findall('marker'):
                    mk_f = start_f + max(0, int(round((_parse_fcpxml_time(mk.attrib.get('start')) - src_in_s) * fps)))
                    project.timeline_markers.append(TimelineMarker(
                        id=f'mk-{uuid4().hex[:8]}',
                        name=(mk.attrib.get('value') or 'Marker').strip(),
                        comment=(mk.attrib.get('note') or '').strip(),
                        color='purple', start_frame=mk_f,
                    ))
                cursor = start_f + dur_f
    project.validate()
    return ImportedTimelineSummary('FCPXML', project, len(project.clips), len(project.timeline_markers), tuple(dict.fromkeys(missing)))


_EDL_EVENT_RE = re.compile(
    r'^\s*(\d{3,4})\s+(\S+)\s+(V|A|AA|AA/V|B)\s+(C|D|W\d+)\s+'
    r'(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+'
    r'(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})'
)


def import_edl(path: str | Path, *, width: int = 1920, height: int = 1080,
               fps_num: int = 24, fps_den: int = 1) -> ImportedTimelineSummary:
    """Import a CMX 3600 EDL file into a validated CutCat Project."""
    p = Path(path).expanduser().resolve()
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    fps_int = max(1, int(round(fps_num / max(1, fps_den))))
    project = Project(name=p.stem, width=width, height=height, fps_num=fps_num, fps_den=fps_den)
    events: list[dict] = []
    for line in lines:
        m = _EDL_EVENT_RE.match(line)
        if m:
            events.append({
                'reel': m.group(2),
                'channel': m.group(3),
                'src_in': _smpte_to_frames(m.group(5), fps_int),
                'src_out': _smpte_to_frames(m.group(6), fps_int),
                'rec_in': _smpte_to_frames(m.group(7), fps_int),
                'rec_out': _smpte_to_frames(m.group(8), fps_int),
                'clip_name': m.group(2),
            })
        elif events and 'FROM CLIP NAME:' in line.upper():
            name = line.split(':', 1)[1].strip()
            if name:
                events[-1]['clip_name'] = name
    if not events:
        raise ValueError('No valid CMX 3600 edit events found in EDL file.')

    base_rec = min(e['rec_in'] for e in events)
    media_by_name: dict[str, Media] = {}
    missing: list[str] = []
    for ev in events:
        is_audio = ev['channel'] == 'A'
        track = 2 if is_audio else 0
        start_f = max(0, ev['rec_in'] - base_rec)
        dur_f = max(1, ev['rec_out'] - ev['rec_in'])
        src_in_f = max(0, ev['src_in'])
        cname = ev['clip_name']
        if cname not in media_by_name:
            cand = p.parent / cname
            full_path = str(cand) if cand.is_file() else cname
            if not Path(full_path).is_file():
                missing.append(full_path)
            media = Media(
                id=f'edl-{uuid4().hex[:8]}', path=full_path, name=cname,
                duration=max(10.0, (src_in_f + dur_f + fps_int) / float(fps_int)),
                width=width, height=height, has_video=not is_audio, has_audio=True,
                fps_num=fps_num, fps_den=fps_den,
            )
            project.media.append(media)
            media_by_name[cname] = media
        else:
            media = media_by_name[cname]
            need_s = (src_in_f + dur_f + fps_int) / float(fps_int)
            if media.duration < need_s:
                media.duration = need_s
        # Avoid overlapping clips on same track by nudging start if EDL specifies dissolve overlap
        same = [c for c in project.clips if c.track == track]
        if same and start_f < max(c.end for c in same):
            start_f = max(c.end for c in same)
        project.clips.append(Clip(
            id=uuid4().hex, media_id=media.id, track=track,
            start=start_f, source_in=src_in_f, duration=dur_f,
        ))
    project.validate()
    return ImportedTimelineSummary('CMX 3600 EDL', project, len(project.clips), 0, tuple(dict.fromkeys(missing)))


def export_otio(project: Project, output_path: str | Path) -> Path:
    """Export a CutCat Project into portable OpenTimelineIO (.otio) JSON format."""
    out = Path(output_path).expanduser().absolute()
    if out.exists():
        raise ValueError('Output file already exists. Choose a new filename.')
    fps = float(project.fps)
    media_map = {m.id: m for m in project.media}
    tracks_json = []
    for tid in project.all_tracks:
        is_vid = project.is_video_track(tid)
        clips = sorted((c for c in project.clips if c.track == tid), key=lambda c: c.start)
        children = []
        cursor = 0
        for c in clips:
            if c.start > cursor:
                children.append({
                    'OTIO_SCHEMA': 'Gap.1',
                    'source_range': {
                        'OTIO_SCHEMA': 'TimeRange.1',
                        'start_time': {'OTIO_SCHEMA': 'RationalTime.1', 'value': 0.0, 'rate': fps},
                        'duration': {'OTIO_SCHEMA': 'RationalTime.1', 'value': float(c.start - cursor), 'rate': fps},
                    },
                })
            m = media_map[c.media_id]
            children.append({
                'OTIO_SCHEMA': 'Clip.2',
                'name': m.name,
                'media_reference': {
                    'OTIO_SCHEMA': 'ExternalReference.1',
                    'target_url': m.path,
                    'available_range': {
                        'OTIO_SCHEMA': 'TimeRange.1',
                        'start_time': {'OTIO_SCHEMA': 'RationalTime.1', 'value': 0.0, 'rate': fps},
                        'duration': {'OTIO_SCHEMA': 'RationalTime.1', 'value': float(project.media_frames(m)), 'rate': fps},
                    },
                },
                'source_range': {
                    'OTIO_SCHEMA': 'TimeRange.1',
                    'start_time': {'OTIO_SCHEMA': 'RationalTime.1', 'value': float(c.source_in), 'rate': fps},
                    'duration': {'OTIO_SCHEMA': 'RationalTime.1', 'value': float(c.duration), 'rate': fps},
                },
            })
            cursor = c.end
        tracks_json.append({
            'OTIO_SCHEMA': 'Track.1',
            'name': f'V{tid + 1}' if is_vid else f'A{tid + 1}',
            'kind': 'Video' if is_vid else 'Audio',
            'children': children,
        })
    markers_json = [
        {
            'OTIO_SCHEMA': 'Marker.2',
            'name': mk.name,
            'color': mk.color.upper(),
            'marked_range': {
                'OTIO_SCHEMA': 'TimeRange.1',
                'start_time': {'OTIO_SCHEMA': 'RationalTime.1', 'value': float(mk.start_frame), 'rate': fps},
                'duration': {'OTIO_SCHEMA': 'RationalTime.1', 'value': float(max(1, (mk.end_frame or mk.start_frame) - mk.start_frame)), 'rate': fps},
            },
        }
        for mk in project.timeline_markers
    ]
    doc = {
        'OTIO_SCHEMA': 'Timeline.1',
        'name': project.name,
        'metadata': {'cutcat': {'width': project.width, 'height': project.height, 'fps_num': project.fps_num, 'fps_den': project.fps_den}},
        'tracks': {
            'OTIO_SCHEMA': 'Stack.1',
            'name': 'tracks',
            'markers': markers_json,
            'children': tracks_json,
        },
    }
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return out


def import_otio(path: str | Path) -> ImportedTimelineSummary:
    """Import an OpenTimelineIO (.otio) JSON timeline into a validated CutCat Project."""
    p = Path(path).expanduser().resolve()
    doc = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(doc, dict) or not str(doc.get('OTIO_SCHEMA', '')).startswith('Timeline'):
        raise ValueError('File is not a valid OpenTimelineIO (.otio) timeline.')
    meta = doc.get('metadata', {}).get('cutcat', {}) if isinstance(doc.get('metadata'), dict) else {}
    width = int(meta.get('width', 1920))
    height = int(meta.get('height', 1080))
    fps_num = int(meta.get('fps_num', 24))
    fps_den = int(meta.get('fps_den', 1))
    project = Project(name=str(doc.get('name') or p.stem), width=width, height=height, fps_num=fps_num, fps_den=fps_den)
    stack = doc.get('tracks', {})
    children = stack.get('children', []) if isinstance(stack, dict) else []

    vid_idx, aud_idx = 0, 0
    media_by_url: dict[str, Media] = {}
    missing: list[str] = []
    fps_f = float(project.fps)

    for trk in children:
        kind = str(trk.get('kind', 'Video')).lower()
        is_vid = kind == 'video'
        if is_vid:
            while vid_idx >= len(project.video_tracks):
                project.video_tracks.append(max(project.all_tracks) + 1)
            tid = project.video_tracks[vid_idx]
            vid_idx += 1
        else:
            while aud_idx >= len(project.audio_tracks):
                project.audio_tracks.append(max(project.all_tracks) + 1)
            tid = project.audio_tracks[aud_idx]
            aud_idx += 1
        cursor = 0
        for item in trk.get('children', []):
            schema = str(item.get('OTIO_SCHEMA', ''))
            sr = item.get('source_range') or {}
            st = sr.get('start_time') or {}
            du = sr.get('duration') or {}
            rate = float(du.get('rate') or fps_f or 24.0)
            dur_f = max(1, int(round(float(du.get('value', 0)) / rate * fps_f)))
            if schema.startswith('Gap'):
                cursor += dur_f
                continue
            if schema.startswith('Clip'):
                src_in_f = max(0, int(round(float(st.get('value', 0)) / float(st.get('rate') or rate) * fps_f)))
                mref = item.get('media_reference') or {}
                url = _uri_to_local_path(str(mref.get('target_url') or item.get('name') or 'clip'))
                if url not in media_by_url:
                    if not Path(url).is_file():
                        missing.append(url)
                    avail = (mref.get('available_range') or {}).get('duration') or {}
                    avail_s = float(avail.get('value', 0)) / max(1.0, float(avail.get('rate') or rate))
                    m = Media(
                        id=f'otio-{uuid4().hex[:8]}', path=url,
                        name=str(item.get('name') or Path(url).name),
                        duration=max(avail_s, (src_in_f + dur_f + fps_f) / fps_f),
                        width=width, height=height, has_video=is_vid, has_audio=True,
                        fps_num=fps_num, fps_den=fps_den,
                    )
                    project.media.append(m)
                    media_by_url[url] = m
                else:
                    m = media_by_url[url]
                    need_s = (src_in_f + dur_f + fps_f) / fps_f
                    if m.duration < need_s:
                        m.duration = need_s
                project.clips.append(Clip(
                    id=uuid4().hex, media_id=m.id, track=tid,
                    start=cursor, source_in=src_in_f, duration=dur_f,
                ))
                cursor += dur_f

    for mk in stack.get('markers', []):
        mr = (mk.get('marked_range') or {}).get('start_time') or {}
        rate = float(mr.get('rate') or fps_f or 24.0)
        mf = max(0, int(round(float(mr.get('value', 0)) / rate * fps_f)))
        project.timeline_markers.append(TimelineMarker(
            id=f'mk-{uuid4().hex[:8]}', name=str(mk.get('name') or 'Marker'),
            comment='', color='purple', start_frame=mf,
        ))
    project.validate()
    return ImportedTimelineSummary('OpenTimelineIO', project, len(project.clips), len(project.timeline_markers), tuple(dict.fromkeys(missing)))


def import_timeline_file(path: str | Path) -> ImportedTimelineSummary:
    suf = Path(path).suffix.lower()
    if suf in ('.fcpxml', '.xml'):
        return import_fcpxml(path)
    if suf == '.edl':
        return import_edl(path)
    if suf == '.otio':
        return import_otio(path)
    raise ValueError('Unsupported timeline interchange format. Choose .fcpxml, .edl, or .otio.')
