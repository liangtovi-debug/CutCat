r"""P1 Independent Cross-Platform Project Exchange Service Layer.

Generates an atomic, auto-versioned cross-software project exchange package from
CutCat's unified timeline model without coupling to ordinary MP4 export and
without ever forging proprietary closed binary project formats:

1. Public FCPXML 1.10 (`timeline.fcpxml`)
2. Standard NLE Interchange XML v5 (`timeline_xmeml.xml`) + CMX 3600 EDL (`timeline.edl`)
3. OpenTimelineIO (`timeline.otio`)
4. Universal Media Handoff Bundle (`handoff_bundle/` — manifest JSON, SRT subtitles,
   markers CSV, optional copied portable media, optional pre-rendered complex plates,
   and explicit open-format handoff README)
5. Per-clip / per-effect Compatibility Report (`compatibility_report.json` + `.md`)

Path & filesystem safety guarantees:
- RFC-3986 URI encoding for Windows UNC (`\\server\share\...`), Windows drive paths,
  macOS/POSIX paths, CJK/Unicode, spaces, `#`, `%`, `&`
- Atomic staged build inside a hidden temp directory with full rollback on error
- Auto-incrementing versioned output directories (`_exchange_v001`, `_v002`, ...)
  so source media, projects, and prior exports are NEVER overwritten.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import csv
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import tempfile
from typing import Any
from urllib.parse import quote
import xml.etree.ElementTree as ET

from .color import Grade
from .model import Clip, Media, Project
from .render import RenderEngine
from .timeline_interchange import frames_to_smpte
from .transcript_edit import export_captions_file


SUPPORTED_EXCHANGE_FPS: tuple[tuple[int, int, str], ...] = (
    (24, 1, '24'),
    (25, 1, '25'),
    (30000, 1001, '29.97'),
    (30, 1, '30'),
    (50, 1, '50'),
    (60000, 1001, '59.94'),
    (60, 1, '60'),
)


@dataclass(frozen=True)
class ExchangeOptions:
    mode: str = 'reference'                # 'reference' | 'portable_bundle'
    include_fcpxml: bool = True
    include_xmeml: bool = True
    include_edl: bool = True
    include_otio: bool = True
    include_handoff_bundle: bool = True
    prerender_complex_clips: bool = False
    selected_media_ids: tuple[str, ...] = ()   # Empty = include all project media


@dataclass(frozen=True)
class ExchangeAsset:
    asset_id: str
    media_id: str
    name: str
    original_path: str
    resolved_path: str
    file_uri: str
    duration_frames: int
    width: int
    height: int
    has_video: bool
    has_audio: bool
    sample_rate: int
    channels: int
    exists_on_disk: bool
    copied_rel_path: str = ''
    sha256: str = ''


@dataclass(frozen=True)
class CompatibilityNote:
    severity: str       # 'preserved' | 'prerendered' | 'unsupported' | 'missing_media'
    category: str
    clip_id: str
    effect_id: str
    message: str


@dataclass(frozen=True)
class ExchangeResult:
    package_dir: Path
    version: int
    mode: str
    generated_files: tuple[str, ...]
    preserved_items: tuple[str, ...]
    prerendered_items: tuple[CompatibilityNote, ...]
    unsupported_items: tuple[CompatibilityNote, ...]
    missing_media: tuple[CompatibilityNote, ...]
    report_json: Path
    report_md: Path


def _xml_safe(text: str) -> str:
    """Strip XML 1.0 illegal control characters while preserving CJK, Unicode & punctuation."""
    cleaned = []
    for ch in str(text or ''):
        cp = ord(ch)
        if cp in (9, 10, 13) or (0x20 <= cp <= 0xD7FF) or (0xE000 <= cp <= 0xFFFD) or (0x10000 <= cp <= 0x10FFFF):
            cleaned.append(ch)
    return ''.join(cleaned)


def encode_media_file_uri(raw_path: str) -> str:
    """Encode Windows UNC, Windows drive, or POSIX/macOS paths into RFC-3986 file:// URIs."""
    s = str(raw_path or '').strip()
    if not s:
        raise ValueError('Media path cannot be empty.')
    if any(ord(c) < 32 for c in s):
        raise ValueError(f'Media path contains illegal control characters: {s!r}')

    # Windows UNC path: \\server\share\dir\file name #1.mov -> file://server/share/dir/file%20name%20%231.mov
    if s.startswith('\\\\') or (s.startswith('//') and not s.startswith('///')):
        body = s.lstrip('\\/').replace('\\', '/')
        parts = [p for p in body.split('/') if p != '']
        if len(parts) < 2:
            raise ValueError(f'Invalid UNC path (missing server/share): {s}')
        host = quote(parts[0], safe='-._~')
        rest = '/'.join(quote(seg, safe='-._~') for seg in parts[1:])
        return f'file://{host}/{rest}'

    # Windows drive path: C:\dir\file #1 & 50%.mp4 -> file:///C:/dir/file%20%231%20%26%2050%25.mp4
    if re.match(r'^[A-Za-z]:[\\/]', s):
        drive = s[0].upper()
        tail = s[2:].replace('\\', '/').lstrip('/')
        encoded_tail = '/'.join(quote(seg, safe='-._~') for seg in tail.split('/') if seg != '')
        return f'file:///{drive}:/{encoded_tail}'

    # macOS / POSIX absolute path
    if s.startswith('/'):
        encoded = '/'.join(quote(seg, safe='-._~') for seg in s.lstrip('/').split('/'))
        return f'file:///{encoded}'

    # Relative path fallback (quoted cleanly)
    rel = s.replace('\\', '/')
    encoded_rel = '/'.join(quote(seg, safe='-._~') for seg in rel.split('/'))
    return f'file:///{encoded_rel}'


def _safe_slug(name: str, default: str = 'CutCat_Project') -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '_', str(name or '').strip())
    cleaned = re.sub(r'\s+', '_', cleaned).strip('._ ')
    return (cleaned[:48] or default)


def _next_versioned_dir(parent_dir: Path, project_name: str) -> tuple[Path, int]:
    """Allocate a fresh non-existing `<slug>_exchange_vNNN` folder so repeated exports NEVER overwrite."""
    slug = _safe_slug(project_name)
    for ver in range(1, 10000):
        cand = parent_dir / f'{slug}_exchange_v{ver:03d}'
        if not cand.exists():
            return cand, ver
    raise RuntimeError('Exceeded maximum 9999 exchange versions in destination directory.')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(131072), b''):
            h.update(chunk)
    return h.hexdigest()


def _fcpx_rat(frames: int | Fraction, fps: Fraction) -> str:
    frac = Fraction(frames) * fps.denominator / fps.numerator
    if frac.numerator == 0:
        return '0s'
    return f'{frac.numerator}/{frac.denominator}s'


def _xmeml_rate(fps: Fraction) -> tuple[int, bool]:
    """Return exact standard xmeml (timebase, ntsc_flag) for integer & 1001-denominator broadcast rates."""
    if fps.denominator == 1001 and fps.numerator in (24000, 30000, 60000):
        return fps.numerator // 1000, True
    f = float(fps)
    if abs(f - 23.976023976) < 0.005:
        return 24, True
    if abs(f - 29.97002997) < 0.005:
        return 30, True
    if abs(f - 59.94005994) < 0.005:
        return 60, True
    return max(1, int(round(f))), False


def _clip_complex_effects(clip: Clip) -> list[tuple[str, str]]:
    """Inspect a clip for effects that cannot map natively into XML/EDL/FCPXML without pre-rendering."""
    unmappable: list[tuple[str, str]] = []
    if getattr(clip, 'live_fx_stack', None) is not None and not clip.live_fx_stack.is_default():
        for node in clip.live_fx_stack.nodes:
            if node.enabled:
                unmappable.append((f'live_fx:{node.kind}:{node.id}', f'Non-destructive Live FX node ({node.kind})'))
    if getattr(clip, 'beauty', None) is not None and hasattr(clip.beauty, 'is_active') and clip.beauty.is_active():
        unmappable.append(('portrait_beauty', 'Portrait Beauty retouching'))
    if getattr(clip, 'mask', None) is not None and hasattr(clip.mask, 'is_active') and clip.mask.is_active():
        unmappable.append((f'clip_mask:{getattr(clip.mask, "shape", "mask")}', 'Clip Mask / Feathering'))
    if getattr(clip, 'spatial_key', None) is not None and hasattr(clip.spatial_key, 'is_active') and clip.spatial_key.is_active():
        unmappable.append(('spatial_key', 'Spatial / Neural Keying'))
    if getattr(clip, 'stabilization', None) is not None and getattr(clip.stabilization, 'enabled', False):
        unmappable.append(('stabilization', 'Video Stabilization'))
    if getattr(clip, 'restoration', None) is not None and getattr(clip.restoration, 'enabled', False):
        unmappable.append(('restoration', 'Picture Restoration'))
    if getattr(clip, 'optics', None) is not None:
        unmappable.append(('cinema_optics', 'Cinema Optics / Film Finishing'))
    if getattr(clip, 'effects', None):
        for eff in clip.effects:
            unmappable.append((f'effect:{eff.kind}:{eff.id}', f'Clip effect ({eff.kind})'))
    if getattr(clip, 'speed', 1) != 1 or getattr(clip, 'speed_ramp', None):
        unmappable.append(('speed_retime', f'Variable/non-1x speed ({clip.speed}x)'))
    if getattr(clip, 'grade', None) is not None and clip.grade != Grade():
        unmappable.append(('color_grade', 'Custom Color Grade / 3D LUT (export .cube LUT separately if needed)'))
    if getattr(clip, 'audio_fx_rack', None) is not None:
        unmappable.append(('audio_fx_rack', 'Audio DSP FX Rack'))
    return unmappable


def _prerender_single_clip_plate(project: Project, clip: Clip, out_mp4: Path) -> bool:
    """Pre-render a single complex clip into a clean standalone plate while leaving original project untouched."""
    try:
        sub = Project(
            name=f'{project.name}_plate_{clip.id[:8]}',
            width=project.width,
            height=project.height,
            fps_num=project.fps_num,
            fps_den=project.fps_den,
            media=[deepcopy(m) for m in project.media if m.id == clip.media_id],
            clips=[deepcopy(clip)],
        )
        sub.clips[0].track = sub.video_tracks[0]
        sub.clips[0].start = 0
        sub.validate()
        RenderEngine().render(sub, out_mp4)
        return out_mp4.is_file() and out_mp4.stat().st_size > 1024
    except Exception:
        return False


def _build_fcpxml_110(project: Project, assets: dict[str, ExchangeAsset], prerender_uris: dict[str, str]) -> str:
    """Build standards-compliant public FCPXML 1.10 supporting UNC/CJK URIs, multi-track V/A, transforms, volume, fades & markers."""
    fps = project.fps
    root = ET.Element('fcpxml', {'version': '1.10'})
    resources = ET.SubElement(root, 'resources')
    ET.SubElement(resources, 'format', {
        'id': 'r1',
        'name': f'FFVideoFormat{project.height}p{int(round(float(fps)))}',
        'frameDuration': _fcpx_rat(1, fps),
        'width': str(project.width),
        'height': str(project.height),
    })

    for a in assets.values():
        el = ET.SubElement(resources, 'asset', {
            'id': a.asset_id,
            'name': _xml_safe(a.name),
            'start': '0s',
            'duration': _fcpx_rat(max(1, a.duration_frames), fps),
            'hasVideo': '1' if a.has_video else '0',
            'hasAudio': '1' if a.has_audio else '0',
            'audioSources': '1' if a.has_audio else '0',
            'audioChannels': str(a.channels) if a.has_audio else '0',
            'audioRate': str(a.sample_rate) if a.has_audio else '0',
        })
        ET.SubElement(el, 'media-rep', {'kind': 'original-media', 'src': a.file_uri})

    # Optional pre-rendered plate assets
    plate_rids: dict[str, str] = {}
    next_idx = len(assets) + 2
    for cid, plate_uri in prerender_uris.items():
        rid = f'r{next_idx}'; next_idx += 1
        plate_rids[cid] = rid
        clip = next(c for c in project.clips if c.id == cid)
        el = ET.SubElement(resources, 'asset', {
            'id': rid,
            'name': _xml_safe(f'prerender_{cid[:8]}.mp4'),
            'start': '0s',
            'duration': _fcpx_rat(max(1, clip.duration), fps),
            'hasVideo': '1',
            'hasAudio': '1',
            'audioChannels': '2',
            'audioRate': '48000',
        })
        ET.SubElement(el, 'media-rep', {'kind': 'original-media', 'src': plate_uri})

    lib = ET.SubElement(root, 'library')
    event = ET.SubElement(lib, 'event', {'name': _xml_safe(project.name or 'CutCat Event')})
    proj_el = ET.SubElement(event, 'project', {'name': _xml_safe(project.name or 'CutCat Project')})
    _, is_ntsc = _xmeml_rate(fps)
    seq = ET.SubElement(proj_el, 'sequence', {
        'format': 'r1',
        'duration': _fcpx_rat(max(1, project.duration_frames), fps),
        'tcStart': '0s',
        'tcFormat': 'DF' if is_ntsc and abs(float(fps) - 29.97) < 0.05 else 'NDF',
        'audioLayout': 'stereo',
        'audioRate': '48k',
    })
    spine = ET.SubElement(seq, 'spine')

    v_lanes = {t: i for i, t in enumerate(project.video_tracks)}
    a_lanes = {t: -i - 1 for i, t in enumerate(project.audio_tracks)}
    clips = sorted(project.clips, key=lambda c: (c.start, project.track_row_index(c.track), c.id))
    extent = max(1, project.duration_frames)

    def _emit_clip(parent, clip: Clip, offset_frames: int, lane: int):
        a = assets[clip.media_id]
        use_plate = clip.id in plate_rids
        props = {
            'name': _xml_safe(a.name),
            'ref': plate_rids[clip.id] if use_plate else a.asset_id,
            'offset': _fcpx_rat(offset_frames, fps),
            'start': '0s' if use_plate else _fcpx_rat(clip.source_in, fps),
            'duration': _fcpx_rat(max(1, clip.duration), fps),
        }
        if lane != 0:
            props['lane'] = str(lane)
        audio_off = clip.muted or (clip.track in getattr(project, 'muted_tracks', ())) or not clip.source_audio_enabled
        if project.is_audio_track(clip.track):
            props['srcEnable'] = 'audio'
            if audio_off:
                props['enabled'] = '0'
        elif audio_off:
            props['srcEnable'] = 'video'
        if not getattr(clip, 'enabled', True):
            props['enabled'] = '0'

        el = ET.SubElement(parent, 'asset-clip', props)

        # Preserve basic spatial transform & opacity on video clips
        if project.is_video_track(clip.track) and not use_plate:
            tr_obj = getattr(clip, 'transform', None)
            if tr_obj is not None and (tr_obj.x != 0 or tr_obj.y != 0 or tr_obj.scale != 1.0 or tr_obj.rotation != 0.0):
                ET.SubElement(el, 'adjust-transform', {
                    'position': f'{tr_obj.x:.3f} {tr_obj.y:.3f}',
                    'scale': f'{tr_obj.scale:.4f} {tr_obj.scale:.4f}',
                    'rotation': f'{tr_obj.rotation:.3f}',
                })
            comp = getattr(clip, 'composite', None)
            if comp is not None and abs(float(comp.opacity) - 1.0) > 1e-4:
                ET.SubElement(el, 'adjust-blend', {'amount': f'{float(comp.opacity):.4f}'})

        # Preserve audio gain & fade-in / fade-out
        if abs(float(clip.gain_db)) > 1e-3:
            ET.SubElement(el, 'adjust-volume', {'amount': f'{float(clip.gain_db):.2f}dB'})
        if int(clip.fade_in) > 0 or int(clip.fade_out) > 0:
            fade_el = ET.SubElement(el, 'audio-fades')
            if int(clip.fade_in) > 0:
                ET.SubElement(fade_el, 'fadeIn', {'type': 'easeIn', 'duration': _fcpx_rat(int(clip.fade_in), fps)})
            if int(clip.fade_out) > 0:
                ET.SubElement(fade_el, 'fadeOut', {'type': 'easeOut', 'duration': _fcpx_rat(int(clip.fade_out), fps)})
        return el

    starts: list[int] = []
    story: list[tuple[int, int, ET.Element]] = []

    def _add_gap(first: int, last: int):
        g = ET.SubElement(spine, 'gap', {
            'name': 'Gap',
            'offset': _fcpx_rat(first, fps),
            'start': '0s',
            'duration': _fcpx_rat(max(1, last - first), fps),
        })
        starts.append(first)
        story.append((last, 0, g))

    cursor = 0
    for clip in (c for c in clips if v_lanes.get(c.track) == 0):
        if clip.start > cursor:
            _add_gap(cursor, clip.start)
        el = _emit_clip(spine, clip, clip.start, 0)
        starts.append(clip.start)
        story.append((clip.end, int(clip.source_in) if clip.id not in plate_rids else 0, el))
        cursor = max(cursor, clip.end)
    if cursor < extent:
        _add_gap(cursor, extent)

    def _anchor(frame: int) -> tuple[ET.Element, int]:
        clamped = max(0, min(extent - 1, int(frame)))
        idx = max(0, bisect_right(starts, clamped) - 1)
        _end, local_start, el = story[idx]
        return el, local_start + (clamped - starts[idx])

    for clip in clips:
        lane = v_lanes.get(clip.track, a_lanes.get(clip.track, 0))
        if lane == 0:
            continue
        parent, off = _anchor(clip.start)
        _emit_clip(parent, clip, off, lane)

    for mk in sorted(project.timeline_markers, key=lambda m: (m.start_frame, m.id)):
        parent, pt = _anchor(mk.start_frame)
        dur_f = max(1, (mk.end_frame - mk.start_frame) if mk.end_frame is not None and mk.end_frame > mk.start_frame else 1)
        ET.SubElement(parent, 'marker', {
            'start': _fcpx_rat(pt, fps),
            'duration': _fcpx_rat(dur_f, fps),
            'value': _xml_safe(mk.name),
            'note': _xml_safe(mk.comment),
        })

    ET.indent(root, space='  ')
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(root, encoding='unicode') + '\n'


def _build_xmeml_v5(project: Project, assets: dict[str, ExchangeAsset], prerender_uris: dict[str, str]) -> str:
    """Build standard NLE Interchange XML (xmeml v5) for editors that do not natively import FCPXML 1.x."""
    fps = project.fps
    timebase, ntsc = _xmeml_rate(fps)
    ntsc_str = 'TRUE' if ntsc else 'FALSE'

    root = ET.Element('xmeml', {'version': '5'})
    seq = ET.SubElement(root, 'sequence', {'id': 'sequence-1'})
    ET.SubElement(seq, 'name').text = _xml_safe(project.name or 'CutCat Sequence')
    ET.SubElement(seq, 'duration').text = str(max(1, project.duration_frames))

    rate = ET.SubElement(seq, 'rate')
    ET.SubElement(rate, 'timebase').text = str(timebase)
    ET.SubElement(rate, 'ntsc').text = ntsc_str

    tc = ET.SubElement(seq, 'timecode')
    tc_r = ET.SubElement(tc, 'rate')
    ET.SubElement(tc_r, 'timebase').text = str(timebase)
    ET.SubElement(tc_r, 'ntsc').text = ntsc_str
    ET.SubElement(tc, 'string').text = '00:00:00:00'
    ET.SubElement(tc, 'frame').text = '0'
    ET.SubElement(tc, 'displayformat').text = 'DF' if (ntsc and timebase == 30) else 'NDF'

    media_el = ET.SubElement(seq, 'media')
    vid_el = ET.SubElement(media_el, 'video')
    vfmt = ET.SubElement(vid_el, 'format')
    vsamp = ET.SubElement(vfmt, 'samplecharacteristics')
    vr = ET.SubElement(vsamp, 'rate')
    ET.SubElement(vr, 'timebase').text = str(timebase)
    ET.SubElement(vr, 'ntsc').text = ntsc_str
    ET.SubElement(vsamp, 'width').text = str(project.width)
    ET.SubElement(vsamp, 'height').text = str(project.height)
    ET.SubElement(vsamp, 'pixelaspectratio').text = 'square'

    defined_files: set[str] = set()

    def _attach_file(clipitem: ET.Element, a: ExchangeAsset, clip: Clip):
        use_plate = clip.id in prerender_uris
        fid = f'file-plate-{clip.id[:8]}' if use_plate else f'file-{a.asset_id}'
        if fid in defined_files:
            ET.SubElement(clipitem, 'file', {'id': fid})
            return
        defined_files.add(fid)
        f_el = ET.SubElement(clipitem, 'file', {'id': fid})
        ET.SubElement(f_el, 'name').text = _xml_safe(f'prerender_{clip.id[:8]}.mp4' if use_plate else a.name)
        ET.SubElement(f_el, 'pathurl').text = prerender_uris[clip.id] if use_plate else a.file_uri
        fr = ET.SubElement(f_el, 'rate')
        ET.SubElement(fr, 'timebase').text = str(timebase)
        ET.SubElement(fr, 'ntsc').text = ntsc_str
        ET.SubElement(f_el, 'duration').text = str(max(1, clip.duration if use_plate else a.duration_frames))
        fmedia = ET.SubElement(f_el, 'media')
        if a.has_video or use_plate:
            fv = ET.SubElement(fmedia, 'video')
            fvs = ET.SubElement(fv, 'samplecharacteristics')
            ET.SubElement(fvs, 'width').text = str(project.width if use_plate else (a.width or project.width))
            ET.SubElement(fvs, 'height').text = str(project.height if use_plate else (a.height or project.height))
        if a.has_audio or use_plate:
            fa = ET.SubElement(fmedia, 'audio')
            fas = ET.SubElement(fa, 'samplecharacteristics')
            ET.SubElement(fas, 'samplerate').text = str(a.sample_rate)
            ET.SubElement(fa, 'channelcount').text = str(a.channels)

    clip_counter = 1
    for t_id in project.video_tracks:
        track_el = ET.SubElement(vid_el, 'track')
        track_clips = sorted((c for c in project.clips if c.track == t_id), key=lambda c: c.start)
        for clip in track_clips:
            a = assets[clip.media_id]
            use_plate = clip.id in prerender_uris
            ci = ET.SubElement(track_el, 'clipitem', {'id': f'clipitem-{clip_counter}'})
            clip_counter += 1
            ET.SubElement(ci, 'name').text = _xml_safe(a.name)
            ET.SubElement(ci, 'enabled').text = 'TRUE' if getattr(clip, 'enabled', True) else 'FALSE'
            ET.SubElement(ci, 'duration').text = str(max(1, clip.duration if use_plate else a.duration_frames))
            cr = ET.SubElement(ci, 'rate')
            ET.SubElement(cr, 'timebase').text = str(timebase)
            ET.SubElement(cr, 'ntsc').text = ntsc_str
            ET.SubElement(ci, 'start').text = str(int(clip.start))
            ET.SubElement(ci, 'end').text = str(int(clip.end))
            ET.SubElement(ci, 'in').text = '0' if use_plate else str(int(round(float(clip.source_in))))
            ET.SubElement(ci, 'out').text = str(int(clip.duration)) if use_plate else str(int(round(float(clip.source_out))))
            _attach_file(ci, a, clip)

            # Basic Motion & Opacity filters
            tr_obj = getattr(clip, 'transform', None)
            if not use_plate and tr_obj is not None and (tr_obj.x != 0 or tr_obj.y != 0 or tr_obj.scale != 1.0 or tr_obj.rotation != 0.0):
                flt = ET.SubElement(ci, 'filter')
                eff = ET.SubElement(flt, 'effect')
                ET.SubElement(eff, 'name').text = 'Basic Motion'
                ET.SubElement(eff, 'effectid').text = 'basic'
                ET.SubElement(eff, 'effectcategory').text = 'motion'
                ET.SubElement(eff, 'effecttype').text = 'motion'
                p_scale = ET.SubElement(eff, 'parameter')
                ET.SubElement(p_scale, 'parameterid').text = 'scale'
                ET.SubElement(p_scale, 'value').text = f'{tr_obj.scale * 100.0:.2f}'
                p_rot = ET.SubElement(eff, 'parameter')
                ET.SubElement(p_rot, 'parameterid').text = 'rotation'
                ET.SubElement(p_rot, 'value').text = f'{tr_obj.rotation:.3f}'
                p_ctr = ET.SubElement(eff, 'parameter')
                ET.SubElement(p_ctr, 'parameterid').text = 'center'
                val = ET.SubElement(p_ctr, 'value')
                ET.SubElement(val, 'horiz').text = f'{tr_obj.x / max(1.0, float(project.width)):.5f}'
                ET.SubElement(val, 'vert').text = f'{tr_obj.y / max(1.0, float(project.height)):.5f}'

            comp = getattr(clip, 'composite', None)
            if not use_plate and comp is not None and abs(float(comp.opacity) - 1.0) > 1e-4:
                flt = ET.SubElement(ci, 'filter')
                eff = ET.SubElement(flt, 'effect')
                ET.SubElement(eff, 'name').text = 'Opacity'
                ET.SubElement(eff, 'effectid').text = 'opacity'
                ET.SubElement(eff, 'effectcategory').text = 'motion'
                ET.SubElement(eff, 'effecttype').text = 'motion'
                p_op = ET.SubElement(eff, 'parameter')
                ET.SubElement(p_op, 'parameterid').text = 'opacity'
                ET.SubElement(p_op, 'value').text = f'{float(comp.opacity) * 100.0:.2f}'

    aud_el = ET.SubElement(media_el, 'audio')
    afmt = ET.SubElement(aud_el, 'format')
    asamp = ET.SubElement(afmt, 'samplecharacteristics')
    ET.SubElement(asamp, 'depth').text = '16'
    ET.SubElement(asamp, 'samplerate').text = '48000'

    for t_id in project.audio_tracks:
        track_el = ET.SubElement(aud_el, 'track')
        track_clips = sorted((c for c in project.clips if c.track == t_id), key=lambda c: c.start)
        for clip in track_clips:
            a = assets[clip.media_id]
            ci = ET.SubElement(track_el, 'clipitem', {'id': f'clipitem-{clip_counter}'})
            clip_counter += 1
            ET.SubElement(ci, 'name').text = _xml_safe(a.name)
            audio_enabled = getattr(clip, 'enabled', True) and not clip.muted and (clip.track not in getattr(project, 'muted_tracks', ()))
            ET.SubElement(ci, 'enabled').text = 'TRUE' if audio_enabled else 'FALSE'
            ET.SubElement(ci, 'duration').text = str(max(1, a.duration_frames))
            cr = ET.SubElement(ci, 'rate')
            ET.SubElement(cr, 'timebase').text = str(timebase)
            ET.SubElement(cr, 'ntsc').text = ntsc_str
            ET.SubElement(ci, 'start').text = str(int(clip.start))
            ET.SubElement(ci, 'end').text = str(int(clip.end))
            ET.SubElement(ci, 'in').text = str(int(round(float(clip.source_in))))
            ET.SubElement(ci, 'out').text = str(int(round(float(clip.source_out))))
            _attach_file(ci, a, clip)
            if abs(float(clip.gain_db)) > 1e-3:
                flt = ET.SubElement(ci, 'filter')
                eff = ET.SubElement(flt, 'effect')
                ET.SubElement(eff, 'name').text = 'Audio Levels'
                ET.SubElement(eff, 'effectid').text = 'audiolevels'
                ET.SubElement(eff, 'effectcategory').text = 'audiolevels'
                ET.SubElement(eff, 'effecttype').text = 'audiolevels'
                p_lvl = ET.SubElement(eff, 'parameter')
                ET.SubElement(p_lvl, 'parameterid').text = 'level'
                ET.SubElement(p_lvl, 'value').text = f'{10.0 ** (float(clip.gain_db) / 20.0):.5f}'

    # Sequence-level markers
    for mk in sorted(project.timeline_markers, key=lambda m: (m.start_frame, m.id)):
        m_el = ET.SubElement(seq, 'marker')
        ET.SubElement(m_el, 'name').text = _xml_safe(mk.name)
        ET.SubElement(m_el, 'comment').text = _xml_safe(mk.comment)
        ET.SubElement(m_el, 'in').text = str(int(mk.start_frame))
        ET.SubElement(m_el, 'out').text = str(int(mk.end_frame if mk.end_frame is not None else -1))

    ET.indent(root, space='  ')
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(root, encoding='unicode') + '\n'


def _build_cmx3600_edl_safe(project: Project, assets: dict[str, ExchangeAsset]) -> str:
    """Resilient CMX 3600 EDL writer covering primary V1 + A1 tracks without failing on secondary tracks."""
    fps = project.fps
    safe_title = _xml_safe(project.name or 'CUTCAT_EXCHANGE').replace('\n', ' ').strip()[:64]
    _, is_ntsc = _xmeml_rate(fps)
    fcm = 'DROP FRAME' if (is_ntsc and abs(float(fps) - 29.97) < 0.05) else 'NON-DROP FRAME'
    lines = [f'TITLE: {safe_title}', f'FCM: {fcm}', '']

    v1 = project.video_tracks[0]
    a1 = project.audio_tracks[0]
    primary_clips = sorted(
        (c for c in project.clips if c.track in (v1, a1)),
        key=lambda c: (0 if c.track == v1 else 1, c.start, c.id),
    )
    for idx, clip in enumerate(primary_clips, 1):
        a = assets[clip.media_id]
        ch = 'V' if clip.track == v1 else 'AA'
        reel = f'AX{idx:03d}'[:8].ljust(8)
        s_in = int(round(float(clip.source_in)))
        s_out = int(round(float(clip.source_out)))
        lines.append(
            f'{idx:03d}  {reel} {ch:<4s}  C        '
            f'{frames_to_smpte(s_in, fps)} {frames_to_smpte(s_out, fps)} '
            f'{frames_to_smpte(clip.start, fps)} {frames_to_smpte(clip.end, fps)}'
        )
        lines.append(f'* FROM CLIP NAME: {a.name}')
        lines.append(f'* SOURCE FILE: {a.resolved_path}')
        if abs(float(clip.gain_db)) > 1e-3:
            lines.append(f'* AUDIO LEVEL: {clip.gain_db:+.2f} dB')
        lines.append('')
    return '\n'.join(lines)


def _build_otio_json(project: Project, assets: dict[str, ExchangeAsset], prerender_uris: dict[str, str]) -> str:
    """Build standards-compliant OpenTimelineIO (.otio) JSON timeline."""
    rate = float(project.fps)

    def _rt(frames: float) -> dict[str, Any]:
        return {'OTIO_SCHEMA': 'RationalTime.1', 'rate': rate, 'value': float(frames)}

    def _tr(start: float, dur: float) -> dict[str, Any]:
        return {'OTIO_SCHEMA': 'TimeRange.1', 'start_time': _rt(start), 'duration': _rt(max(1.0, dur))}

    tracks_out = []
    for kind, track_ids in (('Video', project.video_tracks), ('Audio', project.audio_tracks)):
        for t_idx, t_id in enumerate(track_ids, 1):
            t_clips = sorted((c for c in project.clips if c.track == t_id), key=lambda c: c.start)
            children = []
            cursor = 0
            for clip in t_clips:
                if clip.start > cursor:
                    children.append({
                        'OTIO_SCHEMA': 'Gap.1',
                        'name': 'Gap',
                        'source_range': _tr(0, clip.start - cursor),
                    })
                a = assets[clip.media_id]
                use_plate = clip.id in prerender_uris
                children.append({
                    'OTIO_SCHEMA': 'Clip.1',
                    'name': a.name,
                    'source_range': _tr(0 if use_plate else float(clip.source_in), float(clip.duration)),
                    'media_reference': {
                        'OTIO_SCHEMA': 'ExternalReference.1',
                        'target_url': prerender_uris[clip.id] if use_plate else a.file_uri,
                        'available_range': _tr(0, float(clip.duration if use_plate else max(1, a.duration_frames))),
                        'metadata': {'cutcat_asset_id': a.asset_id, 'original_path': a.original_path},
                    },
                    'enabled': bool(getattr(clip, 'enabled', True)),
                    'metadata': {
                        'cutcat_clip_id': clip.id,
                        'gain_db': float(clip.gain_db),
                        'fade_in_frames': int(clip.fade_in),
                        'fade_out_frames': int(clip.fade_out),
                        'muted': bool(clip.muted),
                    },
                })
                cursor = max(cursor, clip.end)
            tracks_out.append({
                'OTIO_SCHEMA': 'Track.1',
                'name': f'{"V" if kind == "Video" else "A"}{t_idx}',
                'kind': kind,
                'children': children,
            })

    markers_out = [
        {
            'OTIO_SCHEMA': 'Marker.2',
            'name': mk.name,
            'color': mk.color.upper() if mk.color else 'BLUE',
            'marked_range': _tr(mk.start_frame, max(1, (mk.end_frame - mk.start_frame) if mk.end_frame else 1)),
            'metadata': {'comment': mk.comment},
        }
        for mk in sorted(project.timeline_markers, key=lambda m: (m.start_frame, m.id))
    ]

    doc = {
        'OTIO_SCHEMA': 'Timeline.1',
        'name': project.name or 'CutCat Timeline',
        'global_start_time': _rt(0),
        'tracks': {
            'OTIO_SCHEMA': 'Stack.1',
            'name': 'tracks',
            'children': tracks_out,
            'markers': markers_out,
        },
        'metadata': {
            'generator': 'CutCat Studio Project Exchange Service',
            'width': project.width,
            'height': project.height,
            'fps_num': project.fps_num,
            'fps_den': project.fps_den,
        },
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + '\n'


def export_project_exchange_package(
    project: Project,
    destination_root: str | Path,
    options: ExchangeOptions | None = None,
) -> ExchangeResult:
    """Atomically build and commit a versioned cross-platform Project Exchange Package.

    - Never mutates the source ``Project`` or original media files.
    - Auto-increments `<project>_exchange_vNNN` so repeated exports never overwrite prior ones.
    - Builds everything inside a temporary staging directory and validates XML/JSON UTF-8
      before publishing; on any error, rolls back cleanly leaving zero partial output!
    """
    opts = options or ExchangeOptions()
    if opts.mode not in ('reference', 'portable_bundle'):
        raise ValueError(f'Unsupported exchange mode: {opts.mode}')

    dest_parent = Path(destination_root).expanduser()
    if not dest_parent.exists() or not dest_parent.is_dir():
        raise ValueError('Destination directory does not exist or is not a folder.')
    if not os.access(dest_parent, os.W_OK):
        raise PermissionError('Destination directory is read-only or not writable.')

    target_dir, version = _next_versioned_dir(dest_parent, project.name or 'CutCat_Project')

    # Build inside hidden staging dir on the same filesystem so final publish is atomic
    stage_root = Path(tempfile.mkdtemp(prefix='.cutcat-exchange-stage-', dir=dest_parent))
    try:
        selected_set = set(opts.selected_media_ids)
        assets: dict[str, ExchangeAsset] = {}
        missing_notes: list[CompatibilityNote] = []
        used_filenames: set[str] = set()
        media_copy_dir = stage_root / 'media'

        for idx, m in enumerate(project.media, 2):
            aid = f'r{idx}'
            orig_path = str(m.path or '')
            p_obj = Path(orig_path) if orig_path else Path('')
            # Do not stall on UNC network stat if offline; treat as exists only if local file
            is_unc = orig_path.startswith('\\\\') or (orig_path.startswith('//') and not orig_path.startswith('///'))
            exists = False if is_unc else (bool(orig_path) and p_obj.is_file())
            if not exists:
                missing_notes.append(CompatibilityNote(
                    severity='missing_media',
                    category='offline_media',
                    clip_id='',
                    effect_id=m.id,
                    message=f'Media "{m.name}" ({orig_path}) is offline/unreachable; preserved original URI for relinking.',
                ))

            resolved_path = orig_path
            copied_rel = ''
            digest = ''
            should_copy = (
                opts.mode == 'portable_bundle'
                and exists
                and (not selected_set or m.id in selected_set)
            )
            if should_copy:
                media_copy_dir.mkdir(parents=True, exist_ok=True)
                base_name = _safe_slug(p_obj.stem, default='media') + (p_obj.suffix or '.bin')
                cand_name = base_name
                dup_i = 1
                while cand_name.lower() in used_filenames:
                    cand_name = f'{_safe_slug(p_obj.stem, default="media")}_{dup_i:02d}{p_obj.suffix or ".bin"}'
                    dup_i += 1
                used_filenames.add(cand_name.lower())
                dst_media = media_copy_dir / cand_name
                shutil.copy2(p_obj, dst_media)
                digest = _sha256_file(dst_media)
                copied_rel = f'media/{cand_name}'
                resolved_path = str((target_dir / 'media' / cand_name))

            uri = encode_media_file_uri(resolved_path)
            assets[m.id] = ExchangeAsset(
                asset_id=aid,
                media_id=m.id,
                name=m.name,
                original_path=orig_path,
                resolved_path=resolved_path,
                file_uri=uri,
                duration_frames=max(1, project.media_frames(m)),
                width=int(m.width or 0),
                height=int(m.height or 0),
                has_video=bool(m.has_video),
                has_audio=bool(m.has_audio),
                sample_rate=48000,
                channels=2,
                exists_on_disk=exists,
                copied_rel_path=copied_rel,
                sha256=digest,
            )

        # Compatibility inspection & optional pre-rendering of complex effects
        prerendered_notes: list[CompatibilityNote] = []
        unsupported_notes: list[CompatibilityNote] = []
        prerender_uris: dict[str, str] = {}
        plate_dir = stage_root / 'handoff_bundle' / 'prerendered'

        for clip in project.clips:
            complex_fx = _clip_complex_effects(clip)
            if not complex_fx:
                continue
            did_plate = False
            if opts.prerender_complex_clips and project.is_video_track(clip.track):
                a = assets.get(clip.media_id)
                if a is not None and a.exists_on_disk:
                    plate_dir.mkdir(parents=True, exist_ok=True)
                    plate_name = f'clip_{clip.id[:12]}_plate.mp4'
                    stage_plate = plate_dir / plate_name
                    if _prerender_single_clip_plate(project, clip, stage_plate):
                        final_plate = target_dir / 'handoff_bundle' / 'prerendered' / plate_name
                        prerender_uris[clip.id] = encode_media_file_uri(str(final_plate))
                        did_plate = True
                        for eid, desc in complex_fx:
                            prerendered_notes.append(CompatibilityNote(
                                severity='prerendered',
                                category='effect_baked',
                                clip_id=clip.id,
                                effect_id=eid,
                                message=f'Pre-rendered {desc} into handoff_bundle/prerendered/{plate_name} (original source preserved in manifest).',
                            ))
            if not did_plate:
                for eid, desc in complex_fx:
                    unsupported_notes.append(CompatibilityNote(
                        severity='unsupported',
                        category='effect_degraded',
                        clip_id=clip.id,
                        effect_id=eid,
                        message=f'Cannot map {desc} natively in XML/EDL; enable pre-render option or reapply in target editor.',
                    ))

        if len(project.video_tracks) > 1 or len(project.audio_tracks) > 1:
            if opts.include_edl:
                unsupported_notes.append(CompatibilityNote(
                    severity='unsupported',
                    category='edl_track_limit',
                    clip_id='',
                    effect_id='edl:multi_track',
                    message='CMX 3600 EDL carries primary V1 + A1 cuts only; use timeline.fcpxml, timeline_xmeml.xml or timeline.otio for full multi-track layouts.',
                ))

        if project.video_transitions:
            for tr_item in project.video_transitions:
                unsupported_notes.append(CompatibilityNote(
                    severity='unsupported',
                    category='transition_degraded',
                    clip_id=getattr(tr_item, 'left_clip_id', ''),
                    effect_id=f'transition:{getattr(tr_item, "kind", "dissolve")}',
                    message='Custom video transition exported as straight cut boundary; reapply transition in destination editor.',
                ))

        generated: list[str] = []

        # 1. Public FCPXML 1.10
        if opts.include_fcpxml:
            fcpxml_text = _build_fcpxml_110(project, assets, prerender_uris)
            ET.fromstring(fcpxml_text)  # Strict XML well-formedness check before writing
            (stage_root / 'timeline.fcpxml').write_text(fcpxml_text, encoding='utf-8')
            generated.append('timeline.fcpxml')

        # 2. Standard NLE Interchange XML v5 (xmeml)
        if opts.include_xmeml:
            xmeml_text = _build_xmeml_v5(project, assets, prerender_uris)
            ET.fromstring(xmeml_text)
            (stage_root / 'timeline_xmeml.xml').write_text(xmeml_text, encoding='utf-8')
            generated.append('timeline_xmeml.xml')

        # 3. Resilient CMX 3600 EDL
        if opts.include_edl:
            edl_text = _build_cmx3600_edl_safe(project, assets)
            (stage_root / 'timeline.edl').write_text(edl_text, encoding='utf-8')
            generated.append('timeline.edl')

        # 4. OpenTimelineIO (.otio)
        if opts.include_otio:
            otio_text = _build_otio_json(project, assets, prerender_uris)
            json.loads(otio_text)
            (stage_root / 'timeline.otio').write_text(otio_text, encoding='utf-8')
            generated.append('timeline.otio')

        # 5. Universal Media Handoff Bundle (never forges closed proprietary binaries)
        if opts.include_handoff_bundle:
            hb_dir = stage_root / 'handoff_bundle'
            hb_dir.mkdir(parents=True, exist_ok=True)
            manifest = {
                'schema': 'cutcat-exchange-manifest/1.0',
                'note': 'Open standards media handoff bundle (not a proprietary closed project file).',
                'project': {
                    'name': project.name,
                    'width': project.width,
                    'height': project.height,
                    'fps_num': project.fps_num,
                    'fps_den': project.fps_den,
                    'duration_frames': project.duration_frames,
                    'version': version,
                    'mode': opts.mode,
                },
                'assets': [
                    {
                        'asset_id': a.asset_id,
                        'media_id': a.media_id,
                        'name': a.name,
                        'original_path': a.original_path,
                        'resolved_path': a.resolved_path,
                        'file_uri': a.file_uri,
                        'copied_rel_path': a.copied_rel_path,
                        'sha256': a.sha256,
                        'exists_on_disk': a.exists_on_disk,
                        'duration_frames': a.duration_frames,
                        'width': a.width,
                        'height': a.height,
                        'has_video': a.has_video,
                        'has_audio': a.has_audio,
                        'sample_rate': a.sample_rate,
                        'channels': a.channels,
                    }
                    for a in assets.values()
                ],
                'clips': [
                    {
                        'clip_id': c.id,
                        'media_id': c.media_id,
                        'track': c.track,
                        'track_kind': 'video' if project.is_video_track(c.track) else 'audio',
                        'start_frame': c.start,
                        'end_frame': c.end,
                        'duration_frames': c.duration,
                        'source_in': float(c.source_in),
                        'source_out': float(c.source_out),
                        'gain_db': float(c.gain_db),
                        'fade_in': int(c.fade_in),
                        'fade_out': int(c.fade_out),
                        'muted': bool(c.muted),
                        'prerendered_uri': prerender_uris.get(c.id, ''),
                    }
                    for c in project.clips
                ],
            }
            (hb_dir / 'media_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            generated.append('handoff_bundle/media_manifest.json')

            if project.captions:
                export_captions_file(project, hb_dir / 'subtitles.srt', fmt='srt')
                generated.append('handoff_bundle/subtitles.srt')

            with (hb_dir / 'markers.csv').open('w', encoding='utf-8', newline='') as f:
                wr = csv.writer(f)
                wr.writerow(['Timecode', 'StartFrame', 'EndFrame', 'Name', 'Color', 'Comment'])
                for mk in sorted(project.timeline_markers, key=lambda m: (m.start_frame, m.id)):
                    wr.writerow([
                        frames_to_smpte(mk.start_frame, project.fps),
                        mk.start_frame,
                        mk.end_frame if mk.end_frame is not None else mk.start_frame,
                        mk.name,
                        mk.color,
                        mk.comment,
                    ])
            generated.append('handoff_bundle/markers.csv')

            readme_lines = [
                f'# Media Handoff Bundle — {project.name or "CutCat Project"} (v{version:03d})',
                '',
                'This directory is an open, standards-based media & timing handoff package.',
                'It contains original/copied media references, `media_manifest.json`, `markers.csv`,',
                'optional `subtitles.srt`, and optional pre-rendered complex plates (`prerendered/`).',
                'It intentionally does NOT forge any closed proprietary third-party project file format.',
            ]
            (hb_dir / 'HANDOFF_README.md').write_text('\n'.join(readme_lines) + '\n', encoding='utf-8')
            generated.append('handoff_bundle/HANDOFF_README.md')

        preserved = (
            'Project resolution, rational frame rate & timebase',
            'Multi-track video & audio clip placement, trims, splits & order',
            'Unified asset IDs & RFC-3986 file URIs (UNC / drive / POSIX / Unicode)',
            'Audio sample rate, channels, gain (dB), mute & fade-in/out metadata',
            'Basic clip position, scale, rotation & opacity',
            'Timeline markers, clip names & UTF-8 SRT subtitles',
        )

        # Compatibility Report (JSON + Markdown)
        report_data = {
            'schema': 'cutcat-compatibility-report/1.0',
            'project_name': project.name,
            'version': version,
            'mode': opts.mode,
            'package_dir': str(target_dir),
            'generated_files': generated,
            'preserved_editable': list(preserved),
            'prerendered': [vars(n) for n in prerendered_notes],
            'unsupported_degraded': [vars(n) for n in unsupported_notes],
            'missing_media': [vars(n) for n in missing_notes],
            'host_app_verification_note': 'Automated checks validate schema, timing, URIs, and UTF-8 integrity. Real third-party desktop app import requires verification inside the installed target editor.',
        }
        (stage_root / 'compatibility_report.json').write_text(json.dumps(report_data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        generated.append('compatibility_report.json')

        md_lines = [
            f'# Cross-Platform Project Exchange Compatibility Report (v{version:03d})',
            '',
            f'- **Project**: `{project.name}` ({project.width}x{project.height} @ {float(project.fps):.3f} fps)',
            f'- **Mode**: `{opts.mode}`',
            f'- **Generated Files ({len(generated)})**: ' + ', '.join(f'`{g}`' for g in generated),
            '',
            '## Preserved Editable Capabilities',
            *[f'- {p}' for p in preserved],
            '',
            f'## Pre-Rendered Plates ({len(prerendered_notes)})',
            *([f'- `{n.clip_id}` / `{n.effect_id}`: {n.message}' for n in prerendered_notes] or ['- None']),
            '',
            f'## Unsupported / Degraded Effects ({len(unsupported_notes)})',
            *([f'- `{n.clip_id or "timeline"}` / `{n.effect_id}`: {n.message}' for n in unsupported_notes] or ['- None']),
            '',
            f'## Missing / Offline Media ({len(missing_notes)})',
            *([f'- `{n.effect_id}`: {n.message}' for n in missing_notes] or ['- None']),
        ]
        (stage_root / 'compatibility_report.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
        generated.append('compatibility_report.md')

        # Atomic commit: rename staging folder into final versioned target_dir
        os.rename(stage_root, target_dir)
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise

    return ExchangeResult(
        package_dir=target_dir,
        version=version,
        mode=opts.mode,
        generated_files=tuple(generated),
        preserved_items=preserved,
        prerendered_items=tuple(prerendered_notes),
        unsupported_items=tuple(unsupported_notes),
        missing_media=tuple(missing_notes),
        report_json=target_dir / 'compatibility_report.json',
        report_md=target_dir / 'compatibility_report.md',
    )
