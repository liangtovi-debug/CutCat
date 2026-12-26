"""Post-Production Cue Sheet (CSV/Markdown), Chapter Description Generator & Review Notes CSV Importer."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
import io
from pathlib import Path
import re
from uuid import uuid4

from .timeline_markers import TIMELINE_MARKER_COLORS, TimelineMarker


def _frames_to_tc(frame: int, fps: Fraction | float) -> str:
    fps_i = max(1, int(round(float(fps))))
    f = max(0, int(frame))
    rem = f % fps_i
    total_s = f // fps_i
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f'{h:02d}:{m:02d}:{s:02d}:{rem:02d}'


def _frames_to_mmss(frame: int, fps: Fraction | float) -> str:
    total_s = max(0, int(round(frame / max(1.0, float(fps)))))
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f'{h:d}:{m:02d}:{s:02d}' if h > 0 else f'{m:02d}:{s:02d}'


@dataclass(frozen=True)
class CueSheetRow:
    index: int
    track_label: str
    media_name: str
    source_path: str
    tc_in: str
    tc_out: str
    duration_sec: float
    clip_type: str


def build_cue_sheet_rows(project) -> list[CueSheetRow]:
    """Extract ordered timeline music & footage usage cue sheet rows."""
    media_map = {m.id: m for m in project.media}
    fps_val = float(project.fps) if float(project.fps) > 0 else 30.0
    clips = sorted(
        [c for c in project.clips if getattr(c, 'enabled', True)],
        key=lambda c: (c.start, c.track, c.id),
    )
    rows: list[CueSheetRow] = []
    for idx, clip in enumerate(clips, 1):
        m = media_map.get(clip.media_id)
        name = m.name if m else clip.media_id[:8]
        path = m.path if m else ''
        is_vid = project.is_video_track(clip.track)
        t_lbl = f'V{clip.track + 1}' if is_vid else f'A{clip.track - len(project.video_tracks) + 1}'
        c_type = 'Video' if (m and m.has_video and is_vid) else 'Audio / Music'
        rows.append(CueSheetRow(
            index=idx,
            track_label=t_lbl,
            media_name=name,
            source_path=path,
            tc_in=_frames_to_tc(clip.start, project.fps),
            tc_out=_frames_to_tc(clip.end, project.fps),
            duration_sec=round(clip.duration / fps_val, 2),
            clip_type=c_type,
        ))
    return rows


def export_cue_sheet_csv(project, output_csv: str | Path) -> Path:
    """Write a broadcast-ready Cue Sheet CSV report for all active timeline clips & music tracks."""
    rows = build_cue_sheet_rows(project)
    out = Path(output_csv).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['#', 'Track', 'Type', 'Media Name', 'TC In', 'TC Out', 'Duration (s)', 'Source Path'])
        for r in rows:
            w.writerow([r.index, r.track_label, r.clip_type, r.media_name, r.tc_in, r.tc_out, f'{r.duration_sec:.2f}', r.source_path])
    return out


def format_cue_sheet_markdown(project) -> str:
    rows = build_cue_sheet_rows(project)
    lines = [
        f'# Cue Sheet — {project.name}',
        '',
        '| # | Track | Type | Media | TC In | TC Out | Duration |',
        '|---:|---|---|---|---|---|---:|',
    ]
    for r in rows:
        lines.append(f'| {r.index} | {r.track_label} | {r.clip_type} | {r.media_name} | `{r.tc_in}` | `{r.tc_out}` | {r.duration_sec:.2f}s |')
    if not rows:
        lines.append('| - | - | - | *(No active clips on timeline)* | - | - | - |')
    return '\n'.join(lines) + '\n'


def generate_publish_chapters_text(project) -> str:
    """Format timeline markers (or V1 clip boundaries) into copy-ready video platform chapter timestamps."""
    markers = sorted(getattr(project, 'timeline_markers', []), key=lambda m: m.start_frame)
    entries: list[tuple[int, str]] = []
    for mk in markers:
        if mk.soundtrack_clip_id is not None:
            continue
        title = mk.name.strip() or mk.comment.strip() or 'Chapter'
        entries.append((mk.start_frame, title))

    if not entries:
        media_map = {m.id: m for m in project.media}
        v1 = sorted([c for c in project.clips if c.track == 0 and getattr(c, 'enabled', True)], key=lambda c: c.start)
        for i, c in enumerate(v1, 1):
            nm = Path(media_map[c.media_id].name).stem if c.media_id in media_map else f'Part {i}'
            entries.append((c.start, nm))

    if not entries:
        return '00:00 Intro'

    # Ensure first chapter starts at 00:00 as required by major video platforms
    if entries[0][0] > 0:
        entries.insert(0, (0, 'Intro'))
    lines = [f'{_frames_to_mmss(frame, project.fps)} {title}' for frame, title in entries]
    return '\n'.join(lines)


_TC_RE = re.compile(r'^\s*(?:(\d+):)?(\d+):(\d+)(?:[:.;](\d+))?\s*$')


def _parse_timecode_to_frames(raw: str, fps: Fraction | float) -> int:
    s = raw.strip()
    if not s:
        return 0
    fps_f = float(fps) if float(fps) > 0 else 30.0
    try:
        return max(0, int(round(float(s) * fps_f)))
    except ValueError:
        pass
    m = _TC_RE.match(s)
    if not m:
        raise ValueError(f'Unrecognized timecode format: {raw!r}')
    h = int(m.group(1) or 0)
    mins = int(m.group(2))
    secs = int(m.group(3))
    sub = int(m.group(4) or 0)
    # If separated by ':' or ';', sub is frame count; if '.', sub is fractional seconds
    if '.' in s and m.group(4):
        frac_s = sub / (10 ** len(m.group(4)))
        return max(0, int(round((h * 3600 + mins * 60 + secs + frac_s) * fps_f)))
    return max(0, int(round((h * 3600 + mins * 60 + secs) * fps_f)) + sub)


def parse_review_notes_csv(csv_text: str, fps: Fraction | float) -> list[TimelineMarker]:
    """Parse client/team review comments CSV (`Timecode, Author, Comment, Color`) into TimelineMarkers."""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip('\ufeff')))
    markers: list[TimelineMarker] = []
    for idx, row in enumerate(reader, 1):
        norm = {str(k).strip().lower(): (str(v).strip() if v is not None else '') for k, v in row.items() if k is not None}
        tc_raw = norm.get('timecode') or norm.get('tc') or norm.get('time') or norm.get('start') or ''
        comment = norm.get('comment') or norm.get('note') or norm.get('notes') or norm.get('feedback') or ''
        author = norm.get('author') or norm.get('reviewer') or norm.get('name') or f'Review #{idx}'
        color = (norm.get('color') or 'yellow').lower()
        if color not in TIMELINE_MARKER_COLORS:
            color = 'yellow'
        if not tc_raw and not comment:
            continue
        frame = _parse_timecode_to_frames(tc_raw or '0', fps)
        clean_name = author.replace('\r', ' ').replace('\n', ' ')[:120] or f'Review #{idx}'
        clean_comment = comment.replace('\r\n', '\n').replace('\r', '\n')[:4000]
        markers.append(TimelineMarker(
            id=uuid4().hex,
            name=clean_name,
            comment=clean_comment,
            color=color,
            start_frame=frame,
        ))
    return markers


def import_review_notes_to_editor(editor, csv_path_or_text: str | Path) -> int:
    """Import review notes CSV as color-coded TimelineMarkers in 1 atomic Undo."""
    if isinstance(csv_path_or_text, Path) or (
        isinstance(csv_path_or_text, str)
        and '\n' not in csv_path_or_text
        and Path(csv_path_or_text).is_file()
    ):
        raw = Path(csv_path_or_text).read_text(encoding='utf-8', errors='replace')
    else:
        raw = str(csv_path_or_text)
    markers = parse_review_notes_csv(raw, editor.project.fps)
    if not markers:
        raise ValueError('No valid review note rows found in CSV.')

    editor._commit_timeline_markers([*editor.project.timeline_markers, *markers])
    return len(markers)
