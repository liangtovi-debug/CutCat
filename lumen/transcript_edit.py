"""Extract selected caption intervals to a detached editable timeline."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from uuid import uuid4

from .audio_gain import shift_audio_gain_keyframes
from .clip_motion import shift_clip_motion
from .model import Clip, Editor, Project
from .timing import ClipTimeMap, sample_boundary, source_position
from .window_animation import shift_window_animation


@dataclass(frozen=True)
class TranscriptPreview:
    draft: Project
    removed_frames: int
    excluded_cues: int


def clip_slice(clip: Clip, first: int, end: int, target: int, fps) -> Clip:
    """Map a half-open timeline interval back to exact source positions."""
    if not clip.start <= first < end <= clip.end or target < 0:
        raise ValueError('Invalid edit interval.')
    offset = first - clip.start
    timing = clip.timing
    mapping = ClipTimeMap(source_position(timing, offset),
                          min(timing.source_out, source_position(timing, end - clip.start)),
                          timing.speed)
    piece = shift_clip_motion(clip, offset)
    piece.id = uuid4().hex
    piece.start = target
    piece.grade = shift_window_animation(clip.grade, offset)
    piece.audio_gain_keyframes = shift_audio_gain_keyframes(
        clip.audio_gain_keyframes, sample_boundary(first, fps) - sample_boundary(clip.start, fps))
    if first != clip.start:
        piece.fade_in = 0
    if end != clip.end:
        piece.fade_out = 0
    Editor._set_clip_timing(piece, mapping)
    return piece


def transcript_preview(project: Project, selected_ids) -> TranscriptPreview:
    """Keep every intersecting picture and sound layer, in source timeline order."""
    selected = set(selected_ids)
    cues = sorted((c for c in project.captions if c.id in selected), key=lambda c: c.start)
    if not cues or len(cues) != len(selected) or len({c.layer for c in cues}) != 1:
        raise ValueError('Select one or more current captions.')
    draft = Project(name='Transcript draft', width=project.width, height=project.height,
                    fps_num=project.fps_num, fps_den=project.fps_den,
                    caption_style=deepcopy(project.caption_style), master_gain_db=project.master_gain_db,
                    video_tracks=list(project.video_tracks), audio_tracks=list(project.audio_tracks),
                    audio_strips=deepcopy(project.audio_strips), muted_tracks=list(project.muted_tracks),
                    solo_track_id=project.solo_track_id,
                    track_edit_locks=[False] * len(project.track_edit_locks))
    clips = sorted(project.clips, key=lambda c: c.start)
    # Keep the subtitles individually editable. Cut underlying media only
    # where actual time was removed, avoiding a tempo, envelope or effect
    # reset at every adjacent line of the transcript.
    intervals = []
    cursor = index = covered_end = 0
    for cue in cues:
        while index < len(clips) and clips[index].start < cue.end:
            covered_end = max(covered_end, clips[index].end)
            index += 1
        if covered_end <= cue.start:
            raise ValueError('A selected caption has no underlying media.')
        if intervals and intervals[-1][1] == cue.start:
            left, _, destination = intervals[-1]
            intervals[-1] = left, cue.end, destination
        else:
            intervals.append((cue.start, cue.end, cursor))
        draft.captions.append(replace(deepcopy(cue), id=uuid4().hex, start=cursor))
        cursor += cue.duration

    active, index = [], 0
    for left, right, destination in intervals:
        active = [c for c in active if c.end > left]
        while index < len(clips) and clips[index].start < right:
            if clips[index].end > left:
                active.append(clips[index])
            index += 1
        for clip in active:
            first, end = max(clip.start, left), min(clip.end, right)
            piece = clip_slice(clip, first, end, destination + first - left, project.fps)
            draft.clips.append(piece)
            # Mute and solo snapshots are keyed by clip ID. Never bake the
            # temporary mute into a manual one or retain a source-project ID.
            manual = project.clip_manually_muted(clip)
            if draft.solo_track_id is not None:
                draft.solo_original_mutes[piece.id] = manual
            if piece.track in draft.muted_tracks:
                draft.track_clip_mutes[piece.id] = manual
    used = {c.media_id for c in draft.clips}
    draft.media = [deepcopy(m) for m in project.media if m.id in used]
    nested = {m.compound_id for m in draft.media if m.compound_id}
    draft.compounds = [deepcopy(c) for c in project.compounds if c.id in nested]
    draft.validate()
    return TranscriptPreview(draft, project.duration_frames - cursor, len(project.captions) - len(cues))


# ---------------------------------------------------------------------------
# P0-3 Offline Subtitle Management, CJK/EN Safe-Area Reflow, SRT/VTT/ASS
# Round-Trip & Active-Timeline Synchronized Text Rough-Cut (1 Atomic Undo)
# ---------------------------------------------------------------------------

import hashlib
from pathlib import Path
import re
from .model import Caption


@dataclass(frozen=True)
class LocalWhisperModelInfo:
    name: str
    path: str
    size_mb: float
    sha256_prefix: str
    family: str


def discover_local_whisper_models(model_dir: str | Path) -> list[LocalWhisperModelInfo]:
    """Scan a user-selected local directory for offline Whisper / whisper.cpp models (zero network)."""
    root = Path(model_dir).expanduser()
    if not root.is_dir():
        return []
    found: list[LocalWhisperModelInfo] = []
    for ext in ('*.bin', '*.gguf', '*.pt', '*.onnx'):
        for p in sorted(root.glob(ext)):
            if not p.is_file() or p.stat().st_size == 0:
                continue
            low = p.name.lower()
            if 'whisper' not in low and 'ggml' not in low:
                continue
            h = hashlib.sha256()
            with p.open('rb') as f:
                h.update(f.read(65536))
            fam = 'whisper.cpp (ggml)' if p.suffix.lower() in ('.bin', '.gguf') else 'whisper-onnx'
            found.append(LocalWhisperModelInfo(
                name=p.name,
                path=str(p.resolve()),
                size_mb=round(p.stat().st_size / (1024.0 * 1024.0), 2),
                sha256_prefix=h.hexdigest()[:16],
                family=fam,
            ))
    return found


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3040 <= code <= 0x30FF) or (0xAC00 <= code <= 0xD7AF)


def _display_units(text: str) -> float:
    return sum(1.0 if _is_cjk_char(c) else 0.55 for c in text)


def split_text_safe_clauses(text: str, *, max_cjk_units: float = 18.0) -> list[str]:
    """Split mixed CJK/English caption text cleanly at natural punctuation & safe-area width."""
    cleaned = ' '.join(text.strip().split())
    if not cleaned:
        return []
    # First split on strong sentence punctuation while keeping punctuation attached
    raw_parts = [p.strip() for p in re.split(r'(?<=[。！？!?；;])\s*', cleaned) if p.strip()]
    out: list[str] = []
    for part in raw_parts:
        if _display_units(part) <= max_cjk_units:
            out.append(part)
            continue
        # Sub-split on commas / spaces without breaking ASCII words
        tokens = re.findall(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af][，,、：:]?|[A-Za-z0-9_\'-]+[,.:;!?]?|\S', part)
        cur = ''
        for tok in tokens:
            sep = '' if (not cur or _is_cjk_char(cur[-1]) or _is_cjk_char(tok[0])) else ' '
            cand = cur + sep + tok
            if cur and _display_units(cand) > max_cjk_units:
                out.append(cur.strip())
                cur = tok
            else:
                cur = cand
        if cur.strip():
            out.append(cur.strip())
    return out


def reflow_captions_safe_area(editor: Editor, *, max_cjk_units: float = 18.0, layer: int | None = None) -> int:
    """Split long CJK/EN captions into safe-area timed clauses proportionally in 1 atomic Undo."""
    def _change():
        proj = editor.project
        new_caps: list[Caption] = []
        changed = 0
        for cap in proj.captions:
            if layer is not None and cap.layer != layer:
                new_caps.append(cap)
                continue
            clauses = split_text_safe_clauses(cap.text, max_cjk_units=max_cjk_units)
            if len(clauses) <= 1:
                new_caps.append(cap)
                continue
            weights = [max(1.0, _display_units(cl)) for cl in clauses]
            total_w = sum(weights)
            cursor = cap.start
            end = cap.end
            for idx, (cl, w) in enumerate(zip(clauses, weights)):
                if idx == len(clauses) - 1:
                    dur = max(1, end - cursor)
                else:
                    rem_clauses = len(clauses) - idx - 1
                    dur = max(1, min(end - cursor - rem_clauses, int(round(cap.duration * (w / total_w)))))
                new_caps.append(replace(deepcopy(cap), id=uuid4().hex, start=cursor, duration=dur, text=cl))
                cursor += dur
            changed += 1
        proj.captions = new_caps
        proj.validate()
        return changed
    return editor._commit(_change)


def batch_replace_caption_text(
    editor: Editor,
    find_text: str,
    replace_text: str,
    *,
    case_sensitive: bool = False,
    layer: int | None = None,
) -> int:
    """Search & replace across project captions in 1 atomic Undo."""
    needle = str(find_text or '')
    if not needle:
        return 0
    pattern = re.compile(re.escape(needle), 0 if case_sensitive else re.IGNORECASE)

    def _change():
        proj = editor.project
        hits = 0
        updated: list[Caption] = []
        for cap in proj.captions:
            if layer is not None and cap.layer != layer:
                updated.append(cap)
                continue
            new_text, count = pattern.subn(replace_text, cap.text)
            if count > 0:
                hits += count
                updated.append(replace(cap, text=new_text))
            else:
                updated.append(cap)
        proj.captions = updated
        proj.validate()
        return hits

    return editor._commit(_change)


def assign_speaker_label(editor: Editor, caption_ids, speaker: str) -> int:
    """Tag selected captions with a speaker prefix (e.g. 'Speaker 1: ') in 1 atomic Undo."""
    ids = set(caption_ids)
    spk = str(speaker or '').strip()
    if not ids or not spk:
        return 0

    def _change():
        proj = editor.project
        changed = 0
        out: list[Caption] = []
        for cap in proj.captions:
            if cap.id in ids:
                body = re.sub(r'^\[[^\]]+\]\s*', '', cap.text.strip())
                out.append(replace(cap, text=f'[{spk}] {body}'))
                changed += 1
            else:
                out.append(cap)
        proj.captions = out
        proj.validate()
        return changed

    return editor._commit(_change)


def apply_text_rough_cut_to_editor(editor: Editor, kept_caption_ids) -> TranscriptPreview:
    """Apply transcript rough-cut directly onto the active project timeline (1 atomic Undo, zero A/V drift)."""
    preview = transcript_preview(editor.project, kept_caption_ids)

    def _change():
        proj = editor.project
        draft = preview.draft
        proj.clips = deepcopy(draft.clips)
        proj.captions = deepcopy(draft.captions)
        proj.av_links = []
        proj.clip_groups = []
        proj.solo_original_mutes = deepcopy(draft.solo_original_mutes)
        proj.track_clip_mutes = deepcopy(draft.track_clip_mutes)
        proj.validate()
        return preview

    return editor._commit(_change)


def _fmt_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000.0)))
    hh, rem = divmod(ms, 3600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f'{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}'


def _fmt_vtt_ts(sec: float) -> str:
    return _fmt_srt_ts(sec).replace(',', '.')


def _fmt_ass_ts(sec: float) -> str:
    cs = max(0, int(round(sec * 100.0)))
    hh, rem = divmod(cs, 360_000)
    mm, rem = divmod(rem, 6000)
    ss, cs = divmod(rem, 100)
    return f'{hh}:{mm:02d}:{ss:02d}.{cs:02d}'


def export_captions_file(project: Project, output_path: str | Path, *, fmt: str = '', layer: int | None = None) -> Path:
    """Export project captions cleanly to SRT, WebVTT (.vtt), or ASS (.ass) UTF-8."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    kind = (fmt or out.suffix.lstrip('.')).lower()
    if kind not in ('srt', 'vtt', 'ass'):
        raise ValueError(f'Unsupported subtitle export format: {kind}')
    fps = float(project.fps)
    cues = sorted((c for c in project.captions if layer is None or c.layer == layer), key=lambda c: (c.start, c.layer))

    if kind == 'srt':
        blocks = []
        for idx, c in enumerate(cues, 1):
            blocks.append(f'{idx}\n{_fmt_srt_ts(c.start / fps)} --> {_fmt_srt_ts(c.end / fps)}\n{c.text}\n')
        text = '\n'.join(blocks)
    elif kind == 'vtt':
        blocks = ['WEBVTT\n']
        for c in cues:
            blocks.append(f'{_fmt_vtt_ts(c.start / fps)} --> {_fmt_vtt_ts(c.end / fps)}\n{c.text}\n')
        text = '\n'.join(blocks)
    else:
        st = project.caption_style
        lines = [
            '[Script Info]',
            'ScriptType: v4.00+',
            f'PlayResX: {project.width}',
            f'PlayResY: {project.height}',
            '',
            '[V4+ Styles]',
            'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
            f'Style: Default,{st.font_family},{st.font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,{st.outline_width},0,2,30,30,{st.margin_bottom},1',
            '',
            '[Events]',
            'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
        ]
        for c in cues:
            body = c.text.replace('\n', '\\N')
            lines.append(f'Dialogue: {c.layer},{_fmt_ass_ts(c.start / fps)},{_fmt_ass_ts(c.end / fps)},Default,,0,0,0,,{body}')
        text = '\n'.join(lines) + '\n'

    out.write_text(text, encoding='utf-8')
    return out


def _parse_ts_sec(ts: str) -> float:
    ts = ts.strip().replace(',', '.')
    parts = ts.split(':')
    if len(parts) == 3:
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60.0 + float(parts[1])
    return float(ts)


def import_captions_file(path: str | Path, fps, *, layer: int = 0) -> list[Caption]:
    """Import SRT, WebVTT, or ASS subtitles back into timed Caption objects."""
    src = Path(path).expanduser().resolve()
    raw = src.read_text(encoding='utf-8-sig')
    ext = src.suffix.lower().lstrip('.')
    fps_f = float(fps)
    out: list[Caption] = []

    if ext == 'ass':
        for line in raw.splitlines():
            if not line.startswith('Dialogue:'):
                continue
            parts = line.split(',', 9)
            if len(parts) < 10:
                continue
            st = max(0, int(round(_parse_ts_sec(parts[1]) * fps_f)))
            en = max(st + 1, int(round(_parse_ts_sec(parts[2]) * fps_f)))
            body = parts[9].replace('\\N', '\n').strip()
            if body:
                out.append(Caption(uuid4().hex, st, en - st, body, layer=layer))
        return out

    # SRT & VTT share HH:MM:SS[,.]mmm --> HH:MM:SS[,.]mmm blocks
    ts_pat = re.compile(r'(\d{1,2}:\d{2}:\d{2}[.,]\d{2,3}|\d{2}:\d{2}[.,]\d{2,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{2,3}|\d{2}:\d{2}[.,]\d{2,3})')
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        m = ts_pat.search(lines[i])
        if not m:
            i += 1
            continue
        st = max(0, int(round(_parse_ts_sec(m.group(1)) * fps_f)))
        en = max(st + 1, int(round(_parse_ts_sec(m.group(2)) * fps_f)))
        i += 1
        body_lines = []
        while i < len(lines) and lines[i].strip() != '':
            body_lines.append(lines[i])
            i += 1
        body = '\n'.join(body_lines).strip()
        if body:
            out.append(Caption(uuid4().hex, st, en - st, body, layer=layer))
    return out

