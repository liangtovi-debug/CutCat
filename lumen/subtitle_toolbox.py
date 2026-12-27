"""Subtitle Pro Toolbox: SRT / WebVTT / Styled ASS Converter, Timecode Shift, FPS Retime & CPS QC Auto-Fixer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class SubtitleCue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class SubtitleQcIssue:
    cue_index: int
    kind: str       # 'overlap' | 'too_short' | 'too_long' | 'high_cps' | 'long_line'
    detail: str


_SRT_TIME_RE = re.compile(r'(\d{1,3}):([0-5]\d):([0-5]\d)[,.](\d{1,3})')
_ASS_TIME_RE = re.compile(r'(\d+):([0-5]\d):([0-5]\d)\.(\d{1,2})')
_ASS_TAG_RE = re.compile(r'\{[^}]*\}')


def _to_ms(h: str, m: str, s: str, frac: str, *, centis: bool = False) -> int:
    ms = int(frac.ljust(2, '0')[:2]) * 10 if centis else int(frac.ljust(3, '0')[:3])
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 1000 + ms


def _fmt_srt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{millis:03d}'


def _fmt_vtt_ms(ms: int) -> str:
    return _fmt_srt_ms(ms).replace(',', '.')


def _fmt_ass_ms(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f'{h}:{m:02d}:{s:02d}.{millis // 10:02d}'


def parse_subtitles(raw_text: str, fmt_hint: str = 'auto') -> list[SubtitleCue]:
    """Parse SRT, WebVTT, or ASS/SSA subtitle text into normalized SubtitleCue items."""
    text = raw_text.lstrip('\ufeff').replace('\r\n', '\n').replace('\r', '\n')
    fmt = fmt_hint.lower()
    if fmt == 'auto':
        if '[events]' in text.lower() or 'dialogue:' in text.lower():
            fmt = 'ass'
        elif text.lstrip().upper().startswith('WEBVTT'):
            fmt = 'vtt'
        else:
            fmt = 'srt'

    cues: list[SubtitleCue] = []
    if fmt == 'ass':
        idx = 1
        for line in text.splitlines():
            if not line.lstrip().lower().startswith('dialogue:'):
                continue
            body = line.split(':', 1)[1]
            parts = body.split(',', 9)
            if len(parts) < 10:
                continue
            m1 = _ASS_TIME_RE.search(parts[1].strip())
            m2 = _ASS_TIME_RE.search(parts[2].strip())
            if not m1 or not m2:
                continue
            st = _to_ms(*m1.groups(), centis=True)
            en = _to_ms(*m2.groups(), centis=True)
            txt = _ASS_TAG_RE.sub('', parts[9]).replace('\\N', '\n').replace('\\n', '\n').strip()
            if txt and en > st:
                cues.append(SubtitleCue(idx, st, en, txt))
                idx += 1
        return cues

    # SRT or WebVTT block parser
    blocks = re.split(r'\n{2,}', text.strip())
    idx = 1
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines or lines[0].upper().startswith('WEBVTT') or lines[0].upper().startswith('NOTE'):
            continue
        timing_line_i = next((i for i, ln in enumerate(lines) if '-->' in ln), -1)
        if timing_line_i < 0:
            continue
        tline = lines[timing_line_i]
        left, right = tline.split('-->', 1)
        m1 = _SRT_TIME_RE.search(left)
        m2 = _SRT_TIME_RE.search(right)
        if not m1 or not m2:
            continue
        st = _to_ms(*m1.groups())
        en = _to_ms(*m2.groups())
        body_lines = lines[timing_line_i + 1:]
        body = '\n'.join(body_lines).strip()
        if body and en > st:
            cues.append(SubtitleCue(idx, st, en, body))
            idx += 1
    return cues


def format_subtitles(
    cues: list[SubtitleCue],
    target_fmt: str = 'srt',
    *,
    video_width: int = 1920,
    video_height: int = 1080,
    font_name: str = 'Microsoft YaHei',
    font_size: int = 52,
) -> str:
    """Serialize SubtitleCue items into SRT, WebVTT, styled ASS, or clean TXT transcript."""
    fmt = target_fmt.lower().lstrip('.')
    if fmt == 'vtt':
        out = ['WEBVTT', '']
        for i, c in enumerate(cues, 1):
            out.append(str(i))
            out.append(f'{_fmt_vtt_ms(c.start_ms)} --> {_fmt_vtt_ms(c.end_ms)}')
            out.append(c.text)
            out.append('')
        return '\n'.join(out).rstrip() + '\n'
    if fmt == 'txt':
        return '\n'.join(c.text.replace('\n', ' ').strip() for c in cues if c.text.strip()) + '\n'
    if fmt == 'ass':
        header = [
            '[Script Info]',
            'Title: CutCat Studio Subtitles',
            'ScriptType: v4.00+',
            f'PlayResX: {int(video_width)}',
            f'PlayResY: {int(video_height)}',
            'ScaledBorderAndShadow: yes',
            '',
            '[V4+ Styles]',
            'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
            f'Style: Default,{font_name},{int(font_size)},&H00FFFFFF,&H0000FFFF,&H0012141E,&H80000000,-1,0,0,0,100,100,0,0,1,2.6,1.2,2,48,48,54,1',
            '',
            '[Events]',
            'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
        ]
        for c in cues:
            txt = c.text.replace('\n', '\\N')
            header.append(f'Dialogue: 0,{_fmt_ass_ms(c.start_ms)},{_fmt_ass_ms(c.end_ms)},Default,,0,0,0,,{txt}')
        return '\n'.join(header) + '\n'

    # Default SRT
    out = []
    for i, c in enumerate(cues, 1):
        out.append(str(i))
        out.append(f'{_fmt_srt_ms(c.start_ms)} --> {_fmt_srt_ms(c.end_ms)}')
        out.append(c.text)
        out.append('')
    return '\n'.join(out).rstrip() + '\n'


def shift_and_retime_cues(
    cues: list[SubtitleCue],
    *,
    offset_ms: int = 0,
    source_fps: float = 24.0,
    target_fps: float = 24.0,
) -> list[SubtitleCue]:
    """Shift subtitle timecodes by offset_ms and optionally scale for FPS drift (e.g. 23.976 -> 25)."""
    scale = float(source_fps) / max(1.0, float(target_fps))
    out: list[SubtitleCue] = []
    for i, c in enumerate(cues, 1):
        st = max(0, int(round(c.start_ms * scale)) + int(offset_ms))
        en = max(st + 100, int(round(c.end_ms * scale)) + int(offset_ms))
        out.append(SubtitleCue(i, st, en, c.text))
    return out


def _visual_len(line: str) -> float:
    """CJK-aware display width (CJK counts as 1.7 Latin chars for reading speed & wrapping)."""
    total = 0.0
    for ch in line:
        total += 1.7 if ord(ch) > 0x2E80 else 1.0
    return total


def _wrap_caption_text(text: str, max_visual_chars: float = 34.0) -> str:
    flat = ' '.join(ln.strip() for ln in text.splitlines() if ln.strip())
    if _visual_len(flat) <= max_visual_chars:
        return flat
    # Split nicely near midpoint on punctuation or space
    mid = len(flat) // 2
    best_pos = -1
    best_dist = 10**9
    for idx, ch in enumerate(flat):
        if ch in ' ，。！？、,.!?;；' and 2 <= idx <= len(flat) - 2:
            d = abs(idx - mid)
            if d < best_dist:
                best_dist = d
                best_pos = idx + (0 if ch == ' ' else 1)
    if best_pos > 0:
        left = flat[:best_pos].strip()
        right = flat[best_pos:].strip()
        if left and right:
            return f'{left}\n{right}'
    return f'{flat[:mid].strip()}\n{flat[mid:].strip()}'


def audit_subtitle_qc(
    cues: list[SubtitleCue],
    *,
    min_dur_ms: int = 600,
    max_dur_ms: int = 7000,
    max_cps: float = 22.0,
    max_line_visual: float = 36.0,
) -> list[SubtitleQcIssue]:
    """Audit cues for broadcast overlaps, reading-speed (CPS), duration & line-length violations."""
    issues: list[SubtitleQcIssue] = []
    prev_end = -1
    for c in cues:
        dur_ms = c.end_ms - c.start_ms
        if prev_end > c.start_ms:
            issues.append(SubtitleQcIssue(c.index, 'overlap', f'Overlaps previous cue by {prev_end - c.start_ms} ms'))
        if dur_ms < min_dur_ms:
            issues.append(SubtitleQcIssue(c.index, 'too_short', f'Duration {dur_ms} ms < {min_dur_ms} ms'))
        if dur_ms > max_dur_ms:
            issues.append(SubtitleQcIssue(c.index, 'too_long', f'Duration {dur_ms} ms > {max_dur_ms} ms'))
        chars = sum(1 for ch in c.text if not ch.isspace())
        cps = chars / max(0.1, dur_ms / 1000.0)
        if cps > max_cps:
            issues.append(SubtitleQcIssue(c.index, 'high_cps', f'Reading speed {cps:.1f} CPS > {max_cps:.1f}'))
        for ln in c.text.splitlines():
            if _visual_len(ln) > max_line_visual:
                issues.append(SubtitleQcIssue(c.index, 'long_line', f'Line width {_visual_len(ln):.0f} > {max_line_visual:.0f}'))
                break
        prev_end = max(prev_end, c.end_ms)
    return issues


def auto_repair_subtitles(
    cues: list[SubtitleCue],
    *,
    min_dur_ms: int = 700,
    max_dur_ms: int = 6800,
    min_gap_ms: int = 40,
    max_line_visual: float = 34.0,
) -> list[SubtitleCue]:
    """Sort cues chronologically, fix overlaps/short durations, and wrap long CJK/Latin lines cleanly."""
    ordered = sorted(cues, key=lambda c: (c.start_ms, c.end_ms))
    fixed: list[SubtitleCue] = []
    for i, c in enumerate(ordered):
        st = max(0, c.start_ms)
        en = max(st + min_dur_ms, c.end_ms)
        if en - st > max_dur_ms:
            en = st + max_dur_ms
        if fixed and st < fixed[-1].end_ms + min_gap_ms:
            prev = fixed[-1]
            mid_end = max(prev.start_ms + 250, st - min_gap_ms)
            if mid_end < prev.end_ms:
                fixed[-1] = SubtitleCue(prev.index, prev.start_ms, mid_end, prev.text)
            st = max(st, fixed[-1].end_ms + min_gap_ms)
            en = max(st + min_dur_ms, en)
        wrapped = _wrap_caption_text(c.text, max_visual_chars=max_line_visual)
        fixed.append(SubtitleCue(i + 1, st, en, wrapped))
    return fixed


def convert_subtitle_file(
    source_path: str | Path,
    output_path: str | Path,
    *,
    offset_ms: int = 0,
    source_fps: float = 24.0,
    target_fps: float = 24.0,
    auto_repair: bool = True,
) -> tuple[Path, int, int]:
    """Load, retime/repair, and export a subtitle file based on output extension (.srt/.vtt/.ass/.txt)."""
    src = Path(source_path)
    out = Path(output_path)
    raw = src.read_text(encoding='utf-8-sig', errors='replace')
    cues = parse_subtitles(raw, fmt_hint='auto')
    issues_before = len(audit_subtitle_qc(cues))
    cues = shift_and_retime_cues(cues, offset_ms=offset_ms, source_fps=source_fps, target_fps=target_fps)
    if auto_repair:
        cues = auto_repair_subtitles(cues)
    ext = out.suffix.lower().lstrip('.') or 'srt'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_subtitles(cues, target_fmt=ext), encoding='utf-8')
    return out, len(cues), issues_before
