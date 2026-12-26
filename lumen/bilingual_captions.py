"""Bilingual Dual-Language Subtitle Tools (Import/Export Stacked Dual SRT, Split/Merge Dual Layers)."""
from __future__ import annotations

from pathlib import Path
import re


_SRT_TIME_RE = re.compile(
    r'(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})'
)


def _srt_ts_to_frames(h: str, m: str, s: str, ms: str, fps: float) -> int:
    sec = int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
    return max(0, int(round(sec * fps)))


def _frames_to_srt_ts(frame: int, fps: float) -> str:
    sec = max(0.0, float(frame) / max(1.0, fps))
    total_ms = int(round(sec * 1000.0))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f'{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}'


def parse_srt_cues(srt_text: str, fps: float) -> list[tuple[int, int, str]]:
    """Parse SRT content into ``[(start_frame, duration_frames, text), ...]``."""
    cues: list[tuple[int, int, str]] = []
    blocks = re.split(r'\r?\n\r?\n+', srt_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 0 if _SRT_TIME_RE.search(lines[0]) else (1 if len(lines) > 1 and _SRT_TIME_RE.search(lines[1]) else -1)
        if ts_idx < 0:
            continue
        m = _SRT_TIME_RE.search(lines[ts_idx])
        if not m:
            continue
        start_f = _srt_ts_to_frames(m.group(1), m.group(2), m.group(3), m.group(4), fps)
        end_f = _srt_ts_to_frames(m.group(5), m.group(6), m.group(7), m.group(8), fps)
        text = '\n'.join(lines[ts_idx + 1:]).strip()
        if text:
            cues.append((start_f, max(1, end_f - start_f), text))
    return cues


def merge_bilingual_srt_into_editor(
    editor,
    secondary_srt_path: str | Path,
    *,
    mode: str = 'stacked',
) -> int:
    """Import a second-language SRT and pair with existing captions (``'stacked'`` or ``'layer2'``) in 1 Undo."""
    raw = Path(secondary_srt_path).read_text(encoding='utf-8-sig', errors='replace')
    fps = float(editor.project.fps) or 30.0
    cues = parse_srt_cues(raw, fps)
    if not cues:
        raise ValueError('No subtitle cues found in the selected SRT file')

    def change():
        from .model import Caption
        from uuid import uuid4
        updated = 0
        if mode == 'stacked' and editor.project.captions:
            # Match each secondary cue to the nearest primary caption by midpoint overlap
            primaries = sorted(editor.project.captions, key=lambda c: c.start)
            for s_start, s_dur, s_text in cues:
                s_mid = s_start + s_dur * 0.5
                best = min(primaries, key=lambda c: abs((c.start + c.duration * 0.5) - s_mid))
                if abs((best.start + best.duration * 0.5) - s_mid) <= max(int(fps * 2.5), best.duration):
                    if s_text not in best.text:
                        best.text = f'{best.text}\n{s_text}'
                        updated += 1
                else:
                    editor.project.captions.append(Caption(
                        id=uuid4().hex, start=s_start, duration=s_dur, text=s_text, layer=1,
                    ))
                    updated += 1
        else:
            # Place translated captions cleanly on Caption Layer 1 (independent styling / timing)
            for s_start, s_dur, s_text in cues:
                editor.project.captions.append(Caption(
                    id=uuid4().hex, start=s_start, duration=s_dur, text=s_text, layer=1,
                ))
                updated += 1
        return updated

    return editor._commit(change)


def split_stacked_bilingual_to_dual_layers(editor) -> int:
    """Split multi-line bilingual captions (`Line 1\\nLine 2`) into separate Layer 0 and Layer 1 captions (1 Undo)."""
    def change():
        from .model import Caption
        from uuid import uuid4
        created = 0
        new_layer1 = []
        for cap in editor.project.captions:
            if cap.layer == 0 and '\n' in cap.text:
                parts = [p.strip() for p in cap.text.split('\n', 1)]
                if len(parts) == 2 and parts[0] and parts[1]:
                    cap.text = parts[0]
                    new_layer1.append(Caption(
                        id=uuid4().hex,
                        start=cap.start,
                        duration=cap.duration,
                        text=parts[1],
                        layer=1,
                    ))
                    created += 1
        editor.project.captions.extend(new_layer1)
        return created

    return editor._commit(change)


def export_bilingual_srt(project, output_srt: str | Path) -> tuple[Path, int]:
    """Export all caption layers merged chronologically into a clean UTF-8 bilingual SRT file."""
    fps = float(project.fps) or 30.0
    caps = sorted(project.captions, key=lambda c: (c.start, c.layer))
    if not caps:
        raise ValueError('No captions available to export')
    # Group simultaneous layer 0 + layer 1 cues within 3 frames into stacked bilingual blocks
    blocks: list[tuple[int, int, str]] = []
    for cap in caps:
        if blocks and abs(blocks[-1][0] - cap.start) <= 3 and cap.layer > 0:
            prev_s, prev_d, prev_t = blocks[-1]
            blocks[-1] = (prev_s, max(prev_d, cap.duration), f'{prev_t}\n{cap.text}')
        else:
            blocks.append((cap.start, cap.duration, cap.text))
    lines = []
    for idx, (s, d, txt) in enumerate(blocks, 1):
        lines.append(str(idx))
        lines.append(f'{_frames_to_srt_ts(s, fps)} --> {_frames_to_srt_ts(s + d, fps)}')
        lines.append(txt)
        lines.append('')
    out = Path(output_srt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines), encoding='utf-8')
    return out, len(blocks)
