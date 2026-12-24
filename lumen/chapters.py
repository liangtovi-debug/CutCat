"""Video Chapter Markers export: plain-text timestamps, SRT, and FFmpeg MP4 chapter metadata."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import tempfile

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


@dataclass(frozen=True)
class ChapterEntry:
    start_frame: int
    start_seconds: float
    title: str


def format_chapter_timestamp(seconds: float, *, force_hours: bool = False) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0 or force_hours:
        return f'{h}:{m:02d}:{s:02d}'
    return f'{m:02d}:{s:02d}'


def build_chapters_from_markers(project, *, include_intro_at_zero: bool = True) -> list[ChapterEntry]:
    """Convert timeline markers (excluding auto beat markers) into sorted video chapters."""
    from .timeline_markers import is_auto_beat_marker
    fps = float(Fraction(project.fps_num, project.fps_den)) or 30.0
    entries: list[ChapterEntry] = []
    for m in sorted(getattr(project, 'timeline_markers', ()), key=lambda item: (item.start_frame, item.id)):
        if is_auto_beat_marker(m):
            continue
        title = (m.name or getattr(m, 'comment', '') or f'Chapter {len(entries) + 1}').strip()
        if not title:
            continue
        entries.append(ChapterEntry(
            start_frame=int(m.start_frame),
            start_seconds=float(m.start_frame) / fps,
            title=title,
        ))
    # Deduplicate same-second timestamps preserving order
    deduped: list[ChapterEntry] = []
    seen_sec: set[int] = set()
    for ch in entries:
        sec_key = int(round(ch.start_seconds))
        if sec_key in seen_sec:
            continue
        seen_sec.add(sec_key)
        deduped.append(ch)
    if include_intro_at_zero and deduped and int(round(deduped[0].start_seconds)) > 0:
        deduped.insert(0, ChapterEntry(start_frame=0, start_seconds=0.0, title='Intro'))
    return deduped


def chapters_to_plain_text(chapters: list[ChapterEntry]) -> str:
    if not chapters:
        return ''
    force_hours = any(ch.start_seconds >= 3600.0 for ch in chapters)
    return '\n'.join(
        f'{format_chapter_timestamp(ch.start_seconds, force_hours=force_hours)} {ch.title}'
        for ch in chapters
    )


def _srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def chapters_to_srt(chapters: list[ChapterEntry], total_seconds: float) -> str:
    if not chapters:
        return ''
    blocks = []
    for idx, ch in enumerate(chapters, 1):
        end_s = chapters[idx].start_seconds if idx < len(chapters) else max(ch.start_seconds + 1.0, float(total_seconds))
        blocks.append(f'{idx}\n{_srt_time(ch.start_seconds)} --> {_srt_time(end_s)}\n{ch.title}')
    return '\n\n'.join(blocks) + '\n'


def _escape_ffmeta(text: str) -> str:
    for ch in ('\\', '=', ';', '#', '\n'):
        text = text.replace(ch, '\\' + ch)
    return text


def chapters_to_ffmetadata(chapters: list[ChapterEntry], total_seconds: float) -> str:
    lines = [';FFMETADATA1']
    for idx, ch in enumerate(chapters):
        start_ms = max(0, int(round(ch.start_seconds * 1000)))
        end_s = chapters[idx + 1].start_seconds if idx + 1 < len(chapters) else max(ch.start_seconds + 0.5, float(total_seconds))
        end_ms = max(start_ms + 1, int(round(end_s * 1000)))
        lines.extend([
            '[CHAPTER]',
            'TIMEBASE=1/1000',
            f'START={start_ms}',
            f'END={end_ms}',
            f'title={_escape_ffmeta(ch.title)}',
        ])
    return '\n'.join(lines) + '\n'


def embed_chapters_into_mp4(
    source_mp4: str | Path,
    output_mp4: str | Path,
    chapters: list[ChapterEntry],
    total_seconds: float,
) -> Path:
    """Losslessly inject chapter metadata into an MP4 copy without re-encoding."""
    src = Path(source_mp4).expanduser().resolve()
    dst = Path(output_mp4).expanduser().absolute()
    if not src.is_file():
        raise ValueError('Source MP4 file does not exist.')
    if dst.exists() or dst.is_symlink():
        raise ValueError('Output already exists. Choose a new filename; overwriting is disabled.')
    if not chapters:
        raise ValueError('Add at least one timeline marker before exporting chapters.')
    if not ffmpeg_available():
        raise RuntimeError('Install FFmpeg and ffprobe and add them to PATH.')
    meta_text = chapters_to_ffmetadata(chapters, total_seconds)
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with tempfile.TemporaryDirectory(prefix='cutcat-chapters-') as td:
        meta_file = Path(td) / 'chapters.ffmetadata'
        meta_file.write_text(meta_text, encoding='utf-8')
        proc = subprocess.run(
            [
                ffmpeg_binary(), '-hide_banner', '-nostdin', '-y',
                '-i', str(src), '-i', str(meta_file),
                '-map_metadata', '1', '-codec', 'copy',
                '-movflags', '+faststart', str(dst),
            ],
            capture_output=True, text=True, timeout=120, creationflags=creationflags,
        )
        if proc.returncode != 0 or not dst.is_file():
            raise RuntimeError(f'Embedding MP4 chapters failed: {(proc.stderr or "").strip()[-240:]}')
    return dst
