"""One-Click Multi-Platform Publish Kit Exporter (Master MP4 + 16:9 & 9:16 Hero Covers + SRT + Chapters + MD)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class PublishKitOptions:
    title: str = 'CutCat Production'
    tagline: str = ''
    export_video: bool = True
    export_cover_16x9: bool = True
    export_cover_9x16: bool = True
    export_srt: bool = True
    export_chapters: bool = True
    export_summary_md: bool = True
    accent_hex: str = '#7C5CFF'


@dataclass(frozen=True)
class PublishKitResult:
    output_dir: Path
    video_mp4: Path | None
    cover_16x9: Path | None
    cover_9x16: Path | None
    subtitles_srt: Path | None
    chapters_txt: Path | None
    summary_md: Path | None
    video_sha256: str = ''


def _slugify(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', '_', (title or 'cutcat_release').strip())
    cleaned = re.sub(r'\s+', '_', cleaned).strip('_')
    return cleaned[:48] or 'cutcat_release'


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r'C:\Windows\Fonts\msyhbd.ttc',
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\simhei.ttf',
        r'C:\Windows\Fonts\arialbd.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def pick_sharpest_hero_rgb(video_path: str | Path, *, sample_count: int = 10) -> np.ndarray:
    """Sample frames from ``video_path`` and return the sharpest non-black RGB frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.full((720, 1280, 3), 24, dtype=np.uint8)
    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        idxs = np.linspace(0, max(0, total - 1), min(max(1, sample_count), total), dtype=int)
        best_rgb = None
        best_score = -1.0
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            score = lap * (1.0 if luma > 18.0 else 0.1)
            if score > best_score:
                best_score = score
                best_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return best_rgb if best_rgb is not None else np.full((720, 1280, 3), 24, dtype=np.uint8)
    finally:
        cap.release()


def compose_cover_thumbnail(
    hero_rgb: np.ndarray,
    *,
    width: int,
    height: int,
    title: str,
    tagline: str = '',
    accent_hex: str = '#7C5CFF',
) -> np.ndarray:
    """Compose a bold, crisp platform cover thumbnail (16:9 or 9:16) with gradient scrim & title."""
    src_h, src_w = hero_rgb.shape[:2]
    scale = max(width / max(1, src_w), height / max(1, src_h))
    nw, nh = max(width, int(round(src_w * scale))), max(height, int(round(src_h * scale)))
    resized = cv2.resize(hero_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    oy, ox = max(0, (nh - height) // 2), max(0, (nw - width) // 2)
    cropped = resized[oy:oy + height, ox:ox + width].copy()

    # Smooth bottom gradient scrim for legible typography
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    scrim = np.clip((y_grad - 0.35) / 0.65, 0.0, 1.0) * 0.78
    blended = cropped.astype(np.float32) * (1.0 - scrim) + np.array([10.0, 12.0, 20.0], dtype=np.float32) * scrim
    base_img = Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8), mode='RGB')
    draw = ImageDraw.Draw(base_img)

    # Parse accent hex
    hx = accent_hex.lstrip('#')
    accent = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)) if len(hx) == 6 else (124, 92, 255)

    pad_x = int(width * 0.06)
    title_sz = max(32, int(min(width, height) * 0.095))
    tag_sz = max(20, int(title_sz * 0.50))
    f_title = _load_font(title_sz)
    f_tag = _load_font(tag_sz)

    base_y = int(height * (0.72 if height < width else 0.74))
    # Accent pill bar above title
    draw.rounded_rectangle([pad_x, base_y - 16, pad_x + int(width * 0.14), base_y - 8], radius=4, fill=accent)

    t_str = (title or 'CutCat Studio')[:42]
    draw.text((pad_x + 3, base_y + 3), t_str, font=f_title, fill=(0, 0, 0))
    draw.text((pad_x, base_y), t_str, font=f_title, fill=(255, 255, 255))

    if tagline.strip():
        ty = base_y + int(title_sz * 1.25)
        draw.text((pad_x + 2, ty + 2), tagline.strip()[:60], font=f_tag, fill=(0, 0, 0))
        draw.text((pad_x, ty), tagline.strip()[:60], font=f_tag, fill=(224, 231, 255))

    return np.asarray(base_img, dtype=np.uint8)


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def _format_chapter_ts(seconds: float) -> str:
    s_total = max(0, int(round(seconds)))
    h = s_total // 3600
    m = (s_total % 3600) // 60
    s = s_total % 60
    return f'{h:02d}:{m:02d}:{s:02d}' if h > 0 else f'{m:02d}:{s:02d}'


def format_project_srt(project: Any) -> str:
    fps = max(1.0, float(getattr(project, 'fps', 30.0)))
    caps = sorted(getattr(project, 'captions', ()), key=lambda c: (c.start, c.end))
    blocks: list[str] = []
    for idx, cap in enumerate(caps, 1):
        t0 = _format_srt_ts(cap.start / fps)
        t1 = _format_srt_ts(max(cap.start + 1, cap.end) / fps)
        blocks.append(f'{idx}\n{t0} --> {t1}\n{cap.text.strip()}\n')
    return '\n'.join(blocks)


def format_project_chapters(project: Any) -> str:
    fps = max(1.0, float(getattr(project, 'fps', 30.0)))
    markers = sorted(getattr(project, 'timeline_markers', ()), key=lambda m: m.start_frame)
    lines: list[str] = []
    if not markers or markers[0].start_frame > 0:
        lines.append('00:00 Intro')
    for m in markers:
        ts = _format_chapter_ts(m.start_frame / fps)
        lbl = (getattr(m, 'name', '') or getattr(m, 'note', '') or f'Chapter f{m.start_frame}').strip()
        lines.append(f'{ts} {lbl}')
    return '\n'.join(lines) + '\n'


def export_multiplatform_publish_kit(
    project: Any,
    output_dir: str | Path,
    options: PublishKitOptions,
    *,
    hero_rgb_override: np.ndarray | None = None,
    cancel=None,
    progress=None,
) -> PublishKitResult:
    """Export complete multi-platform delivery folder (MP4 + 16:9 & 9:16 covers + SRT + Chapters + MD)."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    slug = _slugify(options.title)

    video_mp4: Path | None = None
    video_sha = ''
    if options.export_video:
        video_mp4 = out_root / f'{slug}.mp4'
        from .render import RenderEngine
        RenderEngine(timeout=600).render(
            project,
            video_mp4,
            progress=(lambda p: progress(0.75 * p)) if progress else None,
            cancel=cancel,
        )
        h = hashlib.sha256()
        with video_mp4.open('rb') as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b''):
                h.update(chunk)
        video_sha = h.hexdigest()

    # Resolve hero RGB frame
    if hero_rgb_override is not None:
        hero = np.ascontiguousarray(hero_rgb_override, dtype=np.uint8)
    elif video_mp4 is not None and video_mp4.is_file():
        hero = pick_sharpest_hero_rgb(video_mp4)
    else:
        first_v = next((m for m in getattr(project, 'media', ()) if getattr(m, 'has_video', False) and Path(m.path).is_file()), None)
        hero = pick_sharpest_hero_rgb(first_v.path) if first_v is not None else np.full((720, 1280, 3), 24, dtype=np.uint8)

    cover_16: Path | None = None
    if options.export_cover_16x9:
        c16 = compose_cover_thumbnail(hero, width=1280, height=720, title=options.title, tagline=options.tagline, accent_hex=options.accent_hex)
        cover_16 = out_root / f'{slug}_cover_16x9.png'
        Image.fromarray(c16, mode='RGB').save(cover_16)

    cover_9: Path | None = None
    if options.export_cover_9x16:
        c9 = compose_cover_thumbnail(hero, width=1080, height=1920, title=options.title, tagline=options.tagline, accent_hex=options.accent_hex)
        cover_9 = out_root / f'{slug}_cover_9x16.png'
        Image.fromarray(c9, mode='RGB').save(cover_9)

    srt_path: Path | None = None
    if options.export_srt:
        srt_path = out_root / f'{slug}.srt'
        srt_path.write_text(format_project_srt(project), encoding='utf-8')

    chapters_path: Path | None = None
    if options.export_chapters:
        chapters_path = out_root / f'{slug}_chapters.txt'
        chapters_path.write_text(format_project_chapters(project), encoding='utf-8')

    summary_path: Path | None = None
    if options.export_summary_md:
        fps = max(1.0, float(getattr(project, 'fps', 30.0)))
        dur_sec = getattr(project, 'duration_frames', 0) / fps
        summary_path = out_root / f'{slug}_publish_info.md'
        lines = [
            f'# {options.title}',
            '',
            f'- **Tagline**: {options.tagline or "—"}',
            f'- **Resolution**: {getattr(project, "width", 1920)}×{getattr(project, "height", 1080)} @ {fps:.2f} fps',
            f'- **Duration**: {_format_chapter_ts(dur_sec)} ({getattr(project, "duration_frames", 0)} frames)',
            f'- **Captions**: {len(getattr(project, "captions", ()))} cues',
            f'- **Master MP4 SHA-256**: `{video_sha or "not exported"}`',
            '',
            '## Chapters',
            '```text',
            format_project_chapters(project).strip(),
            '```',
        ]
        summary_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    if progress:
        progress(1.0)
    return PublishKitResult(
        output_dir=out_root,
        video_mp4=video_mp4,
        cover_16x9=cover_16,
        cover_9x16=cover_9,
        subtitles_srt=srt_path,
        chapters_txt=chapters_path,
        summary_md=summary_path,
        video_sha256=video_sha,
    )
