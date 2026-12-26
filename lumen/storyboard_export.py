"""Storyboard Contact Sheet (PNG + Printable HTML) & Shot List CSV Exporter."""
from __future__ import annotations

import base64
import csv
from dataclasses import dataclass
import html
import io
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from .rich_text import _load_font


@dataclass(frozen=True)
class StoryboardShot:
    index: int
    clip_id: str
    clip_name: str
    track_label: str
    start_tc: str
    duration_sec: float
    marker_notes: str
    thumbnail: Image.Image


def _frames_to_tc(frame: int, fps: float) -> str:
    f_rate = max(1, int(round(fps)))
    total_s, rem_f = divmod(max(0, int(frame)), f_rate)
    hrs, rem_s = divmod(total_s, 3600)
    mins, secs = divmod(rem_s, 60)
    return f'{hrs:02d}:{mins:02d}:{secs:02d}:{rem_f:02d}'


def _sample_clip_thumbnail(media_path: str, source_frame: int, fps: float, size: tuple[int, int] = (320, 180)) -> Image.Image:
    w, h = size
    p = Path(media_path)
    if p.is_file():
        cap = cv2.VideoCapture(str(p))
        try:
            if cap.isOpened():
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
                idx = max(0, int(round((source_frame / max(1.0, fps)) * src_fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    img.thumbnail((w, h), Image.Resampling.LANCZOS)
                    bg = Image.new('RGB', (w, h), (16, 18, 28))
                    bg.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
                    return bg
        finally:
            cap.release()
    placeholder = Image.new('RGB', (w, h), (24, 26, 40))
    draw = ImageDraw.Draw(placeholder)
    draw.rectangle([1, 1, w - 2, h - 2], outline=(90, 95, 130), width=1)
    return placeholder


def collect_storyboard_shots(project, *, thumb_size: tuple[int, int] = (320, 180)) -> list[StoryboardShot]:
    """Extract ordered visual shots from video tracks along with timecode & overlapping marker notes."""
    media_map = {m.id: m for m in project.media}
    fps = float(project.fps) or 30.0
    video_clips = sorted(
        (c for c in project.clips if project.is_video_track(c.track) and getattr(c, 'enabled', True)),
        key=lambda c: (c.start, c.track),
    )
    shots: list[StoryboardShot] = []
    for idx, clip in enumerate(video_clips, 1):
        m = media_map.get(clip.media_id)
        name = m.name if m is not None else clip.media_id
        mid_src = int(round(float(clip.source_in) + (clip.duration * 0.35) * float(clip.speed)))
        thumb = _sample_clip_thumbnail(m.path if m is not None else '', mid_src, fps, thumb_size)
        notes = [
            mk.name + (f': {mk.comment}' if mk.comment else '')
            for mk in getattr(project, 'timeline_markers', ())
            if clip.start <= mk.start_frame < clip.end
        ]
        v_idx = project.video_tracks.index(clip.track) + 1 if clip.track in project.video_tracks else 1
        shots.append(StoryboardShot(
            index=idx,
            clip_id=clip.id,
            clip_name=name,
            track_label=f'V{v_idx}',
            start_tc=_frames_to_tc(clip.start, fps),
            duration_sec=clip.duration / fps,
            marker_notes='; '.join(notes),
            thumbnail=thumb,
        ))
    return shots


def export_storyboard_png(project, output_png: str | Path, *, columns: int = 4) -> tuple[Path, int]:
    """Render a crisp studio Storyboard Contact Sheet PNG with shot metadata and timecodes."""
    shots = collect_storyboard_shots(project)
    if not shots:
        raise ValueError('Add at least one video clip to export a storyboard contact sheet')
    cols = max(1, min(6, int(columns)))
    rows = (len(shots) + cols - 1) // cols
    tw, th = 320, 180
    card_h = th + 62
    pad = 20
    header_h = 68
    canvas_w = pad + cols * (tw + pad)
    canvas_h = header_h + pad + rows * (card_h + pad)

    img = Image.new('RGB', (canvas_w, canvas_h), (14, 15, 24))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(24, bold=True)
    f_meta = _load_font(13, bold=False)
    f_bold = _load_font(14, bold=True)

    title_str = f'{project.name or "CutCat Project"}  ·  {project.width}×{project.height}  ·  {len(shots)} Shots'
    draw.text((pad, 20), title_str, font=f_title, fill=(242, 244, 255))
    draw.line([(pad, header_h - 4), (canvas_w - pad, header_h - 4)], fill=(46, 50, 74), width=1)

    for i, shot in enumerate(shots):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (card_h + pad)
        draw.rounded_rectangle([x - 2, y - 2, x + tw + 2, y + card_h + 2], radius=8, fill=(24, 27, 42), outline=(60, 66, 98))
        img.paste(shot.thumbnail, (x, y))
        draw.text((x + 8, y + th + 6), f'#{shot.index:02d} [{shot.track_label}] {shot.clip_name[:26]}', font=f_bold, fill=(235, 238, 255))
        sub = f'{shot.start_tc}  ·  {shot.duration_sec:.2f}s'
        if shot.marker_notes:
            sub += f'  ·  {shot.marker_notes[:24]}'
        draw.text((x + 8, y + th + 28), sub, font=f_meta, fill=(160, 170, 205))

    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out), format='PNG')
    return out, len(shots)


def export_storyboard_html(project, output_html: str | Path) -> tuple[Path, int]:
    """Export a standalone printable HTML Storyboard Contact Sheet with embedded thumbnails."""
    shots = collect_storyboard_shots(project)
    if not shots:
        raise ValueError('Add at least one video clip to export a storyboard contact sheet')
    cards = []
    for shot in shots:
        buf = io.BytesIO()
        shot.thumbnail.save(buf, format='JPEG', quality=86)
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        notes_html = f'<div class="notes">{html.escape(shot.marker_notes)}</div>' if shot.marker_notes else ''
        cards.append(
            f'<div class="card">'
            f'<img src="data:image/jpeg;base64,{b64}"/>'
            f'<div class="title">#{shot.index:02d} [{html.escape(shot.track_label)}] {html.escape(shot.clip_name)}</div>'
            f'<div class="meta">{html.escape(shot.start_tc)} &middot; {shot.duration_sec:.2f}s</div>'
            f'{notes_html}'
            f'</div>'
        )
    doc = (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<title>{html.escape(project.name or "CutCat Storyboard")}</title>'
        '<style>'
        'body{font-family:system-ui,-apple-system,sans-serif;background:#10121c;color:#eceff8;margin:24px;}'
        'h1{font-size:20px;margin:0 0 16px;border-bottom:1px solid #2b3048;padding-bottom:10px;}'
        '.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px;}'
        '.card{background:#181b2a;border:1px solid #2e3450;border-radius:10px;overflow:hidden;padding-bottom:10px;}'
        '.card img{width:100%;display:block;background:#0a0b12;}'
        '.title{font-weight:700;font-size:13px;padding:8px 10px 2px;}'
        '.meta{font-size:12px;color:#9da7c8;padding:0 10px;}'
        '.notes{font-size:11px;color:#c5b3ff;padding:4px 10px 0;}'
        '@media print{body{background:#fff;color:#111;}.card{border-color:#ccc;background:#fafafa;break-inside:avoid;}}'
        '</style></head><body>'
        f'<h1>{html.escape(project.name or "CutCat Studio")} — Storyboard ({project.width}×{project.height}, {len(shots)} shots)</h1>'
        f'<div class="grid">{"".join(cards)}</div></body></html>'
    )
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding='utf-8')
    return out, len(shots)


def export_shot_list_csv(project, output_csv: str | Path) -> tuple[Path, int]:
    """Export structured Shot List CSV for post-production / client review."""
    shots = collect_storyboard_shots(project, thumb_size=(64, 36))
    if not shots:
        raise ValueError('Add at least one video clip to export a shot list')
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.writer(fh)
        writer.writerow(['Shot #', 'Track', 'Clip Name', 'Timeline Start TC', 'Duration (s)', 'Marker Notes'])
        for s in shots:
            writer.writerow([s.index, s.track_label, s.clip_name, s.start_tc, f'{s.duration_sec:.2f}', s.marker_notes])
    return out, len(shots)
