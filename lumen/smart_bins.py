"""Dynamic Media Smart Bins & Detailed Technical Metadata / Timecode Inspector."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from . import media_process as subprocess
from .media import ffprobe_binary


SMART_BIN_RULES: tuple[tuple[str, str], ...] = (
    ('all', 'All Media'),
    ('4k_uhd', '4K / UHD Footage (≥2160p)'),
    ('portrait', 'Vertical / Portrait (9:16)'),
    ('landscape', 'Landscape / Widescreen'),
    ('high_fps', 'High Frame Rate (≥50 fps)'),
    ('audio_only', 'Audio & Music Only'),
    ('unused', 'Unused Media (Not on Timeline)'),
    ('used', 'Used on Active Timeline'),
    ('offline', 'Offline / Missing Files'),
)


def evaluate_smart_bin(project, rule_key: str) -> list[Any]:
    """Return all Media items in ``project`` matching the dynamic Smart Bin rule."""
    used_ids = {c.media_id for c in project.clips}
    result = []
    for m in project.media:
        if getattr(m, 'compound_id', ''):
            continue
        if rule_key == 'all':
            match = True
        elif rule_key == '4k_uhd':
            match = bool(m.has_video and max(m.width, m.height) >= 3840)
        elif rule_key == 'portrait':
            match = bool(m.has_video and m.height > m.width)
        elif rule_key == 'landscape':
            match = bool(m.has_video and m.width >= m.height)
        elif rule_key == 'high_fps':
            fps = (float(m.fps_num) / float(m.fps_den)) if getattr(m, 'fps_den', 0) else 0.0
            match = bool(m.has_video and fps >= 49.5)
        elif rule_key == 'audio_only':
            match = bool(m.has_audio and not m.has_video)
        elif rule_key == 'unused':
            match = m.id not in used_ids
        elif rule_key == 'used':
            match = m.id in used_ids
        elif rule_key == 'offline':
            match = not Path(m.path).is_file()
        else:
            match = True
        if match:
            result.append(m)
    return result


@dataclass(frozen=True)
class MediaTechnicalMetadata:
    name: str
    path: str
    file_size_bytes: int
    container_format: str
    duration_sec: float
    bitrate_kbps: int
    timecode: str
    video_codec: str
    resolution: str
    fps_text: str
    pixel_format: str
    color_space: str
    audio_codec: str
    audio_sample_rate: int
    audio_channels: int


def inspect_media_metadata(media_path: str | Path) -> MediaTechnicalMetadata:
    """Run read-only ffprobe inspection to extract technical codec, color & timecode metadata."""
    p = Path(media_path)
    if not p.is_file():
        raise ValueError('Media file does not exist on disk')
    cmd = [
        ffprobe_binary(), '-v', 'error',
        '-protocol_whitelist', 'file,pipe',
        '-show_format', '-show_streams', '-of', 'json', str(p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        raise ValueError('Failed to read media technical metadata')
    data = json.loads(res.stdout or '{}')
    fmt = data.get('format') or {}
    streams = data.get('streams') or []
    v = next((s for s in streams if s.get('codec_type') == 'video'), None)
    a = next((s for s in streams if s.get('codec_type') == 'audio'), None)

    tags = dict(fmt.get('tags') or {})
    if v and isinstance(v.get('tags'), dict):
        tags.update(v['tags'])
    tc = str(tags.get('timecode') or tags.get('TIMECODE') or '00:00:00:00')

    fps_text = '—'
    if v:
        rate = str(v.get('avg_frame_rate') or v.get('r_frame_rate') or '0/1')
        if '/' in rate:
            n, d = rate.split('/', 1)
            if int(d) > 0:
                fps_text = f'{int(n) / int(d):.3f} fps'
    color_parts = []
    if v:
        for k in ('color_primaries', 'color_transfer', 'color_space'):
            val = v.get(k)
            if val and val != 'unknown':
                color_parts.append(str(val))

    return MediaTechnicalMetadata(
        name=p.name,
        path=str(p),
        file_size_bytes=p.stat().st_size,
        container_format=str(fmt.get('format_long_name') or fmt.get('format_name') or p.suffix),
        duration_sec=float(fmt.get('duration') or 0.0),
        bitrate_kbps=int(round(float(fmt.get('bit_rate') or 0) / 1000.0)),
        timecode=tc,
        video_codec=str(v.get('codec_name') if v else 'None'),
        resolution=f"{v.get('width', 0)}×{v.get('height', 0)}" if v else '—',
        fps_text=fps_text,
        pixel_format=str(v.get('pix_fmt') if v else '—'),
        color_space=' / '.join(color_parts) if color_parts else 'Rec.709 (inferred)',
        audio_codec=str(a.get('codec_name') if a else 'None'),
        audio_sample_rate=int(a.get('sample_rate') or 0) if a else 0,
        audio_channels=int(a.get('channels') or 0) if a else 0,
    )
