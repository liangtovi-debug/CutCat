"""Animated WebP & Lossless APNG Sticker / Short Social Loop Exporter."""
from __future__ import annotations

from pathlib import Path

import cv2

from . import media_process as subprocess
from .media import ffmpeg_binary


def export_animated_webp(
    source_video: str | Path,
    output_webp: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 3.5,
    width: int = 512,
    fps: int = 15,
    quality: int = 78,
    loop: int = 0,
) -> Path:
    """Export a lightweight looping Animated WebP sticker/clip (uses FFmpeg libwebp with Pillow fallback)."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    out = Path(output_webp).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    w = max(64, min(1920, int(width) & ~1))
    fps_i = max(4, min(30, int(fps)))
    q = max(20, min(100, int(quality)))
    st = max(0.0, float(start_sec))
    dur = max(0.3, min(15.0, float(duration_sec)))

    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe',
        '-ss', f'{st:.3f}', '-t', f'{dur:.3f}', '-i', str(src),
        '-vf', f'fps={fps_i},scale={w}:-2:flags=lanczos',
        '-vcodec', 'libwebp', '-lossless', '0', '-compression_level', '4',
        '-q:v', str(q), '-loop', str(max(0, int(loop))), '-an', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode == 0 and out.is_file() and out.stat().st_size > 100:
        return out

    # Pillow fallback if FFmpeg build lacks libwebp
    from PIL import Image
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f'Animated WebP export failed: {res.stderr[:200]}')
    frames = []
    n_frames = max(2, int(round(dur * fps_i)))
    try:
        for i in range(n_frames):
            cap.set(cv2.CAP_PROP_POS_MSEC, (st + i / float(fps_i)) * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            ih, iw = bgr.shape[:2]
            nh = max(2, int(round(ih * (w / max(1, iw)))) & ~1)
            rgb = cv2.cvtColor(cv2.resize(bgr, (w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError('No readable frames for Animated WebP export.')
    frames[0].save(
        str(out), format='WEBP', save_all=True, append_images=frames[1:],
        duration=int(round(1000.0 / fps_i)), loop=max(0, int(loop)), quality=q,
    )
    return out


def export_animated_apng(
    source_video: str | Path,
    output_png: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 3.0,
    width: int = 480,
    fps: int = 12,
    plays: int = 0,
) -> Path:
    """Export a high-clarity lossless Animated PNG (APNG) loop via FFmpeg."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    out = Path(output_png).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    w = max(64, min(1920, int(width) & ~1))
    fps_i = max(4, min(30, int(fps)))
    st = max(0.0, float(start_sec))
    dur = max(0.3, min(12.0, float(duration_sec)))

    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe',
        '-ss', f'{st:.3f}', '-t', f'{dur:.3f}', '-i', str(src),
        '-vf', f'fps={fps_i},scale={w}:-2:flags=lanczos',
        '-plays', str(max(0, int(plays))), '-f', 'apng', '-an', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'APNG export failed: {res.stderr[:220]}')
    return out
