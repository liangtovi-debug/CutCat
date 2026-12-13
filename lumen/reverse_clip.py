"""1-click Reverse Clip generator (video + audio, matches CapCut 倒放 / Pr Reverse).

Extracts the clip's exact [source_in, source_out] window and reverses video
(`reverse`) and audio (`areverse`) via FFmpeg into a CFR project-matched MP4 so
it integrates seamlessly with grading, motion keyframes, scrubbing, and export.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import os
import tempfile

from . import media_process as subprocess
from .media import ffmpeg_binary, probe
from .derived_media import mark_generated


def generate_reversed_clip_asset(
    project,
    clip,
    *,
    output_dir: str | Path | None = None,
    timeout: float = 90.0,
    cancel=None,
):
    """Reverse `clip`'s source window and return a probed Media asset."""
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None:
        raise ValueError('Clip media not found.')
    source_in_sec = Fraction(clip.source_in) / project.fps
    source_duration = (clip.source_out - clip.source_in) / project.fps

    dest_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir()) / 'cutcat-reversed'
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = '.mp4' if media.has_video else '.wav'
    fd, filename = tempfile.mkstemp(prefix='rev_', suffix=ext, dir=dest_dir)
    os.close(fd)
    out_path = Path(filename)

    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-threads', '4',
        '-ss', f'{float(source_in_sec):.9f}',
        '-t', f'{float(source_duration):.9f}',
        '-i', str(media.path),
    ]
    if media.has_video and media.has_audio:
        rate = f'{project.fps_num}/{project.fps_den}'
        cmd += [
            '-vf', f'fps={rate},reverse',
            '-af', 'areverse',
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart',
            str(out_path),
        ]
    elif media.has_video:
        rate = f'{project.fps_num}/{project.fps_den}'
        cmd += [
            '-an', '-vf', f'fps={rate},reverse',
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            str(out_path),
        ]
    else:
        cmd += [
            '-vn', '-af', 'areverse',
            '-c:a', 'pcm_s16le', '-ar', '48000',
            str(out_path),
        ]

    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if cancel is not None and cancel.is_set():
            raise RuntimeError('Reverse clip cancelled.')
        if res.returncode != 0:
            err = res.stderr.decode('utf-8', errors='replace').strip()
            raise RuntimeError(f'Could not reverse clip: {err[-240:]}')
        return mark_generated(probe(str(out_path)), directory=output_dir, cancel=cancel)
    finally:
        out_path.unlink(missing_ok=True)
