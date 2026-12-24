"""High-quality Animated GIF (2-pass palettegen) & Lossless PNG Image Sequence export.

Both exporters render the exact timeline composite (or optional marked I/O range)
via ``RenderEngine`` without mutating the project or overwriting existing outputs.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Callable

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary
from .render import RenderCancelled, RenderEngine, RenderError


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise RenderCancelled('Render cancelled.')


def export_animated_gif(
    project,
    output_path: str | Path,
    *,
    fps: int = 15,
    width: int | None = 640,
    frame_window: tuple[int, int] | None = None,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Render timeline (or I/O range) to an optimized 2-pass Animated GIF."""
    if not isinstance(fps, int) or not 4 <= fps <= 30:
        raise ValueError('GIF frame rate must be an integer between 4 and 30.')
    if width is not None and (not isinstance(width, int) or not 120 <= width <= 1920):
        raise ValueError('GIF width must be between 120 and 1920 pixels.')
    out = Path(output_path).expanduser().absolute()
    if out.suffix.lower() != '.gif':
        raise RenderError('GIF export filename must end in .gif.')
    if out.exists() or out.is_symlink():
        raise RenderError('Output already exists. Choose a new filename; overwriting is disabled.')
    if not out.parent.is_dir():
        raise RenderError('Output folder does not exist.')
    if not ffmpeg_available():
        raise RenderError('Install FFmpeg and ffprobe and add them to PATH.')
    _check_cancel(cancel)

    with tempfile.TemporaryDirectory(prefix='cutcat-gif-') as td:
        temp_mp4 = Path(td) / 'source.mp4'
        palette = Path(td) / 'palette.png'
        staged_gif = Path(td) / 'out.gif'
        engine = RenderEngine()
        try:
            engine.render(
                project,
                temp_mp4,
                progress=(lambda v: progress(v * 0.6)) if progress else None,
                cancel=cancel,
                export_profile='h264_8bit',
                frame_window=frame_window,
            )
        finally:
            engine.close()
        _check_cancel(cancel)
        scale_filter = f'fps={fps},scale={width}:-1:flags=lanczos' if width else f'fps={fps}'
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        p1 = subprocess.run(
            [
                ffmpeg_binary(), '-hide_banner', '-nostdin', '-y', '-i', str(temp_mp4),
                '-vf', f'{scale_filter},palettegen=stats_mode=diff',
                str(palette),
            ],
            capture_output=True, text=True, timeout=300, creationflags=creationflags,
        )
        if p1.returncode != 0 or not palette.is_file():
            raise RenderError(f'GIF palette generation failed: {(p1.stderr or "").strip()[-240:]}')
        if progress:
            progress(0.8)
        _check_cancel(cancel)
        p2 = subprocess.run(
            [
                ffmpeg_binary(), '-hide_banner', '-nostdin', '-y',
                '-i', str(temp_mp4), '-i', str(palette),
                '-lavfi', f'{scale_filter}[x];[x][1:v]paletteuse=dither=sierra2_4a',
                str(staged_gif),
            ],
            capture_output=True, text=True, timeout=300, creationflags=creationflags,
        )
        if p2.returncode != 0 or not staged_gif.is_file():
            raise RenderError(f'GIF encoding failed: {(p2.stderr or "").strip()[-240:]}')
        out.write_bytes(staged_gif.read_bytes())
        if progress:
            progress(1.0)
    return out


def export_png_sequence(
    project,
    output_dir: str | Path,
    *,
    prefix: str = 'frame_',
    frame_window: tuple[int, int] | None = None,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> tuple[Path, int]:
    """Render timeline (or I/O range) into lossless numbered PNG frames."""
    clean_prefix = ''.join(ch for ch in (prefix or 'frame_') if ch.isalnum() or ch in ('_', '-')) or 'frame_'
    dest = Path(output_dir).expanduser().absolute()
    if dest.exists():
        if not dest.is_dir():
            raise RenderError('PNG sequence destination must be a folder.')
        if any(dest.iterdir()):
            raise RenderError('Choose an empty folder for PNG image sequence export.')
    else:
        dest.mkdir(parents=True, exist_ok=True)
    if not ffmpeg_available():
        raise RenderError('Install FFmpeg and ffprobe and add them to PATH.')
    _check_cancel(cancel)

    with tempfile.TemporaryDirectory(prefix='cutcat-pngseq-') as td:
        temp_mp4 = Path(td) / 'source.mp4'
        engine = RenderEngine()
        try:
            engine.render(
                project,
                temp_mp4,
                progress=(lambda v: progress(v * 0.65)) if progress else None,
                cancel=cancel,
                export_profile='h264_8bit',
                frame_window=frame_window,
            )
        finally:
            engine.close()
        _check_cancel(cancel)
        pattern = str(dest / f'{clean_prefix}%06d.png')
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.run(
            [
                ffmpeg_binary(), '-hide_banner', '-nostdin', '-y', '-i', str(temp_mp4),
                '-vsync', '0', pattern,
            ],
            capture_output=True, text=True, timeout=300, creationflags=creationflags,
        )
        if proc.returncode != 0:
            raise RenderError(f'PNG sequence export failed: {(proc.stderr or "").strip()[-240:]}')
        files = sorted(dest.glob(f'{clean_prefix}*.png'))
        if not files:
            raise RenderError('PNG sequence export produced no image frames.')
        if progress:
            progress(1.0)
        return dest, len(files)
