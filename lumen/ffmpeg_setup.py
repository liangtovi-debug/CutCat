"""FFmpeg environment diagnostics, persistent custom path resolver & explicit guided setup."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil

from . import media_process as subprocess

FFMPEG_CONFIG_PATH = Path.home() / '.cutcat' / 'ffmpeg_paths.json'


@dataclass(frozen=True)
class FFmpegStatus:
    available: bool
    ffmpeg_path: str
    ffprobe_path: str
    version_line: str
    major_version: int
    has_x264: bool
    has_x265: bool
    has_prores: bool
    has_rubberband: bool
    has_vidstab: bool


def load_saved_ffmpeg_paths(config_path: Path | None = None) -> tuple[str, str]:
    p = Path(config_path) if config_path is not None else FFMPEG_CONFIG_PATH
    if not p.is_file():
        return '', ''
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        ff = str(data.get('ffmpeg') or '').strip()
        fp = str(data.get('ffprobe') or '').strip()
        return ff, fp
    except (OSError, ValueError, json.JSONDecodeError):
        return '', ''


def save_custom_ffmpeg_paths(ffmpeg_exe: str, ffprobe_exe: str, config_path: Path | None = None) -> Path:
    ff = Path(ffmpeg_exe).expanduser().resolve(strict=True)
    fp = Path(ffprobe_exe).expanduser().resolve(strict=True)
    if not ff.is_file() or not fp.is_file():
        raise ValueError('Select valid ffmpeg and ffprobe executable files.')
    p = Path(config_path) if config_path is not None else FFMPEG_CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'ffmpeg': str(ff), 'ffprobe': str(fp)}, indent=2), encoding='utf-8')
    os.environ['LUMEN_FFMPEG'] = str(ff)
    os.environ['LUMEN_FFPROBE'] = str(fp)
    return p


def inspect_ffmpeg_environment() -> FFmpegStatus:
    from .media import ffmpeg_binary, ffprobe_binary
    ff = shutil.which(ffmpeg_binary()) or (ffmpeg_binary() if Path(ffmpeg_binary()).is_file() else '')
    fp = shutil.which(ffprobe_binary()) or (ffprobe_binary() if Path(ffprobe_binary()).is_file() else '')
    if not ff or not fp:
        return FFmpegStatus(False, ff, fp, '', 0, False, False, False, False, False)
    try:
        res = subprocess.run([ff, '-version'], capture_output=True, text=True, timeout=10, check=True)
        out = res.stdout or ''
        first = out.splitlines()[0] if out.splitlines() else ''
        m = re.search(r'ffmpeg version\s+(?:n)?(\d+)', first, re.I)
        major = int(m.group(1)) if m else 0
        low = out.lower()
        return FFmpegStatus(
            available=True,
            ffmpeg_path=ff,
            ffprobe_path=fp,
            version_line=first,
            major_version=major,
            has_x264='libx264' in low,
            has_x265='libx265' in low,
            has_prores=True,
            has_rubberband='librubberband' in low,
            has_vidstab='libvidstab' in low,
        )
    except Exception:
        return FFmpegStatus(False, ff, fp, '', 0, False, False, False, False, False)


def winget_available() -> bool:
    return os.name == 'nt' and bool(shutil.which('winget'))


def install_ffmpeg_via_winget(cancel=None) -> str:
    if not winget_available():
        raise RuntimeError('winget is not available on this Windows system.')
    cmd = [
        'winget', 'install', '--id', 'Gyan.FFmpeg', '-e',
        '--accept-source-agreements', '--accept-package-agreements',
    ]
    proc = subprocess.run_cancellable(
        cmd,
        check_cancel=(lambda: (_ for _ in ()).throw(InterruptedError('FFmpeg install cancelled.'))
                      if (cancel is not None and cancel.is_set()) else None),
        timeout=600,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        raise RuntimeError('winget FFmpeg installation did not complete. Please install FFmpeg manually or locate ffmpeg.exe.')
    return 'Gyan.FFmpeg installed via winget.'
