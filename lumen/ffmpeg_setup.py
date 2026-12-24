"""FFmpeg environment diagnostics, persistent custom path resolver & explicit guided setup."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys

from . import media_process as subprocess

FFMPEG_CONFIG_PATH = Path.home() / '.cutcat' / 'ffmpeg_paths.json'
_MACOS = sys.platform == 'darwin'
_BREW_PREFIXES = (Path('/opt/homebrew'), Path('/usr/local'))
_PRIVATE_BIN = Path.home() / 'Library/Application Support/CutCat/Tools/ffmpeg-7/bin'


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
        if not isinstance(data, dict):
            return '', ''
        ff = str(data.get('ffmpeg') or '').strip()
        fp = str(data.get('ffprobe') or '').strip()
        return ff, fp
    except (OSError, ValueError, json.JSONDecodeError):
        return '', ''


def _private_pair_available() -> bool:
    """Discover local tools only in the user's own fixed CutCat tools tree."""
    try:
        for path in (_PRIVATE_BIN, *_PRIVATE_BIN.parents[:3]):
            entry = path.lstat()
            if not stat.S_ISDIR(entry.st_mode) or entry.st_uid != os.getuid() or entry.st_mode & 0o022:
                return False
        for tool in ('ffmpeg', 'ffprobe'):
            path = _PRIVATE_BIN / tool
            entry = path.lstat()
            if (not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.getuid()
                    or entry.st_mode & 0o022 or not os.access(path, os.X_OK)):
                return False
    except OSError:
        return False
    return True


def media_tool(name: str) -> str:
    """Use explicit choices first. Finder may not inherit a shell's Homebrew PATH."""
    env = os.environ.get('LUMEN_' + name.upper(), '').strip()
    if env:
        return env
    saved_ff, saved_fp = load_saved_ffmpeg_paths()
    saved = saved_ff if name == 'ffmpeg' else saved_fp
    if saved and Path(saved).is_file() and (not _MACOS or Path(saved).is_absolute()):
        return saved
    if not _MACOS:
        return name

    # Never assemble a pair from a partial user installation and an unrelated
    # Homebrew install. Only fall back when neither tool was specified or found.
    other = 'ffprobe' if name == 'ffmpeg' else 'ffmpeg'
    companion = saved_fp if name == 'ffmpeg' else saved_ff
    if (os.environ.get('LUMEN_' + other.upper(), '').strip()
            or (companion and Path(companion).is_absolute() and Path(companion).is_file())
            or shutil.which(name) or shutil.which(other)):
        return name
    if _private_pair_available():
        return str(_PRIVATE_BIN / name)
    for prefix in _BREW_PREFIXES:
        for relative in ('opt/ffmpeg@7/bin', 'opt/ffmpeg-full/bin', 'bin'):
            directory = prefix / relative
            if all(shutil.which(str(directory / tool)) for tool in ('ffmpeg', 'ffprobe')):
                return str(directory / name)
    return name


def save_custom_ffmpeg_paths(ffmpeg_exe: str, ffprobe_exe: str, config_path: Path | None = None) -> Path:
    ff = Path(ffmpeg_exe).expanduser().resolve(strict=True)
    fp = Path(ffprobe_exe).expanduser().resolve(strict=True)
    if (not ff.is_file() or not fp.is_file()
            or (_MACOS and not (os.access(ff, os.X_OK) and os.access(fp, os.X_OK)))):
        raise ValueError('Select valid ffmpeg and ffprobe executable files.')
    p = Path(config_path) if config_path is not None else FFMPEG_CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'ffmpeg': str(ff), 'ffprobe': str(fp)}, indent=2), encoding='utf-8')
    os.environ['LUMEN_FFMPEG'] = str(ff)
    os.environ['LUMEN_FFPROBE'] = str(fp)
    return p


def inspect_ffmpeg_environment() -> FFmpegStatus:
    from .media import ffmpeg_binary, ffprobe_binary
    from .render_runtime import read_tool_inventory
    ff = shutil.which(ffmpeg_binary()) or ''
    fp = shutil.which(ffprobe_binary()) or ''
    if not ff or not fp:
        return FFmpegStatus(False, ff, fp, '', 0, False, False, False, False, False)
    try:
        first, filters, codecs = read_tool_inventory(ff, fp)
        m = re.search(r'ffmpeg version\s+(?:n)?(\d+)', first, re.I)
        return FFmpegStatus(
            available=True,
            ffmpeg_path=ff,
            ffprobe_path=fp,
            version_line=first,
            major_version=int(m.group(1)) if m else 0,
            has_x264='libx264' in codecs,
            has_x265='libx265' in codecs,
            has_prores='prores_ks' in codecs,
            has_rubberband='rubberband' in filters,
            has_vidstab={'vidstabdetect', 'vidstabtransform'} <= filters,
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
