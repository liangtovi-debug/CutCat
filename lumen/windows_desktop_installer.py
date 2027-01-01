"""Zero-UAC Windows Desktop Installer Integration (.lumen File Association, Shortcuts) & Self-Updater.

Features:
- Registers `.lumen` file association strictly under `HKCU\\Software\\Classes` (no admin UAC needed)
  so double-clicking any `.lumen` project launches CutCat Studio directly.
- Creates Start Menu & Desktop shortcuts via Windows Shell COM / PowerShell WScript.Shell cleanly.
- Downloads and SHA-256-verifies newer GitHub Release Windows archives into a safe staging folder
  on explicit user click from `Help -> Check for Updates`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import ssl
import subprocess
import sys
import threading
from typing import Any, Callable
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .api_settings import is_blocked_ai_host


PROG_ID = 'CutCatStudio.Project.1'
FILE_EXT = '.lumen'


@dataclass(frozen=True)
class DesktopInstallReceipt:
    installed: bool
    exe_path: str
    association_registered: bool
    start_menu_shortcut: str
    desktop_shortcut: str


def register_lumen_file_association(exe_path: str | Path, *, dry_run: bool = False) -> bool:
    """Register `.lumen` -> CutCat Studio.exe under HKCU\\Software\\Classes (zero admin UAC)."""
    exe = Path(exe_path).resolve()
    if sys.platform != 'win32':
        return False
    if dry_run:
        return exe.suffix.lower() == '.exe'
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf'Software\Classes\{FILE_EXT}') as k:
        winreg.SetValueEx(k, '', 0, winreg.REG_SZ, PROG_ID)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf'Software\Classes\{PROG_ID}') as k:
        winreg.SetValueEx(k, '', 0, winreg.REG_SZ, 'CutCat Studio Video Project')
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf'Software\Classes\{PROG_ID}\DefaultIcon') as k:
        winreg.SetValueEx(k, '', 0, winreg.REG_SZ, f'"{exe}",0')
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf'Software\Classes\{PROG_ID}\shell\open\command') as k:
        winreg.SetValueEx(k, '', 0, winreg.REG_SZ, f'"{exe}" "%1"')
    return True


def unregister_lumen_file_association() -> bool:
    if sys.platform != 'win32':
        return False
    import winreg
    for sub in (
        rf'Software\Classes\{PROG_ID}\shell\open\command',
        rf'Software\Classes\{PROG_ID}\shell\open',
        rf'Software\Classes\{PROG_ID}\shell',
        rf'Software\Classes\{PROG_ID}\DefaultIcon',
        rf'Software\Classes\{PROG_ID}',
        rf'Software\Classes\{FILE_EXT}',
    ):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
        except OSError:
            pass
    return True


def create_windows_shortcut(link_path: Path, target_exe: Path, *, description: str = 'CutCat Studio') -> bool:
    if sys.platform != 'win32':
        return False
    link_path.parent.mkdir(parents=True, exist_ok=True)
    # Escape single quotes for PowerShell single-quoted string safety
    lp = str(link_path).replace("'", "''")
    tp = str(target_exe).replace("'", "''")
    wd = str(target_exe.parent).replace("'", "''")
    desc = str(description).replace("'", "''")
    ps = (
        f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lp}');"
        f"$s.TargetPath='{tp}';$s.WorkingDirectory='{wd}';$s.Description='{desc}';$s.Save()"
    )
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    proc = subprocess.run(
        ['powershell', '-NoProfile', '-NonInteractive', '-Command', ps],
        capture_output=True, timeout=15, creationflags=creationflags,
    )
    return proc.returncode == 0 and link_path.is_file()


def install_desktop_integration(
    exe_path: str | Path,
    *,
    create_desktop: bool = True,
    create_start_menu: bool = True,
    register_assoc: bool = True,
    shortcut_root_override: Path | None = None,
) -> DesktopInstallReceipt:
    """Perform one-click zero-UAC Windows installation: shortcuts + `.lumen` file association."""
    exe = Path(exe_path).resolve()
    assoc_ok = register_lumen_file_association(exe) if register_assoc else False
    sm_path = ''
    dk_path = ''
    if sys.platform == 'win32':
        if shortcut_root_override is not None:
            sm_target = shortcut_root_override / 'StartMenu' / 'CutCat Studio.lnk'
            dk_target = shortcut_root_override / 'Desktop' / 'CutCat Studio.lnk'
        else:
            appdata = Path(os.environ.get('APPDATA', str(Path.home() / 'AppData' / 'Roaming')))
            sm_target = appdata / 'Microsoft' / 'Windows' / 'Start Menu' / 'Programs' / 'CutCat Studio' / 'CutCat Studio.lnk'
            dk_target = Path.home() / 'Desktop' / 'CutCat Studio.lnk'
        if create_start_menu and create_windows_shortcut(sm_target, exe):
            sm_path = str(sm_target)
        if create_desktop and create_windows_shortcut(dk_target, exe):
            dk_path = str(dk_target)
    return DesktopInstallReceipt(
        installed=bool(assoc_ok or sm_path or dk_path),
        exe_path=str(exe),
        association_registered=assoc_ok,
        start_menu_shortcut=sm_path,
        desktop_shortcut=dk_path,
    )


def download_verified_release_update(
    download_url: str,
    dest_dir: Path,
    *,
    expected_sha256: str = '',
    cancel: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
    allow_loopback_http: bool = False,
) -> dict[str, Any]:
    """Download a verified CutCat release archive (.zip/.tar.gz) to a staging directory."""
    parts = urlsplit(str(download_url).strip())
    if not parts.hostname or is_blocked_ai_host(parts.hostname):
        raise ValueError('Invalid or blocked release download host.')
    if parts.scheme != 'https' and not (allow_loopback_http and parts.scheme == 'http' and parts.hostname in ('127.0.0.1', '::1')):
        raise ValueError('Release updates require HTTPS.')
    fname = Path(parts.path).name or 'CutCat-Studio-Update.zip'
    if not fname.lower().endswith(('.zip', '.tar.gz', '.exe')):
        raise ValueError('Unsupported release archive extension.')
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / fname
    part = dest_dir / f'.{fname}.{os.getpid()}.part'
    ctx = ssl.create_default_context() if parts.scheme == 'https' else None
    req = Request(download_url, headers={'User-Agent': 'CutCat-Updater/1.0'})
    digest = hashlib.sha256()
    received = 0
    total = 0
    try:
        with urlopen(req, timeout=45, context=ctx) as resp:
            cl = resp.headers.get('Content-Length')
            if cl and cl.isdigit():
                total = int(cl)
            with part.open('wb') as out:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError('Update download cancelled.')
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    digest.update(chunk)
                    out.write(chunk)
                    if progress is not None:
                        progress(received, total)
        actual_sha = digest.hexdigest().lower()
        exp = str(expected_sha256 or '').strip().lower()
        if exp and actual_sha != exp:
            raise ValueError(f'Update archive SHA-256 mismatch: expected {exp[:12]}…, got {actual_sha[:12]}…')
        os.replace(part, target)
        return {'ok': True, 'path': str(target), 'bytes': received, 'sha256': actual_sha}
    except Exception:
        if part.exists():
            try:
                part.unlink()
            except OSError:
                pass
        raise
