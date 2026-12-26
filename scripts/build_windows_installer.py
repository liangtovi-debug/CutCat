"""Build a Windows Inno Setup installer (.exe) from a verified PyInstaller onedir build."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def find_iscc() -> str | None:
    found = shutil.which('ISCC') or shutil.which('ISCC.exe')
    if found:
        return found
    for candidate in (
        Path(r'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'),
        Path(r'C:\Program Files\Inno Setup 6\ISCC.exe'),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-dir', type=Path, default=ROOT / 'dist' / 'LumenEdit-Draft')
    ap.add_argument('--version', default='0.9.0-beta.9')
    args = ap.parse_args()
    if sys.platform != 'win32':
        ap.error('Windows installer builder must be run on Windows.')
    src = args.source_dir.resolve()
    if not (src / 'LumenEdit-Draft.exe').is_file():
        ap.error(f'Missing frozen app directory: {src}')
    iscc = find_iscc()
    if not iscc:
        print('Inno Setup 6 (ISCC.exe) not found on PATH. Install Inno Setup 6 to compile packaging/CutCatSetup.iss.')
        return 2
    iss = ROOT / 'packaging' / 'CutCatSetup.iss'
    subprocess.run([iscc, f'/DMyAppVersion={args.version}', f'/DSourceDir={src}', str(iss)], cwd=ROOT, check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
