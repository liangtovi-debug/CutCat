"""Create a distributable macOS .dmg disk image from a built CutCat .app bundle (optional codesign)."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--app', type=Path, default=ROOT / 'dist' / 'LumenEdit-Draft.app')
    ap.add_argument('--output', type=Path, default=ROOT / 'dist' / 'CutCat-Studio-macOS.dmg')
    ap.add_argument('--codesign-identity', default='')
    args = ap.parse_args()
    if sys.platform != 'darwin':
        ap.error('macOS DMG builder must be run on macOS.')
    app_path = args.app.resolve()
    if not app_path.is_dir():
        ap.error(f'Missing macOS app bundle: {app_path}')
    if args.codesign_identity:
        subprocess.run(['codesign', '--deep', '--force', '--options', 'runtime',
                        '--sign', args.codesign_identity, str(app_path)], check=True)
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        ap.error(f'Output DMG already exists: {out}')
    with tempfile.TemporaryDirectory(prefix='cutcat-dmg-') as td:
        stage = Path(td) / 'CutCat Studio'
        stage.mkdir()
        shutil.copytree(app_path, stage / app_path.name, symlinks=True)
        (stage / 'Applications').symlink_to('/Applications')
        subprocess.run([
            'hdiutil', 'create', '-volname', 'CutCat Studio',
            '-srcfolder', str(stage), '-ov', '-format', 'UDZO', str(out),
        ], check=True)
    print(f'Created macOS DMG: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
