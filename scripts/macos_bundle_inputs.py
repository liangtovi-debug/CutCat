"""Filter filesystem sidecars from the pinned PyInstaller macOS build recipe."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import stat
import sys

APPLEDOUBLE_MAGIC = bytes.fromhex('00051607')
SPEC_ANCHOR = '\npyz = PYZ(a.pure)\n'


def clean_bundle_entries(entries):
    """Drop only verified regular data sidecars whose twin is also collected."""
    entries = list(entries)
    destinations = {PurePosixPath(dest) for dest, _, _ in entries}
    retained = []
    for entry in entries:
        dest, source, kind = entry
        path = PurePosixPath(dest)
        if not any(part.startswith('._') for part in path.parts):
            retained.append(entry)
            continue
        file = Path(source)
        if (not any(part.startswith('._') for part in path.parent.parts)
                and path.name.startswith('._') and len(path.name) > 2
                and path.with_name(path.name[2:]) in destinations
                and kind == 'DATA' and stat.S_ISREG(file.lstat().st_mode)):
            with file.open('rb') as handle:
                if handle.read(4) == APPLEDOUBLE_MAGIC:
                    print(f'Omitting verified AppleDouble sidecar: {dest}', flush=True)
                    continue
        raise ValueError(f'Ambiguous macOS bundle member: {dest}')
    return retained


def prepare_spec(spec: Path) -> None:
    """Add the TOC check after Analysis and before signing/collecting the bundle."""
    code = spec.read_text(encoding='utf-8')
    if code.count(SPEC_ANCHOR) != 1:
        raise ValueError('Unexpected pinned PyInstaller spec layout')
    pre_collect = (
        '\nfrom scripts.macos_bundle_inputs import clean_bundle_entries\n'
        'a.datas = clean_bundle_entries(a.datas)\n'
        'a.binaries = clean_bundle_entries(a.binaries)\n'
    )
    spec.write_text(code.replace(SPEC_ANCHOR, pre_collect + SPEC_ANCHOR, 1), encoding='utf-8')


def main(argv: list[str]) -> None:
    from PyInstaller import __main__ as pyinstaller

    options = pyinstaller.generate_parser().parse_args(argv)
    spec = Path(pyinstaller.run_makespec(**vars(options)))
    prepare_spec(spec)
    pyinstaller.run(['--noconfirm', '--clean', '--distpath', options.distpath,
                     '--workpath', options.workpath, str(spec)])


if __name__ == '__main__':
    main(sys.argv[1:])
