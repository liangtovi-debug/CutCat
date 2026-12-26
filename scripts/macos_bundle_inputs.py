"""Filter filesystem sidecars from the pinned PyInstaller macOS build recipe."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import plistlib
import re
import stat
import sys
import tomllib

APPLEDOUBLE_MAGIC = bytes.fromhex('00051607')
SPEC_ANCHOR = '\npyz = PYZ(a.pure)\n'
BUNDLE_ANCHOR = '\n    bundle_identifier='


def bundle_info() -> dict[str, str]:
    project = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    version = tomllib.loads(project.read_text(encoding='utf-8'))['project']['version']
    release = re.fullmatch(r'(\d+\.\d+\.\d+)(?:[ab]\d+)?', version)
    if not release:
        raise ValueError(f'Unsupported macOS bundle version: {version}')
    return {
        'CFBundleName': 'CutCat',
        'CFBundleDisplayName': '剪辑猫 CutCat',
        'CFBundleShortVersionString': release[1],
        'CFBundleVersion': version,
        'NSMicrophoneUsageDescription': (
            '剪辑猫使用麦克风录制旁白和接收语音指令。'
            'CutCat uses the microphone to record voiceovers and receive voice commands.'
        ),
    }


def verify_bundle(executable: Path) -> dict:
    """Check the unpacked app at the paths used by Finder and PyInstaller."""
    from scripts.build_app import ROOT, tracked_assets

    contents = executable.parent.parent
    info = plistlib.loads((contents / 'Info.plist').read_bytes())
    expected = dict(bundle_info(), CFBundleExecutable=executable.name, CFBundleIconFile='cutcat.icns')
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f'Unexpected macOS Info.plist entry: {key}')

    # The smoke itself uses offscreen Qt, so check for the desktop plugin too.
    runtime = contents / 'Frameworks'
    for path in (contents / 'Resources/cutcat.icns',
                 runtime / 'PySide6/Qt/plugins/platforms/libqcocoa.dylib',
                 runtime / 'lumen/assets/translations/qtbase_zh_CN.qm'):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing macOS resource: {path.name}')

    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').digest()

    assets = tracked_assets(ROOT)
    if not assets:
        raise ValueError('No tracked CutCat resources to verify')
    for relative in assets:
        path = runtime / relative
        if not path.is_file() or digest(path) != digest(ROOT / relative):
            raise ValueError(f'Missing or changed macOS resource: {relative}')
    return {'tracked_assets': len(assets), 'version': info['CFBundleVersion'],
            'display_name': info['CFBundleDisplayName']}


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


def prepare_spec(spec: Path, *, windowed: bool = False) -> None:
    """Add the TOC check after Analysis and before signing/collecting the bundle."""
    code = spec.read_text(encoding='utf-8')
    if code.count(SPEC_ANCHOR) != 1:
        raise ValueError('Unexpected pinned PyInstaller spec layout')
    if windowed:
        if code.count('\napp = BUNDLE(\n') != 1 or code.count(BUNDLE_ANCHOR) != 1:
            raise ValueError('Unexpected pinned PyInstaller BUNDLE layout')
        code = code.replace(BUNDLE_ANCHOR, f'\n    info_plist={bundle_info()!r},' + BUNDLE_ANCHOR)
    pre_collect = (
        '\nfrom scripts.macos_bundle_inputs import clean_bundle_entries\n'
        'a.datas = clean_bundle_entries(a.datas)\n'
        'a.binaries = clean_bundle_entries(a.binaries)\n'
    )
    spec.write_text(code.replace(SPEC_ANCHOR, pre_collect + SPEC_ANCHOR, 1), encoding='utf-8')


def main(argv: list[str]) -> None:
    from PyInstaller import __main__ as pyinstaller

    options = pyinstaller.generate_parser().parse_args(argv)
    from PySide6.QtCore import QLibraryInfo
    plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    for plugin in sorted((plugins / 'permissions').glob('*microphone*.dylib')):
        options.binaries.append((str(plugin), 'PySide6/Qt/plugins/permissions'))
    spec = Path(pyinstaller.run_makespec(**vars(options)))
    prepare_spec(spec, windowed=not options.console)
    pyinstaller.run(['--noconfirm', '--clean', '--distpath', options.distpath,
                     '--workpath', options.workpath, str(spec)])
    from scripts.build_app import finish_caption_bundle
    finish_caption_bundle(Path(options.distpath), windowed=not options.console)


if __name__ == '__main__':
    main(sys.argv[1:])
