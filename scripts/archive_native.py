"""Archive a native draft without losing macOS executable bits or symlinks.

Run after the packaged runtime smoke test. No network or publishing operations.
"""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import zipfile


def check_mac_member(entry: tarfile.TarInfo) -> tarfile.TarInfo:
    # BSD tar can interpret even an ordinary file with this prefix as metadata.
    if any(part.startswith('._') for part in PurePosixPath(entry.name).parts):
        raise ValueError(f'Mac archive cannot contain an AppleDouble-style member: {entry.name}')
    return entry


def archive_native(dist: Path, platform: str) -> Path:
    dist = dist.resolve()
    if platform == "darwin":
        source = dist / "LumenEdit-Draft.app"
        executable = source / "Contents" / "MacOS" / "LumenEdit-Draft"
        if (source.is_symlink() or executable.is_symlink()
                or not executable.is_file() or not executable.stat().st_mode & 0o111):
            raise ValueError("macOS application executable is missing or not executable")
        target = dist / "LumenEdit-Draft-macOS.tar.gz"
        with tempfile.TemporaryDirectory(prefix='.native-archive-', dir=dist) as staging:
            staged = Path(staging) / target.name
            with tarfile.open(staged, "w:gz", dereference=False) as archive:
                archive.add(source, arcname=source.name, filter=check_mac_member)
            with tarfile.open(staged) as archive:
                for entry in archive:
                    check_mac_member(entry)
                    if entry.issym():
                        # Qt and PyInstaller cross-link Frameworks and Resources.
                        # Every link must still resolve when only this .app moves.
                        try:
                            resolved = (dist / entry.name).resolve(strict=True)
                        except (OSError, RuntimeError) as error:
                            raise ValueError(f'Broken macOS bundle link: {entry.name}') from error
                        if PurePosixPath(entry.linkname).is_absolute() or not resolved.is_relative_to(source):
                            raise ValueError(f'Non-relocatable macOS bundle link: {entry.name}')
                entry = archive.getmember("LumenEdit-Draft.app/Contents/MacOS/LumenEdit-Draft")
                if not entry.isfile() or not entry.mode & 0o111:
                    raise ValueError("Archive lost application executable permissions")
            staged.replace(target)
    elif platform == "win32":
        source = dist / "LumenEdit-Draft"
        if not (source / "LumenEdit-Draft.exe").is_file():
            raise ValueError("Windows application executable is missing")
        if (source / '_internal' / 'PYAV-QA-ONLY.txt').exists():
            raise ValueError("PyAV QA builds cannot be archived for distribution")
        target = Path(shutil.make_archive(str(dist / "LumenEdit-Draft-Windows"), "zip", dist, source.name))
        with zipfile.ZipFile(target) as archive:
            if archive.testzip() is not None:
                raise ValueError("Windows archive integrity check failed")
    else:
        raise ValueError("Native archives require Windows or macOS")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--extract-to", type=Path, help="Fresh folder for testing the archived package")
    args = parser.parse_args()
    target = archive_native(args.dist, sys.platform)
    if args.extract_to is not None:
        if args.extract_to.exists():
            parser.error("Extraction target must not exist")
        args.extract_to.mkdir(parents=True)
        if sys.platform == "darwin":
            with tarfile.open(target) as archive:
                archive.extractall(args.extract_to, filter="data")
        else:
            with zipfile.ZipFile(target) as archive:
                archive.extractall(args.extract_to)
    print(target)
