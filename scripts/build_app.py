"""Build an unsigned native draft. Run separately on Windows and macOS.

No dependency downloads, FFmpeg bundling, release signing, or publishing occur here.
PyInstaller may apply its default ad-hoc macOS signatures, without an identity.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]

# Support both direct script execution and package import by tests.
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from scripts.source_provenance import capture_source_provenance
from scripts.directml_bundle import dml_bundle_args, verify_dml_payload
from scripts.pyav_bundle import pyav_bundle_args, verify_pyav_payload
from scripts.build_qtav import bundle_args as qtav_bundle_args
from scripts.build_native_graph import bundle_args as native_graph_bundle_args
from scripts.build_rust_core import bundle_args as rust_core_bundle_args
from lumen.build_provenance import validate_source_provenance


def tracked_assets(root: Path) -> list[Path]:
    names = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z', '--', 'lumen/assets'])
    return [Path(os.fsdecode(entry)) for entry in names.split(b'\0') if entry]


def stage_assets(root: Path, destination: Path) -> None:
    for relative in tracked_assets(root):
        target = destination / relative.relative_to('lumen/assets')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)


def caption_bundle_args(platform_name):
    from lumen.caption_runtime import require_capability, runtime_directory, verify_windows_payload
    require_capability()
    if platform_name == 'darwin':
        from lumen.caption_runtime import verify_macos_payload
        verify_macos_payload(runtime_directory())
        # The dylib is copied after assembly. PyInstaller would rewrite its
        # LC_ID_DYLIB to @rpath, breaking Pillow's basename-only dlopen.
        return []
    if platform_name != 'win32':
        return []
    directory = runtime_directory().resolve()
    verify_windows_payload(directory)
    destination = 'lumen/assets/native/fribidi'
    arguments = ['--add-binary', str(directory / 'fribidi.dll') + ';' + destination]
    for name in ('receipt.json', 'COPYING', 'fribidi-source.tar.xz', 'BUILDING.txt'):
        arguments.extend(['--add-data', str(directory / name) + ';' + destination])
    return arguments


def finish_caption_bundle(dist: Path, *, windowed: bool):
    """Keep the verified library byte-identical and seal the finished bundle."""
    from lumen.caption_runtime import runtime_directory, verify_macos_payload
    origin = runtime_directory().resolve()
    verify_macos_payload(origin)
    app = dist / 'LumenEdit-Draft.app'
    if windowed:
        frameworks = app / 'Contents/Frameworks'
        resources = app / 'Contents/Resources/CutCatFriBidi'
    else:
        frameworks = dist / 'LumenEdit-Draft/_internal'
        resources = frameworks.parent / 'Resources/CutCatFriBidi'
    library = frameworks / 'libfribidi.dylib'
    if library.exists() or library.is_symlink():
        raise ValueError('Unexpected competing FriBidi in the assembled bundle')
    resources.mkdir(parents=True, exist_ok=False)
    for name in ('receipt.json', 'COPYING', 'fribidi-source.tar.xz', 'BUILDING.txt'):
        shutil.copyfile(origin / name, resources / name)
    shutil.copyfile(origin / library.name, library)
    subprocess.run(['/usr/bin/codesign', '--verify', '--strict', str(library)], check=True, timeout=60)
    if windowed:
        subprocess.run(['/usr/bin/codesign', '--force', '--sign', '-', str(app)], check=True, timeout=180)
        subprocess.run(['/usr/bin/codesign', '--verify', '--deep', '--strict', str(app)], check=True, timeout=180)
    verify_macos_payload(resources, library)


# PyPI opencolorio-2.6.0-cp312-cp312-win_amd64.whl
# SHA256 89fd094448a0cacc8998fcc8e3631f3721548c106c592aad90bd8cbaf1165d5d
_OCIO_FILES = {
    "PyOpenColorIO/__init__.py": "af4992f6fc0bddd0ce4e4b1184108b055fe485c435361dc887f2004f6efa6683",
    "PyOpenColorIO/PyOpenColorIO.pyd": "49af6fe19172a82097d03e1a9f6f4855deb7b8f2d82e26bdc6a4b7221a122c82",
    "PyOpenColorIO/bin/OpenColorIO_2_6.dll": "67efbf135b3bb8eff388a9810e685829e366ca9b666df2b271ee6e712a1c0e4d",
    "opencolorio-2.6.0.dist-info/licenses/LICENSE": "8850b0c83cd41d26ad0e080861d47ee00afb685386a459a1cbe8c347555621a7",
}


_WEBENGINE_EXCLUDES = (
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
)


def webengine_bundle_args() -> list[str]:
    """Exclude Chromium/QtWebEngine (~94 MB compressed) unless explicitly opted in."""
    if os.environ.get("CUTCAT_BUNDLE_WEBENGINE") == "1":
        return []
    args: list[str] = []
    for module in _WEBENGINE_EXCLUDES:
        args.extend(["--exclude-module", module])
    return args


def ocio_bundle_args(staging: Path, platform_name: str):
    if os.environ.get("CUTCAT_BUNDLE_OCIO") != "1":
        return ["--exclude-module", "PyOpenColorIO"]
    if platform_name != "win32":
        raise ValueError("The optional OCIO wheel is pinned for Windows x64 only.")
    site = Path(os.environ.get("CUTCAT_OCIO_SITE", ROOT / "build/beta5-ocio/Lib/site-packages"))
    # Stage only digest-checked files, never add a third-party site directory
    # (including its optional plugins and hooks) to the build interpreter.
    for relative, expected in _OCIO_FILES.items():
        content = (site / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected optional OCIO file: {relative}")
        output = staging / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    return ["--paths", str(staging), "--hidden-import", "PyOpenColorIO.PyOpenColorIO",
            "--add-binary", str(staging / "PyOpenColorIO/bin/OpenColorIO_2_6.dll") + ";PyOpenColorIO/bin",
            "--add-data", str(staging / "opencolorio-2.6.0.dist-info/licenses/LICENSE") +
            ";lumen/assets/licenses/opencolorio"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", action="store_true", help="Keep a console for diagnostics")
    args = parser.parse_args()
    if sys.platform not in ("win32", "darwin"):
        parser.error("Build on Windows or macOS; PyInstaller is not a cross-compiler.")
    if sys.version_info[:2] != (3, 12):
        parser.error("Use the pinned Python 3.12 development environment.")
    expected = {"PyInstaller": "6.12.0", "PySide6": "6.8.3", "pyinstaller-hooks-contrib": "2025.1",
                "numpy": "2.2.4", "fonttools": "4.61.1", "Pillow": "13.0.0", "regex": "2026.9.29",
                "opencv-python-headless": "5.1.0.95"}
    for package, version in expected.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            parser.error(f"Missing {package}; run python -m pip install -e '.[build]'.")
        if actual != version:
            parser.error(f"Expected {package} {version}, found {actual}.")
    # Pre-converted native resources avoid icon conversion during packaging.
    # Pillow is still a pinned runtime dependency for caption text layout.
    # This only changes presentation; executable names and persisted IDs stay put.
    icon = ROOT / "lumen" / "assets" / "app" / ("cutcat.ico" if sys.platform == "win32" else "cutcat.icns")
    if not icon.is_file():
        parser.error(f"Missing approved CutCat application icon: {icon}")
    source = validate_source_provenance(capture_source_provenance(ROOT))
    generated = ROOT / "build" / "launcher"
    generated.mkdir(parents=True, exist_ok=True)
    provenance_path = generated / 'build-provenance.json'
    provenance_path.write_text(json.dumps(source, indent=2) + '\n', encoding='utf-8')
    launcher = generated / "lumen_launcher.py"
    launcher.write_text("from lumen.main import main\n\nif __name__ == '__main__':\n    raise SystemExit(main())\n", encoding="utf-8")
    bundler = 'scripts.macos_bundle_inputs' if sys.platform == 'darwin' else 'PyInstaller'
    bundle_name = "LumenEdit-Draft" if sys.platform == "darwin" else "CutCat Studio"
    command = [sys.executable, "-m", bundler, "--noconfirm", "--clean", "--onedir", "--noupx",
               "--name", bundle_name, "--icon", str(icon), "--paths", str(ROOT),
               "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build" / "pyinstaller"),
               "--specpath", str(generated), "--exclude-module", "PyQt5", "--exclude-module", "PyQt6",
               "--exclude-module", "sherpa_onnx", "--exclude-module", "sherpa_onnx_core",
               "--exclude-module", "tokenizers"]
    if sys.platform == 'darwin':
        command.extend(['--target-arch', 'arm64'])
    command.extend(caption_bundle_args(sys.platform))
    command.extend(['--add-data', str(provenance_path) +
                    (';' if sys.platform == 'win32' else ':') + 'lumen/assets'])
    # Retain Qt's official Simplified Chinese standard-dialog translation.
    from PySide6.QtCore import QLibraryInfo
    qt_zh = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)) / 'qtbase_zh_CN.qm'
    if not qt_zh.is_file():
        parser.error('Pinned PySide6 package is missing qtbase_zh_CN.qm')
    command.extend(['--add-data', str(qt_zh) + (';' if sys.platform == 'win32' else ':') + 'lumen/assets/translations'])
    # Catalog modules are dynamically discovered; frozen builds must retain them.
    for catalog in sorted((ROOT / 'lumen').glob('i18n_catalog_*.py')):
        command.extend(['--hidden-import', 'lumen.' + catalog.stem])
    if not args.console:
        command.append("--windowed")
    with (tempfile.TemporaryDirectory(prefix='assets-', dir=generated) as assets,
          tempfile.TemporaryDirectory(prefix='dml-', dir=generated) as dml_dir,
          tempfile.TemporaryDirectory(prefix='pyav-', dir=generated) as pyav_dir,
          tempfile.TemporaryDirectory(prefix='qtav-', dir=generated) as qtav_dir,
          tempfile.TemporaryDirectory(prefix='ocio-', dir=generated) as ocio_dir):
        command.extend(dml_bundle_args(Path(dml_dir), sys.platform))
        command.extend(pyav_bundle_args(Path(pyav_dir), sys.platform))
        command.extend(qtav_bundle_args(Path(qtav_dir), sys.platform, os.environ))
        command.extend(native_graph_bundle_args(Path(qtav_dir) / 'native_graph', sys.platform, os.environ))
        command.extend(rust_core_bundle_args(Path(qtav_dir) / 'rust_core', sys.platform, os.environ))
        command.extend(ocio_bundle_args(Path(ocio_dir), sys.platform))
        command.extend(webengine_bundle_args())
        stage_assets(ROOT, Path(assets))
        separator = ';' if sys.platform == 'win32' else ':'
        command.extend(['--add-data', assets + separator + 'lumen/assets', str(launcher)])
        subprocess.run(command, cwd=ROOT, check=True)
    if os.environ.get("CUTCAT_BUNDLE_DML") == "1":
        verify_dml_payload(ROOT / 'dist' / bundle_name / '_internal')
        print("DirectML included for local Windows QA. Review the bundled license and privacy notices before distribution.")
    if os.environ.get("CUTCAT_BUNDLE_PYAV") == "1":
        verify_pyav_payload(ROOT / 'dist' / bundle_name / '_internal')
        print("PyAV decoder QA only. Do not distribute this build.")
    if validate_source_provenance(capture_source_provenance(ROOT)) != source:
        raise RuntimeError('Source changed while PyInstaller was running; this draft is not verified')
    print("Draft created under dist/. FFmpeg/ffprobe remain external runtime prerequisites.")
    print("Optional TTS and search-specific tokenizer runtimes are excluded.")
    print("No release signing, notarization, license audit, or public release has been performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
