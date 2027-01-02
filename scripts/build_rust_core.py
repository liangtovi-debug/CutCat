"""Build rust/cutcat_core into cutcat_rust_core.dll / libcutcat_rust_core.dylib via Cargo.

Produces SHA-256 verified native Rust machine code (`cutcat_rust_core.dll` + `rust_core.json`)
for zero-overhead Bezier animation solving, closed-form logarithmic curve speed, pitch-preserving
WSOLA time-stretching & 3-param formant voice changing, 33^3 perceptual 3D LUT baking,
2D UV offset-map warping, and magnetic timeline ripple solving.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CRATE_DIR = ROOT / 'rust' / 'cutcat_core'
DLL_NAME = 'cutcat_rust_core.dll' if sys.platform == 'win32' else (
    'libcutcat_rust_core.dylib' if sys.platform == 'darwin' else 'libcutcat_rust_core.so'
)


def sha256_file(path: Path) -> str:
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def source_tree_digest(crate_dir: Path) -> str:
    h = hashlib.sha256()
    files = sorted(
        [crate_dir / 'Cargo.toml', *sorted((crate_dir / 'src').rglob('*.rs'))],
        key=lambda p: p.relative_to(crate_dir).as_posix(),
    )
    for f in files:
        h.update(f.relative_to(crate_dir).as_posix().encode('utf-8'))
        h.update(b'\0')
        h.update(f.read_bytes())
        h.update(b'\0')
    return h.hexdigest()


def find_cargo(explicit: Path | None = None) -> tuple[Path, dict[str, str]]:
    env = dict(os.environ)
    if explicit is not None and explicit.is_file():
        return explicit, env
    cached_root = Path(r'G:\CutCat-native-test\cache\rust-toolchain')
    cached_cargo = cached_root / 'cargo' / 'bin' / ('cargo.exe' if sys.platform == 'win32' else 'cargo')
    if cached_cargo.is_file():
        env.setdefault('RUSTUP_HOME', str(cached_root / 'rustup'))
        env.setdefault('CARGO_HOME', str(cached_root / 'cargo'))
        bin_dir = str(cached_root / 'cargo' / 'bin')
        env['PATH'] = bin_dir + os.pathsep + env.get('PATH', '')
        return cached_cargo, env
    found = shutil.which('cargo')
    if found:
        return Path(found), env
    raise FileNotFoundError('Cargo toolchain not found; install Rust or pass --cargo')


def build(output: Path, *, cargo: Path | None = None) -> dict:
    cargo_bin, env = find_cargo(cargo)
    target_triple = 'x86_64-pc-windows-gnu' if sys.platform == 'win32' else None
    target_dir = ROOT / 'build' / 'rust_target'
    cmd = [
        str(cargo_bin),
        'build',
        '--release',
        '--manifest-path',
        str(CRATE_DIR / 'Cargo.toml'),
        '--target-dir',
        str(target_dir),
    ]
    if target_triple:
        cmd.extend(['--target', target_triple])
    subprocess.run(cmd, cwd=str(CRATE_DIR), env=env, check=True)

    built_lib = (
        target_dir / target_triple / 'release' / DLL_NAME
        if target_triple
        else target_dir / 'release' / DLL_NAME
    )
    if not built_lib.is_file():
        raise FileNotFoundError(f'Expected compiled Rust library at {built_lib}')

    output.mkdir(parents=True, exist_ok=True)
    dest_lib = output / DLL_NAME
    shutil.copy2(built_lib, dest_lib)
    receipt = {
        'abi': 100,
        'library': DLL_NAME,
        'source_sha256': source_tree_digest(CRATE_DIR),
        'binary_sha256': sha256_file(dest_lib),
        'size_bytes': dest_lib.stat().st_size,
    }
    (output / 'rust_core.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='ascii')
    return receipt


def bundle_args(staging: Path, platform_name: str, environment: dict) -> list[str]:
    """Bundle prebuilt or freshly compiled cutcat_rust_core into PyInstaller builds."""
    if platform_name not in ('win32', 'darwin'):
        return []
    prebuilt = ROOT / 'build' / 'rust_core'
    lib_name = 'cutcat_rust_core.dll' if platform_name == 'win32' else 'libcutcat_rust_core.dylib'
    if environment.get('CUTCAT_REBUILD_RUST') == '1':
        build(staging)
        src_dir = staging
    elif (prebuilt / lib_name).is_file() and (prebuilt / 'rust_core.json').is_file():
        src_dir = prebuilt
    else:
        try:
            build(staging)
            src_dir = staging
        except Exception:
            return []
    sep = ';' if platform_name == 'win32' else ':'
    return [
        '--add-binary', f'{src_dir / lib_name}{sep}lumen/rust_core',
        '--add-data', f'{src_dir / "rust_core.json"}{sep}lumen/rust_core',
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cargo', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'build' / 'rust_core')
    args = parser.parse_args()
    receipt = build(args.output.resolve(), cargo=args.cargo.resolve() if args.cargo else None)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
