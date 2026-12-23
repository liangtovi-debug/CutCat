"""Pinned, offline PyInstaller inputs for an explicitly selected DirectML build.

Only the verified Python inference subset is discoverable by analysis. The
supplied site directory may contain other wheels, entry points and hooks.
"""
from __future__ import annotations

import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import sysconfig


ROOT = Path(__file__).resolve().parents[1]
WHEEL = 'onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl'
WHEEL_SHA256 = 'f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614'
# Extracted from the PyPI wheel above. Do not trust a mutable RECORD in the
# supplied site. The Python binding embeds ORT, so its separate C ABI DLL,
# command-line tools, training packages and model samples are unnecessary.
_FILES = {
    'onnxruntime/__init__.py': (17693, 'bbcdff346dff000fbac075c1fe53b5d093a640e3e7d5362ac11de8d09a4eb124'),
    'onnxruntime/capi/__init__.py': (251, 'b91a78a4cb5fa1ac81859804b2216a1420f5dd8e8b528f3615d66c417f17f0b2'),
    'onnxruntime/capi/_ld_preload.py': (413, '962e9c6d9eb88437d49dd6ade26a6b516ce8c0b6b7450770d2ad84e7ab171701'),
    'onnxruntime/capi/_pybind_state.py': (1533, '9db5299d49dcc01bf9a60240f32ba00d82510384d37c2d206983840f98c3f920'),
    'onnxruntime/capi/build_and_package_info.py': (63, 'ca0da9d1a4c86a0c5d067fd5c2ee4ff66d5dda7acb45f90aa99aa0adcd758ff1'),
    'onnxruntime/capi/DirectML.dll': (18527776, 'b73972115320e906a49602f2027a3266622881b0d325ba685e0f165a9482a8d7'),
    'onnxruntime/capi/onnxruntime_inference_collection.py': (62504, '657d8bc01fc290ecb4a5ebab814931423afbdbb59de63b5023c609d23aef8f00'),
    'onnxruntime/capi/onnxruntime_providers_shared.dll': (21576, 'f6bbae3af4c0673b0d1e6ca8db900dc85ad959a395b69d361038ec7995cc2652'),
    'onnxruntime/capi/onnxruntime_pybind11_state.pyd': (26509336, '40ed801d209e57751643581a8c70fe1a72a3df80b1ce88f26f7950cd1a83ac35'),
    'onnxruntime/capi/onnxruntime_validation.py': (6949, 'a7d02f7973eeefc07e15de303ad0528acbd6de56ae32641ff42c498abb6d7e4f'),
    'onnxruntime/capi/version_info.py': (34, 'f269b55535c5f31831e8df2f14d7b44e28a4f6a760f55be2f5fdf66cf13d92dc'),
    'onnxruntime/LICENSE': (1094, 'c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674'),
    'onnxruntime/Privacy.md': (2490, 'bfb7712b075f3f07e3ebee5dc2a296d1de32dbf71ad28663f73d1538cb6c3b08'),
    'onnxruntime/ThirdPartyNotices.txt': (331175, 'fb0af774b4d7cffc5b9d046f2aaeade2f37df2f80abf8033c95dfffcc77a8866'),
    # Microsoft.AI.DirectML 1.15.4 NuGet notices for the redistributable DLL.
    'directml-notices/LICENSE.txt': (10439, 'a05138e3a085ff60a44881eedfa58dccb03ecc1d7b1f6ae888418e8c2fec4b8d'),
    'directml-notices/LICENSE-CODE.txt': (1093, '903df5512f7d02609fed0c780a9b704f5a3eeb6e4d84ebe42a29845c81899a3c'),
    'directml-notices/ThirdPartyNotices.txt': (4577, '2c95795c13ff48a58b6ed916f37901c23d964b5d9d601af422f17ad2172e7950'),
}
_NOTICE_DIR = 'lumen/assets/licenses/onnxruntime-directml'
_DOCUMENT = 'DIRECTML_PACKAGING.zh-CN.md'


def _destination(source: str) -> str:
    if source.endswith('/DirectML.dll'):
        # The .pyd delay-loads this name. Put our pinned DLL in PyInstaller's
        # DLL directory ahead of the system copy, and verify there is only one.
        return 'DirectML.dll'
    if source.endswith(('.dll', '.pyd', '.py')):
        return source
    if source.startswith('directml-notices/'):
        return _NOTICE_DIR + '/' + source
    return _NOTICE_DIR + '/' + Path(source).name


def _checked(path: Path, relative: str) -> bytes:
    size, digest = _FILES[relative]
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        raise ValueError(f'Missing or unexpected DirectML component: {relative}')
    with path.open('rb') as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected DirectML component digest: {relative}')
    return data


def _receipt():
    return {
        'wheel': WHEEL, 'wheel_sha256': WHEEL_SHA256, 'directml_version': '1.15.4',
        'verified_inputs': {name: {'bytes': size, 'sha256': digest}
                            for name, (size, digest) in _FILES.items()},
    }


def dml_bundle_args(staging: Path, platform_name: str) -> list[str]:
    """Use only a private, empty temporary directory owned by the caller."""
    if os.environ.get('CUTCAT_BUNDLE_DML') != '1':
        return ['--exclude-module', 'onnxruntime']
    if (platform_name != 'win32' or sysconfig.get_platform() != 'win-amd64'
            or sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12)):
        raise ValueError('DirectML requires the pinned Windows x64 CPython 3.12 build.')
    if find_spec('onnxruntime') is not None:
        raise ValueError('Conflicting onnxruntime on the build import path. Use an isolated CUTCAT_DML_SITE.')
    if any(staging.iterdir()):
        raise ValueError('DirectML staging directory must be empty')
    site = Path(os.environ.get('CUTCAT_DML_SITE', ROOT / 'build/live-qa/portrait/ort')).expanduser()
    if site.anchor.startswith(('\\\\', '//')):
        raise ValueError('CUTCAT_DML_SITE must be a local directory')
    notices_source = site / 'directml-notices'
    if not notices_source.exists():
        notices_source = ROOT / 'build/live-qa/dml-package/notices'
    args = ['--paths', str(staging), '--hidden-import', 'onnxruntime',
            '--hidden-import', 'onnxruntime.capi.onnxruntime_pybind11_state']
    for relative in _FILES:
        source = (notices_source / Path(relative).name if relative.startswith('directml-notices/')
                  else site / relative)
        data = _checked(source, relative)
        target = staging / _destination(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        # Python sources and the native extension are resolved via --paths.
        # Keep DirectML outside package discovery to avoid duplicate copies.
        if relative.endswith('.dll'):
            args.extend(['--add-binary', str(target) + ';' + target.parent.relative_to(staging).as_posix()])
        elif not relative.endswith(('.py', '.pyd')):
            args.extend(['--add-data', str(target) + ';' + target.parent.relative_to(staging).as_posix()])
    notices = staging / _NOTICE_DIR
    (notices / _DOCUMENT).write_bytes((ROOT / 'docs' / _DOCUMENT).read_bytes())
    (notices / 'verified-inputs.json').write_text(json.dumps(_receipt(), indent=2) + '\n', encoding='utf8')
    for name in (_DOCUMENT, 'verified-inputs.json'):
        args.extend(['--add-data', str(notices / name) + ';' + _NOTICE_DIR])
    return args


def verify_dml_payload(internal: Path) -> None:
    """Reject missing, replaced, duplicated or unexpected ORT binaries."""
    expected = {_destination(name) for name in _FILES if name.endswith(('.dll', '.pyd'))}
    actual = {path.relative_to(internal).as_posix() for path in internal.rglob('*')
              if path.suffix.lower() in ('.pyd', '.dll')
              and (path.name.lower().startswith(('directml', 'onnxruntime'))
                   or 'onnxruntime' in [p.lower() for p in path.relative_to(internal).parts])}
    if actual != expected:
        raise ValueError(f'Unexpected frozen DirectML runtime: {sorted(actual ^ expected)}')
    for relative in _FILES:
        if not relative.endswith('.py'):
            _checked(internal / _destination(relative), relative)
    notices = internal / _NOTICE_DIR
    if ((notices / _DOCUMENT).read_bytes() != (ROOT / 'docs' / _DOCUMENT).read_bytes()
            or json.loads((notices / 'verified-inputs.json').read_text(encoding='utf8')) != _receipt()):
        raise ValueError('Unexpected frozen DirectML license information or receipt')
