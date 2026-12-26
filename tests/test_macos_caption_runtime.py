"""Guard the dyld basename, architecture, pinned source and actual Pillow use."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from lumen import caption_runtime as runtime


@pytest.fixture
def provider(tmp_path, monkeypatch):
    archive = b'verified source mock'
    monkeypatch.setattr(runtime, 'SOURCE_SHA256', hashlib.sha256(archive).hexdigest())
    header = struct.pack('<8I', 0xfeedfacf, 0x100000c, 0, 6, 1, 48, 0, 0)
    command = struct.pack('<6I24s', 13, 48, 24, 0, 0, 0, b'libfribidi.dylib')
    files = {'libfribidi.dylib': header + command, 'COPYING': b'GNU LESSER GENERAL PUBLIC LICENSE',
             'fribidi-source.tar.xz': archive, 'BUILDING.txt': b'Rebuild directions'}
    for name, blob in files.items():
        (tmp_path / name).write_bytes(blob)
    record = {'architecture': 'arm64', 'version': runtime.VERSION, 'source_sha256': runtime.SOURCE_SHA256,
              'files': {key: runtime.digest(tmp_path / key) for key in files}}
    (tmp_path / 'receipt.json').write_text(json.dumps(record))
    return tmp_path


@pytest.mark.parametrize('field', ['arch', 'name', 'command', 'archive', 'license', 'file'])
def test_invalid_macos_payload_fails_before_loading(provider, field, monkeypatch):
    receipt = runtime.verify_macos_payload(provider)
    library = provider / 'libfribidi.dylib'
    if field in ('arch', 'name', 'command'):
        data = bytearray(library.read_bytes())
        data[{'arch': 4, 'name': 56, 'command': 36}[field]] = 0
        library.write_bytes(data)
    elif field == 'archive':
        (provider / 'fribidi-source.tar.xz').write_bytes(b'other')
    elif field == 'license':
        (provider / 'COPYING').write_bytes(b'other')
    if field != 'file':
        receipt['files'] = {key: runtime.digest(provider / key) for key in receipt['files']}
        (provider / 'receipt.json').write_text(json.dumps(receipt))
    else:
        library.unlink()
    monkeypatch.setattr(runtime, 'runtime_directory', lambda: provider)
    monkeypatch.setattr(runtime.ctypes, 'CDLL', lambda *a, **kw: pytest.fail('unverified load'))
    with pytest.raises(runtime.CaptionRuntimeError):
        runtime._initialize_macos()


def test_frozen_macos_uses_verified_app_resources_only(tmp_path, monkeypatch):
    bundle = tmp_path / '剪辑猫 Studio.app/Contents'
    monkeypatch.setattr(runtime, 'sys', SimpleNamespace(platform='darwin', frozen=True, _MEIPASS=str(bundle / 'Frameworks')))
    monkeypatch.setenv('LUMEN_FRIBIDI_DIR', str(tmp_path / 'wrong'))
    assert runtime.runtime_directory() == bundle / 'Resources/CutCatFriBidi'
    with pytest.raises(runtime.CaptionRuntimeError):
        runtime._initialize_macos()


@pytest.mark.skipif(sys.platform != 'darwin', reason='Requires native macOS dyld')
def test_pinned_provider_works_without_shell_or_dyld_search_paths():
    env = {k: v for k, v in os.environ.items() if not k.startswith('DYLD_')}
    env['PATH'] = '/usr/bin:/bin'
    code = ('from lumen.caption_runtime import require_capability, VERSION; '
            'report = require_capability(); assert report["raqm"] and report["fribidi"] == VERSION')
    subprocess.run([sys.executable, '-c', code], env=env, check=True, timeout=30)
