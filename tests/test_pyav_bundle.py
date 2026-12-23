"""PyAV is a private, locally staged QA dependency only."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from scripts import build_app, pyav_bundle as bundle
from test_build_provenance import identity, native_build


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    site = tmp_path.resolve()/'wheel'
    stage = tmp_path.resolve()/'stage'
    stage.mkdir()
    pins = {}
    for key in bundle._FILES:
        data = ('fixture '+key).encode()
        file = site/key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        pins[key] = (len(data), sha256(data).hexdigest())
    monkeypatch.setattr(bundle, '_FILES', pins)
    monkeypatch.setattr(bundle, 'find_spec', lambda name: None)
    monkeypatch.setattr(bundle.sysconfig, 'get_platform', lambda: 'win-amd64')
    monkeypatch.setattr(bundle, 'sys', SimpleNamespace(implementation=SimpleNamespace(name='cpython'),
                                                       version_info=(3, 12)))
    monkeypatch.setenv('CUTCAT_BUNDLE_PYAV','1')
    monkeypatch.setenv('CUTCAT_PYAV_SITE',str(site))
    return site, stage


def _place(args, internal):
    for option, arg in zip(args[::2], args[1::2], strict=True):
        if option == '--hidden-import':
            continue
        assert option in ('--add-binary', '--add-data')
        source, dest = arg.rsplit(';',1)
        directory = internal/dest
        directory.mkdir(parents=True, exist_ok=True)
        target = directory/Path(source).name
        assert not target.exists()
        shutil.copyfile(source,target)


@pytest.mark.parametrize('flag', [None, '0', 'yes', ' 1', 'true'])
def test_ordinary_build_never_collects_local_av(monkeypatch, tmp_path, flag):
    monkeypatch.setenv('CUTCAT_PYAV_SITE',str(tmp_path))
    if flag is None:
        monkeypatch.delenv('CUTCAT_BUNDLE_PYAV', raising=False)
    else:
        monkeypatch.setenv('CUTCAT_BUNDLE_PYAV', flag)
    for platform in ('win32', 'darwin'):
        assert bundle.pyav_bundle_args(tmp_path, platform) == ['--exclude-module','av']
    assert not list(tmp_path.iterdir())


def test_pyav_qa_requires_supported_platform_and_an_isolated_site(wheel, monkeypatch):
    _, stage = wheel
    with pytest.raises(ValueError, match='Windows x64'):
        bundle.pyav_bundle_args(stage, 'darwin')
    with monkeypatch.context() as m:
        m.setattr(bundle.sysconfig, 'get_platform', lambda: 'win-arm64')
        with pytest.raises(ValueError, match='Windows x64'):
            bundle.pyav_bundle_args(stage, 'win32')
    with monkeypatch.context() as m:
        m.setattr(bundle, 'find_spec', lambda _: object())
        with pytest.raises(ValueError, match='ambient'):
            bundle.pyav_bundle_args(stage, 'win32')
    for path in ('', 'relative', '//host/share', r'\\host\share'):
        monkeypatch.setenv('CUTCAT_PYAV_SITE', path)
        with pytest.raises(ValueError, match='CUTCAT_PYAV_SITE'):
            bundle.pyav_bundle_args(stage, 'win32')
    assert not list(stage.iterdir())


@pytest.mark.parametrize('member', ['av/__init__.py','av/_bundle.pyd','av/codec/__init__.py',
                                    'libav', 'av-19.1.0.dist-info/licenses/LICENSE.txt'])
@pytest.mark.parametrize('defect', ['absent','truncated','wrong-hash'])
def test_staging_checks_each_file(wheel, member, defect):
    site, stage = wheel
    src = next((site/'av.libs').glob('avcodec*.dll')) if member=='libav' else site/member
    if defect=='absent':
        src.unlink()
    elif defect=='truncated':
        src.write_bytes(b'')
    else:
        src.write_bytes(b'x'*src.stat().st_size)
    with pytest.raises(ValueError, match='PyAV'):
        bundle.pyav_bundle_args(stage, 'win32')


def test_exact_private_dll_layout_and_license_receipt(wheel, tmp_path):
    site, stage = wheel
    for name in ('bad.pth','av/hook-av.py','av/datasets.py', 'av.libs/other.dll'):
        (site/name).write_bytes(b'unverified')
    args = bundle.pyav_bundle_args(stage, 'win32')
    assert '--paths' not in args and not any(str(site) in arg for arg in args)
    assert args.count('--add-binary') == 28
    internal = tmp_path/'_internal'
    _place(args, internal)
    bundle.verify_pyav_payload(internal)
    assert (internal/'av/_bundle.pyd').is_file()
    assert (internal/'av/__init__.py').is_file()
    assert not (internal/'av/datasets.py').exists()
    assert not (internal/'av.libs/other.dll').exists()
    assert len(list((internal/'av.libs').glob('*.dll'))) == 27
    assert (internal/'PYAV-QA-ONLY.txt').is_file()
    notices = internal/'lumen/assets/licenses/pyav'
    assert (notices/'LICENSE.txt').is_file() and (notices/'AUTHORS.rst').is_file()
    info = json.loads((notices/'verified-inputs.json').read_text())
    assert info['local_qa_only'] and info['wheel_sha256']==bundle.WHEEL_SHA256
    with pytest.raises(ValueError, match='empty'):
        bundle.pyav_bundle_args(stage,'win32')


@pytest.mark.parametrize('defect', ['untracked', 'moved', 'modified', 'root-duplicate', 'notice'])
def test_malformed_frozen_tree_fails_checks(wheel, tmp_path, defect):
    _, stage = wheel
    internal = tmp_path/'_internal'
    _place(bundle.pyav_bundle_args(stage,'win32'), internal)
    dll = next((internal/'av.libs').glob('*.dll'))
    if defect=='untracked':
        (internal/'av/extra.py').touch()
    elif defect=='moved':
        dll.rename(internal/'av'/dll.name)
    elif defect=='modified':
        (internal/'av/_bundle.pyd').write_bytes(b'replaced')
    elif defect=='root-duplicate':
        shutil.copyfile(dll,internal/dll.name)
    else:
        (internal/bundle._MARKER).write_bytes(b'wrong')
    with pytest.raises(ValueError, match='PyAV'):
        bundle.verify_pyav_payload(internal)


@pytest.mark.parametrize('enabled', [False, True])
def test_build_app_preserves_default_and_rechecks_qa_build(native_build, wheel, monkeypatch, enabled):
    site, _ = wheel
    internal = native_build/'dist/LumenEdit-Draft/_internal'
    monkeypatch.setenv('CUTCAT_BUNDLE_PYAV','1' if enabled else '0')
    monkeypatch.delenv('CUTCAT_BUNDLE_OCIO', raising=False)
    monkeypatch.delenv('CUTCAT_BUNDLE_DML', raising=False)
    monkeypatch.setattr(build_app, 'capture_source_provenance', lambda root: identity())
    def pack(command, **kwargs):
        exclusions = [command[i+1] for i, a in enumerate(command) if a=='--exclude-module']
        assert ('av' not in exclusions) == enabled
        assert 'onnxruntime' in exclusions and 'PyOpenColorIO' in exclusions
        assert not any(str(site) in arg for arg in command)
        if enabled:
            args = []
            for i, option in enumerate(command):
                if option in ('--add-data','--add-binary') and 'pyav-' in command[i+1]:
                    args.extend([option,command[i+1]])
            _place(args,internal)
    monkeypatch.setattr(build_app.subprocess, 'run', pack)
    assert build_app.main() == 0
    assert (internal/'PYAV-QA-ONLY.txt').exists() == enabled
    if enabled:
        def damaged(command, **kwargs):
            (internal/'av/_bundle.pyd').unlink()
        monkeypatch.setattr(build_app.subprocess, 'run', damaged)
        with pytest.raises(ValueError, match='PyAV payload'):
            build_app.main()
