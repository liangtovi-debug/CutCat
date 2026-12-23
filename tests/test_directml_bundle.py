"""DirectML build gates, native file ownership and frozen-payload validation."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from scripts import build_app, directml_bundle as bundle
from test_build_provenance import identity, native_build


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    site = tmp_path / 'independent'
    staging = tmp_path / 'staging'
    staging.mkdir()
    # No dependency downloads. Use small synthetic bytes for every real path.
    pins = {}
    for name in bundle._FILES:
        data = ('fixture ' + name).encode()
        pins[name] = len(data), sha256(data).hexdigest()
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setattr(bundle, '_FILES', pins)
    monkeypatch.setattr(bundle, 'find_spec', lambda name: None)
    monkeypatch.setattr(bundle.sysconfig, 'get_platform', lambda: 'win-amd64')
    monkeypatch.setattr(bundle, 'sys', SimpleNamespace(implementation=SimpleNamespace(name='cpython'),
                                                       version_info=(3, 12)))
    monkeypatch.setenv('CUTCAT_BUNDLE_DML', '1')
    monkeypatch.setenv('CUTCAT_DML_SITE', str(site))
    return site, staging


@pytest.mark.parametrize('flag', [None, '0', 'true', 'yes', ' 1'])
def test_directml_is_explicitly_opt_in(tmp_path, monkeypatch, flag):
    monkeypatch.setenv('CUTCAT_DML_SITE', str(tmp_path / 'missing'))
    if flag is None:
        monkeypatch.delenv('CUTCAT_BUNDLE_DML', raising=False)
    else:
        monkeypatch.setenv('CUTCAT_BUNDLE_DML', flag)
    assert bundle.dml_bundle_args(tmp_path, 'win32') == ['--exclude-module', 'onnxruntime']
    assert bundle.dml_bundle_args(tmp_path, 'darwin') == ['--exclude-module', 'onnxruntime']
    assert not list(tmp_path.iterdir())


def test_webengine_is_explicitly_opt_in(monkeypatch):
    monkeypatch.delenv('CUTCAT_BUNDLE_WEBENGINE', raising=False)
    default_args = build_app.webengine_bundle_args()
    assert '--exclude-module' in default_args and 'PySide6.QtWebEngineCore' in default_args
    assert 'PySide6.QtPdf' in default_args
    monkeypatch.setenv('CUTCAT_BUNDLE_WEBENGINE', '1')
    assert build_app.webengine_bundle_args() == []


def test_directml_rejects_unverified_build_platforms_and_ambient_install(prepared, monkeypatch):
    _, stage = prepared
    with pytest.raises(ValueError, match='Windows x64'):
        bundle.dml_bundle_args(stage, 'darwin')
    monkeypatch.setattr(bundle.sysconfig, 'get_platform', lambda: 'win-arm64')
    with pytest.raises(ValueError, match='Windows x64'):
        bundle.dml_bundle_args(stage, 'win32')
    monkeypatch.setattr(bundle.sysconfig, 'get_platform', lambda: 'win-amd64')
    monkeypatch.setattr(bundle, 'find_spec', lambda name: object())
    with pytest.raises(ValueError, match='Conflicting onnxruntime'):
        bundle.dml_bundle_args(stage, 'win32')
    assert not list(stage.iterdir())


@pytest.mark.parametrize('source', ['onnxruntime/__init__.py', 'onnxruntime/capi/DirectML.dll',
                                    'onnxruntime/capi/onnxruntime_pybind11_state.pyd',
                                    'onnxruntime/Privacy.md', 'directml-notices/LICENSE.txt'])
@pytest.mark.parametrize('mutation', ['missing', 'truncated', 'same-size'])
def test_required_input_must_match_size_and_digest(prepared, source, mutation):
    site, stage = prepared
    target = site / source
    if mutation == 'missing':
        target.unlink()
    elif mutation == 'truncated':
        target.write_bytes(b'')
    else:
        target.write_bytes(b'x' * target.stat().st_size)
    with pytest.raises(ValueError, match='DirectML component'):
        bundle.dml_bundle_args(stage, 'win32')


def test_only_verified_inference_files_staged(prepared):
    site, stage = prepared
    for extra in ('other.pth', 'onnxruntime/capi/onnxruntime.dll', 'onnxruntime/other.py'):
        (site / extra).write_text('untrusted extra', encoding='utf8')
    args = bundle.dml_bundle_args(stage, 'win32')
    assert args[:2] == ['--paths', str(stage)]
    assert not any(str(site) in arg for arg in args)
    assert 'onnxruntime.capi.onnxruntime_pybind11_state' in args
    assert '--exclude-module' not in args
    assert str(stage / 'DirectML.dll') + ';.' in args
    assert not any((stage / extra).exists() for extra in ('other.pth', 'onnxruntime/other.py',
                                                        'onnxruntime/capi/onnxruntime.dll'))
    folder = stage / 'lumen/assets/licenses/onnxruntime-directml'
    assert (folder / 'LICENSE').exists() and (folder / 'Privacy.md').exists()
    assert (folder / 'ThirdPartyNotices.txt').exists() and (folder / 'directml-notices/ThirdPartyNotices.txt').exists()
    assert json.loads((folder/'verified-inputs.json').read_text())['wheel_sha256'] == bundle.WHEEL_SHA256
    bundle.verify_dml_payload(stage)
    with pytest.raises(ValueError, match='must be empty'):
        bundle.dml_bundle_args(stage, 'win32')


@pytest.mark.parametrize('mutation', ['replace', 'duplicate', 'unrelated-ort', 'missing-license', 'receipt'])
def test_frozen_verifier_refuses_replaced_binaries_or_notices(prepared, mutation):
    site, stage = prepared
    bundle.dml_bundle_args(stage, 'win32')
    folder = stage / bundle._NOTICE_DIR
    if mutation == 'replace':
        (stage / 'DirectML.dll').write_bytes(b'wrong')
    elif mutation == 'duplicate':
        shutil.copyfile(stage / 'DirectML.dll', stage / 'onnxruntime/capi/DirectML.dll')
    elif mutation == 'unrelated-ort':
        (stage / 'onnxruntime.dll').touch()
    elif mutation == 'missing-license':
        (folder / 'directml-notices/LICENSE.txt').unlink()
    else:
        (folder / 'verified-inputs.json').write_text('{}')
    with pytest.raises(ValueError):
        bundle.verify_dml_payload(stage)


@pytest.mark.parametrize('enabled', [False, True])
def test_native_build_selects_one_runtime_and_checks_frozen_tree(native_build, prepared, monkeypatch, enabled):
    site, _ = prepared
    monkeypatch.setenv('CUTCAT_BUNDLE_DML', '1' if enabled else '0')
    monkeypatch.delenv('CUTCAT_BUNDLE_OCIO', raising=False)
    monkeypatch.setattr(build_app, 'capture_source_provenance', lambda root: identity())
    internal = native_build / 'dist/LumenEdit-Draft/_internal'
    staged = []

    def package(command, **kwargs):
        exclusions = [command[i+1] for i, arg in enumerate(command) if arg == '--exclude-module']
        assert ('onnxruntime' not in exclusions) == enabled
        assert 'tokenizers' in exclusions and 'sherpa_onnx' in exclusions
        assert 'PySide6.QtWebEngineCore' in exclusions and 'PySide6.QtPdf' in exclusions
        assert not any(str(site) in arg for arg in command)
        if enabled:
            paths = [Path(command[i+1]) for i, arg in enumerate(command) if arg == '--paths']
            stage, = [p for p in paths if p.name.startswith('dml-')]
            staged.append(stage)
            shutil.copytree(stage, internal, ignore=shutil.ignore_patterns('*.py'))

    monkeypatch.setattr(build_app.subprocess, 'run', package)
    assert build_app.main() == 0
    assert bool(staged) == enabled and all(not p.exists() for p in staged)
    if enabled:
        assert (internal / 'DirectML.dll').is_file()
        def invalid_package(command, **kwargs):
            (internal / 'DirectML.dll').write_bytes(b'corrupt')
        monkeypatch.setattr(build_app.subprocess, 'run', invalid_package)
        with pytest.raises(ValueError, match='DirectML component'):
            build_app.main()
