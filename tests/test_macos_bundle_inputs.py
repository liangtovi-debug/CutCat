import ast
from pathlib import Path
import plistlib
import tomllib

import pytest

from scripts import macos_bundle_inputs as mac
from scripts.macos_bundle_inputs import clean_bundle_entries, prepare_spec


def test_appledouble_filtered_before_collect_without_mutating_original(tmp_path):
    twin = tmp_path / 'METADATA'
    twin.write_bytes(b'ordinary package metadata')
    sidecar = tmp_path / '._METADATA'
    data = bytes.fromhex('0005160700020000') + b'sidecar'
    sidecar.write_bytes(data)
    entries = [('numpy.dist-info/METADATA', str(twin), 'DATA'),
               ('numpy.dist-info/._METADATA', str(sidecar), 'DATA')]
    assert clean_bundle_entries(entries) == entries[:1]
    assert sidecar.read_bytes() == data
    assert twin.read_bytes() == b'ordinary package metadata'


@pytest.mark.parametrize('destination,content,include_twin,kind', [
    ('._METADATA', b'actual ordinary file', True, 'DATA'),
    ('._METADATA', bytes.fromhex('00051607'), False, 'DATA'),
    ('._METADATA', bytes.fromhex('00051607'), True, 'BINARY'),
    ('._unusual/child', bytes.fromhex('00051607'), True, 'DATA'),
])
def test_unverified_or_nondata_sidecar_fails_closed(tmp_path, destination, content, include_twin, kind):
    fixture = tmp_path / 'candidate'
    fixture.write_bytes(content)
    entries = [(destination, str(fixture), kind)]
    if include_twin:
        entries.append(('METADATA', str(fixture), 'DATA'))
    with pytest.raises(ValueError, match='Ambiguous macOS bundle member'):
        clean_bundle_entries(entries)
    assert fixture.read_bytes() == content


def test_spec_injects_after_analysis_before_packaging(tmp_path):
    spec = tmp_path / 'app.spec'
    spec.write_text('a = Analysis()\npyz = PYZ(a.pure)\ncoll = COLLECT()\n', encoding='utf-8')
    prepare_spec(spec)
    source = spec.read_text(encoding='utf-8')
    assert source.index('a = Analysis()') < source.index('a.datas = clean_bundle_entries(a.datas)')
    assert source.index('a.binaries = clean_bundle_entries(a.binaries)') < source.index('coll = COLLECT()')
    spec.write_text('unknown layout', encoding='utf-8')
    with pytest.raises(ValueError, match='Unexpected pinned PyInstaller spec layout'):
        prepare_spec(spec)
    assert spec.read_text(encoding='utf-8') == 'unknown layout'


def test_mac_metadata_is_applied_to_bundle_before_signing(tmp_path):
    spec = tmp_path / 'app.spec'
    spec.write_text("a = Analysis()\npyz = PYZ(a.pure)\napp = BUNDLE(\n    coll,\n"
                    "    name='LumenEdit-Draft.app',\n    icon='cutcat.icns',\n    bundle_identifier=None,\n)\n")
    prepare_spec(spec, windowed=True)
    bundle = ast.parse(spec.read_text(encoding='utf-8')).body[-1].value
    assert bundle.func.id == 'BUNDLE' and bundle.args[0].id == 'coll'
    options = {kw.arg: ast.literal_eval(kw.value) for kw in bundle.keywords}
    assert options['name'] == 'LumenEdit-Draft.app' and options['bundle_identifier'] is None
    info = plistlib.loads(plistlib.dumps(options['info_plist']))
    project = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    version = tomllib.loads(project.read_text(encoding='utf-8'))['project']['version']
    assert info['CFBundleVersion'] == version
    assert info['CFBundleShortVersionString'] == version.partition('b')[0]
    assert info['CFBundleName'] == 'CutCat'
    assert 'CutCat' in info['CFBundleDisplayName']
    assert '麦克风' in info['NSMicrophoneUsageDescription']
    assert 'microphone' in info['NSMicrophoneUsageDescription']


def test_missing_windowed_bundle_does_not_silently_ship_a_console_binary(tmp_path):
    spec = tmp_path / 'app.spec'
    original = 'a = Analysis()\npyz = PYZ(a.pure)\n'
    spec.write_text(original)
    with pytest.raises(ValueError, match='BUNDLE'):
        prepare_spec(spec, windowed=True)
    assert spec.read_text() == original


def test_archived_app_validates_plist_cocoa_and_studio_assets(tmp_path, monkeypatch):
    from scripts import build_app
    contents = tmp_path / 'LumenEdit-Draft.app/Contents'
    exe = contents / 'MacOS/LumenEdit-Draft'
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b'app')
    plist = contents / 'Info.plist'
    info = dict(mac.bundle_info(), CFBundleExecutable=exe.name, CFBundleIconFile='cutcat.icns')
    plist.write_bytes(plistlib.dumps(info))
    source = tmp_path / 'source'
    asset = Path('lumen/assets/stickers_extended/camera.png')
    monkeypatch.setattr(build_app, 'ROOT', source)
    monkeypatch.setattr(build_app, 'tracked_assets', lambda root: [asset])
    frameworks = contents / 'Frameworks'
    cocoa = frameworks / 'PySide6/Qt/plugins/platforms/libqcocoa.dylib'
    for path in (cocoa, source / asset, frameworks / asset, contents / 'Resources/cutcat.icns',
                 frameworks / 'lumen/assets/translations/qtbase_zh_CN.qm'):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b'fixture')
    assert mac.verify_bundle(exe)['tracked_assets'] == 1
    (frameworks / asset).write_bytes(b'changed')
    with pytest.raises(ValueError, match='camera.png'):
        mac.verify_bundle(exe)
    (frameworks / asset).write_bytes(b'fixture')
    cocoa.unlink()
    with pytest.raises(ValueError, match='libqcocoa'):
        mac.verify_bundle(exe)
    cocoa.write_bytes(b'fixture')
    info.pop('NSMicrophoneUsageDescription')
    plist.write_bytes(plistlib.dumps(info))
    with pytest.raises(ValueError, match='NSMicrophoneUsageDescription'):
        mac.verify_bundle(exe)
