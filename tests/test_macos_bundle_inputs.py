import pytest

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
