"""Synthetic .cube metadata only. Never use a vendor LUT as a fixture."""
from pathlib import Path

import numpy as np
import pytest

from lumen.color import apply_grade, apply_lut, load_cube
from lumen.color_pro import export_grade_to_cube_lut
from lumen.live_effects import _compile_grade
from lumen.model import Grade
from test_lut_workflow import cube

GRAY = np.full((1, 3), .40625, np.float32)
LOOK = '# Input: Rec.709. Output: Rec.709.'
CAMERA = '# Input: Apple Log (iPhone). Output: Rec.709 (SDR).'


@pytest.mark.parametrize('header', [
    '# Input: Apple Log 1, BT.2020', '# Input: Apple Log 1 Output: Rec709',
    '# input: S-Log3 S-Gamut3.Cine', '# Input: Apple Log 1 BT.2020',
    '# INPUT_GAMMA: F-Log2C', '# Output: Display P3', '# Output: V-709',
    '# Input: Canon Log3', '# Input: Sony S-Gamut3.Cine/S-Log3',
    '# Input: Blackmagic Design Film Gen 5', '# Input: "Apple Log"',
    '# Input: Apple  Log 1', '# Input: Apple Log→Rec.709', '# Input: Rec709 | Output: HLG',
    '# Input: Rec709; Output: Rec709; Input Transfer: Apple Log',
    '# Input: Rec709; Output: Rec709; Input Curve: S-Log3',
    '# Input: Rec.709 (Linear)', '# Input: Apple Log / BT.2020 (scene)',
    '# Apple Log → Rec.709 (SDR)', '# Input: LogC3 / ARRI Wide Gamut 3',
    CAMERA, '# Input: Apple Log 1 / BT.2020', '# Input Color Space: S-Log3',
    '# Input: F-Log2', '# input: D-Log M', '# Input: V-Log',
    '# INPUT: ARRI LogC4', '# Input: Canon C-Log3', '# Input: HLG',
    '# Input: linear Rec.709', '# Output: Rec.2020', '# Output: PQ',
    '# Input: Rec.709; Output: sRGB', '# Input: Apple Log\n' + LOOK,
    '# Apple Log → Rec.709', '# 输入：Apple Log 1\n# 输出：Rec.709',
])
def test_explicit_incompatible_domains_block_both_orders_and_live_fast_path(tmp_path, header):
    path = cube(tmp_path / 'ordinary Rec709.cube', headers=header)
    np.testing.assert_array_equal(apply_lut(GRAY, load_cube(path)), [[.59375, .40625, .40625]])
    for pre in (False, True):
        grade = Grade(lut_path=str(path), lut_before_grade=pre)
        with pytest.raises(ValueError, match='Rec.709'):
            apply_grade(GRAY, grade)
        with pytest.raises(ValueError, match='Rec.709'):
            _compile_grade(grade, lambda: None)


@pytest.mark.parametrize('title', ['Apple Log to Rec.709', 'Look (Apple Log 1 -> Rec709)',
                                   'FLog2_to_BT709', 'Rec709 → HLG'])
def test_explicit_title_mapping_with_opaque_filename(tmp_path, title):
    path = cube(tmp_path / 'a.cube')
    path.write_text(path.read_text().replace('Original fixture', title))
    with pytest.raises(ValueError, match='Rec.709'):
        apply_grade(GRAY, Grade(lut_path=str(path)))


@pytest.mark.parametrize('header,domain', [
    (LOOK + '\n# Apply after converting Apple Log / V-Log to Rec709.', 'rec709'),
    ('# Apple Log footage must be converted to Rec709', 'unknown'),
    ('# Log your changes to Rec709', 'unknown'),
    ('# Input: Apple Log already converted to Rec709', 'unknown'),
    ('# Input: Rec. 709; Output: Rec. 709', 'rec709'),
    pytest.param('# a' + ' ' * 2000 + 'b', 'unknown', id='long-whitespace'),
    ('', 'unknown'), ('# Output: BT.709', 'unknown'),
    ('# A look inspired by Apple Log, not an Apple Log to Rec709 conversion.', 'unknown'),
    ('# Input: unreported; Output: Rec709', 'unknown'),
    ('# Input: Rec709\n# Output: BT.709\n# Source was shot on Apple Log.', 'rec709'),
    (LOOK + ' For use after converting from Apple Log.', 'rec709'),
    ('# Input: Rec.709 (SDR)\n# Output: Rec.709', 'rec709'),
])
def test_metadata_is_not_inferred_from_name_or_incidental_prose(tmp_path, header, domain):
    path = cube(tmp_path / 'Apple Log to Rec.709.cube', headers=header)
    path.write_text(path.read_text().replace('Original fixture', 'Not an Apple Log to Rec709 converter'))
    np.testing.assert_array_equal(apply_grade(GRAY, Grade(lut_path=str(path))),
                                  [[.59375, .40625, .40625]])
    assert load_cube(path).look_domain == domain


@pytest.mark.parametrize('encoding', ['apple_log_bt2020', 'srgb', 'linear_rec709', 'rec709'])
def test_own_cube_export_preserves_input_contract(tmp_path, encoding):
    grade = Grade(input_encoding=encoding)
    out = export_grade_to_cube_lut(grade, tmp_path / 'x.cube', size=3)
    table = load_cube(out)
    x = np.full((1, 3), .5, np.float32)
    np.testing.assert_allclose(apply_lut(x, table), np.clip(apply_grade(x, grade), 0, 1), atol=1.e-6)
    if encoding == 'rec709':
        assert table.look_domain == 'rec709'
    else:
        with pytest.raises(ValueError, match='Rec.709'):
            apply_grade(x, Grade(lut_path=str(out)))


def test_builtin_neutral_stays_valid_but_legacy_conversions_are_blocked():
    root = Path(__file__).resolve().parents[1] / 'lumen/assets/luts'
    np.testing.assert_array_equal(apply_grade(GRAY, Grade(lut_path=str(root / 'Rec709_Neutral.cube'))), GRAY)
    items = [p for p in root.glob('*_Reference.cube') if not p.name.startswith('._')]
    assert len(items) == 6
    for item in items:
        with pytest.raises(ValueError, match='Rec.709'):
            apply_grade(GRAY, Grade(lut_path=str(item)))


def test_pinned_camera_cube_is_blocked_even_if_metadata_missing_or_misleading(tmp_path, monkeypatch):
    import hashlib
    from dataclasses import replace
    from lumen import camera_luts

    path = cube(tmp_path / 'random.cube', headers=LOOK + ' Unique catalog fixture')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(camera_luts, 'CATALOG', (replace(camera_luts.CATALOG[0], sha256=digest),))
    with pytest.raises(ValueError, match='Rec.709'):
        apply_grade(GRAY, Grade(lut_path=str(path)))


def test_ocio_export_labels_the_actual_transform_even_for_detached_renamed_file(tmp_path):
    from lumen.ocio_lut import bake_cube, Transform

    class IdentityProcessor:
        def applyRGB(self, values):
            return None

    class Config:
        digest = 'a' * 64

        def processor(self, spec):
            return IdentityProcessor()

    path = tmp_path / 'unknown.cube'
    path.write_bytes(bake_cube(Config(), Transform('S-Log3 S-Gamut3.Cine', 'Rec.709'), 17))
    with pytest.raises(ValueError, match='Rec.709'):
        apply_grade(GRAY, Grade(lut_path=str(path)))
