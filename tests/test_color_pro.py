"""Tests for ★★★★★ industry-ceiling colorist tools: Auto-Balance, Shot Match & 3D .cube LUT Export."""
import time
import tempfile
from pathlib import Path
import numpy as np
import pytest

from lumen.color import apply_grade, load_cube
from lumen.color_pro import compute_auto_balance, compute_shot_match, export_grade_to_cube_lut
from lumen.model import Grade


def test_auto_balance_neutralizes_dark_blue_cast():
    # Dark, blue-tinted test frame
    dark_blue = np.zeros((180, 320, 3), dtype=np.uint8)
    dark_blue[..., 0] = 45
    dark_blue[..., 1] = 55
    dark_blue[..., 2] = 95
    t0 = time.perf_counter()
    grade = compute_auto_balance(dark_blue)
    dt = (time.perf_counter() - t0) * 1000.0
    assert grade.enabled and grade.white_balance_enabled
    assert grade.linear_exposure > 0.2
    # Red gain must be higher than blue gain to neutralize blue cast!
    assert grade.white_balance_gains[0] > grade.white_balance_gains[2]
    assert dt < 100.0


def test_shot_match_aligns_exposure_and_color_to_reference():
    src = np.full((180, 320, 3), [60, 70, 90], dtype=np.uint8)
    ref = np.full((180, 320, 3), [170, 140, 100], dtype=np.uint8)
    grade = compute_shot_match(src, ref)
    assert grade.enabled and grade.white_balance_enabled
    assert grade.linear_exposure > 0.5
    assert grade.white_balance_gains[0] > grade.white_balance_gains[2]


def test_export_grade_to_33_cube_lut_roundtrip_accuracy():
    grade = Grade(
        enabled=True, contrast=1.22, saturation=1.18, temperature=0.14,
        shadows=-0.06, highlights=0.08, lift=(-0.02, 0.0, 0.03), gain=(1.06, 1.0, 0.94),
    )
    with tempfile.TemporaryDirectory() as td:
        lut_path = Path(td) / 'kodak_test.cube'
        t0 = time.perf_counter()
        export_grade_to_cube_lut(grade, lut_path, size=33, title='Kodak 2383 Test')
        dt = (time.perf_counter() - t0) * 1000.0
        assert lut_path.exists()
        assert dt < 2000.0

        # CutCat's own strict .cube loader must accept it cleanly!
        cube = load_cube(lut_path)
        assert cube.table.shape == (33, 33, 33, 3)

        # Round-trip accuracy: applying the exported LUT to neutral Grade must match original Grade!
        rng = np.random.default_rng(42)
        test_rgb = rng.uniform(0.05, 0.95, size=(16, 16, 3)).astype(np.float32)
        direct = np.clip(apply_grade(test_rgb, grade), 0.0, 1.0)
        via_lut = np.clip(apply_grade(test_rgb, Grade(enabled=True, lut_path=str(lut_path), lut_strength=1.0)), 0.0, 1.0)
        max_err = float(np.max(np.abs(direct - via_lut)))
        assert max_err < 0.015, f'3D LUT roundtrip error too high: {max_err}'
