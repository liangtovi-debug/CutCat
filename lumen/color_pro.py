"""Industry-grade colorist tools: Auto-Balance, Shot-to-Shot Match & 3D .cube LUT Export.

All algorithms operate purely in CutCat's float32 Rec.709 color pipeline:
1. `compute_auto_balance`: 2nd/98th percentile tone normalization + Gray-World white balance.
2. `compute_shot_match`: Matches exposure, contrast, saturation & RGB balance to a Reference Still.
3. `export_grade_to_cube_lut`: Evaluates the exact `apply_grade()` pipeline on a 33x33x33
   RGB lattice and writes a DaVinci / Premiere / FCP-compatible `.cube` 3D LUT.
"""
from __future__ import annotations

from copy import deepcopy
import errno
import math
import os
import tempfile
from pathlib import Path
import numpy as np

from .color import apply_grade, LUMA
from .model import Grade


def _rgb_float(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) * (1.0 / 255.0)
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _mean_saturation(f32: np.ndarray) -> float:
    mx = np.max(f32, axis=-1)
    mn = np.min(f32, axis=-1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    return float(np.mean(sat))


def compute_auto_balance(rgb: np.ndarray, base_grade: Grade | None = None) -> Grade:
    """Compute 1-click Auto-Tone + Auto-White-Balance (DaVinci Auto Balance equivalent)."""
    f32 = _rgb_float(rgb)
    luma = f32 @ LUMA
    # Capture the spatial mask before in-place percentile partitioning.
    # The luma array is private and no later operation needs its order.
    mask = (luma >= 0.08) & (luma <= 0.92)
    p02, p50, p98 = np.percentile(luma, [2, 50, 98], overwrite_input=True)
    span = max(0.08, float(p98 - p02))

    # Target natural dynamic range ~0.82 with midtone around 0.45.
    target_contrast = max(0.75, min(1.45, 0.82 / span))
    # Gentle exposure shift toward balanced midtone without blowing highlights.
    mid = max(0.05, float(p50))
    exp_stops = max(-1.5, min(1.5, math.log2(0.45 / mid) * 0.55))

    # Gray-World neutral reference white balance on non-clipped midtones (0.1..0.9 luma).
    count = np.count_nonzero(mask)
    sample = f32[mask] if 64 < count < mask.size else f32.reshape(-1, 3)
    means = np.mean(sample, axis=0)
    gray = float(np.mean(means))
    if gray > 1e-3 and np.all(means > 1e-3):
        raw_gains = gray / means
        # Blend 65% toward neutral to preserve intentional scene mood while removing cast.
        gains = 1.0 + 0.65 * (raw_gains - 1.0)
        gains = np.clip(gains, 0.5, 2.0)
        wb_gains = [round(float(g), 4) for g in gains]
    else:
        wb_gains = [1.0, 1.0, 1.0]

    grade = deepcopy(base_grade) if base_grade is not None else Grade()
    grade.enabled = True
    grade.linear_exposure = round(float(exp_stops), 2)
    grade.contrast = round(float(target_contrast), 2)
    grade.white_balance_enabled = True
    grade.white_balance_gains = wb_gains
    return grade


def compute_shot_match(source_rgb: np.ndarray, reference_rgb: np.ndarray,
                       base_grade: Grade | None = None) -> Grade:
    """Match source shot exposure, contrast, saturation & RGB color balance to reference still."""
    src = _rgb_float(source_rgb)
    ref = _rgb_float(reference_rgb)

    src_luma = src @ LUMA
    ref_luma = ref @ LUMA

    src_mean, src_std = max(0.04, float(np.mean(src_luma))), max(0.03, float(np.std(src_luma)))
    ref_mean, ref_std = max(0.04, float(np.mean(ref_luma))), max(0.03, float(np.std(ref_luma)))

    exp_stops = max(-2.5, min(2.5, math.log2(ref_mean / src_mean) * 0.85))
    contrast = max(0.5, min(2.0, ref_std / src_std))

    src_sat = max(0.03, _mean_saturation(src))
    ref_sat = max(0.03, _mean_saturation(ref))
    saturation = max(0.3, min(2.2, ref_sat / src_sat))

    # Match per-channel RGB chromaticity ratio in midtones using white_balance_gains.
    src_ch = np.maximum(1e-3, np.mean(src.reshape(-1, 3), axis=0))
    ref_ch = np.maximum(1e-3, np.mean(ref.reshape(-1, 3), axis=0))
    src_norm = src_ch / float(np.mean(src_ch))
    ref_norm = ref_ch / float(np.mean(ref_ch))
    wb_gains = np.clip(ref_norm / src_norm, 0.4, 2.5)

    grade = deepcopy(base_grade) if base_grade is not None else Grade()
    grade.enabled = True
    grade.linear_exposure = round(float(exp_stops), 2)
    grade.contrast = round(float(contrast), 2)
    grade.saturation = round(float(saturation), 2)
    grade.white_balance_enabled = True
    grade.white_balance_gains = [round(float(g), 4) for g in wb_gains]
    return grade


LUT_SPATIAL = 'A .cube LUT cannot store windows or spatial mask adjustments. Turn them off for LUT export, or export the video instead.'
LUT_DESTINATION = 'This drive cannot safely save a new LUT. Choose another drive.'
LUT_COLLISION = 'Output already exists. Choose a new filename; overwriting is disabled.'


def grade_lut_has_active_qualifier(grade: Grade) -> bool:
    q = grade.qualifier
    return grade.enabled and q.enabled and (q.exposure != 0 or q.saturation != 1 or q.hue_shift != 0)


def validate_grade_lut_export(grade: Grade) -> None:
    q = grade.qualifier
    color_change = grade_lut_has_active_qualifier(grade)
    if grade.enabled and q.enabled and (q.window_keyframes or
            (color_change and (q.window_shape != 'off' or q.matte_morphology or q.matte_smoothing))):
        raise ValueError(LUT_SPATIAL)


def export_grade_to_cube_lut(grade: Grade, output_path: str | Path, *,
                             size: int = 33, title: str = 'CutCat Grade') -> Path:
    """Sample a pointwise grade into a .cube without replacing any file.

    Interpolation between grid points need not preserve sharp color selections.
    """
    validate_grade_lut_export(grade)
    requested = Path(output_path).expanduser()
    out = requested.parent.resolve(strict=True) / requested.name
    try:
        out.lstat()
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(LUT_COLLISION)
    if not 2 <= int(size) <= 65:
        raise ValueError('LUT size must be between 2 and 65.')
    n = int(size)
    axis = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # Standard .cube order: red varies fastest, then green, then blue.
    b, g, r = np.meshgrid(axis, axis, axis, indexing='ij')
    grid = np.stack([r, g, b], axis=-1).reshape((-1, 1, 3))
    out_rgb = np.clip(apply_grade(grid, grade), 0.0, 1.0).reshape((-1, 3))

    source = {'rec709': 'Rec.709', 'apple_log_bt2020': 'Apple Log 1 / BT.2020',
              'srgb': 'sRGB', 'linear_rec709': 'Linear Rec.709'}[grade.input_encoding]
    lines = [
        f'TITLE "{title}"',
        f'# Input: {source}',
        '# Output: Rec.709',
        f'LUT_3D_SIZE {n}',
        'DOMAIN_MIN 0.000000 0.000000 0.000000',
        'DOMAIN_MAX 1.000000 1.000000 1.000000',
        '',
    ]
    # Fast vectorized formatting of all 35,937 lattice rows
    body = '\n'.join(f'{rv:.6f} {gv:.6f} {bv:.6f}' for rv, gv, bv in out_rgb.tolist())
    with tempfile.TemporaryDirectory(prefix='.cutcat-lut-', dir=out.parent,
                                     ignore_cleanup_errors=True) as directory:
        staged = Path(directory) / 'complete.cube'
        staged.write_text('\n'.join(lines) + body + '\n', encoding='utf-8', newline='\n')
        try:
            if os.name == 'nt':
                os.rename(staged, out)
            else:
                os.link(staged, out, follow_symlinks=False)
        except FileExistsError as exc:
            raise FileExistsError(LUT_COLLISION) from exc
        except OSError as exc:
            if (exc.errno in {errno.EXDEV, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}
                    or getattr(exc, 'winerror', None) in (1, 50)):
                raise OSError(LUT_DESTINATION) from exc
            raise
    return requested
