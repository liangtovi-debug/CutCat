"""3D LUT Lab: Parse, Trilinear Evaluate, Blend / Cascade Two .cube LUTs, Scale Strength & Invert."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CubeLut:
    title: str
    size: int
    table: np.ndarray  # shape (size, size, size, 3) float32 indexed [b, g, r, rgb]


def load_cube_lut(path: str | Path) -> CubeLut:
    """Parse a standard 3D .cube LUT file into a structured float32 cube tensor."""
    src = Path(path).expanduser()
    if not src.is_file():
        raise ValueError('3D LUT file not found.')
    title = src.stem
    size = 0
    rows: list[tuple[float, float, float]] = []
    for raw in src.read_text(encoding='utf-8', errors='replace').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        upper = line.upper()
        if upper.startswith('TITLE'):
            parts = line.split(None, 1)
            if len(parts) == 2:
                title = parts[1].strip().strip('"')
            continue
        if upper.startswith('LUT_3D_SIZE'):
            size = int(line.split()[1])
            continue
        if upper.startswith(('DOMAIN_MIN', 'DOMAIN_MAX', 'LUT_1D_SIZE')):
            continue
        toks = line.split()
        if len(toks) >= 3:
            try:
                rows.append((float(toks[0]), float(toks[1]), float(toks[2])))
            except ValueError:
                continue
    if size < 2 or len(rows) != size ** 3:
        raise ValueError(f'Invalid 3D .cube LUT: expected {size ** 3} entries, got {len(rows)}.')
    table = np.array(rows, dtype=np.float32).reshape(size, size, size, 3)
    return CubeLut(title=title, size=size, table=table)


def save_cube_lut(lut: CubeLut, output_path: str | Path) -> Path:
    """Write a ``CubeLut`` to a standard R-fastest .cube 3D LUT file."""
    n = int(lut.size)
    flat = np.clip(lut.table.reshape(-1, 3), 0.0, 1.0)
    lines = [
        f'TITLE "{lut.title}"',
        f'LUT_3D_SIZE {n}',
        'DOMAIN_MIN 0.0 0.0 0.0',
        'DOMAIN_MAX 1.0 1.0 1.0',
    ]
    for r, g, b in flat:
        lines.append(f'{r:.6f} {g:.6f} {b:.6f}')
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def identity_cube_lut(size: int = 17, title: str = 'Identity') -> CubeLut:
    n = max(2, min(65, int(size)))
    g = np.linspace(0.0, 1.0, n, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing='ij')
    table = np.stack([rr, gg, bb], axis=-1).astype(np.float32)
    return CubeLut(title=title, size=n, table=table)


def eval_cube_lut_trilinear(lut: CubeLut, rgb_f32: np.ndarray) -> np.ndarray:
    """Vectorized 3D trilinear interpolation of ``lut`` over any ``(..., 3)`` float32 RGB array in [0, 1]."""
    pts = np.clip(np.asarray(rgb_f32, dtype=np.float32), 0.0, 1.0)
    orig_shape = pts.shape
    flat = pts.reshape(-1, 3)
    n = lut.size
    scale = float(n - 1)
    r = flat[:, 0] * scale
    g = flat[:, 1] * scale
    b = flat[:, 2] * scale

    r0 = np.clip(np.floor(r).astype(np.int32), 0, n - 2)
    g0 = np.clip(np.floor(g).astype(np.int32), 0, n - 2)
    b0 = np.clip(np.floor(b).astype(np.int32), 0, n - 2)
    r1, g1, b1 = r0 + 1, g0 + 1, b0 + 1
    dr = (r - r0)[:, None]
    dg = (g - g0)[:, None]
    db = (b - b0)[:, None]

    t = lut.table
    c000 = t[b0, g0, r0]
    c001 = t[b0, g0, r1]
    c010 = t[b0, g1, r0]
    c011 = t[b0, g1, r1]
    c100 = t[b1, g0, r0]
    c101 = t[b1, g0, r1]
    c110 = t[b1, g1, r0]
    c111 = t[b1, g1, r1]

    c00 = c000 * (1.0 - dr) + c001 * dr
    c01 = c010 * (1.0 - dr) + c011 * dr
    c10 = c100 * (1.0 - dr) + c101 * dr
    c11 = c110 * (1.0 - dr) + c111 * dr
    c0 = c00 * (1.0 - dg) + c01 * dg
    c1 = c10 * (1.0 - dg) + c11 * dg
    out = c0 * (1.0 - db) + c1 * db
    return np.clip(out, 0.0, 1.0).reshape(orig_shape).astype(np.float32)


def blend_cube_luts(
    lut_a: CubeLut,
    lut_b: CubeLut,
    mix: float = 0.5,
    *,
    mode: str = 'parallel',
    size: int = 17,
    title: str = 'Blended 3D LUT',
) -> CubeLut:
    """Combine two 3D LUTs in ``parallel`` (weighted blend) or ``cascade`` (LUT A followed by LUT B)."""
    n = max(9, min(33, int(size)))
    alpha = float(np.clip(mix, 0.0, 1.0))
    id_pts = identity_cube_lut(n).table
    out_a = eval_cube_lut_trilinear(lut_a, id_pts)
    if mode == 'cascade':
        chained = eval_cube_lut_trilinear(lut_b, out_a)
        table = out_a * (1.0 - alpha) + chained * alpha
    else:
        out_b = eval_cube_lut_trilinear(lut_b, id_pts)
        table = out_a * (1.0 - alpha) + out_b * alpha
    return CubeLut(title=title, size=n, table=np.clip(table, 0.0, 1.0).astype(np.float32))


def adjust_cube_lut_strength(
    lut: CubeLut,
    strength: float = 1.0,
    *,
    contrast_trim: float = 1.0,
    warmth_trim: float = 0.0,
    title: str | None = None,
) -> CubeLut:
    """Scale a 3D LUT's intensity relative to identity and optionally apply contrast/warmth trim."""
    s = float(np.clip(strength, 0.0, 1.5))
    ident = identity_cube_lut(lut.size).table
    out = ident + (lut.table - ident) * s
    if abs(contrast_trim - 1.0) > 1e-4:
        out = (out - 0.5) * float(contrast_trim) + 0.5
    if abs(warmth_trim) > 1e-4:
        w = float(np.clip(warmth_trim, -0.3, 0.3))
        out = out.copy()
        out[..., 0] = out[..., 0] * (1.0 + w)
        out[..., 2] = out[..., 2] * (1.0 - w)
    return CubeLut(title=title or f'{lut.title} (Trimmed)', size=lut.size, table=np.clip(out, 0.0, 1.0).astype(np.float32))


def invert_cube_lut(lut: CubeLut, *, iterations: int = 16, size: int | None = None, title: str | None = None) -> CubeLut:
    """Numerically invert a monotonic 3D grading LUT via damped fixed-point iteration."""
    n = max(9, min(33, int(size or lut.size)))
    target = identity_cube_lut(n).table
    x = target.copy()
    step = 0.65
    for _ in range(max(4, int(iterations))):
        pred = eval_cube_lut_trilinear(lut, x)
        err = target - pred
        x = np.clip(x + step * err, 0.0, 1.0)
    return CubeLut(title=title or f'{lut.title} (Inverted)', size=n, table=x.astype(np.float32))
