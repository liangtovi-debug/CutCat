"""End-to-End 10-bit HDR10 (SMPTE ST 2084 PQ) & HLG (ARIB STD-B67) Mastering & Nit Scopes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Callable

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary
from .render import RenderCancelled, RenderEngine, RenderError


HDR_STANDARDS = ('pq_hdr10', 'hlg')

# SMPTE ST 2084 PQ constants
_M1 = 2610.0 / 16384.0
_M2 = (2523.0 / 4096.0) * 128.0
_C1 = 3424.0 / 4096.0
_C2 = (2413.0 / 4096.0) * 32.0
_C3 = (2392.0 / 4096.0) * 32.0


@dataclass(frozen=True)
class HDRScopeStats:
    standard: str
    peak_nits: float
    avg_nits: float
    p99_nits: float
    over_1000_pct: float
    column_max_nits: tuple[float, ...]
    column_avg_nits: tuple[float, ...]


def pq_signal_to_nits(e_prime: np.ndarray) -> np.ndarray:
    """Exact SMPTE ST 2084 PQ EOTF mapping normalized code values [0, 1] -> [0, 10000] nits."""
    v = np.clip(e_prime.astype(np.float64), 0.0, 1.0)
    vp = np.power(v, 1.0 / _M2)
    num = np.maximum(vp - _C1, 0.0)
    den = np.maximum(_C2 - _C3 * vp, 1e-12)
    return 10000.0 * np.power(num / den, 1.0 / _M1)


def hlg_signal_to_nits(e_prime: np.ndarray, *, peak_nits: float = 1000.0) -> np.ndarray:
    """ARIB STD-B67 HLG inverse OETF + 1.2 gamma OOTF approximation to display nits."""
    v = np.clip(e_prime.astype(np.float64), 0.0, 1.0)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    linear = np.where(v <= 0.5, (v * v) / 3.0, (np.exp((v - c) / a) + b) / 12.0)
    return float(peak_nits) * np.power(np.clip(linear, 0.0, 1.0), 1.2)


def compute_hdr_nit_scope(rgb_float: np.ndarray, *, standard: str = 'pq_hdr10', columns: int = 64) -> HDRScopeStats:
    """Compute per-column HDR luminance nit scope trace & MaxCLL/MaxFALL-style stats."""
    if standard not in HDR_STANDARDS:
        raise ValueError('HDR standard must be pq_hdr10 or hlg')
    arr = np.clip(rgb_float.astype(np.float32), 0.0, 1.0)
    # BT.2020 luma coefficients
    y = 0.2627 * arr[..., 0] + 0.6780 * arr[..., 1] + 0.0593 * arr[..., 2]
    nits = pq_signal_to_nits(y) if standard == 'pq_hdr10' else hlg_signal_to_nits(y)
    h, w = nits.shape[:2]
    cols = max(8, min(int(columns), max(8, w)))
    edges = np.linspace(0, w, cols + 1, dtype=int)
    col_max, col_avg = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sl = nits[:, a:max(a + 1, b)]
        col_max.append(float(np.max(sl)))
        col_avg.append(float(np.mean(sl)))
    return HDRScopeStats(
        standard=standard,
        peak_nits=float(np.max(nits)),
        avg_nits=float(np.mean(nits)),
        p99_nits=float(np.percentile(nits, 99.0)),
        over_1000_pct=float(np.mean(nits > 1000.0) * 100.0),
        column_max_nits=tuple(col_max),
        column_avg_nits=tuple(col_avg),
    )


def export_hdr_master(
    project,
    output_mp4: str | Path,
    *,
    standard: str = 'pq_hdr10',
    max_cll: int = 1000,
    max_fall: int = 400,
    peak_nits: int = 1000,
    frame_window: tuple[int, int] | None = None,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Master timeline to 10-bit BT.2020 HEVC MP4 with SMPTE ST 2084 PQ HDR10 or HLG signaling."""
    if standard not in HDR_STANDARDS:
        raise ValueError('HDR standard must be pq_hdr10 or hlg')
    if not 100 <= int(max_cll) <= 10000 or not 50 <= int(max_fall) <= int(max_cll):
        raise ValueError('HDR MaxCLL/MaxFALL must satisfy 50 <= MaxFALL <= MaxCLL <= 10000 nits')
    out = Path(output_mp4).expanduser().absolute()
    if out.suffix.lower() != '.mp4':
        raise RenderError('HDR10/HLG master export filename must end in .mp4.')
    if out.exists() or out.is_symlink():
        raise RenderError('Output already exists. Choose a new filename; overwriting is disabled.')
    if not ffmpeg_available():
        raise RenderError('Install FFmpeg and ffprobe and add them to PATH.')

    with tempfile.TemporaryDirectory(prefix='cutcat-hdr-master-') as td:
        temp_src = Path(td) / 'sdr_stage.mp4'
        engine = RenderEngine()
        try:
            engine.render(
                project,
                temp_src,
                progress=(lambda v: progress(v * 0.55)) if progress else None,
                cancel=cancel,
                export_profile='h264_8bit',
                frame_window=frame_window,
            )
        finally:
            engine.close()
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')

        trc = 'smpte2084' if standard == 'pq_hdr10' else 'arib-std-b67'
        # Map staged BT.709 into wide BT.2020 10-bit transfer using zscale (or colorspace fallback)
        vf_zscale = (
            f'zscale=primariesin=709:transferin=709:matrixin=709:rangein=limited:'
            f'primaries=2020:transfer={trc}:matrix=2020_ncl:range=limited:npl={int(peak_nits)},'
            f'format=yuv420p10le'
        )
        # BT.2020 D65 mastering display primaries + L(peak_nits, 0.005)
        master_display = f'G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L({int(peak_nits) * 10000},50)'
        x265_params = (
            f'hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer={trc}:colormatrix=bt2020nc:'
            f'master-display={master_display}:max-cll={int(max_cll)},{int(max_fall)}:log-level=error'
            if standard == 'pq_hdr10'
            else 'repeat-headers=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:atc-sei=18:log-level=error'
        )
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

        def run_encode(vf_expr: str):
            return subprocess.run(
                [
                    ffmpeg_binary(), '-hide_banner', '-nostdin', '-y', '-i', str(temp_src),
                    '-vf', vf_expr,
                    '-c:v', 'libx265', '-preset', 'medium', '-profile:v', 'main10', '-crf', '18',
                    '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1',
                    '-color_primaries', 'bt2020', '-color_trc', trc, '-colorspace', 'bt2020nc',
                    '-x265-params', x265_params,
                    '-c:a', 'copy', '-movflags', '+faststart', str(out),
                ],
                capture_output=True, text=True, timeout=600, creationflags=creationflags,
            )

        proc = run_encode(vf_zscale)
        if proc.returncode != 0:
            # Clean fallback when FFmpeg lacks libzimg/zscale
            vf_fallback = f'colorspace=all=bt2020:iall=bt709:trc={trc}:format=yuv420p10'
            proc = run_encode(vf_fallback)
        if proc.returncode != 0 or not out.is_file():
            raise RenderError(f'10-bit HDR mastering failed: {(proc.stderr or "").strip()[-280:]}')
        if progress:
            progress(1.0)
    return out
