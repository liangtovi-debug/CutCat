"""Broadcast Stereo Audio Phase Correlation Meter & 45-Degree Lissajous Goniometer Scope."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class StereoPhaseMetrics:
    correlation: float      # -1.0 (out of phase) .. +1.0 (in phase / mono)
    balance_db: float       # negative = Left louder, positive = Right louder
    rms_left_dbfs: float
    rms_right_dbfs: float
    stereo_width_pct: float # 0% (pure mono) .. 100% (wide stereo)
    phase_status: str       # 'MONO_SAFE' | 'WIDE_STEREO' | 'PHASE_WARNING'


def analyze_stereo_phase(left: np.ndarray, right: np.ndarray) -> StereoPhaseMetrics:
    """Compute true stereo phase correlation, balance dB, RMS levels & stereo width."""
    l = np.asarray(left, dtype=np.float64)
    r = np.asarray(right, dtype=np.float64)
    n = min(l.size, r.size)
    if n == 0:
        return StereoPhaseMetrics(1.0, 0.0, -60.0, -60.0, 0.0, 'MONO_SAFE')
    l, r = l[:n], r[:n]
    el = float(np.mean(l * l))
    er = float(np.mean(r * r))
    rms_l = math.sqrt(max(el, 1e-12))
    rms_r = math.sqrt(max(er, 1e-12))
    rms_l_db = max(-60.0, 20.0 * math.log10(rms_l))
    rms_r_db = max(-60.0, 20.0 * math.log10(rms_r))
    bal = rms_r_db - rms_l_db

    denom = math.sqrt(max(el * er, 1e-16))
    corr = float(np.clip(float(np.mean(l * r)) / denom, -1.0, 1.0)) if denom > 1e-10 else 1.0

    mid = (l + r) * 0.70710678
    side = (l - r) * 0.70710678
    em = float(np.mean(mid * mid))
    es = float(np.mean(side * side))
    width_pct = float(np.clip((math.sqrt(es) / max(math.sqrt(em + es), 1e-9)) * 141.4, 0.0, 100.0))

    if corr < -0.10:
        status = 'PHASE_WARNING'
    elif corr < 0.35:
        status = 'WIDE_STEREO'
    else:
        status = 'MONO_SAFE'

    return StereoPhaseMetrics(
        correlation=round(corr, 3),
        balance_db=round(bal, 2),
        rms_left_dbfs=round(rms_l_db, 1),
        rms_right_dbfs=round(rms_r_db, 1),
        stereo_width_pct=round(width_pct, 1),
        phase_status=status,
    )


def render_goniometer_rgb(
    left: np.ndarray,
    right: np.ndarray,
    *,
    width: int = 380,
    height: int = 380,
) -> tuple[np.ndarray, StereoPhaseMetrics]:
    """Render a classic 45°-rotated broadcast Lissajous stereo goniometer + correlation bar (RGB uint8)."""
    w, h = max(180, int(width)), max(180, int(height))
    metrics = analyze_stereo_phase(left, right)
    canvas = np.full((h, w, 3), (10, 13, 20), dtype=np.uint8)

    bar_h = 34
    plot_h = h - bar_h - 8
    cx, cy = w // 2, plot_h // 2 + 4
    rad = int(min(w, plot_h) * 0.43)

    # Outer polar circle & +45° (R) / -45° (L) / vertical (M) / horizontal (S) axes
    cv2.circle(canvas, (cx, cy), rad, (42, 52, 74), 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), int(rad * 0.5), (26, 33, 48), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - rad), (cx, cy + rad), (36, 46, 66), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx - rad, cy), (cx + rad, cy), (36, 46, 66), 1, cv2.LINE_AA)
    diag = int(round(rad * 0.7071))
    cv2.line(canvas, (cx - diag, cy - diag), (cx + diag, cy + diag), (52, 64, 90), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx + diag, cy - diag), (cx - diag, cy + diag), (52, 64, 90), 1, cv2.LINE_AA)

    cv2.putText(canvas, 'M', (cx - 5, max(14, cy - rad - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 205), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'L', (max(4, cx - diag - 14), max(16, cy - diag)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 210, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'R', (min(w - 14, cx + diag + 6), max(16, cy - diag)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, '+S', (min(w - 22, cx + rad + 4), cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (125, 138, 165), 1, cv2.LINE_AA)

    # Plot M/S Lissajous stereo vector cloud
    l = np.asarray(left, dtype=np.float32)
    r = np.asarray(right, dtype=np.float32)
    n = min(l.size, r.size)
    if n > 0:
        step = max(1, n // 14000)
        ls, rs = l[:n:step], r[:n:step]
        peak = max(float(np.max(np.abs(ls))), float(np.max(np.abs(rs))), 1e-4)
        ls, rs = ls / peak, rs / peak
        # Standard audio goniometer: vertical = M = (L+R)/sqrt(2), horizontal = (R-L)/sqrt(2)
        gx = (rs - ls) * 0.70710678
        gy = (ls + rs) * 0.70710678
        px = np.clip(np.round(cx + gx * rad * 0.92).astype(np.int32), 0, w - 1)
        py = np.clip(np.round(cy - gy * rad * 0.92).astype(np.int32), 0, plot_h - 1)
        trace = np.zeros_like(canvas)
        col = (242, 80, 86) if metrics.phase_status == 'PHASE_WARNING' else (56, 224, 172)
        trace[py, px] = col
        glow = cv2.GaussianBlur(trace, (0, 0), sigmaX=1.6)
        canvas = cv2.add(canvas, cv2.addWeighted(trace, 0.9, glow, 0.7, 0))

    # Bottom phase correlation bar (-1 .. 0 .. +1)
    bx0, bx1 = 20, w - 20
    by0, by1 = h - bar_h + 6, h - 10
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (24, 30, 44), -1)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (56, 68, 96), 1)
    mid_x = (bx0 + bx1) // 2
    cv2.line(canvas, (mid_x, by0), (mid_x, by1), (120, 134, 160), 1)
    corr_x = int(round(bx0 + ((metrics.correlation + 1.0) * 0.5) * (bx1 - bx0)))
    bar_col = (240, 74, 82) if metrics.correlation < 0 else (56, 218, 158)
    cv2.rectangle(canvas, (min(mid_x, corr_x), by0 + 2), (max(mid_x, corr_x), by1 - 2), bar_col, -1)
    cv2.putText(canvas, '-1', (bx0, by0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 100, 108), 1, cv2.LINE_AA)
    cv2.putText(canvas, '0', (mid_x - 3, by0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, '+1', (bx1 - 16, by0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 225, 168), 1, cv2.LINE_AA)
    return canvas, metrics


def analyze_media_goniometer(
    media_path: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 3.0,
    width: int = 380,
    height: int = 380,
) -> tuple[np.ndarray, StereoPhaseMetrics]:
    """Decode stereo 48 kHz PCM from any media file and render its live Goniometer & Phase metrics."""
    src = Path(media_path).expanduser()
    if not src.is_file():
        raise ValueError('Media file not found for stereo phase analysis.')
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-ss', f'{max(0.0, float(start_sec)):.3f}', '-t', f'{max(0.25, min(10.0, float(duration_sec))):.3f}',
        '-i', str(src), '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=30)
    if proc.returncode != 0 or len(proc.stdout) < 64:
        return render_goniometer_rgb(np.zeros(256, dtype=np.float32), np.zeros(256, dtype=np.float32), width=width, height=height)
    interleaved = np.frombuffer(proc.stdout, dtype=np.float32)
    n_pairs = interleaved.size // 2
    stereo = interleaved[:n_pairs * 2].reshape(n_pairs, 2)
    return render_goniometer_rgb(stereo[:, 0], stereo[:, 1], width=width, height=height)
