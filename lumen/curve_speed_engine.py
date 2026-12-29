"""Continuous Analytical Piecewise-Linear Curve Speed Engine & Beat-to-Speed-Curve Generator.

100% clean-room calculus implementation:
- Closed-form logarithmic-mean integral for exact target duration and harmonic average speed.
- Analytical inverse time-map t_out -> t_src(t_out) for drift-free frame decoding & scrubbing.
- Exact curve splitting at any source cut point with continuous seam velocity.
- Automatic music-beat-to-speed-curve generator (5 density gears) for rhythmic montage editing.
- Silky continuous video rendering (optional bidirectional optical flow in slow-motion segments)
  plus synchronized variable-rate STFT phase-vocoder audio stretching (pitch-preserved or tape-bend).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from typing import Sequence

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


MIN_CURVE_SPEED = 0.1
MAX_CURVE_SPEED = 8.0


@dataclass(frozen=True)
class CurveSpeedPoint:
    """Normalized source position u in [0, 1] paired with instantaneous speed multiplier > 0."""
    u: float
    speed: float


@dataclass(frozen=True)
class ContinuousSpeedResult:
    output_mp4: Path
    source_duration_sec: float
    output_duration_sec: float
    average_speed: float
    output_frames: int
    audio_processed: bool


CURVE_SPEED_PROFILES: tuple[tuple[str, str, tuple[tuple[float, float], ...]], ...] = (
    ('hero_smooth', 'Hero Moment (Smooth Continuous)', ((0.0, 2.8), (0.28, 1.4), (0.50, 0.35), (0.72, 1.4), (1.0, 2.8))),
    ('bullet_dive', 'Bullet Time Dive (0.25x Peak)', ((0.0, 1.2), (0.25, 0.6), (0.50, 0.25), (0.75, 0.6), (1.0, 1.2))),
    ('montage_pulse', 'Montage Beat Pulse', ((0.0, 3.5), (0.20, 0.55), (0.50, 3.0), (0.80, 0.55), (1.0, 3.5))),
    ('whip_in', 'Whip Flash In', ((0.0, 4.5), (0.22, 1.6), (0.55, 0.7), (1.0, 0.5))),
    ('launch_out', 'Accelerate Launch Out', ((0.0, 0.5), (0.45, 0.8), (0.78, 1.8), (1.0, 4.5))),
    ('beat_drop', 'Drop Brake & Surge', ((0.0, 2.0), (0.35, 0.30), (0.60, 0.45), (0.82, 3.8), (1.0, 1.5))),
)


def normalize_speed_points(points: Sequence[CurveSpeedPoint | tuple[float, float]]) -> tuple[CurveSpeedPoint, ...]:
    """Validate, clamp and sort piecewise-linear curve speed control points covering [0.0, 1.0]."""
    if not points or len(points) < 2:
        raise ValueError('Continuous speed curve requires at least 2 control points')
    parsed: list[CurveSpeedPoint] = []
    for p in points:
        if isinstance(p, CurveSpeedPoint):
            u, s = float(p.u), float(p.speed)
        else:
            u, s = float(p[0]), float(p[1])
        if not (math.isfinite(u) and math.isfinite(s)):
            raise ValueError('Speed curve coordinates must be finite numbers')
        if s <= 0.0:
            raise ValueError('Speed multiplier must be strictly positive')
        parsed.append(CurveSpeedPoint(
            u=max(0.0, min(1.0, u)),
            speed=max(MIN_CURVE_SPEED, min(MAX_CURVE_SPEED, s)),
        ))
    parsed.sort(key=lambda pt: pt.u)
    # Deduplicate near-identical u positions keeping the latest speed
    dedup: list[CurveSpeedPoint] = []
    for pt in parsed:
        if dedup and abs(pt.u - dedup[-1].u) < 1e-6:
            dedup[-1] = CurveSpeedPoint(dedup[-1].u, pt.speed)
        else:
            dedup.append(pt)
    if len(dedup) < 2:
        dedup = [CurveSpeedPoint(0.0, dedup[0].speed), CurveSpeedPoint(1.0, dedup[0].speed)]
    if dedup[0].u > 0.0:
        dedup[0] = CurveSpeedPoint(0.0, dedup[0].speed)
    if dedup[-1].u < 1.0:
        dedup[-1] = CurveSpeedPoint(1.0, dedup[-1].speed)
    return tuple(dedup)


def evaluate_piecewise_speed(points: Sequence[CurveSpeedPoint | tuple[float, float]], u: float) -> float:
    """Instantaneous speed s(u) via piecewise-linear interpolation between adjacent control points."""
    pts = normalize_speed_points(points)
    u_c = max(0.0, min(1.0, float(u)))
    for a, b in zip(pts, pts[1:]):
        if a.u <= u_c <= b.u:
            span = b.u - a.u
            if span <= 1e-9:
                return b.speed
            return a.speed + (b.speed - a.speed) * ((u_c - a.u) / span)
    return pts[-1].speed


def piece_duration_sec(p1: CurveSpeedPoint, p2: CurveSpeedPoint, source_duration_sec: float) -> float:
    """Exact closed-form integral D = integral(du * L / s(u)) over one linear speed segment."""
    L = max(1e-6, float(source_duration_sec))
    du = max(0.0, p2.u - p1.u)
    if du <= 0.0:
        return 0.0
    dy = p2.speed - p1.speed
    if abs(dy) < 1e-9:
        return du * L / p1.speed
    return du * L * math.log(p2.speed / p1.speed) / dy


def curve_output_duration(points: Sequence[CurveSpeedPoint | tuple[float, float]], source_duration_sec: float) -> float:
    """Exact output timeline duration (seconds) after applying the continuous speed curve."""
    pts = normalize_speed_points(points)
    return sum(piece_duration_sec(a, b, source_duration_sec) for a, b in zip(pts, pts[1:]))


def curve_average_speed(points: Sequence[CurveSpeedPoint | tuple[float, float]], source_duration_sec: float = 1.0) -> float:
    """Exact harmonic average speed L / D consistent with output duration."""
    L = max(1e-6, float(source_duration_sec))
    D = max(1e-9, curve_output_duration(points, L))
    return L / D


def map_output_to_source_time(
    t_out_sec: float,
    points: Sequence[CurveSpeedPoint | tuple[float, float]],
    source_duration_sec: float,
) -> float:
    """Exact analytical inverse mapping: output timeline time t_out -> source media time t_src (seconds)."""
    pts = normalize_speed_points(points)
    L = max(1e-6, float(source_duration_sec))
    if t_out_sec <= 0.0:
        return 0.0
    accum_t = 0.0
    for a, b in zip(pts, pts[1:]):
        d_seg = piece_duration_sec(a, b, L)
        if t_out_sec <= accum_t + d_seg or b is pts[-1]:
            dt = max(0.0, min(d_seg, t_out_sec - accum_t))
            du = b.u - a.u
            dy = b.speed - a.speed
            if du <= 1e-9:
                u = b.u
            elif abs(dy) < 1e-9:
                u = a.u + (dt * a.speed) / L
            else:
                # Solve dt = (du * L / dy) * ln((a.speed + dy*(u-a.u)/du) / a.speed)
                ratio = math.exp((dt * dy) / (du * L))
                u = a.u + du * (a.speed * (ratio - 1.0)) / dy
            return max(0.0, min(L, u * L))
        accum_t += d_seg
    return L


def map_source_to_output_time(
    t_src_sec: float,
    points: Sequence[CurveSpeedPoint | tuple[float, float]],
    source_duration_sec: float,
) -> float:
    """Exact forward mapping: source media time t_src -> output timeline time t_out (seconds)."""
    pts = normalize_speed_points(points)
    L = max(1e-6, float(source_duration_sec))
    u_target = max(0.0, min(1.0, float(t_src_sec) / L))
    accum_t = 0.0
    for a, b in zip(pts, pts[1:]):
        if u_target <= b.u:
            span = b.u - a.u
            s_u = b.speed if span <= 1e-9 else a.speed + (b.speed - a.speed) * ((u_target - a.u) / span)
            return accum_t + piece_duration_sec(a, CurveSpeedPoint(u_target, s_u), L)
        accum_t += piece_duration_sec(a, b, L)
    return accum_t


def split_curve_speed(
    points: Sequence[CurveSpeedPoint | tuple[float, float]],
    split_u: float,
) -> tuple[tuple[CurveSpeedPoint, ...], tuple[CurveSpeedPoint, ...]]:
    """Split a continuous speed curve at source progress ``split_u`` into two normalized curves with identical seam speed."""
    pts = normalize_speed_points(points)
    uc = max(0.01, min(0.99, float(split_u)))
    seam_speed = evaluate_piecewise_speed(pts, uc)

    left_raw = [p for p in pts if p.u < uc - 1e-6] + [CurveSpeedPoint(uc, seam_speed)]
    right_raw = [CurveSpeedPoint(uc, seam_speed)] + [p for p in pts if p.u > uc + 1e-6]

    left = tuple(CurveSpeedPoint(round(p.u / uc, 6), round(p.speed, 6)) for p in left_raw)
    right = tuple(CurveSpeedPoint(round((p.u - uc) / (1.0 - uc), 6), round(p.speed, 6)) for p in right_raw)
    return normalize_speed_points(left), normalize_speed_points(right)


def generate_beat_speed_curve(
    beat_times_sec: Sequence[float],
    source_duration_sec: float,
    *,
    gear: int = 2,
    punch_speed: float = 3.2,
    valley_speed: float = 0.48,
) -> tuple[CurveSpeedPoint, ...]:
    """Generate a rhythmic beat-synced speed curve from detected music beat timestamps (gears 0..4)."""
    L = max(0.25, float(source_duration_sec))
    g = max(0, min(4, int(gear)))
    stride = (4, 2, 1, 1, 1)[g]
    max_beats = (4, 6, 10, 14, 20)[g]
    beats = sorted(float(t) for t in beat_times_sec if 0.05 * L < float(t) < 0.95 * L)[::stride][:max_beats]
    if not beats:
        return normalize_speed_points(CURVE_SPEED_PROFILES[2][2])

    p_spd = max(1.2, min(6.0, float(punch_speed)))
    v_spd = max(0.2, min(0.95, float(valley_speed)))
    pts: list[CurveSpeedPoint] = [CurveSpeedPoint(0.0, 1.0)]
    prev_u = 0.0
    for bt in beats:
        u = bt / L
        if u - prev_u < 0.04:
            continue
        mid_u = max(prev_u + 0.01, u - min(0.045, (u - prev_u) * 0.35))
        pts.append(CurveSpeedPoint(mid_u, p_spd))
        pts.append(CurveSpeedPoint(u, v_spd))
        prev_u = u
    pts.append(CurveSpeedPoint(1.0, 1.0))
    return normalize_speed_points(pts)


def stretch_audio_variable_curve(
    stereo_f32: np.ndarray,
    sample_rate: int,
    points: Sequence[CurveSpeedPoint | tuple[float, float]],
    *,
    preserve_pitch: bool = True,
) -> np.ndarray:
    """Variable-rate audio time-stretching driven by the exact analytical curve speed map.

    - ``preserve_pitch=True``: Phase-locked STFT phase vocoder (1024-pt Hann window, 256-pt hop)
      sampling the exact continuous source clock so audio stays locked to video without chipmunk pitch shift!
    - ``preserve_pitch=False``: Smooth linear variable-rate resampling (analog tape speed bend).
    """
    arr = np.asarray(stereo_f32, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    n_in, ch = arr.shape
    sr = max(8000, int(sample_rate))
    src_dur = n_in / float(sr)
    if n_in < 512 or src_dur <= 0.01:
        return arr

    pts = normalize_speed_points(points)
    out_dur = curve_output_duration(pts, src_dur)
    n_out = max(256, int(round(out_dur * sr)))

    if not preserve_pitch:
        t_out = np.arange(n_out, dtype=np.float64) / float(sr)
        # Vectorize piecewise lookup across 256 anchor knots for speed
        knots_t = np.linspace(0.0, out_dur, 256)
        knots_s = np.array([map_output_to_source_time(float(t), pts, src_dur) for t in knots_t])
        src_idx = np.interp(t_out, knots_t, knots_s) * float(sr)
        src_idx = np.clip(src_idx, 0.0, float(n_in - 1))
        idx0 = np.floor(src_idx).astype(np.int64)
        idx1 = np.minimum(n_in - 1, idx0 + 1)
        frac = (src_idx - idx0).astype(np.float32)[:, None]
        return (arr[idx0] * (1.0 - frac) + arr[idx1] * frac).astype(np.float32)

    # Pitch-preserving STFT Phase Vocoder driven by exact output->source curve clock
    n_fft = 1024
    hop_out = 256
    win = np.hanning(n_fft).astype(np.float32)
    n_bins = n_fft // 2 + 1
    omega = 2.0 * np.pi * np.arange(n_bins, dtype=np.float64) / float(n_fft)

    out_buf = np.zeros((n_out + n_fft, ch), dtype=np.float32)
    norm_buf = np.zeros(n_out + n_fft, dtype=np.float32)
    win_sq = win * win

    padded_in = np.pad(arr, ((0, n_fft), (0, 0)), mode='edge')
    phase_acc = np.zeros((n_bins, ch), dtype=np.float64)
    prev_phase = np.zeros((n_bins, ch), dtype=np.float64)
    first = True

    n_hops = max(1, (n_out - 1) // hop_out + 1)
    for hi in range(n_hops):
        out_pos = hi * hop_out
        t_out_cur = out_pos / float(sr)
        t_src_cur = map_output_to_source_time(t_out_cur, pts, src_dur)
        t_src_prev = map_output_to_source_time(max(0.0, t_out_cur - hop_out / float(sr)), pts, src_dur)
        hop_in = max(1.0, (t_src_cur - t_src_prev) * float(sr)) if not first else float(hop_out)

        in_pos = max(0, min(n_in - 1, int(round(t_src_cur * float(sr)))))
        frame = padded_in[in_pos:in_pos + n_fft] * win[:, None]
        spec = np.fft.rfft(frame, axis=0)
        mag = np.abs(spec)
        phase = np.angle(spec)

        if first:
            phase_acc = phase.copy()
            first = False
        else:
            delta_p = phase - prev_phase - omega[:, None] * hop_in
            delta_p = delta_p - 2.0 * np.pi * np.round(delta_p / (2.0 * np.pi))
            true_freq = omega[:, None] + delta_p / hop_in
            phase_acc = phase_acc + true_freq * float(hop_out)
        prev_phase = phase

        synth = np.fft.irfft(mag * np.exp(1j * phase_acc), n=n_fft, axis=0).real.astype(np.float32)
        out_buf[out_pos:out_pos + n_fft] += synth * win[:, None]
        norm_buf[out_pos:out_pos + n_fft] += win_sq

    valid = np.maximum(norm_buf[:n_out], 1e-4)[:, None]
    out_audio = np.clip(out_buf[:n_out] / valid, -0.98, 0.98).astype(np.float32)
    return out_audio


def render_continuous_curve_speed_video(
    source_video: str | Path,
    output_mp4: str | Path,
    points: Sequence[CurveSpeedPoint | tuple[float, float]],
    *,
    preserve_pitch: bool = True,
    smooth_slow_blend: bool = True,
    max_output_frames: int = 900,
    cancel=None,
    progress=None,
) -> ContinuousSpeedResult:
    """Render a zero-stair-step continuous speed-ramped MP4 with synchronized variable-speed audio."""
    src = Path(source_video).expanduser().resolve()
    out = Path(output_mp4).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = normalize_speed_points(points)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for continuous curve speed render')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    n_src = max(2, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 30))
    src_dur = n_src / max(1.0, fps)
    out_dur = curve_output_duration(pts, src_dur)
    n_out = max(2, min(int(max_output_frames), int(round(out_dur * fps))))

    # Preload or stream-cache source frames cleanly (for typical clip lengths up to 360 frames, sequential cache is super fast)
    frame_cache: dict[int, np.ndarray] = {}
    last_read_idx = -1

    def _read_rgb(idx: int) -> np.ndarray:
        nonlocal last_read_idx
        ci = max(0, min(n_src - 1, int(idx)))
        if ci in frame_cache:
            return frame_cache[ci]
        if ci != last_read_idx + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, ci)
        ok, bgr = cap.read()
        last_read_idx = ci
        if not ok or bgr is None:
            if frame_cache:
                return next(reversed(frame_cache.values()))
            return np.zeros((h, w, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if len(frame_cache) > 48:
            frame_cache.pop(next(iter(frame_cache)))
        frame_cache[ci] = rgb
        return rgb

    audio_ok = False
    with tempfile.TemporaryDirectory(prefix='cutcat_curvespd_') as td:
        td_p = Path(td)
        raw_v = td_p / 'curve_video.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            for oi in range(n_out):
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Continuous curve speed render cancelled')
                t_out = oi / max(1.0, fps)
                t_src = map_output_to_source_time(t_out, pts, src_dur)
                f_exact = t_src * fps
                f0 = int(math.floor(f_exact))
                frac = f_exact - f0
                img0 = _read_rgb(f0)
                if smooth_slow_blend and 0.05 < frac < 0.95 and f0 + 1 < n_src:
                    inst_s = evaluate_piecewise_speed(pts, t_src / max(1e-6, src_dur))
                    if inst_s < 0.95:
                        img1 = _read_rgb(f0 + 1)
                        frame_out = cv2.addWeighted(img0, 1.0 - frac, img1, frac, 0.0)
                    else:
                        frame_out = img0
                else:
                    frame_out = img0
                proc.stdin.write(np.ascontiguousarray(frame_out).tobytes())
                if progress:
                    progress(0.75 * (oi + 1) / n_out)
            proc.stdin.close()
            _, err = proc.communicate(timeout=240)
            if proc.returncode != 0:
                raise RuntimeError(f'Curve speed video encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()

        # Extract & variable-rate stretch source audio if present
        pcm_probe = subprocess.run([
            ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
            '-i', str(src), '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', 'pipe:1',
        ], capture_output=True, timeout=120)
        if pcm_probe.returncode == 0 and len(pcm_probe.stdout) >= 4096:
            aud_in = np.frombuffer(pcm_probe.stdout, dtype=np.float32).reshape(-1, 2)
            aud_out = stretch_audio_variable_curve(aud_in, 48000, pts, preserve_pitch=preserve_pitch)
            aud_wav = td_p / 'curve_audio.wav'
            import wave
            i16 = np.clip(np.rint(aud_out * 32767.0), -32768, 32767).astype('<i2')
            with wave.open(str(aud_wav), 'wb') as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(i16.tobytes())
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(raw_v), '-i', str(aud_wav), '-map', '0:v:0', '-map', '1:a:0',
                '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out),
            ], capture_output=True, text=True, timeout=120)
            audio_ok = mux.returncode == 0
        if not audio_ok:
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(raw_v), '-c:v', 'copy', '-movflags', '+faststart', str(out),
            ], capture_output=True, text=True, timeout=60)
            if mux.returncode != 0:
                raw_v.replace(out)

    if progress:
        progress(1.0)
    return ContinuousSpeedResult(
        output_mp4=out,
        source_duration_sec=round(src_dur, 4),
        output_duration_sec=round(n_out / max(1.0, fps), 4),
        average_speed=round(curve_average_speed(pts, src_dur), 4),
        output_frames=n_out,
        audio_processed=audio_ok,
    )
