"""Creative Audio Transitions & Spatial Modulation: Vinyl Tape-Stop Brake, Spin-Up Rise & 3D Auto-Pan Orbit."""
from __future__ import annotations

import math
from pathlib import Path
import wave

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


def _decode_stereo_f32(source_media: str | Path, *, sr: int = 48000, max_sec: float = 30.0) -> np.ndarray:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-t', f'{max(0.5, float(max_sec)):.3f}',
        '-i', str(source_media), '-vn', '-ac', '2', '-ar', str(sr), '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or len(proc.stdout) < 64:
        raise ValueError('Could not decode audio stream for creative audio FX.')
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    n = arr.size // 2
    return arr[:n * 2].reshape(n, 2).copy()


def _write_stereo_wav(stereo_f32: np.ndarray, output_wav: str | Path, sr: int = 48000) -> Path:
    out = Path(output_wav).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo_f32, -0.99, 0.99)
    pcm = np.round(clipped * 32767.0).astype(np.int16).reshape(-1)
    with wave.open(str(out), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out


def render_vinyl_tape_stop_wav(
    source_media: str | Path,
    output_wav: str | Path,
    *,
    brake_sec: float = 1.2,
    mode: str = 'brake',   # 'brake' (slow down to halt) | 'spin_up' (accelerate to normal speed)
    curve: float = 1.8,
) -> Path:
    """Apply authentic turntable vinyl tape-stop brake or spin-up pitch-speed ramp and export 48 kHz WAV."""
    sr = 48000
    stereo = _decode_stereo_f32(source_media, sr=sr, max_sec=20.0)
    n_src = stereo.shape[0]
    dur_n = max(4800, min(n_src, int(round(max(0.25, min(6.0, float(brake_sec))) * sr))))
    u = np.linspace(0.0, 1.0, dur_n, dtype=np.float64)
    p = max(1.0, min(3.5, float(curve)))

    if mode == 'spin_up':
        # Speed ramps smoothly from 0.08 -> 1.0 over the opening segment
        speed_curve = 0.08 + 0.92 * (u ** (1.0 / p))
        read_pos = np.cumsum(speed_curve)
        read_pos = np.clip(read_pos, 0.0, max(1.0, n_src - 2.0))
        seg = np.column_stack([
            np.interp(read_pos, np.arange(n_src), stereo[:, 0]),
            np.interp(read_pos, np.arange(n_src), stereo[:, 1]),
        ]).astype(np.float32)
        fade_in = np.linspace(0.0, 1.0, min(dur_n, 2400), dtype=np.float32)[:, None]
        seg[:len(fade_in)] *= fade_in
        tail_start = min(n_src, int(math.ceil(float(read_pos[-1]))))
        out = np.vstack([seg, stereo[tail_start:]]) if tail_start < n_src else seg
    else:
        # Normal playback up to brake start, then smooth exponential deceleration to stop
        start_idx = max(0, n_src - dur_n)
        speed_curve = np.maximum(0.02, (1.0 - u) ** p)
        read_pos = start_idx + np.cumsum(speed_curve)
        read_pos = np.clip(read_pos, 0.0, max(1.0, n_src - 2.0))
        seg = np.column_stack([
            np.interp(read_pos, np.arange(n_src), stereo[:, 0]),
            np.interp(read_pos, np.arange(n_src), stereo[:, 1]),
        ]).astype(np.float32)
        # Gentle power-off fade on final 15% of brake
        tail_f = max(256, int(dur_n * 0.18))
        seg[-tail_f:] *= np.linspace(1.0, 0.0, tail_f, dtype=np.float32)[:, None]
        out = np.vstack([stereo[:start_idx], seg]) if start_idx > 0 else seg

    return _write_stereo_wav(out, output_wav, sr=sr)


def render_binaural_autopan_wav(
    source_media: str | Path,
    output_wav: str | Path,
    *,
    orbit_hz: float = 0.35,
    depth: float = 0.85,
) -> Path:
    """Apply smooth 3D Auto-Pan / Binaural Doppler Orbit modulation via FFmpeg ``apulsator``."""
    src = Path(source_media).expanduser()
    if not src.is_file():
        raise ValueError('Source audio/video file not found.')
    hz = max(0.05, min(6.0, float(orbit_hz)))
    amt = max(0.1, min(1.0, float(depth)))
    out = Path(output_wav).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    af = f'aformat=channel_layouts=stereo,apulsator=mode=sine:hz={hz:.3f}:amount={amt:.3f}:width=1.2'
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', '-i', str(src), '-vn',
        '-af', af, '-c:a', 'pcm_s24le', '-ar', '48000', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'3D Auto-Pan render failed: {res.stderr[:220]}')
    return out
