"""Rust-Powered Multi-LOD Audio Waveform Peak Pyramid Cache, Smart Silence Detection,
and Broadcast Auto-Ducking Keyframe Generator.

Eliminates Python per-sample waveform bottlenecks on 1-2 hour long-form projects
and provides 1-click Rust VAD silence removal & automatic music ducking.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Sequence

import numpy as np

from .media import ffmpeg_binary
from .rust_core import (
    rust_compute_ducking_curve_db,
    rust_compute_waveform_peaks,
    rust_detect_silence_ranges,
)

PEAK_SAMPLE_RATE = 48000
PEAK_LOD0_SAMPLES_PER_BIN = 512  # ~10.67 ms per bin


@dataclass(frozen=True)
class WaveformPyramid:
    sample_rate: int
    samples_per_bin: int
    lod0: np.ndarray  # (N, 3) float32: [min, max, rms]
    lod1: np.ndarray  # 4x downsampled
    lod2: np.ndarray  # 16x downsampled

    def select_for_width(self, pixel_width: int) -> np.ndarray:
        pw = max(16, int(pixel_width))
        if self.lod2.shape[0] >= pw:
            return self.lod2
        if self.lod1.shape[0] >= pw:
            return self.lod1
        return self.lod0


def decode_audio_f32_stereo(media_path: str | Path, *, max_seconds: float = 7200.0) -> np.ndarray:
    """Decode media audio track into interleaved float32 stereo `(N, 2)` at 48 kHz."""
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-loglevel', 'error',
        '-i', str(media_path),
        '-t', f'{max(1.0, float(max_seconds)):.3f}',
        '-vn', '-ac', '2', '-ar', str(PEAK_SAMPLE_RATE),
        '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    n_floats = (len(proc.stdout) // 8) * 2
    if n_floats <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.frombuffer(proc.stdout[:n_floats * 4], dtype=np.float32).reshape(-1, 2).copy()


def _downsample_bins(bins: np.ndarray, factor: int) -> np.ndarray:
    if bins.shape[0] == 0:
        return bins
    n = (bins.shape[0] + factor - 1) // factor
    pad = n * factor - bins.shape[0]
    if pad > 0:
        bins = np.pad(bins, ((0, pad), (0, 0)), mode='edge')
    blk = bins.reshape(n, factor, 3)
    return np.column_stack([
        blk[:, :, 0].min(axis=1),
        blk[:, :, 1].max(axis=1),
        np.sqrt(np.mean(blk[:, :, 2] ** 2, axis=1)),
    ]).astype(np.float32)


def _peak_cache_path(media_path: Path, cache_dir: Path | None) -> Path | None:
    if cache_dir is None:
        return None
    try:
        st = media_path.stat()
        sig = hashlib.sha256(f'{media_path.resolve()}|{st.st_size}|{st.st_mtime_ns}'.encode('utf-8')).hexdigest()[:20]
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f'{sig}.ccpeak.npz'
    except OSError:
        return None


def build_waveform_pyramid_rust(
    media_path: str | Path,
    *,
    cache_dir: Path | None = None,
    pcm_override: np.ndarray | None = None,
) -> WaveformPyramid:
    """Build or load a cached Rust multi-LOD waveform peak pyramid for instant timeline rendering."""
    p = Path(media_path)
    cp = _peak_cache_path(p, cache_dir) if pcm_override is None else None
    if cp is not None and cp.is_file():
        try:
            with np.load(cp) as data:
                return WaveformPyramid(
                    sample_rate=PEAK_SAMPLE_RATE,
                    samples_per_bin=PEAK_LOD0_SAMPLES_PER_BIN,
                    lod0=np.ascontiguousarray(data['lod0'], dtype=np.float32),
                    lod1=np.ascontiguousarray(data['lod1'], dtype=np.float32),
                    lod2=np.ascontiguousarray(data['lod2'], dtype=np.float32),
                )
        except Exception:
            pass

    pcm = pcm_override if pcm_override is not None else decode_audio_f32_stereo(p)
    lod0 = rust_compute_waveform_peaks(pcm, channels=2, samples_per_bin=PEAK_LOD0_SAMPLES_PER_BIN)
    lod1 = _downsample_bins(lod0, 4)
    lod2 = _downsample_bins(lod1, 4)
    if cp is not None and lod0.shape[0] > 0:
        try:
            np.savez_compressed(cp, lod0=lod0, lod1=lod1, lod2=lod2)
        except OSError:
            pass
    return WaveformPyramid(
        sample_rate=PEAK_SAMPLE_RATE,
        samples_per_bin=PEAK_LOD0_SAMPLES_PER_BIN,
        lod0=lod0,
        lod1=lod1,
        lod2=lod2,
    )


def detect_clip_silences_rust(
    media_path: str | Path,
    *,
    in_sec: float = 0.0,
    dur_sec: float | None = None,
    threshold_db: float = -34.0,
    min_silence_sec: float = 0.35,
    pad_sec: float = 0.06,
    pcm_override: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Return local clip-relative `(start_sec, end_sec)` silent spans using native Rust VAD."""
    pcm = pcm_override if pcm_override is not None else decode_audio_f32_stereo(media_path)
    if pcm.shape[0] == 0:
        return []
    i0 = max(0, int(round(max(0.0, float(in_sec)) * PEAK_SAMPLE_RATE)))
    i1 = pcm.shape[0] if dur_sec is None else min(pcm.shape[0], i0 + int(round(max(0.05, float(dur_sec)) * PEAK_SAMPLE_RATE)))
    if i1 <= i0:
        return []
    return rust_detect_silence_ranges(
        pcm[i0:i1],
        channels=2,
        sample_rate=PEAK_SAMPLE_RATE,
        threshold_db=threshold_db,
        min_silence_sec=min_silence_sec,
        pad_sec=pad_sec,
    )


def compute_auto_ducking_keyframes_rust(
    dialogue_pcm: np.ndarray,
    *,
    fps: float = 30.0,
    speech_thresh_db: float = -30.0,
    duck_db: float = -12.0,
    attack_sec: float = 0.12,
    release_sec: float = 0.35,
    min_db_delta: float = 1.2,
) -> list[tuple[int, float]]:
    """Convert Rust smooth auto-ducking curve into compact `(local_frame, gain_db)` keyframes."""
    step_hz = 20.0
    curve = rust_compute_ducking_curve_db(
        dialogue_pcm,
        channels=2 if dialogue_pcm.ndim == 2 and dialogue_pcm.shape[1] >= 2 else 1,
        sample_rate=PEAK_SAMPLE_RATE,
        speech_thresh_db=speech_thresh_db,
        duck_db=duck_db,
        attack_sec=attack_sec,
        release_sec=release_sec,
        step_hz=step_hz,
    )
    if curve.size == 0:
        return []
    keyframes: list[tuple[int, float]] = [(0, round(float(curve[0]), 2))]
    last_db = float(curve[0])
    last_f = 0
    for idx in range(1, curve.size):
        val = float(curve[idx])
        frame = int(round((idx / step_hz) * max(1.0, float(fps))))
        if frame > last_f and (abs(val - last_db) >= min_db_delta or idx == curve.size - 1):
            keyframes.append((frame, round(val, 2)))
            last_db = val
            last_f = frame
    return keyframes
