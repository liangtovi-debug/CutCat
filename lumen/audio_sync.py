"""Offline Audio Waveform Auto-Sync via FFT Normalized Cross-Correlation.

Aligns external recorder audio (e.g. lavalier/shotgun WAV) against camera
scratch audio (or any two audio-bearing clips) with sub-frame precision and
applies the shift atomically inside a single Editor Undo transaction.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class AudioSyncResult:
    reference_clip_id: str
    target_clip_id: str
    offset_seconds: float
    offset_frames: int
    confidence: float  # 0.0 .. 1.0 peak correlation strength


def _decode_mono_envelope(media_path: str | Path, *, sample_rate: int = 8000, max_seconds: float = 90.0) -> np.ndarray:
    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe',
        '-i', str(media_path),
        '-vn', '-sn', '-dn',
        '-t', f'{max_seconds:.2f}',
        '-ac', '1', '-ar', str(sample_rate),
        '-f', 'f32le', 'pipe:1',
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=30)
    if res.returncode != 0 or not res.stdout:
        raise ValueError('Could not decode audio stream for waveform synchronization')
    sig = np.frombuffer(res.stdout, dtype=np.float32)
    if sig.size < 256:
        raise ValueError('Audio clip is too short for waveform synchronization')
    return sig


def compute_audio_sync_offset(
    ref_path: str | Path,
    target_path: str | Path,
    *,
    fps: float = 30.0,
    sample_rate: int = 8000,
    max_seconds: float = 90.0,
) -> tuple[float, int, float]:
    """Return ``(offset_seconds, offset_frames, confidence)`` to shift ``target`` so it aligns with ``ref``.

    Positive ``offset_seconds`` means ``target`` starts AFTER ``ref`` (move ``target.start``
    to ``ref.start + offset_frames``).
    """
    a = _decode_mono_envelope(ref_path, sample_rate=sample_rate, max_seconds=max_seconds)
    b = _decode_mono_envelope(target_path, sample_rate=sample_rate, max_seconds=max_seconds)
    a = a - float(a.mean())
    b = b - float(b.mean())
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-6 or norm_b < 1e-6:
        raise ValueError('One of the clips is completely silent; cannot sync by audio waveform')

    # FFT-based cross-correlation: lag > 0 means b aligns starting at sample `lag` inside a
    n_total = int(a.size + b.size - 1)
    n_fft = 1 << (n_total - 1).bit_length()
    fa = np.fft.rfft(a, n=n_fft)
    fb = np.fft.rfft(b, n=n_fft)
    corr = np.fft.irfft(fa * np.conj(fb), n=n_fft)
    # Reorder so negative lags sit at the end and positive lags at index 0..len(a)-1
    max_pos = min(a.size - 1, int(max_seconds * sample_rate))
    max_neg = min(b.size - 1, int(max_seconds * sample_rate))
    pos_slice = corr[:max_pos + 1]
    neg_slice = corr[n_fft - max_neg:]
    combined = np.concatenate([neg_slice, pos_slice])
    abs_comb = np.abs(combined)
    best_idx = int(np.argmax(abs_comb))
    lag_samples = best_idx - max_neg

    # Confidence: peak-to-RMS ratio mapped smoothly into [0, 1]
    peak = float(abs_comb[best_idx])
    rms = float(np.sqrt(np.mean(combined * combined)) + 1e-9)
    snr = peak / rms
    confidence = max(0.0, min(1.0, (snr - 2.0) / 14.0))

    offset_sec = float(lag_samples) / float(sample_rate)
    offset_frames = int(round(offset_sec * float(fps)))
    return offset_sec, offset_frames, confidence


def align_clips_by_audio_waveform(editor, reference_clip_id: str, target_clip_id: str) -> AudioSyncResult:
    """Align ``target_clip_id`` to ``reference_clip_id`` using audio waveform correlation (1 Undo)."""
    ref = editor._clip(reference_clip_id)
    tgt = editor._clip(target_clip_id)
    if ref.id == tgt.id:
        raise ValueError('Select two different clips to sync by audio waveform')
    if ref.track == tgt.track:
        raise ValueError('Place the two clips on separate tracks before waveform syncing')
    media_map = {m.id: m for m in editor.project.media}
    ref_m = media_map.get(ref.media_id)
    tgt_m = media_map.get(tgt.media_id)
    if ref_m is None or tgt_m is None or not ref_m.has_audio or not tgt_m.has_audio:
        raise ValueError('Both clips must have audible audio streams for waveform sync')

    fps = float(editor.project.fps)
    offset_sec, offset_frames, conf = compute_audio_sync_offset(ref_m.path, tgt_m.path, fps=fps)
    # Account for clip source_in differences!
    ref_src_in = int(round(float(ref.source_in)))
    tgt_src_in = int(round(float(tgt.source_in)))
    desired_start = ref.start + (offset_frames - ref_src_in + tgt_src_in)
    if desired_start < 0:
        shift_both = -desired_start
        desired_start = 0
    else:
        shift_both = 0

    def change():
        editor.guard_track_editable(tgt.track)
        if shift_both:
            editor.guard_track_editable(ref.track)
            editor._clip(ref.id).start += shift_both
        editor._clip(tgt.id).start = int(desired_start)
        return editor._clip(tgt.id)

    editor._commit(change)
    return AudioSyncResult(
        reference_clip_id=ref.id,
        target_clip_id=tgt.id,
        offset_seconds=offset_sec,
        offset_frames=offset_frames,
        confidence=conf,
    )
