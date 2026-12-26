"""Beat-Aware Smart Music Remix / Auto-Retime Engine.

Automatically shortens or extends any audio track to match an exact target
duration (e.g., trim a 3:30 song cleanly to 0:45 or extend a 0:25 loop to 1:30)
by preserving the musical intro + outro and splicing bar-aligned body segments
with equal-power sinusoidal crossfades. 100% offline pure NumPy + FFmpeg.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


SAMPLE_RATE = 48000


@dataclass(frozen=True)
class MusicRemixSummary:
    output_path: Path
    original_seconds: float
    target_seconds: float
    actual_seconds: float
    estimated_bpm: float
    splice_count: int


def _decode_stereo_f32(path: str | Path) -> np.ndarray:
    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe',
        '-i', str(path),
        '-vn', '-sn', '-dn',
        '-ac', '2', '-ar', str(SAMPLE_RATE),
        '-f', 'f32le', 'pipe:1',
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=60)
    if res.returncode != 0 or not res.stdout:
        raise ValueError('Could not decode audio file for music remix')
    raw = np.frombuffer(res.stdout, dtype=np.float32)
    n = (raw.size // 2) * 2
    if n < SAMPLE_RATE // 2:
        raise ValueError('Audio track is too short for music remix')
    return raw[:n].reshape(-1, 2).copy()


def _estimate_beat_period_samples(stereo: np.ndarray) -> tuple[int, float]:
    """Estimate dominant beat period via onset-envelope autocorrelation (65–180 BPM)."""
    mono = stereo.mean(axis=1)
    hop = 480  # 10ms frames
    n_frames = mono.size // hop
    if n_frames < 40:
        return SAMPLE_RATE // 2, 120.0
    energy = np.sqrt(np.mean(mono[:n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    onset = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
    onset -= onset.mean()
    # Autocorrelate lags corresponding to 65..180 BPM -> 0.33s .. 0.92s -> 33..92 frames
    ac = np.correlate(onset, onset, mode='full')[onset.size - 1:]
    lo = max(1, int(round(60.0 / 180.0 * 100.0)))
    hi = min(ac.size - 1, int(round(60.0 / 65.0 * 100.0)))
    if hi <= lo:
        return SAMPLE_RATE // 2, 120.0
    best_lag = lo + int(np.argmax(ac[lo:hi + 1]))
    beat_sec = best_lag / 100.0
    bpm = 60.0 / max(0.2, beat_sec)
    return int(round(beat_sec * SAMPLE_RATE)), float(round(bpm, 1))


def _equal_power_crossfade(a: np.ndarray, b: np.ndarray, xf: int) -> np.ndarray:
    xf = max(1, min(xf, a.shape[0] // 2, b.shape[0] // 2))
    t = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)[:, None]
    fade_out = np.cos(t)
    fade_in = np.sin(t)
    blended = a[-xf:] * fade_out + b[:xf] * fade_in
    return np.vstack([a[:-xf], blended, b[xf:]])


def _write_wav_pcm16(path: Path, stereo_f32: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo_f32, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return path


def remix_music_to_duration(
    source_audio: str | Path,
    output_wav: str | Path,
    target_seconds: float,
    *,
    crossfade_ms: int = 180,
) -> MusicRemixSummary:
    """Retime ``source_audio`` seamlessly to ``target_seconds`` preserving intro & ending cadence."""
    target_seconds = float(target_seconds)
    if not 1.0 <= target_seconds <= 1800.0:
        raise ValueError('Target remix duration must be between 1 and 1800 seconds')

    audio = _decode_stereo_f32(source_audio)
    orig_n = audio.shape[0]
    orig_sec = orig_n / SAMPLE_RATE
    target_n = int(round(target_seconds * SAMPLE_RATE))
    beat_n, bpm = _estimate_beat_period_samples(audio)
    bar_n = max(SAMPLE_RATE // 2, beat_n * 4)
    xf_n = max(480, min(int(SAMPLE_RATE * crossfade_ms / 1000.0), bar_n // 3))

    splices = 0
    if abs(orig_n - target_n) <= SAMPLE_RATE // 5:
        out = audio[:target_n]
        if out.shape[0] < target_n:
            out = np.vstack([out, np.zeros((target_n - out.shape[0], 2), dtype=np.float32)])
    elif target_n < orig_n:
        # Shorten: keep intro + musical ending tail, crossfading cleanly on a beat-aligned splice
        outro_len = min(target_n // 2, max(bar_n, int(SAMPLE_RATE * 2.5)))
        intro_len = max(xf_n * 2, target_n - outro_len + xf_n)
        intro_len = min(intro_len, orig_n - outro_len)
        head = audio[:intro_len]
        tail = audio[orig_n - outro_len:]
        out = _equal_power_crossfade(head, tail, xf_n)
        splices = 1
    else:
        # Extend: keep intro, repeat a smooth bar-aligned middle loop as needed, finish with natural outro
        intro_end = min(orig_n // 2, max(bar_n, orig_n // 4))
        outro_start = max(intro_end + xf_n * 2, orig_n - max(bar_n, orig_n // 4))
        loop_seg = audio[intro_end:outro_start]
        if loop_seg.shape[0] < xf_n * 3:
            loop_seg = audio
        # Snap loop length to integer number of beats for tight groove
        if loop_seg.shape[0] > beat_n * 2:
            snapped = (loop_seg.shape[0] // beat_n) * beat_n
            if snapped >= xf_n * 3:
                loop_seg = loop_seg[:snapped]
        outro = audio[outro_start:]
        out = audio[:outro_start]
        while out.shape[0] + outro.shape[0] - xf_n < target_n:
            out = _equal_power_crossfade(out, loop_seg, xf_n)
            splices += 1
            if splices > 120:
                break
        # Trim body so body + outro lands exactly on target_n
        keep_body = max(xf_n * 2, target_n - outro.shape[0] + xf_n)
        out = _equal_power_crossfade(out[:keep_body], outro, xf_n)
        splices += 1

    # Final exact sample length + gentle 25ms tail fade-out to avoid click
    if out.shape[0] > target_n:
        out = out[:target_n]
    elif out.shape[0] < target_n:
        out = np.vstack([out, np.zeros((target_n - out.shape[0], 2), dtype=np.float32)])
    tail_f = min(int(SAMPLE_RATE * 0.04), out.shape[0] // 4)
    if tail_f > 1:
        out[-tail_f:] *= np.linspace(1.0, 0.0, tail_f, dtype=np.float32)[:, None]

    dest = _write_wav_pcm16(Path(output_wav), out)
    return MusicRemixSummary(
        output_path=dest,
        original_seconds=orig_sec,
        target_seconds=target_seconds,
        actual_seconds=out.shape[0] / SAMPLE_RATE,
        estimated_bpm=bpm,
        splice_count=splices,
    )
