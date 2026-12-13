"""Offline audio onset & beat detection for automatic timeline beat markers.

Decodes the clip's source audio window via FFmpeg to 16 kHz mono float32 PCM,
computes bass/percussion-weighted log-spectral flux with numpy FFT, estimates
tempo (BPM) via onset-envelope autocorrelation, and returns musically spaced
project-frame beat positions.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary

BEAT_MARKER_TAG = 'auto-beat'
SAMPLE_RATE = 16000
WINDOW_SIZE = 1024
HOP_SIZE = 256


@dataclass(frozen=True)
class BeatDetectionResult:
    bpm: float
    beat_frames: tuple[int, ...]
    beat_seconds: tuple[float, ...]


def _decode_mono_pcm(path: str, start_seconds: float, duration_seconds: float,
                     *, timeout: float = 30.0, cancel=None, local_only=False, source_filters=()) -> np.ndarray:
    if duration_seconds <= 0.05:
        return np.zeros(0, dtype=np.float32)
    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin',
        '-ss', f'{max(0.0, start_seconds):.6f}',
        '-t', f'{duration_seconds:.6f}',
        '-i', str(path),
        '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
        '-f', 'f32le', 'pipe:1',
    ]
    if source_filters:
        # Time-aligned analysis starts at the visual origin. Do not seek the
        # demuxer or cap the input before applying the source-offset filters.
        cmd = [
            ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(path),
            '-af', ','.join(source_filters), '-t', f'{duration_seconds:.6f}',
            '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
            '-f', 'f32le', 'pipe:1',
        ]
    if local_only:
        cmd[4:4] = ['-protocol_whitelist', 'file,pipe']
        cmd[cmd.index('-vn'):cmd.index('-vn')] = ['-map', '0:a:0']
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.wait()
        raise RuntimeError('Beat detection timed out while decoding audio.') from exc
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Beat detection cancelled.')
    if proc.returncode != 0:
        msg = stderr.decode('utf-8', errors='replace').strip()
        raise RuntimeError(f'Audio decode failed for beat detection: {msg or proc.returncode}')
    if not stdout:
        return np.zeros(0, dtype=np.float32)
    usable = (len(stdout) // 4) * 4
    return np.frombuffer(stdout[:usable], dtype='<f4').copy()


def detect_beats_from_pcm(samples: np.ndarray, sample_rate: int = SAMPLE_RATE,
                          *, sensitivity: float = 1.0,
                          min_bpm: float = 65.0, max_bpm: float = 180.0) -> tuple[float, list[float]]:
    """Return (estimated_bpm, beat_timestamps_in_seconds) from mono float32 PCM."""
    if samples.size < WINDOW_SIZE * 2:
        return 0.0, []
    peak_amp = float(np.max(np.abs(samples)))
    if not math.isfinite(peak_amp) or peak_amp < 1e-4:
        return 0.0, []
    audio = samples.astype(np.float32) / peak_amp

    num_frames = 1 + (audio.size - WINDOW_SIZE) // HOP_SIZE
    if num_frames < 8:
        return 0.0, []

    # Frame the signal with a Hann window using stride tricks (zero-copy view).
    stride = audio.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        audio, shape=(num_frames, WINDOW_SIZE), strides=(HOP_SIZE * stride, stride)
    )
    window = np.hanning(WINDOW_SIZE).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1))

    # Emphasize rhythmic frequencies (40 Hz - 4000 Hz) with extra weight on bass kick (40-250 Hz).
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / sample_rate)
    weights = np.where((freqs >= 40.0) & (freqs <= 4000.0), 1.0, 0.15).astype(np.float32)
    weights = np.where((freqs >= 40.0) & (freqs <= 250.0), 1.8, weights).astype(np.float32)

    log_spec = np.log1p(spec * 10.0) * weights[None, :]
    diff = np.maximum(0.0, np.diff(log_spec, axis=0))
    flux = np.mean(diff, axis=1)
    if flux.size < 4 or float(np.max(flux)) <= 1e-6:
        return 0.0, []

    hop_sec = HOP_SIZE / float(sample_rate)

    # Estimate tempo (BPM) via normalized autocorrelation of centered flux.
    centered = flux - float(np.mean(flux))
    acf = np.correlate(centered, centered, mode='full')[flux.size - 1:]
    min_lag = max(1, int(round((60.0 / max_bpm) / hop_sec)))
    max_lag = min(acf.size - 1, int(round((60.0 / min_bpm) / hop_sec)))
    bpm = 120.0
    if max_lag > min_lag:
        window_acf = acf[min_lag:max_lag + 1]
        best_idx = int(np.argmax(window_acf))
        if window_acf[best_idx] > 0:
            best_lag = min_lag + best_idx
            bpm = 60.0 / (best_lag * hop_sec)

    # Adaptive local threshold using a ~0.45 s sliding window.
    win_half = max(3, int(round(0.22 / hop_sec)))
    padded = np.pad(flux, win_half, mode='reflect')
    csum = np.cumsum(np.insert(padded, 0, 0.0))
    csum2 = np.cumsum(np.insert(padded * padded, 0, 0.0))
    win_len = 2 * win_half + 1
    local_mean = (csum[win_len:] - csum[:-win_len]) / win_len
    local_var = np.maximum(0.0, (csum2[win_len:] - csum2[:-win_len]) / win_len - local_mean * local_mean)
    local_std = np.sqrt(local_var)

    # Higher sensitivity -> lower threshold multiplier.
    sens = max(0.3, min(2.0, float(sensitivity)))
    thresh = local_mean + (1.15 / sens) * local_std + 0.02 * float(np.max(flux))

    # Minimum spacing derived from estimated tempo (at least half a beat, >= 0.22 s).
    min_spacing_sec = max(0.22, min(0.55, (60.0 / max(bpm, 60.0)) * 0.58))
    min_spacing_hops = max(2, int(round(min_spacing_sec / hop_sec)))

    beats: list[float] = []
    last_hop = -min_spacing_hops
    for i in range(1, flux.size - 1):
        val = flux[i]
        if val >= thresh[i] and val >= flux[i - 1] and val >= flux[i + 1]:
            if i - last_hop >= min_spacing_hops:
                beats.append((i + 1) * hop_sec)
                last_hop = i
            elif beats and val > flux[last_hop]:
                # Replace immediately preceding weaker peak inside refractory window.
                beats[-1] = (i + 1) * hop_sec
                last_hop = i

    return round(bpm, 1), beats


def detect_clip_beats(project, clip, *, sensitivity: float = 1.0,
                      max_beats: int = 500, timeout: float = 30.0,
                      cancel=None) -> BeatDetectionResult:
    """Return timeline frames and matching unrounded clip-local seconds."""
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None or not media.has_audio:
        raise ValueError('Selected clip has no audio stream for beat detection.')
    fps = float(project.fps)
    source_in_sec = float(Fraction(clip.source_in)) / fps
    source_out_sec = float(Fraction(clip.source_out)) / fps
    source_dur = max(0.0, source_out_sec - source_in_sec)
    if source_dur <= 0.1:
        return BeatDetectionResult(0.0, (), ())

    speed = float(Fraction(clip.speed))
    if media.audio_offset:
        # Demuxer seeking follows file timestamps, not the selected audio
        # stream's origin. Analyze the same aligned clip-local PCM window as
        # the mixer when audio and picture start at different times.
        from .audio_timing import compile_audio_timing
        timing = compile_audio_timing(clip, project.fps, media.audio_offset, pad_tail=False)
        if timing.silent:
            return BeatDetectionResult(0.0, (), ())
        pcm = _decode_mono_pcm(media.path, 0, clip.duration / fps, timeout=timeout,
                               cancel=cancel, local_only=True, source_filters=timing.filters)
        # The graph already applies speed, including to leading silence.
        speed = 1.0
    else:
        pcm = _decode_mono_pcm(media.path, source_in_sec, source_dur,
                               timeout=timeout, cancel=cancel)
    bpm, beat_secs = detect_beats_from_pcm(pcm, SAMPLE_RATE, sensitivity=sensitivity)

    frames: list[int] = []
    kept_seconds: list[float] = []
    seen: set[int] = set()
    clip_end = clip.start + clip.duration
    for sec in beat_secs:
        timeline_sec = sec / speed
        frame = clip.start + int(round(timeline_sec * fps))
        if clip.start <= frame < clip_end and frame not in seen:
            seen.add(frame)
            frames.append(frame)
            kept_seconds.append(timeline_sec)
            if len(frames) >= max_beats:
                break
    return BeatDetectionResult(bpm, tuple(frames), tuple(kept_seconds))
