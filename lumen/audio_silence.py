"""Offline silence detection (auto-cut dead air) and EBU R128 loudness measurement.

Uses FFmpeg to decode clip audio to 16 kHz mono float32 PCM for fast RMS speech
activity detection, and FFmpeg's `ebur128` filter for accurate integrated LUFS
measurement (YouTube / Bilibili -14 LUFS loudness normalization).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import re
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary
from .audio_beat import _decode_mono_pcm, SAMPLE_RATE

_LUFS_RE = re.compile(r'I:\s*(-?\d+(?:\.\d+)?)\s*LUFS')


@dataclass(frozen=True)
class SilenceAnalysisResult:
    keep_spans: tuple[tuple[int, int], ...]
    removed_frames: int
    original_frames: int


def detect_active_spans_from_pcm(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    threshold_db: float = -34.0,
    min_silence_sec: float = 0.45,
    padding_sec: float = 0.08,
    min_keep_sec: float = 0.15,
) -> list[tuple[float, float]]:
    """Return list of (start_sec, end_sec) non-silent active audio intervals."""
    if samples.size == 0:
        return []
    total_sec = samples.size / float(sample_rate)
    win = max(160, int(round(0.02 * sample_rate)))  # 20 ms frames
    n_frames = samples.size // win
    if n_frames == 0:
        return [(0.0, total_sec)]

    trimmed = samples[:n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    active = db >= float(threshold_db)

    if not np.any(active):
        return []
    if np.all(active):
        return [(0.0, total_sec)]

    frame_sec = win / float(sample_rate)
    # Extract raw active intervals
    raw: list[list[float]] = []
    in_seg = False
    seg_start = 0.0
    for idx, is_on in enumerate(active):
        t = idx * frame_sec
        if is_on and not in_seg:
            seg_start = t
            in_seg = True
        elif not is_on and in_seg:
            raw.append([seg_start, t])
            in_seg = False
    if in_seg:
        raw.append([seg_start, total_sec])

    # Apply padding around each active segment and merge gaps shorter than min_silence_sec.
    padded: list[list[float]] = []
    for s, e in raw:
        ps = max(0.0, s - padding_sec)
        pe = min(total_sec, e + padding_sec)
        if padded and (ps - padded[-1][1]) < max(0.0, min_silence_sec - 2.0 * padding_sec):
            padded[-1][1] = max(padded[-1][1], pe)
        else:
            padded.append([ps, pe])

    return [(s, e) for s, e in padded if (e - s) >= min_keep_sec]


def analyze_clip_silence(
    project,
    clip,
    *,
    threshold_db: float = -34.0,
    min_silence_sec: float = 0.45,
    padding_sec: float = 0.08,
    timeout: float = 30.0,
    cancel=None,
) -> SilenceAnalysisResult:
    """Analyze a clip's audio and return timeline frame spans (start, end) to KEEP."""
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None or not media.has_audio:
        raise ValueError('Selected clip has no audio stream for silence detection.')
    fps = float(project.fps)
    source_in_sec = float(Fraction(clip.source_in)) / fps
    source_out_sec = float(Fraction(clip.source_out)) / fps
    source_dur = max(0.0, source_out_sec - source_in_sec)
    if source_dur <= 0.2:
        return SilenceAnalysisResult(((clip.start, clip.end),), 0, clip.duration)

    pcm = _decode_mono_pcm(media.path, source_in_sec, source_dur, timeout=timeout, cancel=cancel)
    spans_sec = detect_active_spans_from_pcm(
        pcm, SAMPLE_RATE,
        threshold_db=threshold_db,
        min_silence_sec=min_silence_sec,
        padding_sec=padding_sec,
    )
    speed = float(Fraction(clip.speed)) if hasattr(clip, 'speed') else 1.0
    if speed <= 0:
        speed = 1.0

    keep: list[tuple[int, int]] = []
    for s_sec, e_sec in spans_sec:
        sf = clip.start + int(math.floor((s_sec / speed) * fps))
        ef = clip.start + int(math.ceil((e_sec / speed) * fps))
        sf = max(clip.start, min(clip.end - 1, sf))
        ef = max(sf + 1, min(clip.end, ef))
        if keep and sf <= keep[-1][1]:
            keep[-1] = (keep[-1][0], max(keep[-1][1], ef))
        else:
            keep.append((sf, ef))

    kept_frames = sum(e - s for s, e in keep)
    removed = max(0, clip.duration - kept_frames)
    return SilenceAnalysisResult(tuple(keep), removed, clip.duration)


def measure_clip_integrated_lufs(project, clip, *, timeout: float = 30.0, cancel=None) -> float:
    """Measure integrated EBU R128 loudness (LUFS) of the clip's source window."""
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None or not media.has_audio:
        raise ValueError('Selected clip has no audio stream for loudness measurement.')
    source_in_sec = Fraction(clip.source_in) / project.fps
    source_dur = (Fraction(clip.source_out) - Fraction(clip.source_in)) / project.fps

    cmd = [
        ffmpeg_binary(), '-nostdin', '-v', 'info',
        '-ss', f'{max(0.0, float(source_in_sec)):.6f}',
        '-t', f'{float(source_dur):.6f}',
        '-i', str(media.path),
        '-vn', '-af', 'ebur128=framelog=quiet',
        '-f', 'null', '-',
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.wait()
        raise RuntimeError('Loudness measurement timed out.') from exc
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Loudness measurement cancelled.')
    text = stderr.decode('utf-8', errors='replace')
    matches = _LUFS_RE.findall(text)
    if proc.returncode != 0 or not matches:
        raise RuntimeError('Could not measure integrated LUFS for this clip.')
    lufs = float(matches[-1])
    if not math.isfinite(lufs):
        raise RuntimeError('Could not measure integrated LUFS for this clip.')
    if lufs <= -70.0:
        # One full 400 ms block is required for an integrated measurement.
        # Reaching the absolute gate does not establish that the PCM is silent.
        if source_dur < Fraction(2, 5):
            raise RuntimeError('Clip is too short for integrated loudness. Use at least 400 ms of audio or adjust gain manually.')
        raise RuntimeError('No measurable integrated loudness. Audio may be silent or below the measurement threshold.')
    return lufs
