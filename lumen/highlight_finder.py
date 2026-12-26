"""AI Highlight & Viral Shorts Finder (Offline Audio Peak + Visual Action Motion Scoring)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


@dataclass(frozen=True)
class HighlightSegment:
    start_sec: float
    end_sec: float
    score: float         # 0..100 overall virality / hook score
    audio_energy: float  # 0..1 normalized peak audio energy
    motion_energy: float # 0..1 normalized visual action intensity
    reason: str


def _extract_audio_energy_curve(video_path: Path, bins: int, duration_sec: float) -> np.ndarray:
    """Compute per-bin normalized audio RMS energy curve via FFmpeg 8 kHz mono PCM."""
    if bins <= 0 or duration_sec <= 0 or not ffmpeg_available():
        return np.zeros(max(1, bins), dtype=np.float32)
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-i', str(video_path), '-vn', '-ac', '1', '-ar', '8000', '-f', 'f32le', 'pipe:1',
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0 or len(proc.stdout) < 64:
            return np.zeros(bins, dtype=np.float32)
        samples = np.frombuffer(proc.stdout, dtype=np.float32)
        if samples.size == 0:
            return np.zeros(bins, dtype=np.float32)
        edges = np.linspace(0, samples.size, bins + 1, dtype=np.int64)
        rms = np.zeros(bins, dtype=np.float32)
        for i in range(bins):
            seg = samples[edges[i]:edges[i + 1]]
            if seg.size > 0:
                rms[i] = float(np.sqrt(np.mean(seg * seg)))
        peak = float(np.max(rms))
        return rms / peak if peak > 1e-6 else rms
    except Exception:
        return np.zeros(bins, dtype=np.float32)


def _extract_motion_curve(video_path: Path, sample_fps: float = 2.0, max_samples: int = 360) -> tuple[np.ndarray, float]:
    """Compute visual frame-difference action curve across the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError('Could not open video for highlight analysis.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
    if duration <= 0:
        cap.release()
        raise ValueError('Video duration could not be determined.')

    step_sec = max(1.0 / max(0.5, sample_fps), duration / max(8, max_samples))
    n_steps = max(4, min(max_samples, int(round(duration / step_sec))))
    motion = np.zeros(n_steps, dtype=np.float32)
    prev_gray = None
    try:
        for i in range(n_steps):
            t_sec = min(duration - 0.02, i * step_sec)
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec * 1000.0))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            if prev_gray is not None:
                diff = float(np.mean(np.abs(gray - prev_gray)))
                # Penalize pure-black cuts while rewarding active scenes
                brightness = float(np.mean(gray))
                motion[i] = diff * (1.0 if brightness > 0.08 else 0.2)
            prev_gray = gray
    finally:
        cap.release()
    peak = float(np.max(motion))
    if peak > 1e-6:
        motion = motion / peak
    return motion, duration


def analyze_video_highlights(
    video_path: str | Path,
    *,
    target_clip_sec: float = 15.0,
    top_k: int = 5,
    sample_fps: float = 2.0,
) -> list[HighlightSegment]:
    """Identify top non-overlapping high-engagement highlight moments offline."""
    src = Path(video_path).expanduser()
    if not src.is_file():
        raise ValueError('Video file not found for highlight analysis.')

    motion, duration = _extract_motion_curve(src, sample_fps=sample_fps)
    bins = len(motion)
    audio = _extract_audio_energy_curve(src, bins, duration)
    has_audio = bool(np.max(audio) > 1e-4)

    combined = (0.52 * audio + 0.48 * motion) if has_audio else motion
    bin_sec = duration / max(1, bins)
    win_sec = min(max(1.5, float(target_clip_sec)), duration)
    win_bins = max(1, min(bins, int(round(win_sec / max(1e-4, bin_sec)))))

    # Sliding window average score + hook bonus for peaks inside first 25% of segment
    candidates: list[tuple[float, int, float, float]] = []
    for start_idx in range(0, max(1, bins - win_bins + 1)):
        end_idx = start_idx + win_bins
        seg_comb = combined[start_idx:end_idx]
        seg_aud = audio[start_idx:end_idx]
        seg_mot = motion[start_idx:end_idx]
        hook_end = max(1, win_bins // 4)
        base_score = float(np.mean(seg_comb)) * 0.65 + float(np.max(seg_comb[:hook_end])) * 0.35
        candidates.append((base_score, start_idx, float(np.mean(seg_aud)), float(np.mean(seg_mot))))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[HighlightSegment] = []
    used_intervals: list[tuple[float, float]] = []
    max_score = max((c[0] for c in candidates), default=1.0) or 1.0

    for raw_score, start_idx, a_val, m_val in candidates:
        if len(selected) >= max(1, int(top_k)):
            break
        s_sec = round(start_idx * bin_sec, 2)
        e_sec = round(min(duration, s_sec + win_sec), 2)
        if e_sec - s_sec < 0.5:
            continue
        # Reject heavy overlap (>35% overlap with an already-picked highlight)
        overlaps = False
        for us, ue in used_intervals:
            inter = max(0.0, min(e_sec, ue) - max(s_sec, us))
            if inter > 0.35 * (e_sec - s_sec):
                overlaps = True
                break
        if overlaps:
            continue
        used_intervals.append((s_sec, e_sec))
        norm_score = round(min(99.0, max(45.0, (raw_score / max_score) * 96.0)), 1)
        if a_val >= m_val and has_audio:
            reason = 'Peak audio energy & vocal hook'
        elif m_val > a_val + 0.12:
            reason = 'High visual action & dynamic motion'
        else:
            reason = 'Balanced audio-visual peak moment'
        selected.append(HighlightSegment(
            start_sec=s_sec,
            end_sec=e_sec,
            score=norm_score,
            audio_energy=round(a_val, 3),
            motion_energy=round(m_val, 3),
            reason=reason,
        ))

    if not selected:
        selected.append(HighlightSegment(0.0, round(duration, 2), 80.0, 0.5, 0.5, 'Full clip highlight'))
    selected.sort(key=lambda seg: seg.score, reverse=True)
    return selected


def apply_highlights_to_editor(
    editor,
    media_id: str,
    highlights: list[HighlightSegment],
    *,
    vertical_9_16: bool = False,
) -> list[str]:
    """Append selected highlight subclips sequentially onto V1 (and optionally switch to 9:16) in 1 Undo."""
    if not highlights:
        raise ValueError('No highlight segments selected.')
    media = next((m for m in editor.project.media if m.id == media_id), None)
    if media is None:
        raise ValueError('Selected media item not found in project.')

    fps_float = float(editor.project.fps)
    created_ids: list[str] = []

    def _apply():
        if vertical_9_16:
            editor.project.width = 1080
            editor.project.height = 1920
        cursor = max((c.end for c in editor.project.clips if c.track == 0), default=0)
        media_frames = max(1, int(round(float(media.duration) * fps_float)))
        from .model import Clip
        for seg in highlights:
            s_in = max(0, int(round(seg.start_sec * fps_float)))
            s_out = max(s_in + 1, int(round(seg.end_sec * fps_float)))
            dur = min(max(1, s_out - s_in), max(1, media_frames - s_in))
            if dur <= 0:
                continue
            cid = uuid4().hex
            clip = Clip(
                id=cid,
                media_id=media.id,
                track=0,
                start=cursor,
                source_in=int(s_in),
                duration=dur,
            )
            editor.project.clips.append(clip)
            created_ids.append(cid)
            cursor += dur
        return created_ids

    return editor._commit(_apply)
