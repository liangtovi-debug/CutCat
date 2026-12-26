"""Batch Shot-Sequence Color Consistency Matcher (Match All Clips on Track/Timeline to One Hero Shot in 1 Undo)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ShotColorStats:
    mean_luma: float
    std_luma: float
    mean_sat: float
    mean_rgb: tuple[float, float, float]


def _sample_clip_frame_rgb(media_path: str | Path, time_sec: float = 0.25) -> np.ndarray | None:
    p = Path(media_path).expanduser()
    if not p.is_file():
        return None
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_sec) * 1000.0))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        small = cv2.resize(bgr, (256, 144), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def measure_shot_color_stats(rgb_u8: np.ndarray) -> ShotColorStats:
    f = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    mean_sat = float(np.mean(hsv[:, :, 1])) / 255.0
    rgb_m = np.mean(f.reshape(-1, 3), axis=0)
    return ShotColorStats(
        mean_luma=float(np.mean(luma)),
        std_luma=max(0.02, float(np.std(luma))),
        mean_sat=max(0.02, mean_sat),
        mean_rgb=(float(rgb_m[0]), float(rgb_m[1]), float(rgb_m[2])),
    )


def compute_matched_grade_deltas(hero: ShotColorStats, target: ShotColorStats, *, strength: float = 0.75) -> dict[str, float]:
    """Compute bounded Grade parameter deltas (exposure, contrast, saturation, temperature, tint) matching target -> hero."""
    s = max(0.0, min(1.0, float(strength)))
    exp_delta = float(np.clip((hero.mean_luma - target.mean_luma) * 2.2 * s, -0.85, 0.85))
    con_ratio = hero.std_luma / max(0.04, target.std_luma)
    contrast = float(np.clip(1.0 + (con_ratio - 1.0) * 0.55 * s, 0.72, 1.38))
    sat_ratio = hero.mean_sat / max(0.04, target.mean_sat)
    saturation = float(np.clip(1.0 + (sat_ratio - 1.0) * 0.50 * s, 0.65, 1.45))

    # Warmth (R - B balance) & Tint (G vs R/B average)
    hero_warm = hero.mean_rgb[0] - hero.mean_rgb[2]
    tgt_warm = target.mean_rgb[0] - target.mean_rgb[2]
    temp = float(np.clip((hero_warm - tgt_warm) * 1.4 * s, -0.45, 0.45))

    hero_tint = (hero.mean_rgb[0] + hero.mean_rgb[2]) * 0.5 - hero.mean_rgb[1]
    tgt_tint = (target.mean_rgb[0] + target.mean_rgb[2]) * 0.5 - target.mean_rgb[1]
    tint = float(np.clip((hero_tint - tgt_tint) * 1.4 * s, -0.35, 0.35))

    return {
        'exposure': round(exp_delta, 3),
        'contrast': round(contrast, 3),
        'saturation': round(saturation, 3),
        'temperature': round(temp, 3),
        'tint': round(tint, 3),
    }


def batch_match_sequence_color(
    editor,
    hero_clip_id: str,
    *,
    scope: str = 'track',   # 'track' | 'all_video'
    strength: float = 0.75,
) -> int:
    """Match color exposure, contrast, saturation & temperature of sibling clips to ``hero_clip_id`` in 1 Undo."""
    proj = editor.project
    media_map = {m.id: m for m in proj.media}
    hero = next((c for c in proj.clips if c.id == hero_clip_id), None)
    if hero is None:
        raise ValueError('Select a hero reference clip on the timeline first.')
    hero_media = media_map.get(hero.media_id)
    if hero_media is None:
        raise ValueError('Hero clip media not found.')

    fps_f = float(proj.fps) if float(proj.fps) > 0 else 30.0
    hero_rgb = _sample_clip_frame_rgb(hero_media.path, (hero.source_in + hero.duration * 0.5) / fps_f)
    if hero_rgb is None:
        raise ValueError('Could not sample frame from hero reference clip.')
    hero_stats = measure_shot_color_stats(hero_rgb)

    updates: dict[str, dict] = {}
    for clip in proj.clips:
        if clip.id == hero.id or not proj.is_video_track(clip.track):
            continue
        if scope == 'track' and clip.track != hero.track:
            continue
        m = media_map.get(clip.media_id)
        if m is None or not m.has_video:
            continue
        rgb = _sample_clip_frame_rgb(m.path, (clip.source_in + clip.duration * 0.5) / fps_f)
        if rgb is None:
            continue
        deltas = compute_matched_grade_deltas(hero_stats, measure_shot_color_stats(rgb), strength=strength)
        g = deepcopy(clip.grade)
        g.enabled = True
        g.exposure = deltas['exposure']
        g.contrast = deltas['contrast']
        g.saturation = deltas['saturation']
        g.temperature = deltas['temperature']
        g.tint = deltas['tint']
        updates[clip.id] = {'grade': g}

    if not updates:
        return 0
    editor.update_clips_batch(updates)
    return len(updates)
