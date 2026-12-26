"""Clean-room Temporal Gain Slew-Rate Gate & Face-Area-Aware Adaptive Portrait Auto-Toning.

1. TemporalGainLimiter:
   - On the first frame or across a hard scene cut, snaps instantaneously to target gains
     (no slow ramp-up artifacts at video start or cut points).
   - On continuous frames, applies a configurable deadband + per-frame slew-rate clamp
     so subtle lighting fluctuations or head motion never cause exposure breathing/flicker.

2. FacePresenceSmoother + compute_adaptive_portrait_tone:
   - Analyzes a fast <=200px thumbnail histogram (2%/50%/88%/98% quantiles + Rec.709 luma
     + chroma variance) together with smoothed face-area coverage ratio.
   - Smoothly blends between portrait skin-preserving fill (close-ups) and full dynamic-range
     tonal expansion (wide shots / no face), resisting 1-2 frame detector dropouts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (float(x) - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


class TemporalGainLimiter:
    """Per-frame slew-rate limiter with deadband and instant first-frame / scene-cut reset."""

    def __init__(
        self,
        *,
        max_step: float = 0.05,
        deadband: float = 0.03,
        shot_cut_luma_jump: float = 0.18,
    ):
        self.max_step = max(1e-4, float(max_step))
        self.deadband = max(0.0, float(deadband))
        self.shot_cut_luma_jump = max(0.05, float(shot_cut_luma_jump))
        self._values: tuple[float, ...] | None = None
        self._prev_luma: float | None = None
        self._transitioning: bool = False

    def reset(self) -> None:
        self._values = None
        self._prev_luma = None
        self._transitioning = False

    def step(
        self,
        targets: Sequence[float],
        *,
        frame_luma: float | None = None,
        is_first_frame: bool = False,
    ) -> tuple[float, ...]:
        tgt = tuple(float(v) for v in targets)
        scene_cut = (
            frame_luma is not None
            and self._prev_luma is not None
            and abs(float(frame_luma) - self._prev_luma) >= self.shot_cut_luma_jump
        )
        if frame_luma is not None:
            self._prev_luma = float(frame_luma)

        if is_first_frame or scene_cut or self._values is None or len(self._values) != len(tgt):
            self._values = tgt
            self._transitioning = False
            return tgt

        max_delta = max(abs(t - c) for t, c in zip(tgt, self._values))
        if not self._transitioning and max_delta <= self.deadband:
            return self._values

        updated: list[float] = []
        still_moving = False
        for cur, goal in zip(self._values, tgt):
            diff = goal - cur
            if abs(diff) <= self.max_step:
                updated.append(goal)
            else:
                updated.append(cur + (self.max_step if diff > 0.0 else -self.max_step))
                still_moving = True
        self._values = tuple(updated)
        self._transitioning = still_moving
        return self._values


class FacePresenceSmoother:
    """Short rolling-window smoother for face area coverage & presence to prevent dropout flicker."""

    def __init__(self, window: int = 5):
        self._window = max(1, int(window))
        self._areas: deque[float] = deque(maxlen=self._window)
        self._counts: deque[int] = deque(maxlen=self._window)

    def reset(self) -> None:
        self._areas.clear()
        self._counts.clear()

    def update(self, face_area_ratio: float, face_count: int, *, is_first_frame: bool = False) -> tuple[float, float]:
        area = max(0.0, min(1.0, float(face_area_ratio)))
        cnt = max(0, int(face_count))
        if is_first_frame or not self._areas:
            self._areas.clear()
            self._counts.clear()
            self._areas.append(area)
            self._counts.append(cnt)
            return area, float(cnt)
        self._areas.append(area)
        self._counts.append(cnt)
        # Median resists 1-2 frame detector dropouts cleanly without sluggish lag
        smooth_area = float(np.median(np.asarray(self._areas, dtype=np.float32)))
        smooth_cnt = float(np.median(np.asarray(self._counts, dtype=np.float32)))
        return smooth_area, smooth_cnt


@dataclass(frozen=True)
class AdaptiveToneGains:
    shadow_lift: float        # -0.15 .. +0.35
    highlight_rolloff: float  # -0.25 .. +0.25 (negative compresses blown highlights)
    contrast_gain: float      # 0.85 .. 1.25
    face_fill: float          # 0.0 .. 0.35 backlit face lift
    portrait_weight: float    # 0.0 (landscape/wide) .. 1.0 (portrait close-up)
    black_point: float        # 0..1 p02 luma
    white_point: float        # 0..1 p98 luma
    mean_luma: float          # 0..1 thumbnail mean luma


def _downsample_thumb_rgb(rgb: np.ndarray, max_side: int = 200) -> np.ndarray:
    """Downsample float32 [0,1] or uint8 [0,255] RGB frame to <=200px float32 [0,1] thumbnail."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        tw, th = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        small = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    if small.dtype == np.uint8:
        return small.astype(np.float32) * np.float32(1.0 / 255.0)
    return np.clip(np.asarray(small, dtype=np.float32), 0.0, 1.0)


def estimate_backlit_fill_factor(
    rgb_f32: np.ndarray,
    faces: Sequence,
    *,
    limiter: TemporalGainLimiter | None = None,
    is_first_frame: bool = False,
) -> float:
    """Estimate bounded adaptive backlit fill multiplier [0.85, 1.35] for portrait relight."""
    h, w = rgb_f32.shape[:2]
    thumb = _downsample_thumb_rgb(rgb_f32, max_side=160)
    th, tw = thumb.shape[:2]
    luma_t = np.float32(0.2126) * thumb[..., 0] + np.float32(0.7152) * thumb[..., 1] + np.float32(0.0722) * thumb[..., 2]
    frame_mean = float(np.mean(luma_t))

    if not faces:
        raw_factor = 1.0
    else:
        sx, sy = tw / max(1.0, float(w)), th / max(1.0, float(h))
        face_lumas: list[float] = []
        for f in faces:
            x0 = max(0, min(tw - 1, int(round((f.x + f.w * 0.2) * sx))))
            x1 = max(x0 + 1, min(tw, int(round((f.x + f.w * 0.8) * sx))))
            y0 = max(0, min(th - 1, int(round((f.y + f.h * 0.2) * sy))))
            y1 = max(y0 + 1, min(th, int(round((f.y + f.h * 0.8) * sy))))
            roi = luma_t[y0:y1, x0:x1]
            if roi.size > 0:
                face_lumas.append(float(np.median(roi)))
        if face_lumas:
            face_luma = float(np.mean(face_lumas))
            # Backlit when surrounding frame is significantly brighter than the face, or face is underexposed
            backlight_gap = max(0.0, frame_mean - face_luma - 0.06)
            underexpose = max(0.0, 0.42 - face_luma)
            overexpose = max(0.0, face_luma - 0.72)
            raw_factor = 1.0 + backlight_gap * 0.85 + underexpose * 0.55 - overexpose * 0.60
            raw_factor = max(0.82, min(1.35, raw_factor))
        else:
            raw_factor = 1.0

    if limiter is None:
        return round(raw_factor, 4)
    (smoothed,) = limiter.step((raw_factor,), frame_luma=frame_mean, is_first_frame=is_first_frame)
    return round(float(smoothed), 4)


def compute_adaptive_portrait_tone(
    rgb: np.ndarray,
    faces: Sequence = (),
    *,
    strength: float = 0.75,
    face_smoother: FacePresenceSmoother | None = None,
    gain_limiter: TemporalGainLimiter | None = None,
    is_first_frame: bool = False,
) -> AdaptiveToneGains:
    """Compute portrait-aware auto-toning gains from a fast <=200px histogram + face area weight."""
    h, w = rgb.shape[:2]
    thumb = _downsample_thumb_rgb(rgb, max_side=200)
    th, tw = thumb.shape[:2]
    luma = np.float32(0.2126) * thumb[..., 0] + np.float32(0.7152) * thumb[..., 1] + np.float32(0.0722) * thumb[..., 2]

    # Fast 256-bin CDF quantiles on thumbnail
    bins = np.clip(np.round(luma * 255.0), 0, 255).astype(np.uint8)
    hist = np.bincount(bins.ravel(), minlength=256).astype(np.float32)
    cdf = np.cumsum(hist) / max(1.0, float(bins.size))
    black_pt = float(np.searchsorted(cdf, 0.02)) / 255.0
    median_pt = float(np.searchsorted(cdf, 0.50)) / 255.0
    hi_pt = float(np.searchsorted(cdf, 0.88)) / 255.0
    white_pt = float(np.searchsorted(cdf, 0.98)) / 255.0
    mean_luma = float(np.mean(luma))
    spread = max(0.05, white_pt - black_pt)

    # Compute raw face coverage ratio & optional temporal face-count smoothing
    frame_area = max(1.0, float(w * h))
    raw_area = min(1.0, sum(max(0.0, float(f.w) * float(f.h)) for f in faces) / frame_area)
    if face_smoother is not None:
        smooth_area, smooth_cnt = face_smoother.update(raw_area, len(faces), is_first_frame=is_first_frame)
    else:
        smooth_area, smooth_cnt = raw_area, float(len(faces))

    portrait_w = _smoothstep(0.015, 0.22, smooth_area) if smooth_cnt >= 0.5 else 0.0

    # Measure primary face luma when present to protect portrait skin exposure
    face_luma = mean_luma
    if faces:
        sx, sy = tw / max(1.0, float(w)), th / max(1.0, float(h))
        f0 = max(faces, key=lambda f: float(f.w) * float(f.h))
        x0 = max(0, min(tw - 1, int(round((f0.x + f0.w * 0.22) * sx))))
        x1 = max(x0 + 1, min(tw, int(round((f0.x + f0.w * 0.78) * sx))))
        y0 = max(0, min(th - 1, int(round((f0.y + f0.h * 0.22) * sy))))
        y1 = max(y0 + 1, min(th, int(round((f0.y + f0.h * 0.72) * sy))))
        roi = luma[y0:y1, x0:x1]
        if roi.size > 0:
            face_luma = float(np.median(roi))

    s = max(0.0, min(1.0, float(strength)))

    # Scene-wide shadow & highlight balance (stronger on wide/landscape shots)
    scene_shadow = float(np.clip((0.46 - median_pt) * 0.52, -0.10, 0.28))
    scene_hi_roll = float(np.clip((0.86 - white_pt) * 0.45 - max(0.0, hi_pt - 0.82) * 0.55, -0.22, 0.18))
    # Gentle contrast recovery for flat/hazy footage, restrained on high-contrast shots
    scene_contrast = float(np.clip(1.0 + (0.68 - spread) * 0.42, 0.90, 1.22))

    # Portrait-preserving tone targets: ideal face median around ~0.56 without crushing skin shadows
    port_shadow = float(np.clip((0.54 - face_luma) * 0.48, -0.06, 0.28))
    port_hi_roll = float(np.clip(-max(0.0, hi_pt - 0.80) * 0.45, -0.18, 0.08))
    port_contrast = float(np.clip(1.0 + (0.62 - spread) * 0.22, 0.92, 1.12))
    raw_face_fill = float(np.clip(max(0.0, mean_luma - face_luma - 0.05) * 0.95 + max(0.0, 0.44 - face_luma) * 0.45, 0.0, 0.30)) * portrait_w

    shadow_lift = ((1.0 - portrait_w) * scene_shadow + portrait_w * port_shadow) * s
    hi_rolloff = ((1.0 - portrait_w) * scene_hi_roll + portrait_w * port_hi_roll) * s
    contrast_g = 1.0 + (((1.0 - portrait_w) * scene_contrast + portrait_w * port_contrast) - 1.0) * s
    face_fill = raw_face_fill * s

    if gain_limiter is not None:
        shadow_lift, hi_rolloff, contrast_g, face_fill = gain_limiter.step(
            (shadow_lift, hi_rolloff, contrast_g, face_fill),
            frame_luma=mean_luma,
            is_first_frame=is_first_frame,
        )

    return AdaptiveToneGains(
        shadow_lift=round(float(shadow_lift), 4),
        highlight_rolloff=round(float(hi_rolloff), 4),
        contrast_gain=round(float(contrast_g), 4),
        face_fill=round(float(face_fill), 4),
        portrait_weight=round(float(portrait_w), 4),
        black_point=round(black_pt, 4),
        white_point=round(white_pt, 4),
        mean_luma=round(mean_luma, 4),
    )


def apply_adaptive_tone_f32(rgb_f32: np.ndarray, gains: AdaptiveToneGains) -> np.ndarray:
    """Apply smooth shadow/highlight/contrast adaptive tone curve on float32 [0,1] RGB preserving chroma."""
    img = np.clip(np.asarray(rgb_f32, dtype=np.float32), 0.0, 1.0)
    y = np.float32(0.2126) * img[..., 0] + np.float32(0.7152) * img[..., 1] + np.float32(0.0722) * img[..., 2]

    # Shadow weight peaks in lower midtones/shadows; highlight weight peaks in upper highlights
    w_sh = np.power(np.clip(np.float32(1.0) - y, 0.0, 1.0), np.float32(1.8)) * y * np.float32(2.6)
    w_hi = np.power(y, np.float32(1.8)) * np.clip(np.float32(1.0) - y, 0.0, 1.0) * np.float32(2.6)

    y_new = y + np.float32(gains.shadow_lift + gains.face_fill * 0.65) * w_sh + np.float32(gains.highlight_rolloff) * w_hi
    # Smooth contrast pivot around 0.48
    if abs(gains.contrast_gain - 1.0) > 1e-4:
        y_new = np.float32(0.48) + (y_new - np.float32(0.48)) * np.float32(gains.contrast_gain)
    y_new = np.clip(y_new, 0.0, 1.0)

    # Preserve hue via bounded luma-ratio scaling (avoids neon oversaturation in lifted shadows)
    ratio = np.clip((y_new + np.float32(1e-4)) / (y + np.float32(1e-4)), np.float32(0.55), np.float32(1.65))
    scaled = img * ratio[..., None]
    # Gentle chroma preservation mix at extreme lifts
    out = np.clip(scaled * np.float32(0.85) + (img + (y_new - y)[..., None]) * np.float32(0.15), 0.0, 1.0)
    return out.astype(np.float32)


def apply_adaptive_tone_rgb(rgb_u8: np.ndarray, gains: AdaptiveToneGains) -> np.ndarray:
    """Apply AdaptiveToneGains to an RGB uint8 frame."""
    f = np.asarray(rgb_u8, dtype=np.float32) * np.float32(1.0 / 255.0)
    out = apply_adaptive_tone_f32(f, gains)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
