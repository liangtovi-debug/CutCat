"""Smart Auto-Reframe (16:9 ↔ 9:16 / 1:1 / 4:5) subject-tracking dynamic crop engine.

Analyzes sampled video frames using bundled YuNet face detection with Sobel
edge-energy + temporal motion saliency fallback, applies bidirectional smoothing
and velocity clamping, and produces editable ClipMotionKeyframe trajectories
that keep the primary subject centered with zero black bars.
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
from typing import Callable

import numpy as np

from .clip_motion import ClipMotionKeyframe, MAX_MOTION_KEYFRAMES


AUTO_REFRAME_TARGETS: tuple[tuple[str, str, int, int], ...] = (
    ('9:16', '9:16 Vertical (1080 × 1920)', 1080, 1920),
    ('1:1', '1:1 Square (1080 × 1080)', 1080, 1080),
    ('4:5', '4:5 Portrait Feed (1080 × 1350)', 1080, 1350),
    ('16:9', '16:9 Widescreen (1920 × 1080)', 1920, 1080),
)


def compute_fill_scale(src_w: int, src_h: int, target_w: int, target_h: int) -> tuple[float, float, float]:
    """Return ``(fill_scale, max_pan_x_px, max_pan_y_px)`` so source covers target with zero bars."""
    if min(src_w, src_h, target_w, target_h) <= 0:
        raise ValueError('Auto-reframe requires positive source and target dimensions.')
    # Base fit inside target canvas preserves aspect ratio (letterbox/pillarbox):
    fit = min(target_w / src_w, target_h / src_h)
    fitted_w = src_w * fit
    fitted_h = src_h * fit
    # Scale multiplier needed to fill the entire target canvas cleanly:
    scale_x = target_w / max(1e-6, fitted_w)
    scale_y = target_h / max(1e-6, fitted_h)
    fill_scale = max(scale_x, scale_y)
    # Extra half-margin available to pan in target canvas pixels:
    scaled_w = fitted_w * fill_scale
    scaled_h = fitted_h * fill_scale
    max_pan_x = max(0.0, (scaled_w - target_w) * 0.5)
    max_pan_y = max(0.0, (scaled_h - target_h) * 0.5)
    return float(fill_scale), float(max_pan_x), float(max_pan_y)


def estimate_subject_center_norm(rgb: np.ndarray, prev_gray: np.ndarray | None = None) -> tuple[float, float, np.ndarray]:
    """Estimate normalized subject center ``(cx, cy)`` in ``[0, 1] × [0, 1]`` plus grayscale cache."""
    import cv2
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1) Primary detector: bundled YuNet face detection (largest/highest-confidence face)
    try:
        from .face_detect import detect_faces_rgb
        faces = detect_faces_rgb(rgb)
        if faces:
            best = max(faces, key=lambda f: float(f.w * f.h) * (0.5 + float(getattr(f, 'score', 0.8))))
            cx = (float(best.x) + float(best.w) * 0.5) / max(1.0, float(w))
            cy = (float(best.y) + float(best.h) * 0.45) / max(1.0, float(h))
            return float(np.clip(cx, 0.05, 0.95)), float(np.clip(cy, 0.05, 0.95)), gray
    except Exception:
        pass

    # 2) Clean-room visual saliency fallback: Sobel edge energy + frame-diff motion + gentle center bias
    small_w = 160
    small_h = max(32, int(round(h * (small_w / max(1, w)))))
    g_small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(g_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_small, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.hypot(gx, gy)
    if prev_gray is not None and prev_gray.shape == gray.shape:
        p_small = cv2.resize(prev_gray, (small_w, small_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        energy = energy + 1.8 * np.abs(g_small - p_small)
    # Soft Gaussian center prior prevents edge noise from pulling framing wildly
    xs = np.linspace(0.0, 1.0, small_w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, small_h, dtype=np.float32)[:, None]
    prior = np.exp(-((xs - 0.5) ** 2 / 0.18 + (ys - 0.46) ** 2 / 0.22))
    weight = (energy + 1.0) * (0.35 + 0.65 * prior)
    total = float(weight.sum())
    if total <= 1e-6:
        return 0.5, 0.5, gray
    cx = float((weight * xs).sum() / total)
    cy = float((weight * ys).sum() / total)
    return float(np.clip(cx, 0.05, 0.95)), float(np.clip(cy, 0.05, 0.95)), gray


def smooth_trajectory(
    samples: list[tuple[int, float, float]],
    *,
    smoothing: float = 0.35,
    max_step_per_sample: float = 0.08,
) -> list[tuple[int, float, float]]:
    """Bidirectional exponential smoothing + velocity clamp for cinematic reframing."""
    if len(samples) <= 1:
        return list(samples)
    alpha = float(np.clip(1.0 - smoothing, 0.08, 0.92))
    xs = [s[1] for s in samples]
    ys = [s[2] for s in samples]
    # Forward pass with velocity clamp
    fwd_x, fwd_y = [xs[0]], [ys[0]]
    for x, y in zip(xs[1:], ys[1:]):
        nx = fwd_x[-1] + float(np.clip(alpha * (x - fwd_x[-1]), -max_step_per_sample, max_step_per_sample))
        ny = fwd_y[-1] + float(np.clip(alpha * (y - fwd_y[-1]), -max_step_per_sample, max_step_per_sample))
        fwd_x.append(nx)
        fwd_y.append(ny)
    # Backward pass eliminates phase lag
    bwd_x, bwd_y = [fwd_x[-1]], [fwd_y[-1]]
    for x, y in zip(reversed(fwd_x[:-1]), reversed(fwd_y[:-1])):
        bwd_x.append(bwd_x[-1] + alpha * (x - bwd_x[-1]))
        bwd_y.append(bwd_y[-1] + alpha * (y - bwd_y[-1]))
    bwd_x.reverse()
    bwd_y.reverse()
    return [(samples[i][0], float(bwd_x[i]), float(bwd_y[i])) for i in range(len(samples))]


def build_reframe_keyframes(
    samples: list[tuple[int, float, float]],
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    *,
    smoothing: float = 0.35,
) -> list[ClipMotionKeyframe]:
    """Convert sampled normalized subject centers into bounded ClipMotionKeyframes."""
    fill_scale, max_pan_x, max_pan_y = compute_fill_scale(src_w, src_h, target_w, target_h)
    smoothed = smooth_trajectory(samples, smoothing=smoothing)
    # Thin to at most MAX_MOTION_KEYFRAMES - 2 evenly if very long clip
    max_keys = max(2, min(48, MAX_MOTION_KEYFRAMES - 2))
    if len(smoothed) > max_keys:
        indices = sorted({int(round(i * (len(smoothed) - 1) / (max_keys - 1))) for i in range(max_keys)})
        smoothed = [smoothed[i] for i in indices]
    fit = min(target_w / src_w, target_h / src_h)
    scaled_w = src_w * fit * fill_scale
    scaled_h = src_h * fit * fill_scale
    keys: list[ClipMotionKeyframe] = []
    seen_frames: set[int] = set()
    for local_frame, cx, cy in smoothed:
        f = int(max(0, local_frame))
        if f in seen_frames:
            continue
        seen_frames.add(f)
        # Positive x moves video right; if subject is right of center (cx > 0.5), shift video left (-x)
        desired_x = -(cx - 0.5) * scaled_w
        desired_y = -(cy - 0.5) * scaled_h
        pan_x = float(np.clip(desired_x, -max_pan_x, max_pan_x))
        pan_y = float(np.clip(desired_y, -max_pan_y, max_pan_y))
        keys.append(ClipMotionKeyframe(
            frame=f,
            x=round(pan_x, 2),
            y=round(pan_y, 2),
            scale=round(fill_scale, 4),
            opacity=1.0,
            interpolation='ease_in_out',
        ))
    return keys


def analyze_clip_reframe(
    media_path: str | Path,
    *,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    source_in_frame: float,
    duration_frames: int,
    project_fps: Fraction,
    speed: float = 1.0,
    sample_step: int = 8,
    smoothing: float = 0.35,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> list[ClipMotionKeyframe]:
    """Decode sampled frames from ``media_path`` and compute smooth Auto-Reframe keyframes."""
    import cv2
    path = Path(media_path)
    if not path.is_file():
        raise ValueError('Media file does not exist for Auto-Reframe.')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Unable to open video file for Auto-Reframe.')
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or float(project_fps) or 30.0)
        proj_fps_f = float(project_fps) or 30.0
        step = max(2, int(sample_step))
        sample_locals = list(range(0, max(1, duration_frames), step))
        if duration_frames > 1 and sample_locals[-1] != duration_frames - 1:
            sample_locals.append(duration_frames - 1)
        samples: list[tuple[int, float, float]] = []
        prev_gray = None
        total = max(1, len(sample_locals))
        for idx, lf in enumerate(sample_locals):
            if cancel is not None and cancel.is_set():
                raise RuntimeError('Auto-Reframe cancelled.')
            src_time_sec = (float(source_in_frame) + lf * float(speed)) / proj_fps_f
            src_idx = max(0, int(round(src_time_sec * src_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                cx, cy = (samples[-1][1], samples[-1][2]) if samples else (0.5, 0.5)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cx, cy, prev_gray = estimate_subject_center_norm(rgb, prev_gray)
            samples.append((lf, cx, cy))
            if progress:
                progress((idx + 1) / total)
        if not samples:
            samples = [(0, 0.5, 0.5)]
        return build_reframe_keyframes(samples, src_w, src_h, target_w, target_h, smoothing=smoothing)
    finally:
        cap.release()
