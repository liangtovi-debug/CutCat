"""Auto Skin-Tone I-Line Aligner (YuNet Face Sampling -> 123° Rec.709 I-Line) & Gray-World Auto White Balance."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .color_advanced import bake_color_transform_to_cube
from .face_detect import detect_faces_rgb_u8


TARGET_SKIN_ANGLE_DEG = 123.0


@dataclass(frozen=True)
class AutoColorAlignResult:
    mode: str                 # 'skin_iline' | 'gray_world'
    detected_faces: int
    measured_angle_deg: float
    rotation_deg: float
    wb_gains: tuple[float, float, float]
    cube_path: Path | None = None


def _rec709_cbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    cb = (rgb[..., 2] - y) / (2.0 * (1.0 - 0.0722))
    cr = (rgb[..., 0] - y) / (2.0 * (1.0 - 0.2126))
    return y, cb, cr


def _cbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + 2.0 * (1.0 - 0.2126) * cr
    b = y + 2.0 * (1.0 - 0.0722) * cb
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def compute_gray_world_wb_gains(rgb_u8: np.ndarray, *, strength: float = 0.8) -> tuple[float, float, float]:
    """Compute bounded linear-neutral Gray-World illuminant white-balance RGB gains."""
    f = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    luma = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    # Exclude crushed blacks and clipped specular highlights
    mid = f[(luma > 0.10) & (luma < 0.90)]
    if mid.shape[0] < 32:
        mid = f.reshape(-1, 3)
    means = np.maximum(np.mean(mid, axis=0), 1e-3)
    avg = float(np.mean(means))
    raw = avg / means
    s = max(0.0, min(1.0, float(strength)))
    gains = 1.0 + (raw - 1.0) * s
    gains = np.clip(gains, 0.65, 1.50)
    return (round(float(gains[0]), 4), round(float(gains[1]), 4), round(float(gains[2]), 4))


def analyze_and_align_skin_tone(
    rgb_u8: np.ndarray,
    output_cube: str | Path | None = None,
    *,
    strength: float = 0.75,
) -> AutoColorAlignResult:
    """Detect facial skin via YuNet, align its chroma vector onto the 123° Skin-Tone I-Line, and optionally bake a .cube LUT."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    faces = detect_faces_rgb_u8(img, score_threshold=0.42, max_side=640, max_faces=4)
    wb_gains = compute_gray_world_wb_gains(img, strength=strength)

    if faces:
        # Sample central cheek/forehead ROI of primary face to avoid hair/background
        f0 = faces[0]
        x0 = max(0, int(f0.x + f0.w * 0.22))
        x1 = min(w, int(f0.x + f0.w * 0.78))
        y0 = max(0, int(f0.y + f0.h * 0.22))
        y1 = min(h, int(f0.y + f0.h * 0.72))
        roi = img[y0:y1, x0:x1].astype(np.float32) / 255.0
        if roi.size < 12:
            roi = img.astype(np.float32) / 255.0
        _y, cb, cr = _rec709_cbcr(roi)
        mean_cb = float(np.median(cb))
        mean_cr = float(np.median(cr))
        angle = math.degrees(math.atan2(mean_cr, mean_cb))
        if angle < 0.0:
            angle += 360.0
        delta = TARGET_SKIN_ANGLE_DEG - angle
        if delta > 180.0:
            delta -= 360.0
        elif delta < -180.0:
            delta += 360.0
        # Clamp correction to a natural safe range (-28°..+28°)
        rot_deg = max(-28.0, min(28.0, delta * max(0.0, min(1.0, float(strength)))))
        rad = math.radians(rot_deg)
        c_rot, s_rot = math.cos(rad), math.sin(rad)

        cube_out = None
        if output_cube is not None:
            def _skin_rot(pts: np.ndarray) -> np.ndarray:
                y, cb_p, cr_p = _rec709_cbcr(pts)
                # Weight rotation gently toward warm skin hue quadrant so blue sky / green foliage stay clean
                ang = np.degrees(np.arctan2(cr_p, cb_p))
                ang = np.where(ang < 0, ang + 360.0, ang)
                dist = np.minimum(np.abs(ang - TARGET_SKIN_ANGLE_DEG), 360.0 - np.abs(ang - TARGET_SKIN_ANGLE_DEG))
                w_hue = np.clip(1.0 - dist / 65.0, 0.0, 1.0)
                cb_r = cb_p * c_rot - cr_p * s_rot
                cr_r = cb_p * s_rot + cr_p * c_rot
                cb_f = cb_p * (1.0 - w_hue) + cb_r * w_hue
                cr_f = cr_p * (1.0 - w_hue) + cr_r * w_hue
                return _cbcr_to_rgb(y, cb_f, cr_f)

            cube_out = bake_color_transform_to_cube(_skin_rot, output_cube, title='CutCat Skin-Tone I-Line Align', size=17)
        return AutoColorAlignResult(
            mode='skin_iline', detected_faces=len(faces),
            measured_angle_deg=round(angle, 1), rotation_deg=round(rot_deg, 1),
            wb_gains=wb_gains, cube_path=cube_out,
        )

    # Fallback when no face is in frame: Gray-World Auto White Balance LUT
    cube_out = None
    if output_cube is not None:
        g_vec = np.array(wb_gains, dtype=np.float32)
        cube_out = bake_color_transform_to_cube(
            lambda pts: np.clip(pts * g_vec, 0.0, 1.0),
            output_cube, title='CutCat Gray-World Auto WB', size=17,
        )
    return AutoColorAlignResult(
        mode='gray_world', detected_faces=0,
        measured_angle_deg=TARGET_SKIN_ANGLE_DEG, rotation_deg=0.0,
        wb_gains=wb_gains, cube_path=cube_out,
    )


def render_adaptive_portrait_tone_cube(
    rgb_u8: np.ndarray,
    output_cube: str | Path,
    *,
    strength: float = 0.75,
    face_smoother=None,
    gain_limiter=None,
    is_first_frame: bool = True,
):
    """Analyze frame with YuNet + <=200px face-aware auto-toning and bake a 17^3 .cube LUT."""
    from .portrait_adaptive_tone import apply_adaptive_tone_f32, compute_adaptive_portrait_tone

    img = np.asarray(rgb_u8, dtype=np.uint8)
    faces = detect_faces_rgb_u8(img, score_threshold=0.42, max_side=640, max_faces=4)
    gains = compute_adaptive_portrait_tone(
        img, faces, strength=strength,
        face_smoother=face_smoother, gain_limiter=gain_limiter, is_first_frame=is_first_frame,
    )
    cube_out = bake_color_transform_to_cube(
        lambda pts: apply_adaptive_tone_f32(pts, gains),
        output_cube, title='CutCat Adaptive Portrait Auto-Tone', size=17,
    )
    return cube_out, gains
