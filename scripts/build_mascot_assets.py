"""Build Alan's (Muse) AI 3D Mascot transparent 512x512 stills & 24fps animated WebP loops.

Sources:
  - docs/mascot/CutCat_AI_3D_Design_v2.webp      (2048x1152 master character & 4 key poses)
  - docs/mascot/CutCat_AI_3D_Storyboard_v1.webp  (2048x1152 12-frame storyboard poses)

Outputs into lumen/assets/mascot/:
  - manifest.json
  - stills/mascot_<state>.png                    (512x512 transparent PNG, reduced-motion mode)
  - mascot_<state>_<phase>.webp                  (320x320 24fps transparent animated WebP loops)

Strictly follows CutCat_AI_3D_DevDoc_Alang.md:
  - Transparent background, zero jagged card chunks, zero `?` / checkmark / arrow artifacts
  - Working states retain 100% of the laptop + glowing mint-green CutCat logo (no black box)
  - Seamless first-to-last frame ease-in-out loops at 24 fps
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STORY_PATH = ROOT / 'docs' / 'mascot' / 'CutCat_AI_3D_Storyboard_v1.webp'
OUT_DIR = ROOT / 'lumen' / 'assets' / 'mascot'
STILLS_DIR = OUT_DIR / 'stills'

STILL_SIZE = 512
ANIM_SIZE = 320
FPS = 24


def _extract_transparent_kitten(
    rgb_crop: np.ndarray,
    *,
    erase_rects: tuple[tuple[float, float, float, float], ...] = (),
    has_laptop: bool = False,
    pad_frac: float = 0.08,
) -> np.ndarray:
    """Clean border-seeded Lab background matte preserving 100% of the kitten & laptop."""
    src = rgb_crop.copy()
    h, w = src.shape[:2]

    # Sample dark-purple card background color from outer top corners
    bg_samples = np.concatenate([
        src[4:16, 4:w // 6].reshape(-1, 3),
        src[4:16, (5 * w) // 6:w - 4].reshape(-1, 3),
        src[h // 3:(2 * h) // 3, 4:14].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(bg_samples, axis=0).astype(np.float32)

    # Erase storyboard text/badges/motion arrows cleanly to background
    for (x0f, y0f, x1f, y1f) in erase_rects:
        x0, y0 = max(0, int(x0f * w)), max(0, int(y0f * h))
        x1, y1 = min(w, int(x1f * w)), min(h, int(y1f * h))
        if x1 > x0 and y1 > y0:
            src[y0:y1, x0:x1] = bg_rgb.astype(np.uint8)

    # Convert to CIE Lab & HSV for robust dark-purple card vs lavender-fur / white-chest / laptop separation
    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_rgb.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    d_lab = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    # Background pixels share the dark purple/indigo hue (hue 115..148) with low/mid brightness (val < 132)
    # and small-to-moderate Lab distance from the card backdrop.
    # Kitten fur is bright lavender/white/pink (val >= 115 or lower sat or pinkish-lavender),
    # and eyes/nose/mint-logo have distinct chroma or high brightness.
    is_bg_color = (
        (d_lab < 32.0)
        | ((hue >= 112.0) & (hue <= 152.0) & (val < 122.0) & (sat > 85.0))
        | ((val < 78.0) & (d_lab < 44.0))
    )

    # Protect the laptop body & screen when `has_laptop=True`:
    # Locate the unmistakable glowing mint-green CutCat logo on the laptop lid!
    laptop_protect = np.zeros((h, w), dtype=bool)
    if has_laptop:
        mint = (hue >= 62.0) & (hue <= 106.0) & (sat > 75.0) & (val > 85.0)
        mys, mxs = np.where(mint)
        if mys.size > 15:
            lx0, lx1 = int(mxs.min()), int(mxs.max())
            ly0, ly1 = int(mys.min()), int(mys.max())
            lcx = 0.5 * (lx0 + lx1)
            lcy = 0.5 * (ly0 + ly1)
            lw = max(28.0, (lx1 - lx0) * 1.0)
            lh = max(26.0, (ly1 - ly0) * 1.0)
            # Build clean slightly-tilted laptop lid + base polygon around the CutCat logo
            pts = np.array([
                [int(lcx - lw * 1.35), int(lcy - lh * 0.95)],  # top-left lid corner
                [int(lcx + lw * 1.38), int(lcy - lh * 1.15)],  # top-right lid corner
                [int(lcx + lw * 1.18), int(lcy + lh * 1.18)],  # bottom-right hinge
                [int(lcx - lw * 1.95), int(lcy + lh * 1.28)],  # bottom-left keyboard base
                [int(lcx - lw * 2.15), int(lcy + lh * 0.72)],  # keyboard left edge
            ], dtype=np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            mask_poly = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask_poly, pts, 255)
            # Keep every pixel inside the laptop polygon that is either the glowing bezel/logo or dark metallic lid
            laptop_protect = (mask_poly > 0)

    # Flood-fill background strictly from the outer borders so dark eyes/pupils & interior shadows stay 100% solid!
    bg_candidate = (is_bg_color & (~laptop_protect)).astype(np.uint8) * 255
    # Ensure 1-px outer border is seedable
    bg_candidate[0, :] = 255
    bg_candidate[-1, :] = 255
    bg_candidate[:, 0] = 255
    bg_candidate[:, -1] = 255

    # Connected components on bg_candidate: keep ONLY components touching the outer border as true background!
    num_bg, bg_lbls = cv2.connectedComponents(bg_candidate, connectivity=4)
    border_labels = set(np.unique(np.concatenate([
        bg_lbls[0, :], bg_lbls[-1, :], bg_lbls[:, 0], bg_lbls[:, -1],
    ])))
    border_labels.discard(0)
    is_outer_bg = np.isin(bg_lbls, list(border_labels))

    fg_bin = (~is_outer_bg).astype(np.uint8) * 255

    # Keep only the main character (+ laptop) connected component so stray card floor sparkles disappear
    num_fg, fg_lbls, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_fg > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_lbl = 1 + int(np.argmax(areas))
        fg_bin = np.where(fg_lbls == main_lbl, 255, 0).astype(np.uint8)

    # Gentle morphological smoothing + 1.4px soft alpha feather + dark-purple fringe trim
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k3, iterations=1)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k3, iterations=1)

    alpha = cv2.GaussianBlur(fg_bin.astype(np.float32) / 255.0, (0, 0), sigmaX=1.35)
    # Trim ultra-dark outer halo fringe slightly while keeping soft fur anti-aliasing
    dark_rim = (alpha < 0.72) & (val < 95.0) & (~laptop_protect)
    alpha[dark_rim] *= 0.45
    alpha = np.clip((alpha - 0.06) / 0.88, 0.0, 1.0)

    ys, xs = np.where(alpha > 0.12)
    if ys.size < 20 or xs.size < 20:
        rgba = np.dstack([src, (alpha * 255).astype(np.uint8)])
        return cv2.resize(rgba, (STILL_SIZE, STILL_SIZE), interpolation=cv2.INTER_LANCZOS4)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgba = np.dstack([src[y0:y1, x0:x1], np.clip(np.rint(alpha[y0:y1, x0:x1] * 255.0), 0, 255).astype(np.uint8)])

    # Compose onto 512x512 transparent canvas with soft lavender floor aura ellipse
    canvas = np.zeros((STILL_SIZE, STILL_SIZE, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:STILL_SIZE, 0:STILL_SIZE].astype(np.float32)
    ex = (xx - STILL_SIZE * 0.50) / (STILL_SIZE * 0.36)
    ey = (yy - STILL_SIZE * 0.86) / (STILL_SIZE * 0.068)
    ed = np.sqrt(ex * ex + ey * ey)
    halo_a = np.clip(1.0 - ed, 0.0, 1.0) ** 2.3 * 0.38
    ring = np.exp(-((ed - 0.78) / 0.10) ** 2) * 0.22
    floor_a = np.clip(halo_a + ring, 0.0, 0.52)
    canvas[:, :, 0] = 152
    canvas[:, :, 1] = 128
    canvas[:, :, 2] = 255
    canvas[:, :, 3] = np.clip(np.rint(floor_a * 255.0), 0, 255).astype(np.uint8)

    ch, cw = crop_rgba.shape[:2]
    max_h = int(STILL_SIZE * (1.0 - 2.0 * pad_frac))
    max_w = int(STILL_SIZE * (1.0 - 1.4 * pad_frac))
    scale = min(max_w / max(1, cw), max_h / max(1, ch))
    nw = max(2, int(round(cw * scale)))
    nh = max(2, int(round(ch * scale)))
    resized = cv2.resize(crop_rgba, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

    ox = (STILL_SIZE - nw) // 2
    oy = int(STILL_SIZE * 0.88) - nh
    oy = max(int(STILL_SIZE * 0.05), min(STILL_SIZE - nh - 8, oy))

    dst = canvas[oy:oy + nh, ox:ox + nw].astype(np.float32)
    fg = resized.astype(np.float32)
    fa = fg[:, :, 3:4] / 255.0
    ba = dst[:, :, 3:4] / 255.0
    out_a = fa + ba * (1.0 - fa)
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (fg[:, :, :3] * fa + dst[:, :, :3] * ba * (1.0 - fa)) / safe_a
    canvas[oy:oy + nh, ox:ox + nw, :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    canvas[oy:oy + nh, ox:ox + nw, 3] = np.clip(np.rint(out_a[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
    return canvas


def _warp_pose(
    rgba: np.ndarray,
    *,
    dy_px: float = 0.0,
    dx_px: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    rot_deg: float = 0.0,
    pivot_y: float = 0.82,
    glow_boost: float = 0.0,
    sparkle_phase: float = -1.0,
) -> np.ndarray:
    h, w = rgba.shape[:2]
    px, py = w * 0.5, h * pivot_y
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    a00, a01 = ca * scale_x, -sa * scale_y
    a10, a11 = sa * scale_x, ca * scale_y
    b0 = px + dx_px - (a00 * px + a01 * py)
    b1 = py + dy_px - (a10 * px + a11 * py)
    M = np.float32([[a00, a01, b0], [a10, a11, b1]])
    out = cv2.warpAffine(
        rgba, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    if abs(glow_boost) > 1e-3:
        hsv = cv2.cvtColor(out[:, :, :3], cv2.COLOR_RGB2HSV)
        mint = (hsv[:, :, 0] >= 62) & (hsv[:, :, 0] <= 106) & (hsv[:, :, 1] > 70) & (out[:, :, 3] > 120)
        if np.any(mint):
            boosted = out[:, :, :3].astype(np.float32)
            boosted[mint] = np.clip(boosted[mint] * (1.0 + glow_boost) + glow_boost * 24.0, 0, 255)
            out[:, :, :3] = boosted.astype(np.uint8)

    if sparkle_phase >= 0.0:
        pts = [
            (0.20, 0.28, 0.0), (0.82, 0.24, 0.2), (0.15, 0.52, 0.4),
            (0.86, 0.48, 0.15), (0.30, 0.16, 0.3), (0.72, 0.15, 0.35),
        ]
        for (fx, fy, offset) in pts:
            local = sparkle_phase - offset
            if 0.0 < local < 0.75:
                alpha_s = math.sin((local / 0.75) * math.pi)
                cx, cy = int(fx * w), int((fy - local * 0.06) * h)
                rad_s = max(2, int(round(6 * alpha_s)))
                color = (224, 248, 255, int(220 * alpha_s))
                cv2.line(out, (cx - rad_s, cy), (cx + rad_s, cy), color, 2, cv2.LINE_AA)
                cv2.line(out, (cx, cy - rad_s), (cx, cy + rad_s), color, 2, cv2.LINE_AA)
    return out


def _crossfade(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    u = max(0.0, min(1.0, float(t)))
    if u <= 1e-4:
        return a
    if u >= 1.0 - 1e-4:
        return b
    w = u * u * (3.0 - 2.0 * u)
    return np.clip(np.rint(a.astype(np.float32) * (1.0 - w) + b.astype(np.float32) * w), 0, 255).astype(np.uint8)


def _save_webp_anim(frames: list[np.ndarray], out_path: Path, *, fps: int = FPS, loop: bool = True) -> None:
    pil_frames = [
        Image.fromarray(cv2.resize(f, (ANIM_SIZE, ANIM_SIZE), interpolation=cv2.INTER_AREA), mode='RGBA')
        for f in frames
    ]
    duration_ms = max(20, int(round(1000.0 / fps)))
    pil_frames[0].save(
        out_path,
        format='WEBP',
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0 if loop else 1,
        quality=82,
        method=4,
    )


def build_all() -> dict:
    story = np.array(Image.open(STORY_PATH).convert('RGB'))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STILLS_DIR.mkdir(parents=True, exist_ok=True)

    # Exact unclipped inner storyboard cells (zero ear clipping, zero badge artifacts!)
    s_idle_1 = _extract_transparent_kitten(story[190:435, 295:630], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.0, 0.45, 0.25, 0.72)))
    s_idle_2 = _extract_transparent_kitten(story[190:435, 725:1060], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.0, 0.45, 0.25, 0.72)))
    s_idle_3 = _extract_transparent_kitten(story[190:435, 1155:1490], erase_rects=((0.0, 0.0, 0.25, 0.14),))
    s_idle_4 = _extract_transparent_kitten(
        story[190:435, 1585:1920],
        erase_rects=((0.0, 0.0, 0.25, 0.14), (0.0, 0.18, 0.23, 0.85), (0.80, 0.18, 1.0, 0.85)),
    )

    s_work_1 = _extract_transparent_kitten(story[500:735, 295:640], erase_rects=((0.0, 0.0, 0.22, 0.14),), has_laptop=True)
    s_work_2 = _extract_transparent_kitten(story[500:735, 725:1070], erase_rects=((0.0, 0.0, 0.22, 0.14),), has_laptop=True)
    s_work_3 = _extract_transparent_kitten(
        story[500:735, 1155:1500],
        erase_rects=((0.0, 0.0, 0.22, 0.14), (0.80, 0.44, 1.0, 0.70)),
        has_laptop=True,
    )
    s_work_4 = _extract_transparent_kitten(story[500:735, 1585:1930], erase_rects=((0.0, 0.0, 0.22, 0.14),), has_laptop=True)

    s_succ_1 = _extract_transparent_kitten(story[796:1025, 295:630], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.72, 0.0, 1.0, 0.22)))
    s_succ_2 = _extract_transparent_kitten(story[796:1025, 725:1060], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.72, 0.0, 1.0, 0.22)))
    s_err_1 = _extract_transparent_kitten(story[796:1025, 1155:1490], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.72, 0.0, 1.0, 0.22)))
    s_err_2 = _extract_transparent_kitten(story[796:1025, 1585:1920], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.72, 0.0, 1.0, 0.22)))

    stills = {
        'mascot_idle.png': s_idle_1,
        'mascot_working_analyzing.png': s_work_1,
        'mascot_working_rough_cut.png': s_work_2,
        'mascot_working_beauty_color.png': s_work_3,
        'mascot_working_music.png': s_work_4,
        'mascot_working_exporting.png': s_work_1,
        'mascot_success.png': s_succ_1,
        'mascot_error.png': s_err_2,
    }
    for fname, img in stills.items():
        Image.fromarray(img, mode='RGBA').save(STILLS_DIR / fname, format='PNG', optimize=True)

    # 1. IDLE (4.0s = 96 frames @ 24fps)
    idle_frames = []
    for i in range(96):
        u = i / 96.0
        breath = math.sin(2.0 * math.pi * 2.0 * u)
        sy, sx, dy = 1.0 + 0.014 * breath, 1.0 - 0.008 * breath, -2.5 * breath
        if u < 0.24:
            base = s_idle_1
        elif u < 0.28:
            base = _crossfade(s_idle_1, s_idle_2, (u - 0.24) / 0.04)
        elif u < 0.35:
            base = s_idle_2
        elif u < 0.40:
            base = _crossfade(s_idle_2, s_idle_1, (u - 0.35) / 0.05)
        elif u < 0.50:
            base = _crossfade(s_idle_1, s_idle_3, (u - 0.40) / 0.10)
        elif u < 0.70:
            base = s_idle_3
        elif u < 0.80:
            base = _crossfade(s_idle_3, s_idle_4, (u - 0.70) / 0.10)
        elif u < 0.90:
            base = s_idle_4
        else:
            base = _crossfade(s_idle_4, s_idle_1, (u - 0.90) / 0.10)
        idle_frames.append(_warp_pose(base, dy_px=dy, scale_x=sx, scale_y=sy, rot_deg=1.4 * math.sin(2.0 * math.pi * u)))
    _save_webp_anim(idle_frames, OUT_DIR / 'mascot_idle_loop.webp', fps=FPS, loop=True)

    # 2. WORKING.ANALYZING (2.0s = 48 frames)
    ana_frames = [
        _warp_pose(
            _crossfade(s_work_1, s_work_4, 0.5 - 0.5 * math.cos(2.0 * math.pi * (i / 48.0))) if i > 26 else s_work_1,
            dx_px=3.0 * math.sin(4.0 * math.pi * i / 48.0),
            dy_px=-2.0 * math.sin(2.0 * math.pi * i / 48.0),
            scale_y=1.0 + 0.012 * math.sin(2.0 * math.pi * i / 48.0),
            rot_deg=1.6 * math.sin(4.0 * math.pi * i / 48.0),
            glow_boost=0.22 * (0.5 + 0.5 * math.sin(4.0 * math.pi * i / 48.0)),
        )
        for i in range(48)
    ]
    _save_webp_anim(ana_frames, OUT_DIR / 'mascot_working_analyzing_loop.webp', fps=FPS, loop=True)

    # 3. WORKING.ROUGH_CUT (2.0s = 48 frames)
    rc_frames = []
    for i in range(48):
        u = i / 48.0
        base = (
            _crossfade(s_work_1, s_work_2, u / 0.25) if u < 0.25 else
            _crossfade(s_work_2, s_work_3, (u - 0.25) / 0.30) if u < 0.55 else
            _crossfade(s_work_3, s_work_4, (u - 0.55) / 0.25) if u < 0.80 else
            _crossfade(s_work_4, s_work_1, (u - 0.80) / 0.20)
        )
        tap = math.sin(2.0 * math.pi * 6.0 * u)
        rc_frames.append(_warp_pose(base, dy_px=-3.2 * abs(tap), scale_x=1.0 + 0.008 * tap, scale_y=1.0 - 0.010 * tap, rot_deg=1.1 * math.sin(4.0 * math.pi * u), glow_boost=0.18 * abs(tap)))
    _save_webp_anim(rc_frames, OUT_DIR / 'mascot_working_rough_cut_loop.webp', fps=FPS, loop=True)

    # 4. WORKING.BEAUTY_COLOR (2.0s = 48 frames)
    bc_frames = [
        _warp_pose(
            _crossfade(s_work_3, s_work_1, 0.5 - 0.5 * math.cos(2.0 * math.pi * (i / 48.0))),
            dx_px=2.2 * math.sin(2.0 * math.pi * i / 48.0),
            dy_px=-1.8 * math.cos(4.0 * math.pi * i / 48.0),
            rot_deg=2.8 * math.sin(2.0 * math.pi * i / 48.0),
            scale_y=1.0 + 0.010 * math.sin(2.0 * math.pi * i / 48.0),
            glow_boost=0.16 * (0.5 + 0.5 * math.sin(2.0 * math.pi * i / 48.0)),
        )
        for i in range(48)
    ]
    _save_webp_anim(bc_frames, OUT_DIR / 'mascot_working_beauty_color_loop.webp', fps=FPS, loop=True)

    # 5. WORKING.MUSIC (2.0s = 48 frames)
    mus_frames = []
    for i in range(48):
        u = i / 48.0
        beat = abs(math.sin(4.0 * math.pi * u))
        sway = math.sin(4.0 * math.pi * u)
        base = _crossfade(s_work_2, s_work_4, 0.5 - 0.5 * math.cos(2.0 * math.pi * u))
        mus_frames.append(_warp_pose(base, dx_px=3.5 * sway, dy_px=-5.5 * (beat ** 1.5), scale_x=1.0 + 0.015 * (1.0 - beat), scale_y=1.0 + 0.020 * beat, rot_deg=3.0 * sway, glow_boost=0.25 * beat))
    _save_webp_anim(mus_frames, OUT_DIR / 'mascot_working_music_loop.webp', fps=FPS, loop=True)

    # 6. WORKING.EXPORTING (3.0s = 72 frames)
    exp_frames = [
        _warp_pose(
            s_work_1,
            dy_px=-1.5 * math.sin(2.0 * math.pi * i / 72.0),
            scale_y=1.0 + 0.008 * math.sin(2.0 * math.pi * i / 72.0),
            scale_x=1.0 - 0.005 * math.sin(2.0 * math.pi * i / 72.0),
            glow_boost=0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * i / 72.0)),
        )
        for i in range(72)
    ]
    _save_webp_anim(exp_frames, OUT_DIR / 'mascot_working_exporting_loop.webp', fps=FPS, loop=True)

    # 7. SUCCESS ENTER (1.2s = 28 frames)
    suc_frames = []
    for i in range(28):
        u = i / 27.0
        pop = math.sin(min(1.0, u * 1.6) * math.pi)
        base = s_succ_1 if u < 0.52 else (_crossfade(s_succ_1, s_succ_2, (u - 0.52) / 0.16) if u < 0.68 else s_succ_2)
        suc_frames.append(_warp_pose(base, dy_px=-12.0 * pop, scale_x=1.0 + 0.03 * pop, scale_y=1.0 + 0.045 * pop, rot_deg=2.2 * math.sin(u * math.pi * 2.0), sparkle_phase=u))
    _save_webp_anim(suc_frames, OUT_DIR / 'mascot_success_enter.webp', fps=FPS, loop=False)

    # 8. ERROR ENTER (1.0s = 24 frames) + ERROR LOOP (3.0s = 72 frames)
    err_enter = [_warp_pose(_crossfade(s_err_1, s_err_2, i / 23.0), dy_px=3.0 * (i / 23.0), rot_deg=-3.2 * math.sin((i / 23.0) * math.pi * 0.5)) for i in range(24)]
    _save_webp_anim(err_enter, OUT_DIR / 'mascot_error_enter.webp', fps=FPS, loop=False)

    err_loop = [_warp_pose(s_err_2, dy_px=3.0 - 1.5 * math.sin(2.0 * math.pi * i / 72.0), scale_y=1.0 + 0.008 * math.sin(2.0 * math.pi * i / 72.0), rot_deg=-3.2 + 1.1 * math.sin(2.0 * math.pi * i / 72.0)) for i in range(72)]
    _save_webp_anim(err_loop, OUT_DIR / 'mascot_error_loop.webp', fps=FPS, loop=True)

    manifest = {
        'version': 1,
        'transition_ms': 250,
        'states': {
            'idle': {'loop': 'mascot_idle_loop.webp', 'fps': FPS, 'still': 'stills/mascot_idle.png'},
            'working.analyzing': {'loop': 'mascot_working_analyzing_loop.webp', 'fps': FPS, 'still': 'stills/mascot_working_analyzing.png'},
            'working.rough_cut': {'loop': 'mascot_working_rough_cut_loop.webp', 'fps': FPS, 'still': 'stills/mascot_working_rough_cut.png'},
            'working.beauty_color': {'loop': 'mascot_working_beauty_color_loop.webp', 'fps': FPS, 'still': 'stills/mascot_working_beauty_color.png'},
            'working.music': {'loop': 'mascot_working_music_loop.webp', 'fps': FPS, 'still': 'stills/mascot_working_music.png'},
            'working.exporting': {'loop': 'mascot_working_exporting_loop.webp', 'fps': FPS, 'still': 'stills/mascot_working_exporting.png'},
            'success': {'enter': 'mascot_success_enter.webp', 'fps': FPS, 'then': 'idle', 'still': 'stills/mascot_success.png'},
            'error': {'enter': 'mascot_error_enter.webp', 'loop': 'mascot_error_loop.webp', 'fps': FPS, 'still': 'stills/mascot_error.png'},
        },
    }
    (OUT_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    m = build_all()
    total_kb = sum(p.stat().st_size for p in OUT_DIR.rglob('*') if p.is_file()) / 1024.0
    print(f'Rebuilt clean mascot assets ({len(m["states"])} states, total {total_kb:.1f} KB)')
