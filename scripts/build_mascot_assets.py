"""Build silky-smooth 30 fps Live2D-style AI 3D Mascot assets for CutCat Studio.

Eliminates ALL pose-crossfade ghosting and loop-seam jumps by:
  1. Extracting crisp 512x512 transparent master character cutouts (pinned paws + laptop intact).
  2. Keeping the glowing lavender floor aura rock-solid on the ground (never tilts!).
  3. Animating each state via continuous articulated 2.5D Live2D non-rigid UV mesh deformation
     (anchored base, organic chest breathing, phase-delayed head tilt & ear sway, natural quick
     eyelid blink, rhythmic paw-typing micro-bounce, pulsing mint CutCat logo glow & rising sparkles)
     with exact 0..2*pi periodic closure at 30 fps.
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
FPS = 30


def _extract_character_only(
    rgb_crop: np.ndarray,
    *,
    erase_rects: tuple[tuple[float, float, float, float], ...] = (),
    has_laptop: bool = False,
    pad_frac: float = 0.08,
) -> np.ndarray:
    """Clean border-seeded Lab matte placing ONLY the character (+ laptop) onto a 512x512 RGBA canvas."""
    src = rgb_crop.copy()
    h, w = src.shape[:2]

    bg_samples = np.concatenate([
        src[4:16, 4:w // 6].reshape(-1, 3),
        src[4:16, (5 * w) // 6:w - 4].reshape(-1, 3),
        src[h // 3:(2 * h) // 3, 4:14].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(bg_samples, axis=0).astype(np.float32)

    for (x0f, y0f, x1f, y1f) in erase_rects:
        x0, y0 = max(0, int(x0f * w)), max(0, int(y0f * h))
        x1, y1 = min(w, int(x1f * w)), min(h, int(y1f * h))
        if x1 > x0 and y1 > y0:
            src[y0:y1, x0:x1] = bg_rgb.astype(np.uint8)

    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_rgb.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    d_lab = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    is_bg_color = (
        (d_lab < 32.0)
        | ((hue >= 112.0) & (hue <= 152.0) & (val < 122.0) & (sat > 85.0))
        | ((val < 78.0) & (d_lab < 44.0))
    )

    laptop_protect = np.zeros((h, w), dtype=bool)
    if has_laptop:
        mint = (hue >= 62.0) & (hue <= 106.0) & (sat > 75.0) & (val > 85.0)
        mys, mxs = np.where(mint)
        if mys.size > 15:
            lx0, lx1 = int(mxs.min()), int(mxs.max())
            ly0, ly1 = int(mys.min()), int(mys.max())
            lcx = 0.5 * (lx0 + lx1)
            lcy = 0.5 * (ly0 + ly1)
            lw = max(28.0, float(lx1 - lx0))
            lh = max(26.0, float(ly1 - ly0))
            pts = np.array([
                [int(lcx - lw * 1.35), int(lcy - lh * 0.95)],
                [int(lcx + lw * 1.38), int(lcy - lh * 1.15)],
                [int(lcx + lw * 1.18), int(lcy + lh * 1.18)],
                [int(lcx - lw * 1.95), int(lcy + lh * 1.28)],
                [int(lcx - lw * 2.15), int(lcy + lh * 0.72)],
            ], dtype=np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            mask_poly = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask_poly, pts, 255)
            laptop_protect = (mask_poly > 0)

    bg_candidate = (is_bg_color & (~laptop_protect)).astype(np.uint8) * 255
    bg_candidate[0, :] = 255
    bg_candidate[-1, :] = 255
    bg_candidate[:, 0] = 255
    bg_candidate[:, -1] = 255

    _n_bg, bg_lbls = cv2.connectedComponents(bg_candidate, connectivity=4)
    border_labels = set(np.unique(np.concatenate([
        bg_lbls[0, :], bg_lbls[-1, :], bg_lbls[:, 0], bg_lbls[:, -1],
    ])))
    border_labels.discard(0)
    fg_bin = (~np.isin(bg_lbls, list(border_labels))).astype(np.uint8) * 255

    num_fg, fg_lbls, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_fg > 1:
        main_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_bin = np.where(fg_lbls == main_lbl, 255, 0).astype(np.uint8)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k3, iterations=1)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k3, iterations=1)

    alpha = cv2.GaussianBlur(fg_bin.astype(np.float32) / 255.0, (0, 0), sigmaX=1.35)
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

    canvas = np.zeros((STILL_SIZE, STILL_SIZE, 4), dtype=np.uint8)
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
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def _compose_on_pinned_floor(char_rgba: np.ndarray, *, aura_pulse: float = 0.0, tint_rgb: tuple[int, int, int] = (152, 128, 255)) -> np.ndarray:
    """Composite warped character cleanly over a rock-solid grounded floor aura ring."""
    h, w = char_rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ex = (xx - w * 0.50) / (w * (0.36 + 0.015 * aura_pulse))
    ey = (yy - h * 0.86) / (h * 0.068)
    ed = np.sqrt(ex * ex + ey * ey)
    halo_a = np.clip(1.0 - ed, 0.0, 1.0) ** 2.2 * (0.36 + 0.10 * aura_pulse)
    ring = np.exp(-((ed - 0.78) / 0.095) ** 2) * (0.24 + 0.12 * aura_pulse)
    floor_a = np.clip(halo_a + ring, 0.0, 0.58)

    out = np.zeros((h, w, 4), dtype=np.float32)
    out[:, :, 0] = tint_rgb[0]
    out[:, :, 1] = tint_rgb[1]
    out[:, :, 2] = tint_rgb[2]
    out[:, :, 3] = floor_a

    fg = char_rgba.astype(np.float32)
    fa = fg[:, :, 3:4] / 255.0
    ba = out[:, :, 3:4]
    out_a = fa + ba * (1.0 - fa)
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (fg[:, :, :3] * fa + out[:, :, :3] * ba * (1.0 - fa)) / safe_a
    res = np.empty((h, w, 4), dtype=np.uint8)
    res[:, :, :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    res[:, :, 3] = np.clip(np.rint(out_a[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
    return res


def _live2d_deform(
    char_rgba: np.ndarray,
    *,
    breath: float = 0.0,       # -1 .. +1 torso chest breathing
    head_sway: float = 0.0,    # -1 .. +1 gentle horizontal head/ear tilt
    head_nod: float = 0.0,     # -1 .. +1 subtle vertical nod/bounce
    ear_perk: float = 0.0,     # -1 .. +1 ear tip flutter
    hop_px: float = 0.0,       # vertical jump/bounce in px (positive = upward)
    blink_amt: float = 0.0,    # 0 .. 1 natural eyelid close squash
    glow_boost: float = 0.0,   # mint CutCat logo & screen pulse
    sparkle_u: float = -1.0,   # 0 .. 1 periodic rising ambient sparkles
    aura_pulse: float = 0.0,
    aura_tint: tuple[int, int, int] = (152, 128, 255),
) -> np.ndarray:
    """Articulated 2.5D Live2D-style non-rigid UV mesh deformation (zero seam, zero ghosting)."""
    h, w = char_rgba.shape[:2]
    # Work at ANIM_SIZE for fast, razor-sharp cubic remap
    if h != ANIM_SIZE or w != ANIM_SIZE:
        base = cv2.resize(char_rgba, (ANIM_SIZE, ANIM_SIZE), interpolation=cv2.INTER_AREA)
    else:
        base = char_rgba
    sz = ANIM_SIZE
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    nx = (xx - sz * 0.5) / (sz * 0.5)   # -1 .. +1
    ny = yy / float(sz)                  # 0 (top) .. 1 (bottom)

    # Smooth articulation weights:
    # 1. Feet/paws anchored near y >= 0.80 -> anchor_w goes 0 at bottom to 1 above waist
    anchor_w = np.clip((0.84 - ny) / 0.42, 0.0, 1.0)
    anchor_w = anchor_w * anchor_w * (3.0 - 2.0 * anchor_w)

    # 2. Head & ears region weight (y < 0.56)
    head_w = np.clip((0.58 - ny) / 0.28, 0.0, 1.0)
    head_w = head_w * head_w * (3.0 - 2.0 * head_w)

    # 3. Ear tips weight (top corners: y < 0.34 & |nx| > 0.14)
    ear_w = np.clip((0.36 - ny) / 0.18, 0.0, 1.0) * np.clip((np.abs(nx) - 0.12) / 0.28, 0.0, 1.0)

    # 4. Torso breathing bulge (mid region 0.42..0.78)
    torso_w = np.exp(-((ny - 0.60) / 0.16) ** 2)

    # Inverse-map pixel displacements (dx, dy in pixels):
    # Breathing lifts upper body smoothly and widens chest subtly
    dy = -breath * 3.4 * anchor_w + head_nod * 3.2 * head_w + hop_px
    dx = -head_sway * 5.2 * head_w - breath * 2.2 * nx * torso_w

    # Gentle head rotation around neck pivot (0.5, 0.56)
    theta = math.radians(head_sway * 3.4)
    if abs(theta) > 1e-4:
        px, py = sz * 0.5, sz * 0.56
        rx = xx - px
        ry = yy - py
        ct, st = math.cos(theta), math.sin(theta)
        rot_dx = (rx * ct - ry * st + px) - xx
        rot_dy = (rx * st + ry * ct + py) - yy
        dx = dx + rot_dx * head_w
        dy = dy + rot_dy * head_w

    # Cute ear perk micro-flutter
    if abs(ear_perk) > 1e-4:
        dx = dx - np.sign(nx) * ear_perk * 2.6 * ear_w
        dy = dy - ear_perk * 2.8 * ear_w

    # Natural organic eyelid blink: gently compresses upper/lower eye band vertically around y~0.42
    if blink_amt > 1e-3:
        eye_band = np.exp(-((ny - 0.415) / 0.042) ** 2) * np.exp(-((np.abs(nx) - 0.21) / 0.16) ** 2)
        dy = dy + (ny - 0.415) * (sz * 1.15) * blink_amt * eye_band

    map_x = (xx - dx).astype(np.float32)
    map_y = (yy - dy).astype(np.float32)

    warped = cv2.remap(
        base, map_x, map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    # Pulse glowing mint-green CutCat logo on the laptop screen
    if abs(glow_boost) > 1e-3:
        hsv = cv2.cvtColor(warped[:, :, :3], cv2.COLOR_RGB2HSV)
        mint = (hsv[:, :, 0] >= 62) & (hsv[:, :, 0] <= 106) & (hsv[:, :, 1] > 65) & (warped[:, :, 3] > 100)
        if np.any(mint):
            rgb_f = warped[:, :, :3].astype(np.float32)
            rgb_f[mint] = np.clip(rgb_f[mint] * (1.0 + glow_boost) + glow_boost * 28.0, 0, 255)
            warped[:, :, :3] = rgb_f.astype(np.uint8)

    composed = _compose_on_pinned_floor(warped, aura_pulse=aura_pulse, tint_rgb=aura_tint)

    # Smooth periodic floating sparkles (exact 0..1 wraparound)
    if sparkle_u >= 0.0:
        specs = (
            (0.18, 0.42, 0.00), (0.84, 0.36, 0.25), (0.14, 0.60, 0.50),
            (0.86, 0.55, 0.75), (0.28, 0.22, 0.38), (0.76, 0.20, 0.66),
        )
        for fx, fy, phase_off in specs:
            p = (sparkle_u + phase_off) % 1.0
            a = math.sin(p * math.pi) ** 1.4
            if a > 0.08:
                cx = int(round(fx * sz))
                cy = int(round((fy - p * 0.10) * sz))
                rad = max(2, int(round(5.0 * a)))
                col = (232, 248, 255, int(round(215 * a)))
                cv2.line(composed, (cx - rad, cy), (cx + rad, cy), col, 2, cv2.LINE_AA)
                cv2.line(composed, (cx, cy - rad), (cx, cy + rad), col, 2, cv2.LINE_AA)
    return composed


def _blink_curve(u: float, center: float = 0.48, half_w: float = 0.045) -> float:
    d = abs(u - center)
    if d >= half_w:
        return 0.0
    t = 1.0 - (d / half_w)
    return t * t * (3.0 - 2.0 * t)


def _save_webp_anim(frames: list[np.ndarray], out_path: Path, *, fps: int = FPS, loop: bool = True) -> None:
    pil_frames = [Image.fromarray(f, mode='RGBA') for f in frames]
    duration_ms = max(20, int(round(1000.0 / fps)))
    pil_frames[0].save(
        out_path,
        format='WEBP',
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0 if loop else 1,
        quality=84,
        method=4,
    )


def build_all() -> dict:
    story = np.array(Image.open(STORY_PATH).convert('RGB'))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STILLS_DIR.mkdir(parents=True, exist_ok=True)

    # Extract ultra-clean character-only cutouts (no floor aura baked in so aura stays rock-solid pinned!)
    c_idle = _extract_character_only(story[190:435, 295:630], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.0, 0.45, 0.25, 0.72)))
    c_work_1 = _extract_character_only(story[500:735, 295:640], erase_rects=((0.0, 0.0, 0.22, 0.14),), has_laptop=True)
    c_work_2 = _extract_character_only(story[500:735, 725:1070], erase_rects=((0.0, 0.0, 0.22, 0.14),), has_laptop=True)
    c_work_3 = _extract_character_only(
        story[500:735, 1155:1500],
        erase_rects=((0.0, 0.0, 0.22, 0.14), (0.80, 0.44, 1.0, 0.70)),
        has_laptop=True,
    )
    c_work_4 = _extract_character_only(story[500:735, 1585:1930], erase_rects=((0.0, 0.0, 0.22, 0.14),), has_laptop=True)
    c_succ = _extract_character_only(story[796:1025, 295:630], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.72, 0.0, 1.0, 0.22)))
    c_err = _extract_character_only(story[796:1025, 1585:1920], erase_rects=((0.0, 0.0, 0.25, 0.14), (0.72, 0.0, 1.0, 0.22)))

    stills = {
        'mascot_idle.png': _compose_on_pinned_floor(c_idle),
        'mascot_working_analyzing.png': _compose_on_pinned_floor(c_work_1),
        'mascot_working_rough_cut.png': _compose_on_pinned_floor(c_work_2),
        'mascot_working_beauty_color.png': _compose_on_pinned_floor(c_work_3),
        'mascot_working_music.png': _compose_on_pinned_floor(c_work_4),
        'mascot_working_exporting.png': _compose_on_pinned_floor(c_work_1),
        'mascot_success.png': _compose_on_pinned_floor(c_succ, aura_pulse=0.7, tint_rgb=(110, 231, 183)),
        'mascot_error.png': _compose_on_pinned_floor(c_err, aura_pulse=0.5, tint_rgb=(244, 114, 182)),
    }
    for fname, img in stills.items():
        Image.fromarray(img, mode='RGBA').save(STILLS_DIR / fname, format='PNG', optimize=True)

    # 1. IDLE (3.0s = 90 frames @ 30fps): smooth breathing + phase-delayed head/ear sway + organic double-blink
    idle_frames = []
    for i in range(90):
        u = i / 90.0
        th = 2.0 * math.pi * u
        blink = max(_blink_curve(u, 0.36, 0.042), _blink_curve(u, 0.78, 0.038))
        idle_frames.append(_live2d_deform(
            c_idle,
            breath=math.sin(th * 2.0),
            head_sway=0.65 * math.sin(th - 0.45),
            head_nod=0.35 * math.sin(th * 2.0 - 0.6),
            ear_perk=0.55 * math.sin(th * 3.0 - 0.9),
            blink_amt=blink,
            aura_pulse=0.5 + 0.5 * math.sin(th * 2.0),
        ))
    _save_webp_anim(idle_frames, OUT_DIR / 'mascot_idle_loop.webp', fps=FPS, loop=True)

    # 2. WORKING.ANALYZING (2.0s = 60 frames @ 30fps): attentive scanning tilt + glowing CutCat laptop pulse
    ana_frames = []
    for i in range(60):
        u = i / 60.0
        th = 2.0 * math.pi * u
        ana_frames.append(_live2d_deform(
            c_work_1,
            breath=0.8 * math.sin(th * 2.0),
            head_sway=0.85 * math.sin(th),
            head_nod=0.45 * math.sin(th * 2.0 - 0.4),
            ear_perk=0.70 * math.sin(th * 2.0 - 0.8),
            blink_amt=_blink_curve(u, 0.62, 0.045),
            glow_boost=0.32 * (0.5 + 0.5 * math.sin(th * 2.0)),
            aura_pulse=0.5 + 0.5 * math.sin(th * 2.0),
        ))
    _save_webp_anim(ana_frames, OUT_DIR / 'mascot_working_analyzing_loop.webp', fps=FPS, loop=True)

    # 3. WORKING.ROUGH_CUT (1.6s = 48 frames @ 30fps): brisk rhythmic keyboard typing micro-bounce
    rc_frames = []
    for i in range(48):
        u = i / 48.0
        th = 2.0 * math.pi * u
        tap = 0.5 - 0.5 * math.cos(th * 4.0)
        rc_frames.append(_live2d_deform(
            c_work_2,
            breath=0.7 * math.sin(th * 2.0),
            head_sway=0.55 * math.sin(th * 2.0),
            head_nod=0.65 * tap,
            ear_perk=0.80 * math.sin(th * 4.0 - 0.5),
            hop_px=2.4 * tap,
            glow_boost=0.28 * tap,
            aura_pulse=0.4 + 0.6 * tap,
        ))
    _save_webp_anim(rc_frames, OUT_DIR / 'mascot_working_rough_cut_loop.webp', fps=FPS, loop=True)

    # 4. WORKING.BEAUTY_COLOR (2.0s = 60 frames @ 30fps): artistic head tilt + sparkles + warm lavender pulse
    bc_frames = []
    for i in range(60):
        u = i / 60.0
        th = 2.0 * math.pi * u
        bc_frames.append(_live2d_deform(
            c_work_3,
            breath=0.85 * math.sin(th),
            head_sway=0.95 * math.sin(th - 0.3),
            head_nod=0.35 * math.cos(th * 2.0),
            ear_perk=0.65 * math.sin(th * 2.0 - 0.7),
            glow_boost=0.25 * (0.5 + 0.5 * math.sin(th * 2.0)),
            sparkle_u=u,
            aura_pulse=0.5 + 0.5 * math.sin(th * 2.0),
        ))
    _save_webp_anim(bc_frames, OUT_DIR / 'mascot_working_beauty_color_loop.webp', fps=FPS, loop=True)

    # 5. WORKING.MUSIC (1.6s = 48 frames @ 30fps): upbeat tempo bob & musical groove sway
    mus_frames = []
    for i in range(48):
        u = i / 48.0
        th = 2.0 * math.pi * u
        beat = (0.5 - 0.5 * math.cos(th * 4.0)) ** 1.3
        mus_frames.append(_live2d_deform(
            c_work_4,
            breath=0.75 * math.sin(th * 2.0),
            head_sway=1.05 * math.sin(th * 2.0),
            head_nod=0.70 * beat,
            ear_perk=0.90 * math.sin(th * 4.0 - 0.4),
            hop_px=4.8 * beat,
            glow_boost=0.34 * beat,
            sparkle_u=u,
            aura_pulse=0.35 + 0.65 * beat,
        ))
    _save_webp_anim(mus_frames, OUT_DIR / 'mascot_working_music_loop.webp', fps=FPS, loop=True)

    # 6. WORKING.EXPORTING (2.4s = 72 frames @ 30fps): steady focused rendering glow
    exp_frames = []
    for i in range(72):
        u = i / 72.0
        th = 2.0 * math.pi * u
        exp_frames.append(_live2d_deform(
            c_work_1,
            breath=0.65 * math.sin(th * 2.0),
            head_sway=0.40 * math.sin(th),
            head_nod=0.25 * math.sin(th * 2.0),
            blink_amt=_blink_curve(u, 0.52, 0.042),
            glow_boost=0.38 * (0.5 + 0.5 * math.sin(th * 3.0)),
            sparkle_u=u,
            aura_pulse=0.45 + 0.55 * math.sin(th * 2.0),
            aura_tint=(94, 234, 212),
        ))
    _save_webp_anim(exp_frames, OUT_DIR / 'mascot_working_exporting_loop.webp', fps=FPS, loop=True)

    # 7. SUCCESS ENTER (1.3s = 39 frames @ 30fps): joyful elastic celebration hop + mint sparkles
    suc_frames = []
    for i in range(39):
        u = i / 38.0
        hop = math.sin(min(1.0, u * 1.45) * math.pi) ** 1.15
        suc_frames.append(_live2d_deform(
            c_succ,
            breath=0.8 * math.sin(u * math.pi * 2.0),
            head_sway=0.75 * math.sin(u * math.pi * 2.0),
            head_nod=-0.5 * hop,
            ear_perk=1.0 * hop,
            hop_px=9.5 * hop,
            sparkle_u=u,
            aura_pulse=0.6 + 0.4 * hop,
            aura_tint=(110, 231, 183),
        ))
    _save_webp_anim(suc_frames, OUT_DIR / 'mascot_success_enter.webp', fps=FPS, loop=False)

    # 8. ERROR ENTER (0.9s = 27 frames) + ERROR LOOP (2.4s = 72 frames): gentle empathetic head tilt
    err_enter = []
    for i in range(27):
        u = i / 26.0
        ease = u * u * (3.0 - 2.0 * u)
        err_enter.append(_live2d_deform(
            c_err,
            breath=0.4 * math.sin(u * math.pi),
            head_sway=-0.85 * ease,
            head_nod=0.45 * ease,
            ear_perk=-0.65 * ease,
            aura_pulse=0.5 * ease,
            aura_tint=(244, 114, 182),
        ))
    _save_webp_anim(err_enter, OUT_DIR / 'mascot_error_enter.webp', fps=FPS, loop=False)

    err_loop = []
    for i in range(72):
        u = i / 72.0
        th = 2.0 * math.pi * u
        err_loop.append(_live2d_deform(
            c_err,
            breath=0.65 * math.sin(th * 2.0),
            head_sway=-0.85 + 0.25 * math.sin(th),
            head_nod=0.45 + 0.20 * math.sin(th * 2.0),
            ear_perk=-0.55 + 0.25 * math.sin(th),
            blink_amt=_blink_curve(u, 0.50, 0.045),
            aura_pulse=0.35 + 0.35 * math.sin(th * 2.0),
            aura_tint=(244, 114, 182),
        ))
    _save_webp_anim(err_loop, OUT_DIR / 'mascot_error_loop.webp', fps=FPS, loop=True)

    manifest = {
        'version': 2,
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
    print(f'Rebuilt silky-smooth 30fps Live2D mascot assets ({len(m["states"])} states, total {total_kb:.1f} KB)')
