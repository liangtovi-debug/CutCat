"""Offline Portrait Digital Makeup, Multi-Finish Lipstick, Hair Tint & Eye Catchlight Engine."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .face_detect import DetectedFace, detect_faces_rgb_u8
from .media import ffmpeg_binary
from .rich_text import _hex_rgba


LIPSTICK_FINISHES: tuple[tuple[str, str], ...] = (
    ('matte', 'Velvet Matte Lipstick'),
    ('velvet', 'Satin Natural Lipstick'),
    ('glossy', 'Dewy Glossy Lip Sheen'),
)


@dataclass(frozen=True)
class PortraitMakeupConfig:
    lipstick: float = 0.45            # 0.0 .. 1.0
    lipstick_hex: str = '#C84B5A'     # rose/coral/crimson/berry
    lipstick_finish: str = 'velvet'   # 'matte' | 'velvet' | 'glossy'
    blush: float = 0.28               # 0.0 .. 1.0 warm cheek blush
    blush_hex: str = '#E87A86'
    eyeshadow: float = 0.22           # 0.0 .. 1.0 subtle upper-lid shading
    eyeshadow_hex: str = '#8C5E58'
    catchlight: float = 0.50          # 0.0 .. 1.0 natural studio eye catchlight & clarity
    hair_tint: float = 0.0            # 0.0 .. 1.0 crown/side hair recolor tint
    hair_hex: str = '#5E3828'
    # Extended 9-Entity Studio Makeup controls (all default 0.0 for full backward compatibility)
    eyebrow: float = 0.0              # 0.0 .. 1.0 sculpted upper brow tint & density
    eyebrow_hex: str = '#3B2B23'
    eyeliner: float = 0.0             # 0.0 .. 1.0 upper lash-line definition & subtle wing
    eyeliner_hex: str = '#181416'
    contacts: float = 0.0             # 0.0 .. 1.0 iris contact lens tint preserving dark pupil
    contacts_hex: str = '#4F83B8'
    contour: float = 0.0              # 0.0 .. 1.0 nose bridge & cheekbone studio contour
    aegyo_sal: float = 0.0            # 0.0 .. 1.0 warm lower-lid highlight brighten
    foundation: float = 0.0           # 0.0 .. 1.0 even-tone complexion veil

    def is_default(self) -> bool:
        return (
            self.lipstick <= 1e-3 and self.blush <= 1e-3
            and self.eyeshadow <= 1e-3 and self.catchlight <= 1e-3
            and self.hair_tint <= 1e-3 and self.eyebrow <= 1e-3
            and self.eyeliner <= 1e-3 and self.contacts <= 1e-3
            and self.contour <= 1e-3 and self.aegyo_sal <= 1e-3
            and self.foundation <= 1e-3
        )


def _soft_light_tint(base_f: np.ndarray, target_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Luminance-preserving color blend that retains skin pores, lip creases and hair strands."""
    y = np.float32(0.2126) * base_f[..., 0] + np.float32(0.7152) * base_f[..., 1] + np.float32(0.0722) * base_f[..., 2]
    t_y = max(0.08, float(0.2126 * target_rgb[0] + 0.7152 * target_rgb[1] + 0.0722 * target_rgb[2]))
    # Blend luminance softly with target chroma so specular highlights & shadows stay intact
    tinted = np.clip(target_rgb[None, None, :] * (y[..., None] / np.float32(t_y)) * np.float32(0.72) + target_rgb[None, None, :] * np.float32(0.28), 0.0, 1.0)
    m = np.clip(mask, 0.0, 1.0)[..., None]
    return base_f * (np.float32(1.0) - m) + tinted * m


def _apply_makeup_to_face(img_f: np.ndarray, face: DetectedFace, cfg: PortraitMakeupConfig) -> np.ndarray:
    h, w = img_f.shape[:2]
    # Expand ROI generously to include crown hair if hair_tint > 0
    pad_top = int(round(face.h * (0.65 if cfg.hair_tint > 0.02 else 0.25)))
    pad_side = int(round(face.w * (0.45 if cfg.hair_tint > 0.02 else 0.20)))
    x0 = max(0, int(math.floor(face.x - pad_side)))
    y0 = max(0, int(math.floor(face.y - pad_top)))
    x1 = min(w, int(math.ceil(face.x + face.w + pad_side)))
    y1 = min(h, int(math.ceil(face.y + face.h * 1.25)))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return img_f

    roi = img_f[y0:y1, x0:x1].copy()
    rh, rw = roi.shape[:2]
    le = (face.left_eye[0] - x0, face.left_eye[1] - y0)
    re = (face.right_eye[0] - x0, face.right_eye[1] - y0)
    lm = (face.left_mouth[0] - x0, face.left_mouth[1] - y0)
    rm = (face.right_mouth[0] - x0, face.right_mouth[1] - y0)
    inter_eye = max(10.0, math.hypot(re[0] - le[0], re[1] - le[1]))
    mouth_w = max(8.0, math.hypot(rm[0] - lm[0], rm[1] - lm[1]))
    roll_deg = math.degrees(math.atan2(re[1] - le[1], re[0] - le[0]))

    # 1. Hair Tint (crown + side hair mask excluding face ellipse & bright background)
    if cfg.hair_tint > 0.02:
        hr, hg, hb, _ = _hex_rgba(cfg.hair_hex)
        hair_rgb = np.array([hr / 255.0, hg / 255.0, hb / 255.0], dtype=np.float32)
        crown_mask = np.zeros((rh, rw), dtype=np.float32)
        fcx = int(round(face.x + face.w * 0.5 - x0))
        fcy = int(round(face.y + face.h * 0.45 - y0))
        # Outer hair halo
        cv2.ellipse(crown_mask, (fcx, max(0, fcy - int(face.h * 0.14))), (int(face.w * 0.78), int(face.h * 0.82)), roll_deg, 0, 360, 1.0, -1)
        # Subtract inner face oval
        cv2.ellipse(crown_mask, (fcx, fcy), (int(face.w * 0.44), int(face.h * 0.52)), roll_deg, 0, 360, 0.0, -1)
        # Hair luminance prior (darker strands than bright blown background)
        luma = 0.2126 * roi[..., 0] + 0.7152 * roi[..., 1] + 0.0722 * roi[..., 2]
        hair_prior = np.clip((0.55 - luma) / 0.35, 0.0, 1.0).astype(np.float32)
        hm = cv2.GaussianBlur(crown_mask * hair_prior, (0, 0), sigmaX=max(2.0, inter_eye * 0.08))
        roi = _soft_light_tint(roi, hair_rgb, hm * float(np.clip(cfg.hair_tint, 0.0, 1.0)) * 0.65)

    # 2. Cheek Blush (soft radial glow below outer eyes, above mouth corners)
    if cfg.blush > 0.02:
        br, bg, bb, _ = _hex_rgba(cfg.blush_hex)
        blush_rgb = np.array([br / 255.0, bg / 255.0, bb / 255.0], dtype=np.float32)
        bmask = np.zeros((rh, rw), dtype=np.float32)
        for ex, ey, mx, my in ((le[0], le[1], lm[0], lm[1]), (re[0], re[1], rm[0], rm[1])):
            ck_x = int(round(ex * 0.58 + mx * 0.42))
            ck_y = int(round(ey * 0.52 + my * 0.48))
            cv2.ellipse(bmask, (ck_x, ck_y), (max(4, int(inter_eye * 0.24)), max(3, int(inter_eye * 0.15))), roll_deg, 0, 360, 1.0, -1)
        bmask = cv2.GaussianBlur(bmask, (0, 0), sigmaX=max(3.0, inter_eye * 0.16))
        roi = _soft_light_tint(roi, blush_rgb, bmask * float(np.clip(cfg.blush, 0.0, 1.0)) * 0.36)

    # 3. Upper-Eyelid Eyeshadow
    if cfg.eyeshadow > 0.02:
        er, eg, eb, _ = _hex_rgba(cfg.eyeshadow_hex)
        es_rgb = np.array([er / 255.0, eg / 255.0, eb / 255.0], dtype=np.float32)
        emask = np.zeros((rh, rw), dtype=np.float32)
        for ex, ey in (le, re):
            cv2.ellipse(emask, (int(round(ex)), int(round(ey - inter_eye * 0.09))), (max(4, int(inter_eye * 0.21)), max(2, int(inter_eye * 0.08))), roll_deg, 180, 360, 1.0, -1)
        emask = cv2.GaussianBlur(emask, (0, 0), sigmaX=max(2.0, inter_eye * 0.07))
        roi = _soft_light_tint(roi, es_rgb, emask * float(np.clip(cfg.eyeshadow, 0.0, 1.0)) * 0.45)

    # 4. Multi-Finish Lipstick (matte / velvet / glossy, lip-chroma gated so teeth stay clean)
    if cfg.lipstick > 0.02:
        lr, lg, lb, _ = _hex_rgba(cfg.lipstick_hex)
        lip_rgb = np.array([lr / 255.0, lg / 255.0, lb / 255.0], dtype=np.float32)
        mcx = int(round((lm[0] + rm[0]) * 0.5))
        mcy = int(round((lm[1] + rm[1]) * 0.5))
        lip_mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(lip_mask, (mcx, mcy), (max(5, int(mouth_w * 0.52)), max(3, int(mouth_w * 0.23))), roll_deg, 0, 360, 1.0, -1)
        # Gate out white teeth / bright gaps via mild red-minus-blue lip warmth prior
        lip_warm = np.clip((roi[..., 0] - roi[..., 2] - 0.02) / 0.14, 0.25, 1.0).astype(np.float32)
        lip_mask = cv2.GaussianBlur(lip_mask * lip_warm, (0, 0), sigmaX=max(1.5, mouth_w * 0.08))
        strength = float(np.clip(cfg.lipstick, 0.0, 1.0)) * (0.62 if cfg.lipstick_finish == 'matte' else 0.54)
        roi = _soft_light_tint(roi, lip_rgb, lip_mask * strength)
        if cfg.lipstick_finish == 'glossy':
            # Subtle specular highlight arc on center lower lip
            gloss_m = np.zeros((rh, rw), dtype=np.float32)
            cv2.ellipse(gloss_m, (mcx, int(round(mcy + mouth_w * 0.08))), (max(3, int(mouth_w * 0.24)), max(2, int(mouth_w * 0.07))), roll_deg, 0, 360, 1.0, -1)
            gloss_m = cv2.GaussianBlur(gloss_m, (0, 0), sigmaX=max(1.2, mouth_w * 0.05))
            roi = np.clip(roi + gloss_m[..., None] * np.float32(0.24 * cfg.lipstick), 0.0, 1.0)

    # 5. Studio Eye Catchlight Sparkle & Iris Clarity
    if cfg.catchlight > 0.02:
        cs = float(np.clip(cfg.catchlight, 0.0, 1.0))
        dot_r = max(1, int(round(inter_eye * 0.032)))
        for ex, ey in (le, re):
            # Bright natural key-light catchlight at upper-left 10-o'clock iris rim
            dx = int(round(ex - inter_eye * 0.035))
            dy = int(round(ey - inter_eye * 0.035))
            cmask = np.zeros((rh, rw), dtype=np.float32)
            if 0 <= dx < rw and 0 <= dy < rh:
                cv2.circle(cmask, (dx, dy), dot_r, 1.0, -1, cv2.LINE_AA)
                cmask = cv2.GaussianBlur(cmask, (0, 0), sigmaX=max(0.8, dot_r * 0.65))
                roi = np.clip(roi + cmask[..., None] * np.float32(0.58 * cs), 0.0, 1.0)

    # 6. Foundation Even-Tone Veil (soft_light complexion uniformity)
    if cfg.foundation > 0.02:
        from .blend_modes_27 import blend_rgb_f32
        fmask = np.zeros((rh, rw), dtype=np.float32)
        fcx = int(round(face.x + face.w * 0.5 - x0))
        fcy = int(round(face.y + face.h * 0.48 - y0))
        cv2.ellipse(fmask, (fcx, fcy), (max(6, int(face.w * 0.42)), max(6, int(face.h * 0.48))), roll_deg, 0, 360, 1.0, -1)
        fmask = cv2.GaussianBlur(fmask, (0, 0), sigmaX=max(4.0, inter_eye * 0.16))
        veil = np.full_like(roi, np.array([0.96, 0.88, 0.83], dtype=np.float32))
        blended = blend_rgb_f32(roi, veil, mode='soft_light', opacity=float(np.clip(cfg.foundation, 0.0, 1.0)) * 0.42)
        roi = roi * (1.0 - fmask[..., None]) + blended * fmask[..., None]

    # 7. Sculpted Eyebrow Tint & Arch Definition (multiply blend)
    if cfg.eyebrow > 0.02:
        from .blend_modes_27 import blend_rgb_f32
        br_r, br_g, br_b, _ = _hex_rgba(cfg.eyebrow_hex)
        brow_layer = np.full_like(roi, np.array([br_r / 255.0, br_g / 255.0, br_b / 255.0], dtype=np.float32))
        brmask = np.zeros((rh, rw), dtype=np.float32)
        for ex, ey in (le, re):
            cv2.ellipse(
                brmask,
                (int(round(ex)), int(round(ey - inter_eye * 0.24))),
                (max(5, int(inter_eye * 0.24)), max(2, int(inter_eye * 0.055))),
                roll_deg, 195, 345, 1.0, -1,
            )
        brmask = cv2.GaussianBlur(brmask, (0, 0), sigmaX=max(1.5, inter_eye * 0.045))
        mul_brow = blend_rgb_f32(roi, brow_layer, mode='multiply', opacity=float(np.clip(cfg.eyebrow, 0.0, 1.0)) * 0.65)
        roi = roi * (1.0 - brmask[..., None]) + mul_brow * brmask[..., None]

    # 8. Upper-Lash Eyeliner & Subtle Outer Wing (multiply blend)
    if cfg.eyeliner > 0.02:
        from .blend_modes_27 import blend_rgb_f32
        el_r, el_g, el_b, _ = _hex_rgba(cfg.eyeliner_hex)
        el_layer = np.full_like(roi, np.array([el_r / 255.0, el_g / 255.0, el_b / 255.0], dtype=np.float32))
        elmask = np.zeros((rh, rw), dtype=np.float32)
        for ex, ey in (le, re):
            cv2.ellipse(
                elmask,
                (int(round(ex)), int(round(ey - inter_eye * 0.03))),
                (max(4, int(inter_eye * 0.19)), max(2, int(inter_eye * 0.05))),
                roll_deg, 190, 355, 1.0, max(1, int(round(inter_eye * 0.03))),
            )
        elmask = cv2.GaussianBlur(elmask, (0, 0), sigmaX=max(1.0, inter_eye * 0.025))
        mul_el = blend_rgb_f32(roi, el_layer, mode='multiply', opacity=float(np.clip(cfg.eyeliner, 0.0, 1.0)) * 0.78)
        roi = roi * (1.0 - elmask[..., None]) + mul_el * elmask[..., None]

    # 9. Colored Contact Lenses (iris ring preserving dark pupil center)
    if cfg.contacts > 0.02:
        from .blend_modes_27 import blend_rgb_f32
        cr, cg, cb, _ = _hex_rgba(cfg.contacts_hex)
        iris_layer = np.full_like(roi, np.array([cr / 255.0, cg / 255.0, cb / 255.0], dtype=np.float32))
        imask = np.zeros((rh, rw), dtype=np.float32)
        iris_r = max(3, int(round(inter_eye * 0.095)))
        pupil_r = max(1, int(round(inter_eye * 0.038)))
        for ex, ey in (le, re):
            cv2.circle(imask, (int(round(ex)), int(round(ey))), iris_r, 1.0, -1, cv2.LINE_AA)
            cv2.circle(imask, (int(round(ex)), int(round(ey))), pupil_r, 0.0, -1, cv2.LINE_AA)
        imask = cv2.GaussianBlur(imask, (0, 0), sigmaX=max(0.8, iris_r * 0.25))
        # Gate to dark iris pixels so sclera whites stay clean
        luma_e = 0.2126 * roi[..., 0] + 0.7152 * roi[..., 1] + 0.0722 * roi[..., 2]
        iris_gate = np.clip((0.55 - luma_e) / 0.30, 0.15, 1.0).astype(np.float32)
        tinted_iris = blend_rgb_f32(roi, iris_layer, mode='color', opacity=float(np.clip(cfg.contacts, 0.0, 1.0)) * 0.72)
        m_i = (imask * iris_gate)[..., None]
        roi = roi * (1.0 - m_i) + tinted_iris * m_i

    # 10. Nose-Bridge & Jawline Studio Contouring + Under-Eye Aegyo-Sal Highlight
    if cfg.contour > 0.02:
        from .blend_modes_27 import blend_rgb_f32
        cmask = np.zeros((rh, rw), dtype=np.float32)
        mid_x = int(round((le[0] + re[0]) * 0.5))
        nose_y0 = int(round((le[1] + re[1]) * 0.5 + inter_eye * 0.08))
        nose_y1 = int(round((lm[1] + rm[1]) * 0.5 - inter_eye * 0.22))
        half_n = max(2, int(round(inter_eye * 0.12)))
        for side in (-1, 1):
            cv2.line(cmask, (mid_x + side * half_n, nose_y0), (mid_x + side * half_n, max(nose_y0 + 2, nose_y1)), 1.0, max(2, int(inter_eye * 0.05)))
        cmask = cv2.GaussianBlur(cmask, (0, 0), sigmaX=max(2.5, inter_eye * 0.09))
        shade = np.full_like(roi, np.array([0.62, 0.50, 0.44], dtype=np.float32))
        contoured = blend_rgb_f32(roi, shade, mode='multiply', opacity=float(np.clip(cfg.contour, 0.0, 1.0)) * 0.45)
        roi = roi * (1.0 - cmask[..., None]) + contoured * cmask[..., None]

    if cfg.aegyo_sal > 0.02:
        amask = np.zeros((rh, rw), dtype=np.float32)
        for ex, ey in (le, re):
            cv2.ellipse(
                amask,
                (int(round(ex)), int(round(ey + inter_eye * 0.13))),
                (max(4, int(inter_eye * 0.18)), max(2, int(inter_eye * 0.05))),
                roll_deg, 0, 180, 1.0, -1,
            )
        amask = cv2.GaussianBlur(amask, (0, 0), sigmaX=max(1.5, inter_eye * 0.06))
        roi = np.clip(roi + amask[..., None] * np.float32(0.16 * np.clip(cfg.aegyo_sal, 0.0, 1.0)), 0.0, 1.0)

    out = img_f.copy()
    out[y0:y1, x0:x1] = np.clip(roi, 0.0, 1.0)
    return out


def apply_portrait_makeup_rgb(rgb_u8: np.ndarray, cfg: PortraitMakeupConfig, *, faces=None) -> np.ndarray:
    """Apply offline digital portrait makeup (lipstick, blush, eyeshadow, hair tint, catchlight) to RGB frame."""
    if cfg.is_default():
        return rgb_u8
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    det = list(faces) if faces is not None else detect_faces_rgb_u8(img, score_threshold=0.40, max_side=640, max_faces=4)
    if not det:
        return img
    f32 = img.astype(np.float32) * np.float32(1.0 / 255.0)
    for face in det:
        f32 = _apply_makeup_to_face(f32, face, cfg)
    return np.clip(np.rint(f32 * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)


def render_portrait_makeup_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: PortraitMakeupConfig,
    *,
    max_frames: int = 600,
    cancel=None,
    progress=None,
) -> Path:
    """Render digital portrait makeup onto an MP4 preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for portrait makeup rendering')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_makeup_') as td:
        raw_v = Path(td) / 'makeup.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        idx = 0
        try:
            assert proc.stdin is not None
            while idx < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Portrait makeup cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_portrait_makeup_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Portrait makeup encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Portrait makeup audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
