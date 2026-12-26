"""Auto Hero-Frame Picker & High-Impact Video Thumbnail / Cover Designer."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from .face_detect import detect_faces_rgb_u8


ASPECT_SIZES: dict[str, tuple[int, int]] = {
    '16:9': (1280, 720),
    '3:4': (1080, 1440),
    '9:16': (1080, 1920),
    '1:1': (1080, 1080),
}


@dataclass(frozen=True)
class HeroFrameCandidate:
    time_sec: float
    score: float
    sharpness: float
    face_count: int
    exposure_score: float
    rgb_u8: np.ndarray


def pick_hero_frames(
    video_path: str | Path,
    *,
    count: int = 4,
    max_samples: int = 24,
) -> list[HeroFrameCandidate]:
    """Score evenly spaced video frames by focus sharpness, face presence & balanced exposure."""
    src = Path(video_path).expanduser()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video to pick cover hero frames.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
    if duration <= 0:
        cap.release()
        raise ValueError('Could not determine video duration for cover picker.')

    n_samples = max(count, min(max_samples, max(6, int(duration * 1.5))))
    candidates: list[HeroFrameCandidate] = []
    try:
        for i in range(n_samples):
            frac = (i + 0.5) / n_samples
            t_sec = frac * duration
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            mean_luma = float(np.mean(gray)) / 255.0
            # Penalize very dark or blown-out frames; sweet spot ~0.35..0.68
            exposure = max(0.0, 1.0 - abs(mean_luma - 0.50) * 2.1)
            faces = detect_faces_rgb_u8(rgb, score_threshold=0.45, max_side=480, max_faces=4)
            face_n = len(faces)
            score = min(100.0, sharpness * 0.06) * 0.45 + exposure * 40.0 + min(2, face_n) * 18.0
            candidates.append(HeroFrameCandidate(
                time_sec=round(t_sec, 2),
                score=round(score, 2),
                sharpness=round(sharpness, 1),
                face_count=face_n,
                exposure_score=round(exposure, 3),
                rgb_u8=rgb,
            ))
    finally:
        cap.release()

    if not candidates:
        raise ValueError('No readable frames found in video.')
    candidates.sort(key=lambda c: c.score, reverse=True)
    # Diversify temporally so picked hero frames are not duplicates 0.1s apart
    picked: list[HeroFrameCandidate] = []
    min_gap = max(0.4, duration / max(2, count * 2.2))
    for cand in candidates:
        if len(picked) >= count:
            break
        if all(abs(cand.time_sec - p.time_sec) >= min_gap for p in picked):
            picked.append(cand)
    for cand in candidates:
        if len(picked) >= count:
            break
        if cand not in picked:
            picked.append(cand)
    return picked[:count]


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.strip().lstrip('#')
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        except ValueError:
            pass
    return (124, 92, 255)


def _find_bold_cjk_font() -> str | None:
    """Locate a crisp system bold CJK/Latin font for headless cover typography."""
    candidates: list[Path] = []
    env_dir = os.environ.get('LUMEN_TEST_CJK_FONT_DIR')
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            candidates.extend(sorted(p.glob('*.otf')) + sorted(p.glob('*.ttf')) + sorted(p.glob('*.ttc')))
    if sys.platform == 'win32':
        wf = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
        candidates.extend([
            wf / 'msyhbd.ttc', wf / 'msyh.ttc', wf / 'simhei.ttf',
            wf / 'SourceHanSansCN-Bold.otf', wf / 'arialbd.ttf', wf / 'segoeuib.ttf',
        ])
    elif sys.platform == 'darwin':
        candidates.extend([
            Path('/System/Library/Fonts/PingFang.ttc'),
            Path('/System/Library/Fonts/STHeiti Medium.ttc'),
            Path('/Library/Fonts/Arial Bold.ttf'),
        ])
    else:
        candidates.extend([
            Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'),
            Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
        ])
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _cover_crop_resize(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = max(target_w / max(1, w), target_h / max(1, h))
    nw, nh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0:y0 + target_h, x0:x0 + target_w].copy()


def render_thumbnail_cover_png(
    frame_rgb_u8: np.ndarray,
    output_png: str | Path,
    *,
    headline: str = '',
    subheadline: str = '',
    badge: str = '',
    aspect: str = '16:9',
    accent_color: str = '#7C5CFF',
    contrast_pop: float = 1.12,
) -> Path:
    """Render a bold, publication-ready cover thumbnail PNG with gradient vignette, badge & outlined headline."""
    tw, th = ASPECT_SIZES.get(aspect, ASPECT_SIZES['16:9'])
    canvas = _cover_crop_resize(np.asarray(frame_rgb_u8, dtype=np.uint8), tw, th).astype(np.float32) / 255.0

    # Subtle contrast & vibrance pop so cover stands out in feeds
    pop = max(0.85, min(1.45, float(contrast_pop)))
    canvas = np.clip((canvas - 0.5) * pop + 0.5, 0.0, 1.0)
    luma = 0.2126 * canvas[:, :, 0] + 0.7152 * canvas[:, :, 1] + 0.0722 * canvas[:, :, 2]
    canvas = np.clip(luma[:, :, None] + (canvas - luma[:, :, None]) * 1.14, 0.0, 1.0)

    # Bottom cinematic gradient vignette + subtle radial edge darken for readable title contrast
    yy = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    bot_grad = np.clip((yy - 0.42) / 0.58, 0.0, 1.0) ** 1.35 * 0.72
    canvas = canvas * (1.0 - bot_grad[:, :, None])

    # Crisp accent frame bar at bottom edge
    ar, ag, ab = _hex_to_rgb(accent_color)
    canvas_u8 = np.clip(np.round(canvas * 255.0), 0, 255).astype(np.uint8)
    bar_h = max(6, th // 90)
    canvas_u8[th - bar_h:, :] = (ar, ag, ab)

    # Draw crisp CJK/Latin typography using Pillow (works completely headless & cross-platform)
    try:
        from PIL import Image, ImageDraw, ImageFont
        im = Image.fromarray(canvas_u8, mode='RGB')
        draw = ImageDraw.Draw(im)
        font_path = _find_bold_cjk_font()

        def _load_font(px: int):
            if font_path:
                try:
                    return ImageFont.truetype(font_path, px)
                except Exception:
                    pass
            return ImageFont.load_default()

        pad_x = int(tw * 0.055)
        if badge.strip():
            bf = _load_font(max(22, int(th * 0.036)))
            btxt = badge.strip()
            bbox = draw.textbbox((0, 0), btxt, font=bf)
            bw = (bbox[2] - bbox[0]) + 34
            bh = (bbox[3] - bbox[1]) + 20
            bx, by = pad_x, int(th * 0.055)
            draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh // 2, fill=(ar, ag, ab))
            draw.text((bx + 17, by + 8), btxt, font=bf, fill=(255, 255, 255))

        y_cursor = int(th * (0.72 if subheadline.strip() else 0.78))
        if headline.strip():
            hf = _load_font(max(36, int(th * 0.088)))
            draw.text(
                (pad_x, y_cursor),
                headline.strip(),
                font=hf,
                fill=(255, 255, 255),
                stroke_width=max(3, int(th * 0.008)),
                stroke_fill=(12, 14, 22),
            )
            y_cursor += int(th * 0.115)

        if subheadline.strip():
            sf = _load_font(max(24, int(th * 0.044)))
            draw.text(
                (pad_x, y_cursor),
                subheadline.strip(),
                font=sf,
                fill=(232, 236, 250),
                stroke_width=max(2, int(th * 0.004)),
                stroke_fill=(12, 14, 22),
            )
        canvas_u8 = np.asarray(im, dtype=np.uint8)
    except Exception:
        # OpenCV fallback if Pillow is absent
        if headline.strip():
            cv2.putText(
                canvas_u8, headline.strip(), (int(tw * 0.05), int(th * 0.84)),
                cv2.FONT_HERSHEY_DUPLEX, max(1.0, th / 420.0), (12, 14, 22), 8, cv2.LINE_AA,
            )
            cv2.putText(
                canvas_u8, headline.strip(), (int(tw * 0.05), int(th * 0.84)),
                cv2.FONT_HERSHEY_DUPLEX, max(1.0, th / 420.0), (255, 255, 255), 3, cv2.LINE_AA,
            )

    out = Path(output_png).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    bgr_out = cv2.cvtColor(canvas_u8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.png', bgr_out)
    if not ok:
        raise RuntimeError('Failed to encode cover thumbnail PNG.')
    out.write_bytes(buf.tobytes())
    return out
