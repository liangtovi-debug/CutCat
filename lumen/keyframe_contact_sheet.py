"""Smart Sharpest-Keyframe Extractor & Technical MediaInfo Video Contact Sheet Generator."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .media import probe
from .rich_text import _load_font


@dataclass(frozen=True)
class ScoredKeyframe:
    frame_idx: int
    timestamp_sec: float
    sharpness_score: float
    exposure_score: float
    face_count: int
    total_score: float
    output_path: Path | None = None


def score_frame_quality(rgb_u8: np.ndarray, *, detect_faces: bool = True) -> tuple[float, float, int, float]:
    """Score frame sharpness (Laplacian variance), exposure balance, and optional YuNet face bonus."""
    h, w = rgb_u8.shape[:2]
    scale = min(1.0, 480.0 / max(1.0, float(max(h, w))))
    small = cv2.resize(rgb_u8, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb_u8
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    # Laplacian variance normalized to [0..100]
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_score = min(100.0, math.log1p(lap_var) * 14.5)

    # Penalize crushed black or blown-out frames; peak around balanced midtone exposure
    mean_luma = float(np.mean(gray)) / 255.0
    std_luma = float(np.std(gray)) / 255.0
    exp_balance = max(0.0, 1.0 - abs(mean_luma - 0.48) * 2.2)
    contrast_ok = min(1.0, std_luma / 0.16)
    exposure_score = (exp_balance * 0.65 + contrast_ok * 0.35) * 100.0

    face_count = 0
    if detect_faces:
        try:
            from .face_detect import detect_faces_rgb_u8
            faces = detect_faces_rgb_u8(small, score_threshold=0.45, max_side=480, max_faces=4)
            face_count = len(faces)
        except Exception:
            face_count = 0

    total = sharp_score * 0.58 + exposure_score * 0.32 + min(2, face_count) * 12.0
    return round(sharp_score, 2), round(exposure_score, 2), face_count, round(total, 2)


def extract_smart_keyframes(
    source_video: str | Path,
    output_dir: str | Path,
    *,
    top_k: int = 6,
    sample_count: int = 24,
    detect_faces: bool = True,
    image_format: str = 'png',
) -> list[ScoredKeyframe]:
    """Scan video intervals, reject blurry/dark frames, and export Top-K sharpest stills."""
    src = Path(source_video)
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for smart keyframe extraction')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    n_samples = max(top_k, min(total_frames, int(sample_count)))
    indices = np.unique(np.linspace(0, max(0, total_frames - 1), n_samples, dtype=int))

    candidates: list[tuple[ScoredKeyframe, np.ndarray]] = []
    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sh, ex, fc, tot = score_frame_quality(rgb, detect_faces=detect_faces)
            kf = ScoredKeyframe(
                frame_idx=int(idx),
                timestamp_sec=round(float(idx) / max(1.0, fps), 2),
                sharpness_score=sh,
                exposure_score=ex,
                face_count=fc,
                total_score=tot,
            )
            candidates.append((kf, rgb))
    finally:
        cap.release()

    if not candidates:
        raise ValueError('No readable video frames found for keyframe extraction.')

    # Divide into top_k temporal buckets to ensure diverse coverage while picking sharpest per bucket
    k = max(1, min(len(candidates), int(top_k)))
    buckets = np.array_split(np.arange(len(candidates)), k)
    chosen: list[ScoredKeyframe] = []
    ext = 'jpg' if image_format.lower() in {'jpg', 'jpeg'} else 'png'
    for rank, b_idx in enumerate(buckets, 1):
        if len(b_idx) == 0:
            continue
        best_i = max(b_idx, key=lambda i: candidates[i][0].total_score)
        kf, rgb = candidates[best_i]
        out_file = out_dir / f'{src.stem}_key_{rank:02d}_t{kf.timestamp_sec:06.2f}s.{ext}'
        Image.fromarray(rgb, mode='RGB').save(str(out_file), quality=94)
        chosen.append(ScoredKeyframe(
            frame_idx=kf.frame_idx, timestamp_sec=kf.timestamp_sec,
            sharpness_score=kf.sharpness_score, exposure_score=kf.exposure_score,
            face_count=kf.face_count, total_score=kf.total_score, output_path=out_file,
        ))
    return chosen


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000)) % 1000
    return f'{h:02d}:{m:02d}:{s:02d}.{ms:03d}' if h > 0 else f'{m:02d}:{s:02d}.{ms:03d}'


def render_mediainfo_contact_sheet(
    source_video: str | Path,
    output_png: str | Path,
    *,
    cols: int = 4,
    rows: int = 3,
    tile_width: int = 384,
) -> Path:
    """Render a technical MediaInfo video contact sheet (MxN grid + header specs + per-tile timestamps)."""
    src = Path(source_video)
    out = Path(output_png).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    info = probe(src)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for contact sheet')

    fps = float(cap.get(cv2.CAP_PROP_FPS) or getattr(info, 'fps', 30.0) or 30.0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or getattr(info, 'width', 1920) or 1920)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or getattr(info, 'height', 1080) or 1080)
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    dur_sec = float(getattr(info, 'duration', 0.0) or (total_frames / max(1.0, fps)))

    c = max(2, min(8, int(cols)))
    r = max(2, min(8, int(rows)))
    tw = max(160, int(tile_width))
    th = max(90, int(round(tw * (vh / max(1.0, float(vw))))))
    gap = 12
    pad = 24
    header_h = 112

    sheet_w = pad * 2 + c * tw + (c - 1) * gap
    sheet_h = pad * 2 + header_h + r * th + (r - 1) * gap
    sheet = Image.new('RGB', (sheet_w, sheet_h), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)

    # Header block with technical MediaInfo metadata
    size_mb = src.stat().st_size / (1024.0 * 1024.0) if src.is_file() else 0.0
    bitrate_mbps = (size_mb * 8.0) / max(0.1, dur_sec)
    f_title = _load_font(22, bold=True)
    f_meta = _load_font(15, bold=False)
    f_ts = _load_font(14, bold=True)
    draw.rounded_rectangle((pad, pad, sheet_w - pad, pad + header_h - 14), radius=10, fill=(22, 26, 38), outline=(58, 66, 92), width=1)
    draw.text((pad + 16, pad + 14), f'MEDIA CONTACT SHEET  ·  {src.name}', font=f_title, fill=(246, 248, 255))
    meta_1 = f'Resolution: {vw}×{vh}   |   FPS: {fps:.3f}   |   Duration: {_fmt_ts(dur_sec)}   |   Frames: {total_frames}'
    meta_2 = f'File Size: {size_mb:.2f} MB   |   Avg Bitrate: {bitrate_mbps:.2f} Mbps   |   Audio: {"Yes" if getattr(info, "has_audio", False) else "No"}   |   Grid: {c}×{r}'
    draw.text((pad + 16, pad + 48), meta_1, font=f_meta, fill=(176, 188, 214))
    draw.text((pad + 16, pad + 72), meta_2, font=f_meta, fill=(142, 154, 180))

    n_tiles = c * r
    indices = np.linspace(0, max(0, total_frames - 1), n_tiles, dtype=int)
    try:
        for i, fidx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, bgr = cap.read()
            row_i, col_i = divmod(i, c)
            x0 = pad + col_i * (tw + gap)
            y0 = pad + header_h + row_i * (th + gap)
            if ok and bgr is not None:
                tile_rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (tw, th), interpolation=cv2.INTER_AREA)
                sheet.paste(Image.fromarray(tile_rgb, mode='RGB'), (x0, y0))
            else:
                draw.rectangle((x0, y0, x0 + tw, y0 + th), fill=(26, 30, 42))
            draw.rectangle((x0, y0, x0 + tw, y0 + th), outline=(60, 68, 92), width=1)
            ts = _fmt_ts(float(fidx) / max(1.0, fps))
            bb = draw.textbbox((0, 0), ts, font=f_ts)
            bw, bh = bb[2] - bb[0] + 12, bb[3] - bb[1] + 6
            draw.rounded_rectangle((x0 + tw - bw - 6, y0 + th - bh - 6, x0 + tw - 6, y0 + th - 6), radius=5, fill=(10, 12, 18))
            draw.text((x0 + tw - bw, y0 + th - bh - 3 - bb[1]), ts, font=f_ts, fill=(242, 246, 255))
    finally:
        cap.release()

    sheet.save(str(out))
    return out
