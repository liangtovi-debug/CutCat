"""Auto Face Privacy Blur & Mosaic Tracker (Offline Redaction / Censoring for Vlogs & Interviews)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .face_detect import detect_faces_rgb_u8
from .media import ffmpeg_binary


PRIVACY_STYLES = ('mosaic', 'gaussian', 'black_bar')


@dataclass(frozen=True)
class FacePrivacySummary:
    output_path: Path
    frames_processed: int
    faces_blurred_frames: int


def apply_privacy_box_rgb(
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    style: str = 'mosaic',
    strength: float = 0.75,
) -> np.ndarray:
    """Apply soft-feathered mosaic pixelation, Gaussian blur, or solid censor bar to ``box=(x,y,w,h)``."""
    h_img, w_img = rgb.shape[:2]
    x, y, bw, bh = box
    pad_x, pad_y = int(bw * 0.14), int(bh * 0.18)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w_img, x + bw + pad_x)
    y1 = min(h_img, y + bh + pad_y)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return rgb
    out = rgb.copy()
    roi = out[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]

    if style == 'black_bar':
        bar_y0 = int(rh * 0.24)
        bar_y1 = int(rh * 0.56)
        roi[bar_y0:bar_y1, :] = (16, 18, 24)
        return out

    # Elliptical feather mask so blur blends naturally onto hair/neck
    mask = np.zeros((rh, rw), dtype=np.float32)
    cv2.ellipse(mask, (rw // 2, rh // 2), (max(2, rw // 2 - 1), max(2, rh // 2 - 1)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.5, min(rw, rh) * 0.08))[:, :, None]

    if style == 'mosaic':
        cell = max(6, int(round(min(rw, rh) * (0.06 + 0.14 * float(strength)))))
        sw = max(2, rw // cell)
        sh = max(2, rh // cell)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        treated = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        sigma = max(4.0, min(rw, rh) * (0.12 + 0.22 * float(strength)))
        treated = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)

    blended = roi.astype(np.float32) * (1.0 - mask) + treated.astype(np.float32) * mask
    out[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def render_auto_face_privacy_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    style: str = 'mosaic',
    strength: float = 0.75,
    max_frames: int = 900,
    fallback_box_norm: tuple[float, float, float, float] | None = None,
    cancel=None,
    progress=None,
) -> FacePrivacySummary:
    """Detect and temporally smooth-track faces across ``source_video`` and render redacted MP4 preserving audio."""
    if style not in PRIVACY_STYLES:
        raise ValueError('Unsupported face privacy blur style')
    src = Path(source_video)
    if not src.is_file():
        raise ValueError('Source video file not found')

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for auto face privacy blur')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))
    if w < 16 or h < 16:
        cap.release()
        raise ValueError('Invalid source video dimensions')

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_done = 0
    face_frames = 0
    held_boxes: list[tuple[float, float, float, float]] = []
    hold_ttl = 0

    with tempfile.TemporaryDirectory(prefix='cutcat_privacy_') as td:
        raw_vid = Path(td) / 'blurred_video.mp4'
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            str(raw_vid),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            while frames_done < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Face privacy blur cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                faces = detect_faces_rgb_u8(rgb, score_threshold=0.45, max_side=640, max_faces=8)
                if faces:
                    cur = [(f.x, f.y, f.w, f.h) for f in faces]
                    if held_boxes and len(held_boxes) == len(cur):
                        # Temporal EMA smoothing prevents box jitter
                        held_boxes = [
                            tuple(0.45 * p + 0.55 * n for p, n in zip(pb, nb))
                            for pb, nb in zip(held_boxes, cur)
                        ]
                    else:
                        held_boxes = cur
                    hold_ttl = 8
                elif hold_ttl > 0:
                    hold_ttl -= 1
                else:
                    held_boxes = []

                boxes_to_apply = [tuple(int(round(v)) for v in b) for b in held_boxes]
                if not boxes_to_apply and fallback_box_norm is not None:
                    fx0, fy0, fx1, fy1 = fallback_box_norm
                    boxes_to_apply = [(int(fx0 * w), int(fy0 * h), max(8, int((fx1 - fx0) * w)), max(8, int((fy1 - fy0) * h)))]

                if boxes_to_apply:
                    face_frames += 1
                    for bx in boxes_to_apply:
                        rgb = apply_privacy_box_rgb(rgb, bx, style=style, strength=strength)
                proc.stdin.write(rgb.tobytes())
                frames_done += 1
                if progress and total > 0:
                    progress(0.85 * frames_done / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Privacy encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()

        # Re-mux original audio cleanly
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_vid), '-i', str(src),
            '-map', '0:v:0', '-map', '1:a?', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
            '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Privacy audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)

    return FacePrivacySummary(output_path=out_path, frames_processed=frames_done, faces_blurred_frames=face_frames)
