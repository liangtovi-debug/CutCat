"""Tracked Video Object, Watermark & Passerby Remover (Static Mask + Tracked Temporal Hybrid Inpaint)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


REMOVE_MODES: tuple[tuple[str, str], ...] = (
    ('static_watermark', 'Static Box (Logo / Watermark / Timestamp / Tripod)'),
    ('tracked_moving', 'Auto-Tracked Moving Object / Passerby Removal'),
)

INPAINT_METHODS: tuple[tuple[str, str], ...] = (
    ('temporal_hybrid', 'Temporal Background Hybrid + Telea Feather (Best for Moving)'),
    ('telea', 'Fast Marching Telea Inpaint (Crisp Logo / Text)'),
    ('navier_stokes', 'Navier-Stokes Fluid PDE Inpaint (Smooth Gradients)'),
)


@dataclass(frozen=True)
class ObjectRemoveConfig:
    mode: str = 'static_watermark'      # 'static_watermark' | 'tracked_moving'
    method: str = 'temporal_hybrid'     # 'temporal_hybrid' | 'telea' | 'navier_stokes'
    box_x: float = 0.78                 # 0..1 normalized top-left X
    box_y: float = 0.82                 # 0..1 normalized top-left Y
    box_w: float = 0.18                 # 0.02..0.60 normalized width
    box_h: float = 0.10                 # 0.02..0.60 normalized height
    inpaint_radius: int = 5             # 2..15 px
    feather_px: int = 4                 # edge feather smoothing


def _box_pixels(w: int, h: int, bx: float, by: float, bw: float, bh: float) -> tuple[int, int, int, int]:
    x0 = max(0, min(w - 8, int(round(np.clip(bx, 0.0, 0.96) * w))))
    y0 = max(0, min(h - 8, int(round(np.clip(by, 0.0, 0.96) * h))))
    pw = max(6, min(w - x0, int(round(np.clip(bw, 0.02, 0.70) * w))))
    ph = max(6, min(h - y0, int(round(np.clip(bh, 0.02, 0.70) * h))))
    return x0, y0, pw, ph


def remove_object_frame_rgb(
    rgb_u8: np.ndarray,
    cfg: ObjectRemoveConfig,
    *,
    box_px: tuple[int, int, int, int] | None = None,
    clean_bg_rgb: np.ndarray | None = None,
    lama_session=None,
) -> np.ndarray:
    """Remove boxed object/watermark from a single RGB uint8 frame using ROI-accelerated inpainting."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    x0, y0, pw, ph = box_px if box_px is not None else _box_pixels(w, h, cfg.box_x, cfg.box_y, cfg.box_w, cfg.box_h)

    # Crop generous context margin around ROI so 4K frames inpaint in <15 ms instead of scanning full frame!
    pad = max(24, int(max(pw, ph) * 0.65))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x0 + pw + pad), min(h, y0 + ph + pad)
    roi = img[ry0:ry1, rx0:rx1].copy()
    rh, rw = roi.shape[:2]

    mask = np.zeros((rh, rw), dtype=np.uint8)
    mx0, my0 = x0 - rx0, y0 - ry0
    mask[my0:my0 + ph, mx0:mx0 + pw] = 255
    dil = max(1, int(cfg.feather_px) // 2)
    if dil > 0:
        mask = cv2.dilate(mask, np.ones((dil * 2 + 1, dil * 2 + 1), np.uint8), iterations=1)

    rad = max(2, min(18, int(cfg.inpaint_radius)))
    roi_out = None
    if lama_session is not None:
        try:
            from .neural_onnx_bridge import run_lama_onnx_inpaint
            repaired = run_lama_onnx_inpaint(lama_session, roi, mask)
            fmask = cv2.GaussianBlur(mask.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), sigmaX=max(1.2, float(cfg.feather_px) * 0.6))
            blended = roi.astype(np.float32) * (1.0 - fmask[:, :, None]) + repaired.astype(np.float32) * fmask[:, :, None]
            roi_out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        except Exception:
            roi_out = None
    if roi_out is not None:
        pass
    elif cfg.method == 'temporal_hybrid' and clean_bg_rgb is not None and clean_bg_rgb.shape == img.shape:
        bg_roi = clean_bg_rgb[ry0:ry1, rx0:rx1]
        inpainted = bg_roi.copy()
        # Soft feather boundary blend into live frame
        fmask = cv2.GaussianBlur(mask.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), sigmaX=max(1.5, float(cfg.feather_px)))
        blended = roi.astype(np.float32) * (1.0 - fmask[:, :, None]) + inpainted.astype(np.float32) * fmask[:, :, None]
        roi_out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    else:
        flag = cv2.INPAINT_NS if cfg.method == 'navier_stokes' else cv2.INPAINT_TELEA
        bgr_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
        repaired_bgr = cv2.inpaint(bgr_roi, mask, rad, flag)
        repaired = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)
        if cfg.feather_px > 1:
            fmask = cv2.GaussianBlur(mask.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), sigmaX=float(cfg.feather_px) * 0.6)
            blended = roi.astype(np.float32) * (1.0 - fmask[:, :, None]) + repaired.astype(np.float32) * fmask[:, :, None]
            roi_out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        else:
            roi_out = repaired

    out = img.copy()
    out[ry0:ry1, rx0:rx1] = roi_out
    return out


def render_object_removed_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: ObjectRemoveConfig,
    *,
    max_frames: int = 450,
    use_neural_onnx: bool = True,
    neural_model_path: str | Path | None = None,
    cancel=None,
    progress=None,
) -> Path:
    """Remove static watermark or auto-tracked moving object across video frames preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for object/watermark removal')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    lama_session = None
    if use_neural_onnx:
        try:
            from .neural_onnx_bridge import detect_onnx_runtime_status, discover_neural_models, load_onnx_session
            if detect_onnx_runtime_status().available:
                mpath = Path(neural_model_path) if neural_model_path else None
                if mpath is None or not mpath.is_file():
                    rec = discover_neural_models().get('lama')
                    mpath = rec.path if rec is not None else None
                if mpath is not None and mpath.is_file():
                    lama_session = load_onnx_session(mpath)
        except Exception:
            lama_session = None

    # For temporal_hybrid + tracked_moving, compute fast median clean background from sampled frames
    clean_bg = None
    if cfg.method == 'temporal_hybrid' and cfg.mode == 'tracked_moving' and total >= 6:
        sample_idxs = np.linspace(0, total - 1, min(11, total), dtype=int)
        buf = []
        for si in sample_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(si))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                buf.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if len(buf) >= 3:
            clean_bg = np.median(np.stack(buf, axis=0), axis=0).astype(np.uint8)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cur_box = _box_pixels(w, h, cfg.box_x, cfg.box_y, cfg.box_w, cfg.box_h)
    template_gray = None
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_objrm_') as td:
        raw_v = Path(td) / 'removed.mp4'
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
                    raise InterruptedError('Object removal cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if cfg.mode == 'tracked_moving':
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    x0, y0, pw, ph = cur_box
                    if template_gray is None:
                        template_gray = gray[y0:y0 + ph, x0:x0 + pw].copy()
                    elif template_gray.shape == (ph, pw) and pw >= 6 and ph >= 6:
                        sr = max(24, int(max(pw, ph) * 0.65))
                        sx0, sy0 = max(0, x0 - sr), max(0, y0 - sr)
                        sx1, sy1 = min(w, x0 + pw + sr), min(h, y0 + ph + sr)
                        search = gray[sy0:sy1, sx0:sx1]
                        if search.shape[0] >= ph and search.shape[1] >= pw:
                            res = cv2.matchTemplate(search, template_gray, cv2.TM_CCOEFF_NORMED)
                            _, max_val, _, max_loc = cv2.minMaxLoc(res)
                            if max_val > 0.45:
                                nx = int(round(x0 * 0.35 + (sx0 + max_loc[0]) * 0.65))
                                ny = int(round(y0 * 0.35 + (sy0 + max_loc[1]) * 0.65))
                                cur_box = (max(0, min(w - pw, nx)), max(0, min(h - ph, ny)), pw, ph)
                cleaned = remove_object_frame_rgb(rgb, cfg, box_px=cur_box, clean_bg_rgb=clean_bg, lama_session=lama_session)
                proc.stdin.write(cleaned.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Object removal encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Object removal audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
