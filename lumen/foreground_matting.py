"""Local MODNet portrait matting for no-green-screen foreground extraction."""
from __future__ import annotations

import threading
from pathlib import Path
import sys

import numpy as np

_MODEL = 'modnet_portrait_matting.onnx'
_LOCK = threading.Lock()
_NET = None
_PATH = None


def model_path() -> Path | None:
    candidates = []
    if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
        root = Path(sys._MEIPASS)
        candidates += [root / 'lumen' / 'assets' / 'models' / _MODEL,
                       root / 'assets' / 'models' / _MODEL]
    candidates.append(Path(__file__).resolve().parent / 'assets' / 'models' / _MODEL)
    return next((path for path in candidates if path.is_file() and path.stat().st_size > 1024), None)


def matting_available() -> bool:
    return _get_net() is not None


def _get_net():
    global _NET, _PATH
    path = model_path()
    if path is None:
        return None
    with _LOCK:
        if _NET is None or _PATH != str(path):
            try:
                import cv2
                _NET = cv2.dnn.readNetFromONNX(str(path))
                _PATH = str(path)
            except Exception:
                _NET = None
                _PATH = None
        return _NET


def portrait_matte_rgb_u8(rgb_u8: np.ndarray, *, cancel=None) -> np.ndarray:
    """Return an immutable float32 alpha matte in [0, 1]."""
    if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
        raise ValueError('Portrait matting requires an RGB uint8 image')
    h, w = rgb_u8.shape[:2]
    if h < 16 or w < 16 or h * w > 16_777_216:
        raise ValueError('Portrait matting image dimensions are outside the supported budget')
    net = _get_net()
    if net is None:
        raise RuntimeError('MODNet portrait matting model is not installed or OpenCV DNN is unavailable')
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Portrait matting cancelled')
    import cv2
    resized = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_AREA)
    tensor = resized.astype(np.float32) / 127.5 - 1.0
    tensor = tensor.transpose(2, 0, 1)[None, ...]
    with _LOCK:
        net.setInput(tensor)
        output = net.forward()
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Portrait matting cancelled')
    alpha = np.clip(output[0, 0], 0.0, 1.0)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    alpha.setflags(write=False)
    return alpha


def remove_background_rgba_u8(rgb_u8: np.ndarray, *, cancel=None, threshold: float | None = None) -> np.ndarray:
    """Return an RGBA cutout. Thresholding is optional and keeps soft hair edges by default."""
    alpha = portrait_matte_rgb_u8(rgb_u8, cancel=cancel)
    if threshold is not None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError('Portrait matte threshold must be between 0 and 1')
        alpha = (alpha >= threshold).astype(np.float32)
    output = np.empty((rgb_u8.shape[0], rgb_u8.shape[1], 4), dtype=np.uint8)
    output[:, :, :3] = rgb_u8
    output[:, :, 3] = np.rint(alpha * 255.0).astype(np.uint8)
    return output


def cutout_spans(project, clip):
    """Half-open clip-local spans. Adjustment tracks target only the foreground."""
    def amount(effects):
        return max((fx.amount for fx in effects if fx.enabled and fx.kind == 'portrait_cutout'), default=0)
    direct = max((e for e in clip.effects if e.enabled and e.kind == 'portrait_cutout'
                  and e.amount > 0), key=lambda e:e.amount, default=None)
    spans = []
    if direct is not None:
        from .matte_refine import local_settings
        data = local_settings(direct.matte,clip) if hasattr(direct,'matte') else None
        spans.append((0, clip.duration, direct.amount, data))
    for layer in project.effect_clips:
        strength = amount(layer.effects) if layer.enabled else 0
        left, right = max(layer.start, clip.start), min(layer.end, clip.end)
        if not strength or left >= right:
            continue
        # Split at changes of the visible source. A background must not be
        # segmented a second time just because an FX clip spans both layers.
        intervals = [(left, right)]
        for other in project.clips:
            if (not project.is_video_track(other.track) or other.track <= clip.track
                    or other.end <= left or other.start >= right):
                continue
            intervals = [(a, b) for lo, hi in intervals
                         for a, b in ((lo, min(hi, other.start)), (max(lo, other.end), hi)) if a < b]
        spans.extend((a - clip.start, b - clip.start, strength) for a, b in intervals)
    return tuple(spans)


def portrait_alpha_transform(spans, cancel):
    """Straight alpha, with 0 meaning bypass and 1 the model's soft matte."""
    def transform(encoded_rgb, frame):
        active = [s for s in spans if s[0] <= frame < s[1]]
        strength = max((s[2] for s in active), default=0)
        if not strength:
            return np.full(encoded_rgb.shape[:2], 65535, dtype='<u2')
        rgb8 = ((encoded_rgb.astype(np.uint32) + 128) // 257).astype(np.uint8)
        matte = portrait_matte_rgb_u8(rgb8, cancel=cancel)
        corrections = next((s[3] for s in active if len(s) > 3 and s[3]), None)
        if corrections:
            from .matte_refine import refine_alpha, despill_rgb16
            matte = refine_alpha(matte,corrections,frame)
            despill_rgb16(encoded_rgb,matte,corrections['despill'] * strength)
        alpha = (1.0 - strength) + strength * matte
        return np.rint(np.clip(alpha, 0, 1) * 65535).astype('<u2')
    return transform
