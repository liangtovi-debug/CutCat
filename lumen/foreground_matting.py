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

