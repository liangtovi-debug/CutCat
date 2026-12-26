"""Local, zero-cloud YuNet face detection & 5-point facial landmark tracking.

Uses OpenCV's lightweight MIT-licensed YuNet ONNX model (227 KB) bundled under
``lumen/assets/models/face_detection_yunet_2023mar.onnx``. Runs in ~6-10 ms on
CPU, works on full-body vertical shots, side profiles and multi-person frames,
and gracefully degrades to an empty tuple if OpenCV or the model is absent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import sys
import threading

import numpy as np


_MODEL_FILENAME = 'face_detection_yunet_2023mar.onnx'
_DETECTOR_LOCK = threading.Lock()
_CACHED_DETECTOR = None
_CACHED_MODEL_PATH: str | None = None
_CV2_MOD = None
_CV2_CHECKED = False


@dataclass(frozen=True)
class DetectedFace:
    """Detected face bounding box and 5 facial landmarks in pixel coordinates."""
    index: int
    x: float
    y: float
    w: float
    h: float
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    right_mouth: tuple[float, float]
    left_mouth: tuple[float, float]
    score: float

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def iod(self) -> float:
        """Inter-ocular distance in pixels (robust scale anchor)."""
        dx = self.left_eye[0] - self.right_eye[0]
        dy = self.left_eye[1] - self.right_eye[1]
        return max(4.0, math.hypot(dx, dy))

    @property
    def roll_rad(self) -> float:
        """Face in-plane roll angle in radians (clamped for extreme profiles)."""
        dx = self.left_eye[0] - self.right_eye[0]
        dy = self.left_eye[1] - self.right_eye[1]
        if math.hypot(dx, dy) < 2.0:
            return 0.0
        angle = math.atan2(dy, dx)
        return max(-0.65, min(0.65, angle))

    def normalized_box(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        iw = max(1.0, float(img_w))
        ih = max(1.0, float(img_h))
        return (self.x / iw, self.y / ih, self.w / iw, self.h / ih)

    def scaled(self, sx: float, sy: float, index: int | None = None) -> DetectedFace:
        return DetectedFace(
            index=self.index if index is None else index,
            x=self.x * sx,
            y=self.y * sy,
            w=self.w * sx,
            h=self.h * sy,
            right_eye=(self.right_eye[0] * sx, self.right_eye[1] * sy),
            left_eye=(self.left_eye[0] * sx, self.left_eye[1] * sy),
            nose=(self.nose[0] * sx, self.nose[1] * sy),
            right_mouth=(self.right_mouth[0] * sx, self.right_mouth[1] * sy),
            left_mouth=(self.left_mouth[0] * sx, self.left_mouth[1] * sy),
            score=self.score,
        )


def _get_cv2():
    global _CV2_MOD, _CV2_CHECKED
    if not _CV2_CHECKED:
        _CV2_CHECKED = True
        try:
            os.environ.setdefault('OPENCV_LOG_LEVEL', 'SILENT')
            import cv2 as _cv2
            try:
                _cv2.setLogLevel(0)
            except Exception:
                pass
            _CV2_MOD = _cv2
        except Exception:
            _CV2_MOD = None
    return _CV2_MOD


def yunet_model_path() -> Path | None:
    """Locate bundled YuNet ONNX file across source checkout and frozen PyInstaller builds."""
    candidates: list[Path] = []
    if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
        base = Path(sys._MEIPASS)
        candidates.append(base / 'lumen' / 'assets' / 'models' / _MODEL_FILENAME)
        candidates.append(base / 'assets' / 'models' / _MODEL_FILENAME)
    here = Path(__file__).resolve().parent
    candidates.append(here / 'assets' / 'models' / _MODEL_FILENAME)
    for path in candidates:
        if path.is_file() and path.stat().st_size > 1024:
            return path
    return None


def face_detector_available() -> bool:
    cv2 = _get_cv2()
    return bool(cv2 is not None and hasattr(cv2, 'FaceDetectorYN_create') and yunet_model_path() is not None)


def _get_detector(width: int, height: int, score_threshold: float):
    global _CACHED_DETECTOR, _CACHED_MODEL_PATH
    cv2 = _get_cv2()
    if cv2 is None or not hasattr(cv2, 'FaceDetectorYN_create'):
        return None
    model = yunet_model_path()
    if model is None:
        return None
    model_str = str(model)
    if _CACHED_DETECTOR is None or _CACHED_MODEL_PATH != model_str:
        _CACHED_DETECTOR = cv2.FaceDetectorYN_create(
            model_str, '', (max(32, width), max(32, height)),
            float(score_threshold), 0.30, 16,
        )
        _CACHED_MODEL_PATH = model_str
    else:
        _CACHED_DETECTOR.setInputSize((max(32, width), max(32, height)))
        try:
            _CACHED_DETECTOR.setScoreThreshold(float(score_threshold))
        except Exception:
            pass
    return _CACHED_DETECTOR


def detect_faces_rgb_u8(
    rgb_u8: np.ndarray,
    *,
    score_threshold: float = 0.45,
    max_side: int = 640,
    max_faces: int = 8,
) -> tuple[DetectedFace, ...]:
    """Detect faces & 5 landmarks on an `(H, W, 3)` uint8 RGB image.

    Returns faces sorted deterministically left-to-right by face center X.
    """
    if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        return ()
    cv2 = _get_cv2()
    if cv2 is None:
        return ()
    h, w = rgb_u8.shape[:2]
    if h < 32 or w < 32:
        return ()

    scale = 1.0
    if max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        dw = max(32, int(round(w * scale)))
        dh = max(32, int(round(h * scale)))
        small = cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        dw, dh = w, h
        small = rgb_u8
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)

    with _DETECTOR_LOCK:
        detector = _get_detector(dw, dh, score_threshold)
        if detector is None:
            return ()
        try:
            _, raw = detector.detect(bgr)
        except Exception:
            return ()

    if raw is None or len(raw) == 0:
        return ()

    inv_sx = float(w) / float(dw)
    inv_sy = float(h) / float(dh)
    found: list[DetectedFace] = []
    for row in raw:
        fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if fw < 8.0 or fh < 8.0:
            continue
        score = float(row[14])
        if score < score_threshold:
            continue
        face = DetectedFace(
            index=0,
            x=max(0.0, fx * inv_sx),
            y=max(0.0, fy * inv_sy),
            w=min(float(w), fw * inv_sx),
            h=min(float(h), fh * inv_sy),
            right_eye=(float(row[4]) * inv_sx, float(row[5]) * inv_sy),
            left_eye=(float(row[6]) * inv_sx, float(row[7]) * inv_sy),
            nose=(float(row[8]) * inv_sx, float(row[9]) * inv_sy),
            right_mouth=(float(row[10]) * inv_sx, float(row[11]) * inv_sy),
            left_mouth=(float(row[12]) * inv_sx, float(row[13]) * inv_sy),
            score=score,
        )
        found.append(face)

    # Keep highest-confidence faces up to max_faces, then order left-to-right
    found.sort(key=lambda f: f.score, reverse=True)
    found = found[:max_faces]
    found.sort(key=lambda f: (f.cx, f.cy))
    return tuple(
        DetectedFace(
            index=idx,
            x=f.x, y=f.y, w=f.w, h=f.h,
            right_eye=f.right_eye, left_eye=f.left_eye, nose=f.nose,
            right_mouth=f.right_mouth, left_mouth=f.left_mouth, score=f.score,
        )
        for idx, f in enumerate(found)
    )


def detect_faces_rgb_f32(
    rgb_f32: np.ndarray,
    *,
    score_threshold: float = 0.45,
    max_side: int = 640,
    max_faces: int = 8,
) -> tuple[DetectedFace, ...]:
    if rgb_f32 is None or rgb_f32.ndim != 3 or rgb_f32.shape[2] != 3:
        return ()
    u8 = np.clip(rgb_f32 * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
    return detect_faces_rgb_u8(u8, score_threshold=score_threshold, max_side=max_side, max_faces=max_faces)


def crop_face_avatar_rgb_u8(rgb_u8: np.ndarray, face: DetectedFace, size: int = 72) -> np.ndarray:
    """Crop a neat square portrait avatar around `face` for the Wink-style face picker."""
    h, w = rgb_u8.shape[:2]
    side = max(face.w, face.h) * 1.45
    cx, cy = face.cx, face.cy - face.h * 0.04
    x0 = max(0, int(round(cx - side * 0.5)))
    y0 = max(0, int(round(cy - side * 0.5)))
    x1 = min(w, int(round(cx + side * 0.5)))
    y1 = min(h, int(round(cy + side * 0.5)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        crop = rgb_u8
    else:
        crop = rgb_u8[y0:y1, x0:x1]
    cv2 = _get_cv2()
    if cv2 is not None:
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    from PIL import Image
    return np.asarray(Image.fromarray(crop, mode='RGB').resize((size, size), Image.Resampling.BILINEAR))


class FaceTrackSmoother:
    """Temporal EMA tracker that eliminates inter-frame landmark jitter during playback/export."""

    def __init__(self, alpha: float = 0.60, hold_frames: int = 3) -> None:
        self._alpha = max(0.1, min(1.0, float(alpha)))
        self._hold_frames = max(0, int(hold_frames))
        self._prev: list[DetectedFace] = []
        self._missed: int = 0
        self._meshes = {}
        # Keep temporarily missing slots separate from the faces we paint.
        # Retired slots are never recycled in this playback/export stream.
        self._missing: dict[int, tuple[DetectedFace, int]] = {}
        self._next_slot = 0

    @property
    def current_faces(self) -> tuple[DetectedFace, ...]:
        """Snapshot for a second processing scale, without advancing history."""
        return tuple(self._prev)

    def resume_slots(self, skipped: int):
        """Remember IDs across a scheduler gap without coasting any shapes."""
        tracker = FaceTrackSmoother(self._alpha, self._hold_frames)
        tracker._next_slot = self._next_slot
        elapsed = self._missed + max(0, skipped)
        if elapsed <= self._hold_frames:
            tracker._missing = {i: (f, age + elapsed) for i, (f, age) in self._missing.items()
                                if age + elapsed <= self._hold_frames}
            tracker._missing.update({f.index: (f, elapsed) for f in self._prev})
        return tracker

    def stabilize_mesh(self, index, mesh):
        """Reduce local jitter without delaying gross face translation."""
        previous = self._meshes.get(index)
        if previous is not None:
            delta = np.mean(mesh[[468,473]] - previous[[468,473]], axis=0)
            span = np.linalg.norm(mesh[468]-mesh[473])
            residual = previous + delta - mesh
            if np.linalg.norm(delta) < span and np.max(np.linalg.norm(residual,axis=1)) < .5 * span:
                mesh = mesh + residual * (1. - self._alpha)
        self._meshes[index] = mesh.copy()
        return mesh

    def update(self, detected: tuple[DetectedFace, ...]) -> tuple[DetectedFace, ...]:
        if not detected:
            if self._prev and self._missed < self._hold_frames:
                self._missed += 1
                return tuple(self._prev)
            self._prev = []
            self._missing.clear()
            self._meshes.clear()
            self._missed = 0
            return ()

        if not self._next_slot:
            self._prev = list(detected)
            self._next_slot = max(f.index for f in detected) + 1
            return detected

        previous = {f.index: (f, self._missed) for f in self._prev}
        previous.update({slot: (f, age + self._missed)
                         for slot, (f, age) in self._missing.items()
                         if age + self._missed <= self._hold_frames})
        self._missed = 0
        # Match nearest pairs first, independently of left-to-right order.
        # Only allow short movements after an interruption. A far-away
        # newcomer must not inherit a departed person's selected index.
        pairs = []
        for i, cur in enumerate(detected):
            for slot, (prev, age) in previous.items():
                span = min(math.hypot(prev.w, prev.h), math.hypot(cur.w, cur.h))
                distance = math.hypot(cur.cx - prev.cx, cur.cy - prev.cy)
                if distance < span * (.25 if age else .45):
                    pairs.append((distance, i, slot))
        matches = {}
        for _, i, slot in sorted(pairs):
            if i not in matches and slot in previous:
                matches[i] = previous.pop(slot)[0]
        self._missing = {slot: (f, age + 1) for slot, (f, age) in previous.items()
                         if age < self._hold_frames}

        a = self._alpha
        b = 1.0 - a
        smoothed: list[DetectedFace] = []

        def _lerp_pt(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
            return (p1[0] * a + p2[0] * b, p1[1] * a + p2[1] * b)

        for i, cur in enumerate(detected):
            if i in matches:
                p = matches[i]
                smoothed.append(DetectedFace(
                    index=p.index,
                    x=cur.x * a + p.x * b,
                    y=cur.y * a + p.y * b,
                    w=cur.w * a + p.w * b,
                    h=cur.h * a + p.h * b,
                    right_eye=_lerp_pt(cur.right_eye, p.right_eye),
                    left_eye=_lerp_pt(cur.left_eye, p.left_eye),
                    nose=_lerp_pt(cur.nose, p.nose),
                    right_mouth=_lerp_pt(cur.right_mouth, p.right_mouth),
                    left_mouth=_lerp_pt(cur.left_mouth, p.left_mouth),
                    score=cur.score,
                ))
            else:
                smoothed.append(replace(cur, index=self._next_slot))
                self._next_slot += 1

        self._prev = smoothed
        self._meshes = {f.index:self._meshes[f.index] for f in smoothed if f.index in self._meshes}
        return tuple(smoothed)
