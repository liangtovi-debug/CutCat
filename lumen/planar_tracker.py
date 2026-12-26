"""Planar 4-Corner-Pin Perspective Tracker (LK Optical Flow + RANSAC Homography) & Corner-Pin Composite."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


@dataclass(frozen=True)
class PlanarQuadFrame:
    """Four normalized [0, 1] corner coordinates (TL, TR, BR, BL) for one clip-local frame."""
    frame: int
    corners: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    confidence: float = 1.0


def track_planar_quad(
    video_path: str | Path,
    initial_corners_norm: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    *,
    start_frame: int = 0,
    max_frames: int = 180,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> list[PlanarQuadFrame]:
    """Track a 4-corner planar surface via Lucas-Kanade Optical Flow + RANSAC Homography."""
    import cv2
    src = Path(video_path).expanduser()
    if not src.is_file():
        raise ValueError('Source video file does not exist for planar tracking.')
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Unable to open video file for planar tracking.')
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(start_frame)))
        ok, prev_bgr = cap.read()
        if not ok or prev_bgr is None:
            raise ValueError('Could not read initial frame for planar tracking.')
        h, w = prev_bgr.shape[:2]
        prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        quad_px = np.array([[c[0] * w, c[1] * h] for c in initial_corners_norm], dtype=np.float32)
        results: list[PlanarQuadFrame] = [
            PlanarQuadFrame(0, tuple((float(p[0] / w), float(p[1] / h)) for p in quad_px), 1.0)
        ]

        def seed_features(gray, poly_px):
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.round(poly_px).astype(np.int32), 255)
            pts = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.01, minDistance=6, mask=mask)
            return pts

        pts = seed_features(prev_gray, quad_px)
        lk_params = dict(winSize=(21, 21), maxLevel=3,
                         criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        total = max(1, int(max_frames))

        for idx in range(1, total):
            if cancel is not None and cancel.is_set():
                raise RuntimeError('Planar tracking cancelled.')
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            conf = 0.0
            if pts is None or len(pts) < 12:
                pts = seed_features(prev_gray, quad_px)
            if pts is not None and len(pts) >= 4:
                nxt, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **lk_params)
                bwd, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **lk_params)
                if nxt is not None and bwd is not None:
                    fb_err = np.linalg.norm((pts - bwd).reshape(-1, 2), axis=1)
                    good = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < 2.5)
                    p0 = pts[good].reshape(-1, 2)
                    p1 = nxt[good].reshape(-1, 2)
                    if len(p0) >= 4:
                        H, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
                        if H is not None and np.all(np.isfinite(H)):
                            warped = cv2.perspectiveTransform(quad_px.reshape(-1, 1, 2), H).reshape(4, 2)
                            # Reject degenerate inversions/explosions
                            if np.all(np.isfinite(warped)) and np.max(np.abs(warped)) < max(w, h) * 3.0:
                                quad_px = warped
                                conf = float(inliers.sum()) / float(len(p0)) if inliers is not None else 0.7
                                pts = p1.reshape(-1, 1, 2)
            results.append(PlanarQuadFrame(
                frame=idx,
                corners=tuple((float(p[0] / w), float(p[1] / h)) for p in quad_px),
                confidence=round(conf, 3),
            ))
            prev_gray = gray
            if progress:
                progress((idx + 1) / total)
        return results
    finally:
        cap.release()


def render_planar_corner_pin_composite(
    source_video: str | Path,
    insert_image: str | Path,
    tracked_frames: list[PlanarQuadFrame],
    output_mp4: str | Path,
    *,
    start_frame: int = 0,
    feather_px: int = 2,
    opacity: float = 1.0,
    cancel=None,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Composite a corner-pinned image onto the tracked 4-point planar surface and encode MP4."""
    import cv2
    src = Path(source_video).expanduser().resolve()
    ins = Path(insert_image).expanduser().resolve()
    out = Path(output_mp4).expanduser().absolute()
    if out.exists():
        raise ValueError('Output file already exists. Choose a new filename.')
    overlay_bgra = cv2.imread(str(ins), cv2.IMREAD_UNCHANGED)
    if overlay_bgra is None:
        raise ValueError('Unable to read replacement image for corner-pin composite.')
    if overlay_bgra.ndim == 2:
        overlay_bgra = cv2.cvtColor(overlay_bgra, cv2.COLOR_GRAY2BGRA)
    elif overlay_bgra.shape[2] == 3:
        overlay_bgra = cv2.cvtColor(overlay_bgra, cv2.COLOR_BGR2BGRA)
    oh, ow = overlay_bgra.shape[:2]
    src_quad = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], dtype=np.float32)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Unable to open source video for corner-pin composite.')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(start_frame)))
        quad_map = {q.frame: q.corners for q in tracked_frames}
        last_corners = tracked_frames[-1].corners if tracked_frames else ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))

        cmd = [
            ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}', '-i', 'pipe:0',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(out),
        ]
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creationflags)
        total = max(1, len(tracked_frames))
        try:
            for idx in range(total):
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    raise RuntimeError('Planar composite cancelled.')
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                corners = quad_map.get(idx, last_corners)
                dst_quad = np.array([[c[0] * w, c[1] * h] for c in corners], dtype=np.float32)
                H = cv2.getPerspectiveTransform(src_quad, dst_quad)
                warped = cv2.warpPerspective(overlay_bgra, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                alpha = (warped[:, :, 3].astype(np.float32) / 255.0) * float(np.clip(opacity, 0.0, 1.0))
                if feather_px > 0:
                    k = (int(feather_px) * 2) | 1
                    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
                a3 = alpha[:, :, None]
                comp = (frame_bgr.astype(np.float32) * (1.0 - a3) + warped[:, :, :3].astype(np.float32) * a3)
                proc.stdin.write(np.clip(comp, 0, 255).astype(np.uint8).tobytes())
                if progress:
                    progress((idx + 1) / total)
            proc.stdin.close()
            _, stderr = proc.communicate(timeout=120)
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f'Planar composite encode failed: {stderr.decode(errors="replace")[-240:]}')
        except Exception:
            proc.kill()
            raise
        return out
    finally:
        cap.release()
