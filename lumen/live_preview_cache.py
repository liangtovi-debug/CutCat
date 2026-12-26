"""Real-time multi-layer live frame composite evaluator & LRU preview cache.

Evaluates multi-track video clips, transforms/motion keyframes, color grades (including
Multi-Node Color Graph), Bezier & geometric masks, and cross-track Adjustment Layers
directly in Python/OpenCV/NumPy for instantaneous monitor updates without waiting for
a full FFmpeg pre-render.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np


class LiveCompositeCache:
    """Bounded LRU cache for fast multi-layer preview frames at monitor resolution."""

    def __init__(self, max_entries: int = 32):
        self._max = max(4, int(max_entries))
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

    def clear(self) -> None:
        self._cache.clear()

    def render_frame(self, project, frame: int, *, max_width: int = 960, revision: int = 0) -> np.ndarray | None:
        key = (revision, int(frame), int(max_width), project.width, project.height)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        img = render_live_composite_frame(project, frame, max_width=max_width)
        if img is not None:
            self._cache[key] = img
            if len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return img


def _decode_source_rgb(path: str, src_frame_idx: int, out_w: int, out_h: int) -> np.ndarray | None:
    import cv2
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(src_frame_idx)))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return rgb
    finally:
        cap.release()


def render_live_composite_frame(project, frame: int, *, max_width: int = 960) -> np.ndarray | None:
    """Composite all active video tracks + grades + masks + adjustment layers at ``frame``."""
    import cv2
    from .color import apply_grade
    from .clip_motion import evaluate_clip_motion

    w = max(2, int(project.width))
    h = max(2, int(project.height))
    scale_down = min(1.0, float(max_width) / float(max(w, 1)))
    out_w = max(2, int(round(w * scale_down)) & ~1)
    out_h = max(2, int(round(h * scale_down)) & ~1)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.float32)

    media_map = {m.id: m for m in project.media}
    video_tracks = list(project.video_tracks)
    active = [
        c for c in project.clips
        if getattr(c, 'enabled', True)
        and c.track in video_tracks and c.start <= frame < c.end
        and c.media_id in media_map and media_map[c.media_id].has_video
        and not getattr(media_map[c.media_id], 'compound_id', '')
    ]
    if not active:
        return None
    active.sort(key=lambda c: video_tracks.index(c.track))
    proj_fps = float(project.fps) or 30.0

    for clip in active:
        m = media_map[clip.media_id]
        src_fps = (float(m.fps_num) / float(m.fps_den)) if m.fps_den else proj_fps
        local_f = frame - clip.start
        src_sec = (float(clip.source_in) + local_f * float(clip.speed)) / proj_fps
        rgb_u8 = _decode_source_rgb(m.path, int(round(src_sec * src_fps)), out_w, out_h)
        if rgb_u8 is None:
            continue
        layer = rgb_u8.astype(np.float32) / 255.0
        if clip.grade.enabled:
            layer = np.clip(apply_grade(layer, clip.grade, bypass=False), 0.0, 1.0)
        opt = getattr(clip, 'optics', None)
        if opt is not None and opt.has_spatial_effect():
            from .cinema_optics import apply_cinema_optics_rgb
            layer = np.clip(apply_cinema_optics_rgb(layer, opt), 0.0, 1.0)
        alpha = np.ones((out_h, out_w), dtype=np.float32) * float(getattr(clip, 'opacity', 1.0))

        # Apply Bezier Pen Mask when active on clip
        mask = getattr(clip, 'mask', None)
        if mask is not None and mask.is_active():
            if mask.shape == 'bezier':
                from .bezier_mask import rasterize_bezier_mask
                m_alpha = rasterize_bezier_mask(mask, out_w, out_h, local_frame=local_f)
                alpha *= m_alpha
            else:
                from .clip_mask import rasterize_geometric_mask
                alpha *= rasterize_geometric_mask(mask, out_w, out_h, local_frame=local_f)

        # Apply motion keyframes or transform pan/scale
        tx, ty, sc, op = 0.0, 0.0, 1.0, 1.0
        if clip.motion_keyframes:
            ev = evaluate_clip_motion(clip.motion_keyframes, local_f)
            tx, ty, sc, op = ev.x * scale_down, ev.y * scale_down, ev.scale, ev.opacity
        elif hasattr(clip, 'transform') and clip.transform is not None:
            tx = float(clip.transform.x) * scale_down
            ty = float(clip.transform.y) * scale_down
            sc = float(clip.transform.scale)
        if abs(tx) > 0.5 or abs(ty) > 0.5 or abs(sc - 1.0) > 1e-3:
            cx, cy = out_w * 0.5, out_h * 0.5
            M = np.array([[sc, 0.0, (1.0 - sc) * cx + tx], [0.0, sc, (1.0 - sc) * cy + ty]], dtype=np.float32)
            layer = cv2.warpAffine(layer, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            alpha = cv2.warpAffine(alpha, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        alpha = np.clip(alpha * float(op), 0.0, 1.0)[..., None]
        canvas = canvas * (1.0 - alpha) + layer * alpha

    # Cross-track Adjustment Layers on top
    for ec in sorted(getattr(project, 'effect_clips', ()), key=lambda item: (item.track, item.start)):
        if ec.enabled and ec.start <= frame < ec.end:
            adj_g = getattr(ec, 'grade', None)
            if adj_g is not None and getattr(adj_g, 'enabled', False):
                canvas = np.clip(apply_grade(canvas, adj_g, bypass=False), 0.0, 1.0)

    return np.clip(canvas * 255.0 + 0.5, 0, 255).astype(np.uint8)
