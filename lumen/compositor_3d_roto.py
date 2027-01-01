"""GPU/OpenCL 3D Camera Space Compositor, Interactive Smart Roto Brush & Dynamic Particle/Optical FX.

All operations run 100% locally with deterministic math and full undoable state objects:
1. ``Camera3D`` + ``Layer3DTransform`` + ``composite_3d_scene``:
   True 4x4 perspective projection, Z-depth sorting, virtual camera pitch/yaw/roll/FOV,
   depth-of-field blur driven by |layer.z - camera.focus_distance|, and OpenCL warpPerspective.
2. ``RotoBrushSession`` + ``propagate_matte_optical_flow``:
   Interactive foreground/background brush strokes -> OpenCV GrabCut + guided feathering
   alpha matte + Farneback optical-flow frame-to-frame matte propagation + stroke undo/redo.
3. ``render_particle_fx``:
   Frame-deterministic dynamic particle & optical FX (bokeh embers, 3-layer parallax snow,
   highlight-reactive anamorphic light flares, radial speed lines, twinkling starlight).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. 3D Layer Space & Virtual Camera Compositor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Camera3D:
    fov_deg: float = 50.0
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = -1000.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    focus_distance: float = 1000.0
    dof_strength: float = 0.0


@dataclass(frozen=True)
class Layer3DTransform:
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    rot_x_deg: float = 0.0
    rot_y_deg: float = 0.0
    rot_z_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    opacity: float = 1.0


def _rot_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


def project_layer_homography(
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
    layer: Layer3DTransform,
    camera: Camera3D,
) -> tuple[np.ndarray, float]:
    """Compute exact 3x3 perspective homography and camera-space depth for a 3D plane layer."""
    fov_rad = math.radians(max(10.0, min(140.0, float(camera.fov_deg))))
    focal = (canvas_h * 0.5) / math.tan(fov_rad * 0.5)

    hw = src_w * 0.5 * float(layer.scale_x)
    hh = src_h * 0.5 * float(layer.scale_y)
    corners_local = np.array([
        [-hw, -hh, 0.0],
        [hw, -hh, 0.0],
        [hw, hh, 0.0],
        [-hw, hh, 0.0],
    ], dtype=np.float64)

    r_layer = _rot_matrix_xyz(layer.rot_x_deg, layer.rot_y_deg, layer.rot_z_deg)
    t_layer = np.array([layer.pos_x, layer.pos_y, layer.pos_z], dtype=np.float64)
    world = (corners_local @ r_layer.T) + t_layer

    r_cam = _rot_matrix_xyz(-camera.pitch_deg, -camera.yaw_deg, -camera.roll_deg)
    t_cam = np.array([camera.pos_x, camera.pos_y, camera.pos_z], dtype=np.float64)
    cam_pts = (world - t_cam) @ r_cam.T

    # Clamp near plane to avoid projection singularity
    z = np.maximum(cam_pts[:, 2], 40.0)
    mean_depth = float(np.mean(z))

    px = (cam_pts[:, 0] * focal / z) + (canvas_w * 0.5)
    py = (cam_pts[:, 1] * focal / z) + (canvas_h * 0.5)
    dst_pts = np.stack([px, py], axis=-1).astype(np.float32)
    src_pts = np.array([[0, 0], [src_w - 1, 0], [src_w - 1, src_h - 1], [0, src_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return H, mean_depth


def composite_3d_scene(
    layers: list[tuple[np.ndarray, Layer3DTransform]],
    canvas_size: tuple[int, int],
    camera: Camera3D | None = None,
    *,
    background_rgb: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Render multiple 2D RGB/RGBA layers in true 3D camera space with Z-sorting and DoF blur."""
    cam = camera or Camera3D()
    cw, ch = int(canvas_size[0]), int(canvas_size[1])
    canvas = np.empty((ch, cw, 3), dtype=np.float32)
    canvas[:, :, 0] = background_rgb[0]
    canvas[:, :, 1] = background_rgb[1]
    canvas[:, :, 2] = background_rgb[2]

    prepared: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for img, tr in layers:
        if img is None or img.size == 0 or tr.opacity <= 1e-4:
            continue
        sh, sw = img.shape[:2]
        H, depth = project_layer_homography(sw, sh, cw, ch, tr, cam)
        prepared.append((depth, H, img, float(np.clip(tr.opacity, 0.0, 1.0))))

    # Painter's algorithm: farthest depth first -> nearest on top
    prepared.sort(key=lambda item: item[0], reverse=True)

    for depth, H, img, opacity in prepared:
        if img.ndim == 2:
            rgba = np.stack([img, img, img, np.full_like(img, 255)], axis=-1)
        elif img.shape[2] == 3:
            rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, dtype=np.uint8)], axis=-1)
        else:
            rgba = img

        if cv2.ocl.useOpenCL():
            warped = cv2.warpPerspective(
                cv2.UMat(rgba), H, (cw, ch),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
            ).get()
        else:
            warped = cv2.warpPerspective(
                rgba, H, (cw, ch),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
            )

        if cam.dof_strength > 1e-3:
            coc = abs(depth - float(cam.focus_distance)) / max(150.0, float(cam.focus_distance))
            sigma = min(14.0, coc * float(cam.dof_strength) * 18.0)
            if sigma >= 0.6:
                k = max(3, int(round(sigma * 3.0)) | 1)
                warped = cv2.GaussianBlur(warped, (k, k), sigmaX=sigma)

        alpha = (warped[:, :, 3:4].astype(np.float32) / 255.0) * opacity
        rgb_f = warped[:, :, :3].astype(np.float32)
        canvas = rgb_f * alpha + canvas * (1.0 - alpha)

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Interactive Smart Roto Brush (GrabCut + Optical-Flow Propagation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RotoStroke:
    is_foreground: bool
    points: tuple[tuple[float, float], ...]  # normalized [0..1] (x, y)
    radius_px: int = 14


class RotoBrushEngine:
    """Interactive foreground/background brush segmentation with undo/redo and optical-flow propagation."""

    def __init__(self, *, feather_px: float = 2.0, grabcut_iters: int = 3):
        self.feather_px = max(0.0, float(feather_px))
        self.grabcut_iters = max(1, min(8, int(grabcut_iters)))
        self._strokes: list[RotoStroke] = []
        self._redo_strokes: list[RotoStroke] = []

    @property
    def strokes(self) -> tuple[RotoStroke, ...]:
        return tuple(self._strokes)

    def add_stroke(self, is_foreground: bool, points: list[tuple[float, float]], *, radius_px: int = 14) -> None:
        pts = tuple((float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))) for x, y in points)
        if not pts:
            return
        self._strokes.append(RotoStroke(bool(is_foreground), pts, max(2, int(radius_px))))
        self._redo_strokes.clear()

    def undo(self) -> bool:
        if not self._strokes:
            return False
        self._redo_strokes.append(self._strokes.pop())
        return True

    def redo(self) -> bool:
        if not self._redo_strokes:
            return False
        self._strokes.append(self._redo_strokes.pop())
        return True

    def clear(self) -> None:
        self._strokes.clear()
        self._redo_strokes.clear()

    def compute_matte(self, frame_rgb_u8: np.ndarray) -> np.ndarray:
        """Compute a soft HxW uint8 alpha matte [0..255] from painted foreground/background strokes."""
        h, w = frame_rgb_u8.shape[:2]
        if not self._strokes:
            return np.full((h, w), 255, dtype=np.uint8)

        # Work on bounded preview resolution (max 640px long side) for interactive speed, then refine
        scale = min(1.0, 640.0 / max(w, h))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small_bgr = cv2.cvtColor(
            cv2.resize(frame_rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_rgb_u8,
            cv2.COLOR_RGB2BGR,
        )

        # Initialize mask as probable background everywhere, then paint strokes
        mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        has_fg = False
        has_bg = False
        for stroke in self._strokes:
            val = cv2.GC_FGD if stroke.is_foreground else cv2.GC_BGD
            has_fg = has_fg or stroke.is_foreground
            has_bg = has_bg or (not stroke.is_foreground)
            rad = max(2, int(round(stroke.radius_px * scale)))
            pts = [(int(round(x * (sw - 1))), int(round(y * (sh - 1)))) for x, y in stroke.points]
            if len(pts) == 1:
                cv2.circle(mask, pts[0], rad, int(val), thickness=-1)
            else:
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    cv2.line(mask, p0, p1, int(val), thickness=rad * 2)

        if not has_fg:
            return np.zeros((h, w), dtype=np.uint8)
        if not has_bg:
            # Ensure GrabCut always has a definite background border seed if user only painted FG
            mask[0:2, :] = cv2.GC_BGD
            mask[-2:, :] = cv2.GC_BGD
            mask[:, 0:2] = cv2.GC_BGD
            mask[:, -2:] = cv2.GC_BGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small_bgr, mask, None, bgd_model, fgd_model, self.grabcut_iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass

        bin_matte = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # Morphological hole closing + clean edge feather
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bin_matte = cv2.morphologyEx(bin_matte, cv2.MORPH_CLOSE, kernel)
        if scale < 1.0:
            matte = cv2.resize(bin_matte, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            matte = bin_matte
        if self.feather_px > 0.2:
            k = max(3, int(round(self.feather_px * 2.0)) | 1)
            matte = cv2.GaussianBlur(matte, (k, k), sigmaX=self.feather_px)
        return matte

    @staticmethod
    def propagate_matte_optical_flow(
        prev_rgb_u8: np.ndarray,
        next_rgb_u8: np.ndarray,
        prev_matte_u8: np.ndarray,
    ) -> np.ndarray:
        """Propagate an alpha matte from ``prev_rgb_u8`` to ``next_rgb_u8`` via Farneback dense optical flow."""
        h, w = prev_rgb_u8.shape[:2]
        scale = min(1.0, 480.0 / max(w, h))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        g0 = cv2.cvtColor(cv2.resize(prev_rgb_u8, (sw, sh)), cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(cv2.resize(next_rgb_u8, (sw, sh)), cv2.COLOR_RGB2GRAY)
        # Backward flow from next -> prev lets cv2.remap warp prev_matte cleanly onto next
        flow = cv2.calcOpticalFlowFarneback(
            g1, g0, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        grid_x, grid_y = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
        map_x = (grid_x + flow[:, :, 0]).astype(np.float32)
        map_y = (grid_y + flow[:, :, 1]).astype(np.float32)
        m_small = cv2.resize(prev_matte_u8, (sw, sh), interpolation=cv2.INTER_LINEAR)
        warped = cv2.remap(m_small, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.resize(warped, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else warped

    @staticmethod
    def apply_matte_rgba(frame_rgb_u8: np.ndarray, matte_u8: np.ndarray) -> np.ndarray:
        """Return an HxWx4 RGBA image with alpha channel set to ``matte_u8``."""
        return np.concatenate([frame_rgb_u8, matte_u8[:, :, None]], axis=-1)


# ---------------------------------------------------------------------------
# 3. Dynamic Particle & Optical Motion FX (Deterministic Frame-Seeded)
# ---------------------------------------------------------------------------

DYNAMIC_PARTICLE_PRESETS: tuple[str, ...] = (
    'bokeh_embers',
    'cinema_snow',
    'anamorphic_flare',
    'speed_lines_pro',
    'sparkle_dust',
)


def render_particle_fx(
    rgb_u8: np.ndarray,
    preset: str,
    frame_index: int,
    *,
    intensity: float = 0.7,
    seed: int = 42,
) -> np.ndarray:
    """Render deterministic dynamic particle & optical FX onto an HxWx3 uint8 RGB frame."""
    amp = float(np.clip(intensity, 0.0, 1.0))
    if amp <= 1e-3 or preset not in DYNAMIC_PARTICLE_PRESETS:
        return rgb_u8
    h, w = rgb_u8.shape[:2]
    t = float(frame_index) / 30.0
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    rng = np.random.default_rng(int(seed))

    if preset == 'bokeh_embers':
        count = 42
        xs = rng.uniform(0.0, 1.0, count)
        ys = rng.uniform(0.0, 1.0, count)
        speeds = rng.uniform(0.06, 0.18, count)
        radii = rng.uniform(0.008, 0.032, count) * min(w, h)
        phases = rng.uniform(0.0, math.tau, count)
        for i in range(count):
            px = int(((xs[i] + 0.04 * math.sin(t * 1.4 + phases[i])) % 1.0) * w)
            py = int(((ys[i] - t * speeds[i]) % 1.0) * h)
            rad = max(2, int(radii[i]))
            pulse = 0.65 + 0.35 * math.sin(t * 3.0 + phases[i])
            col = (255.0 * pulse, (165.0 + 45.0 * (i % 2)) * pulse, 70.0 * pulse)
            cv2.circle(overlay, (px, py), rad, col, -1, lineType=cv2.LINE_AA)
        overlay = cv2.GaussianBlur(overlay, (0, 0), sigmaX=max(2.0, min(w, h) * 0.008))

    elif preset == 'cinema_snow':
        count = 95
        xs = rng.uniform(0.0, 1.0, count)
        ys = rng.uniform(0.0, 1.0, count)
        depth = rng.uniform(0.35, 1.0, count)
        phases = rng.uniform(0.0, math.tau, count)
        for i in range(count):
            d = depth[i]
            px = int(((xs[i] + 0.03 * d * math.sin(t * 1.7 + phases[i]) + t * 0.02 * d) % 1.0) * w)
            py = int(((ys[i] + t * 0.14 * d) % 1.0) * h)
            rad = max(1, int(round(d * min(w, h) * 0.006)))
            br = 185.0 + 70.0 * d
            cv2.circle(overlay, (px, py), rad, (br, br, min(255.0, br + 12.0)), -1, lineType=cv2.LINE_AA)
        overlay = cv2.GaussianBlur(overlay, (3, 3), sigmaX=0.9)

    elif preset == 'anamorphic_flare':
        # Highlight-reactive horizontal blue/cyan cinema lens flare streak
        luma = 0.2126 * rgb_u8[:, :, 0].astype(np.float32) + 0.7152 * rgb_u8[:, :, 1].astype(np.float32) + 0.0722 * rgb_u8[:, :, 2].astype(np.float32)
        hi = np.clip((luma - 185.0) / 70.0, 0.0, 1.0)
        if float(hi.max()) < 0.05:
            # Synthesize a gentle sweeping optical flare when frame has no clipped highlights
            cy = int(h * (0.35 + 0.15 * math.sin(t * 0.9)))
            cx = int(w * (0.5 + 0.25 * math.cos(t * 0.7)))
            cv2.circle(hi, (cx, cy), max(4, min(w, h) // 28), 0.85, -1)
        streak = cv2.GaussianBlur(hi, (0, 0), sigmaX=max(12.0, w * 0.09), sigmaY=max(1.5, h * 0.004))
        overlay[:, :, 0] = streak * 110.0
        overlay[:, :, 1] = streak * 195.0
        overlay[:, :, 2] = streak * 255.0

    elif preset == 'speed_lines_pro':
        cx, cy = w * 0.5, h * 0.5
        rays = 72
        max_r = math.hypot(cx, cy) * 1.05
        angle_offset = (frame_index % 6) * 0.07
        for i in range(rays):
            ang = (i / rays) * math.tau + angle_offset + rng.uniform(-0.02, 0.02)
            r_in = max_r * rng.uniform(0.42, 0.68)
            p0 = (int(cx + math.cos(ang) * r_in), int(cy + math.sin(ang) * r_in))
            p1 = (int(cx + math.cos(ang) * max_r), int(cy + math.sin(ang) * max_r))
            cv2.line(overlay, p0, p1, (245.0, 248.0, 255.0), max(1, int(w / 640)), lineType=cv2.LINE_AA)

    elif preset == 'sparkle_dust':
        count = 55
        xs = rng.uniform(0.05, 0.95, count)
        ys = rng.uniform(0.05, 0.95, count)
        phases = rng.uniform(0.0, math.tau, count)
        for i in range(count):
            twinkle = max(0.0, math.sin(t * 4.5 + phases[i])) ** 3
            if twinkle < 0.08:
                continue
            px, py = int(xs[i] * w), int(ys[i] * h)
            arm = max(3, int(twinkle * min(w, h) * 0.018))
            col = (255.0 * twinkle, 245.0 * twinkle, 210.0 * twinkle)
            cv2.line(overlay, (px - arm, py), (px + arm, py), col, 1, lineType=cv2.LINE_AA)
            cv2.line(overlay, (px, py - arm), (px, py + arm), col, 1, lineType=cv2.LINE_AA)

    # Screen blend: 1 - (1 - base) * (1 - overlay * amp)
    base_f = rgb_u8.astype(np.float32) / 255.0
    ov_f = np.clip((overlay / 255.0) * amp, 0.0, 1.0)
    blended = 1.0 - (1.0 - base_f) * (1.0 - ov_f)
    return np.clip(np.rint(blended * 255.0), 0, 255).astype(np.uint8)
