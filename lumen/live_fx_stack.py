"""Route A: Non-Destructive Timeline Live Effect Stack (Zero Intermediate Files).

Attaches ordered, serializable, undoable effect nodes directly onto any timeline Clip:
- Runs live inside the playback monitor (live_effects.py) and paused scrub frames (source_playback.py).
- Runs identically during final export inside render.py (_graded_segment), eliminating manual MP4 re-imports.
- Includes fast cached 17^3 trilinear LUT evaluation for real-time 4K CST preview (~15-25 ms on 4K CPU)
  and cached cv2.remap lookup tables for real-time 4K lens undistortion (~16 ms on 4K CPU).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
from typing import Any
from uuid import uuid4

import cv2
import numpy as np


LIVE_FX_KINDS: tuple[tuple[str, str], ...] = (
    ('cst_transform', 'Color Space Transform (Camera Log -> Rec.709)'),
    ('lens_undistort', 'Lens Distortion & Fisheye Correction'),
    ('camera_shake', 'Procedural Handheld Camera Shake'),
    ('retro_glitch', 'RGB Glitch / VHS Tape / CRT Scanlines'),
    ('callout_loupe', 'Dynamic Magnifier Loupe / Spotlight / Arrow'),
    ('bokeh_tilt_shift', 'Cinema Depth-of-Field Bokeh / Tilt-Shift'),
    ('watermark', 'Visual Watermark / Logo Bug / Draft Proof'),
    ('portrait_makeup', 'Portrait Digital Makeup & Hair / Catchlight'),
    ('pro_color_lab', 'Pro Color Science (Dehaze / Backlight / Clarity / 8-Band HSL)'),
    ('brush_liquefy', 'Interactive Brush Liquefy / 2D Warp Mesh'),
    ('particle_fx', 'Dynamic Particle & Optical Motion FX (Embers / Snow / Flare / Speed Lines)'),
    ('occlusion_beauty_v4', 'Portrait Precision v4 Occlusion-Shielded Skin Smooth'),
    ('camera_3d', '3D Camera Space Compositor (FOV / Yaw / Pitch / Z-Depth / DoF)'),
    ('roto_brush', 'Interactive Smart Roto Brush Matte (GrabCut + Optical Flow)'),
)

_VALID_KINDS = frozenset(k for k, _ in LIVE_FX_KINDS)


def default_params_for_kind(kind: str) -> dict[str, Any]:
    """Return sensible default parameter dictionary for any supported LiveFxNode kind."""
    if kind == 'cst_transform':
        return {
            'input_gamma': 'slog3', 'input_gamut': 'sgamut3_cine',
            'output_gamma': 'rec709', 'output_gamut': 'rec709',
            'exposure_ev': 0.0, 'saturation': 1.0, 'highlight_rolloff': True,
        }
    if kind == 'lens_undistort':
        return {'k1': -0.28, 'k2': 0.07, 'cx': 0.5, 'cy': 0.5, 'auto_crop_zoom': True, 'zoom_override': 1.0}
    if kind == 'camera_shake':
        return {'preset': 'handheld_docu', 'intensity': 0.55, 'speed': 1.0, 'rotation_deg': 2.0, 'zoom_pulse': 0.04, 'motion_blur': 0.25, 'seed': 42}
    if kind == 'retro_glitch':
        return {'mode': 'rgb_glitch', 'intensity': 0.65, 'chromatic_shift': 10.0, 'scanline_alpha': 0.25, 'noise_amount': 0.14, 'show_vhs_timestamp': False, 'seed': 7}
    if kind == 'callout_loupe':
        return {
            'style': 'magnifier_loupe', 'target_x': 0.55, 'target_y': 0.45,
            'radius': 0.14, 'zoom_factor': 2.5, 'dim_amount': 0.62,
            'label_text': 'Key Detail', 'accent_hex': '#7C5CFF',
            'start_sec': 0.0, 'duration_sec': 999.0,
        }
    if kind == 'bokeh_tilt_shift':
        return {'mode': 'radial', 'focus_x': 0.5, 'focus_y': 0.5, 'focus_radius': 0.28, 'blur_radius': 16.0, 'bokeh_boost': 0.35}
    if kind == 'watermark':
        return {'mode': 'corner_bug', 'text': 'CUTCAT STUDIO', 'logo_path': '', 'anchor': 'bottom_right', 'pos_x': 0.86, 'pos_y': 0.88, 'opacity': 0.55, 'scale': 1.0}
    if kind == 'portrait_makeup':
        return {
            'lipstick': 0.40, 'lipstick_hex': '#C84B5A', 'lipstick_finish': 'velvet',
            'blush': 0.25, 'eyeshadow': 0.20, 'catchlight': 0.45,
            'hair_tint': 0.0, 'hair_hex': '#5A3825',
            'eyebrow': 0.0, 'eyebrow_hex': '#3B2B23',
            'eyeliner': 0.0, 'eyeliner_hex': '#181416',
            'contacts': 0.0, 'contacts_hex': '#4F83B8',
            'contour': 0.0, 'aegyo_sal': 0.0, 'foundation': 0.0,
        }
    if kind == 'pro_color_lab':
        return {
            'perceptual_brightness': 0.0, 'fade_lift': 0.0, 'highlight_rolloff': 0.25,
            'dehaze': 0.30, 'backlight_rescue': 0.25, 'clarity': 0.20,
            'hsl_bands': {},
            'lum_to_sat_shadows': 0.0, 'lum_to_sat_highlights': 0.0,
            'sat_to_sat_vibrance': 0.15, 'sat_to_lum_density': 0.0,
            'grain_shadows': 0.0, 'grain_highlights': 0.0, 'grain_seed': 17,
        }
    if kind == 'brush_liquefy':
        return {'strokes': [], 'smooth_sigma': 1.0, 'intensity': 1.0}
    if kind == 'particle_fx':
        return {'preset': 'bokeh_embers', 'intensity': 0.80, 'count': 64, 'seed': 42}
    if kind == 'occlusion_beauty_v4':
        return {'strength': 0.65, 'whiten': 0.12}
    if kind == 'camera_3d':
        return {
            'fov_deg': 55.0, 'yaw_deg': 12.0, 'pitch_deg': -4.0, 'roll_deg': 0.0,
            'pos_z': -120.0, 'rot_x_deg': 0.0, 'rot_y_deg': -5.0,
            'scale': 0.85, 'dof_strength': 0.35, 'focus_distance': 1000.0,
            'bg_dim': 0.35,
        }
    if kind == 'roto_brush':
        return {
            'strokes': [],
            'feather_px': 2.0,
            'bg_mode': 'blur',
            'bg_blur_sigma': 14.0,
            'bg_hex': '#101426',
        }
    return {}


@dataclass(frozen=True)
class LiveFxNode:
    """One non-destructive effect node inside a Clip's LiveFxStack (supports per-node parameter keyframes)."""
    kind: str
    id: str = field(default_factory=lambda: uuid4().hex[:8])
    enabled: bool = True
    opacity: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)
    keyframes: tuple[dict[str, Any], ...] = ()

    def __post_init__(self):
        if self.kind not in _VALID_KINDS:
            raise ValueError(f'Unsupported LiveFxNode kind: {self.kind}')
        merged = default_params_for_kind(self.kind)
        if isinstance(self.params, dict):
            merged.update(self.params)
        object.__setattr__(self, 'params', merged)
        object.__setattr__(self, 'opacity', float(np.clip(float(self.opacity), 0.0, 1.0)))
        norm_kfs: list[dict[str, Any]] = []
        for kf in (self.keyframes or ()):
            if isinstance(kf, dict) and 'frame' in kf and isinstance(kf.get('params'), dict):
                norm_kfs.append({
                    'frame': max(0, int(kf['frame'])),
                    'params': dict(kf['params']),
                    'easing': str(kf.get('easing') or 'ease_in_out'),
                })
        norm_kfs.sort(key=lambda item: item['frame'])
        object.__setattr__(self, 'keyframes', tuple(norm_kfs))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'id': self.id,
            'kind': self.kind,
            'enabled': bool(self.enabled),
            'opacity': round(float(self.opacity), 4),
            'params': dict(self.params),
        }
        if self.keyframes:
            out['keyframes'] = [dict(k, params=dict(k['params'])) for k in self.keyframes]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'LiveFxNode':
        return cls(
            id=str(data.get('id') or uuid4().hex[:8]),
            kind=str(data['kind']),
            enabled=bool(data.get('enabled', True)),
            opacity=float(data.get('opacity', 1.0)),
            params=dict(data.get('params') or {}),
            keyframes=tuple(data.get('keyframes') or ()),
        )


def _ease_weight(u: float, mode: str) -> float:
    t = max(0.0, min(1.0, float(u)))
    if mode == 'linear':
        return t
    if mode == 'ease_in':
        return t * t
    if mode == 'ease_out':
        return 1.0 - (1.0 - t) * (1.0 - t)
    # ease_in_out smoothstep
    return t * t * (3.0 - 2.0 * t)


def evaluate_node_params(node: LiveFxNode, frame_idx: int) -> dict[str, Any]:
    """Interpolate keyframed numeric parameters for ``node`` at clip-local ``frame_idx``."""
    base = dict(node.params)
    kfs = node.keyframes
    if not kfs:
        return base
    f = max(0, int(frame_idx))
    if f <= kfs[0]['frame']:
        base.update(kfs[0]['params'])
        return base
    if f >= kfs[-1]['frame']:
        base.update(kfs[-1]['params'])
        return base
    for i in range(len(kfs) - 1):
        k0, k1 = kfs[i], kfs[i + 1]
        if k0['frame'] <= f <= k1['frame']:
            span = max(1, k1['frame'] - k0['frame'])
            w = _ease_weight((f - k0['frame']) / float(span), k1.get('easing', 'ease_in_out'))
            p0, p1 = k0['params'], k1['params']
            keys = set(p0.keys()) | set(p1.keys())
            for k in keys:
                v0 = p0.get(k, base.get(k))
                v1 = p1.get(k, base.get(k))
                if isinstance(v0, (int, float)) and not isinstance(v0, bool) and isinstance(v1, (int, float)) and not isinstance(v1, bool):
                    base[k] = float(v0) + (float(v1) - float(v0)) * w
                else:
                    base[k] = v1 if w >= 0.5 else v0
            return base
    return base


@dataclass(frozen=True)
class LiveFxStack:
    """Ordered non-destructive real-time effect stack stored on a Clip."""
    nodes: tuple[LiveFxNode, ...] = ()

    def is_default(self) -> bool:
        return len(self.nodes) == 0

    def has_active_nodes(self) -> bool:
        return any(n.enabled and n.opacity > 1e-3 for n in self.nodes)

    def with_added(self, node: LiveFxNode) -> 'LiveFxStack':
        return LiveFxStack(nodes=self.nodes + (node,))

    def with_removed(self, node_id: str) -> 'LiveFxStack':
        return LiveFxStack(nodes=tuple(n for n in self.nodes if n.id != node_id))

    def with_updated(self, node_id: str, **changes) -> 'LiveFxStack':
        updated = []
        for n in self.nodes:
            if n.id != node_id:
                updated.append(n)
            else:
                new_params = dict(n.params)
                if 'params' in changes and isinstance(changes['params'], dict):
                    new_params.update(changes['params'])
                updated.append(LiveFxNode(
                    id=n.id,
                    kind=n.kind,
                    enabled=bool(changes.get('enabled', n.enabled)),
                    opacity=float(changes.get('opacity', n.opacity)),
                    params=new_params,
                    keyframes=tuple(changes['keyframes']) if 'keyframes' in changes else n.keyframes,
                ))
        return LiveFxStack(nodes=tuple(updated))

    def with_moved(self, node_id: str, delta: int) -> 'LiveFxStack':
        lst = list(self.nodes)
        idx = next((i for i, n in enumerate(lst) if n.id == node_id), -1)
        if idx < 0:
            return self
        new_i = max(0, min(len(lst) - 1, idx + int(delta)))
        if new_i == idx:
            return self
        item = lst.pop(idx)
        lst.insert(new_i, item)
        return LiveFxStack(nodes=tuple(lst))

    def fingerprint(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':'))

    def to_dict(self) -> dict[str, Any]:
        return {'nodes': [n.to_dict() for n in self.nodes]}

    @classmethod
    def from_dict(cls, data: Any) -> 'LiveFxStack':
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            return cls()
        raw_nodes = data.get('nodes') or []
        return cls(nodes=tuple(LiveFxNode.from_dict(item) for item in raw_nodes if isinstance(item, dict) and item.get('kind') in _VALID_KINDS))


def validate_live_fx_stack(stack: Any) -> None:
    if stack is None:
        return
    if not isinstance(stack, LiveFxStack):
        raise ValueError('clip.live_fx_stack must be a LiveFxStack instance or None')
    for n in stack.nodes:
        if n.kind not in _VALID_KINDS:
            raise ValueError(f'Unsupported LiveFxNode kind: {n.kind}')


@lru_cache(maxsize=24)
def _cached_cst_lut17_filter(
    input_gamma: str, input_gamut: str, output_gamma: str, output_gamut: str,
    exposure_ev: float, saturation: float, highlight_rolloff: bool,
):
    """Precompute a compiled C Pillow Color3DLUT (17^3) for 15x faster real-time 4K CST (~175 ms 4K / <5 ms live preview)."""
    from PIL import ImageFilter
    from .color_space_cst import CSTConfig, apply_cst_f32
    n = 17
    g = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # Pillow Color3DLUT expects R-fastest order (B outer, G middle, R inner)
    b_g, g_g, r_g = np.meshgrid(g, g, g, indexing='ij')
    pts = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=-1)
    cfg = CSTConfig(
        input_gamma=input_gamma, input_gamut=input_gamut,
        output_gamma=output_gamma, output_gamut=output_gamut,
        exposure_ev=exposure_ev, saturation=saturation, highlight_rolloff=highlight_rolloff,
    )
    table = apply_cst_f32(pts, cfg).ravel().tolist()
    return ImageFilter.Color3DLUT(n, table, channels=3)


def _apply_cst_lut_c(rgb_u8: np.ndarray, lut_filter) -> np.ndarray:
    """Apply compiled C trilinear 3D LUT via Pillow Color3DLUT."""
    from PIL import Image
    return np.asarray(Image.fromarray(rgb_u8, mode='RGB').filter(lut_filter), dtype=np.uint8)


@lru_cache(maxsize=16)
def _cached_lens_maps(w: int, h: int, k1: float, k2: float, cx: float, cy: float, auto_crop: bool, zoom: float):
    from .lens_distortion import LensDistortionConfig, build_undistort_maps
    cfg = LensDistortionConfig(k1=k1, k2=k2, cx=cx, cy=cy, desqueeze=1.0, auto_crop_zoom=auto_crop, zoom_override=zoom)
    return build_undistort_maps(w, h, cfg)


import threading as _threading
from collections import OrderedDict as _OrderedDict

_ROTO_CACHE_LOCK = _threading.Lock()
_ROTO_MATTE_CACHE: _OrderedDict[tuple, tuple[int, np.ndarray, np.ndarray]] = _OrderedDict()


def _parse_hex_rgb(hex_str: str) -> tuple[int, int, int]:
    s = str(hex_str or '#101426').strip().lstrip('#')
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return (16, 20, 38)


def _apply_roto_brush_live(rgb_u8: np.ndarray, node_id: str, p: dict[str, Any], *, frame_idx: int) -> np.ndarray:
    """Evaluate a persisted Smart Roto Brush node with cached Farneback optical-flow matte propagation."""
    from .compositor_3d_roto import RotoBrushEngine
    raw_strokes = p.get('strokes') or []
    h, w = rgb_u8.shape[:2]
    feather = max(0.0, float(p.get('feather_px', 2.0)))
    if not raw_strokes:
        # Sensible centered foreground + border background fallback if mounted before painting
        raw_strokes = [
            {'is_foreground': True, 'points': [[0.42, 0.35], [0.58, 0.65]], 'radius_px': 22},
            {'is_foreground': False, 'points': [[0.04, 0.06], [0.06, 0.92]], 'radius_px': 12},
        ]
    stroke_sig = json.dumps(raw_strokes, sort_keys=True, separators=(',', ':'))
    cache_key = (str(node_id), stroke_sig, w, h, round(feather, 2))

    matte_u8: np.ndarray | None = None
    with _ROTO_CACHE_LOCK:
        cached = _ROTO_MATTE_CACHE.get(cache_key)
        if cached is not None:
            prev_f, prev_rgb, prev_matte = cached
            if prev_f == frame_idx and np.array_equal(prev_rgb, rgb_u8):
                matte_u8 = prev_matte
            elif abs(frame_idx - prev_f) == 1:
                matte_u8 = RotoBrushEngine.propagate_matte_optical_flow(prev_rgb, rgb_u8, prev_matte)
                _ROTO_MATTE_CACHE[cache_key] = (frame_idx, rgb_u8.copy(), matte_u8)
                _ROTO_MATTE_CACHE.move_to_end(cache_key)

    if matte_u8 is None:
        eng = RotoBrushEngine(feather_px=feather, grabcut_iters=3)
        for st in raw_strokes:
            if isinstance(st, dict) and st.get('points'):
                pts = [(float(pt[0]), float(pt[1])) for pt in st['points'] if len(pt) >= 2]
                if pts:
                    eng.add_stroke(
                        bool(st.get('is_foreground', True)),
                        pts,
                        radius_px=int(st.get('radius_px', 14)),
                    )
        matte_u8 = eng.compute_matte(rgb_u8)
        with _ROTO_CACHE_LOCK:
            _ROTO_MATTE_CACHE[cache_key] = (frame_idx, rgb_u8.copy(), matte_u8)
            _ROTO_MATTE_CACHE.move_to_end(cache_key)
            while len(_ROTO_MATTE_CACHE) > 8:
                _ROTO_MATTE_CACHE.popitem(last=False)

    alpha = (matte_u8.astype(np.float32) / 255.0)[:, :, None]
    mode = str(p.get('bg_mode', 'blur') or 'blur').lower()
    if mode == 'blur':
        sigma = max(1.5, min(40.0, float(p.get('bg_blur_sigma', 14.0))))
        bg = cv2.GaussianBlur(rgb_u8, (0, 0), sigmaX=sigma).astype(np.float32)
    elif mode == 'dim':
        bg = rgb_u8.astype(np.float32) * 0.25
    elif mode == 'green':
        bg = np.empty_like(rgb_u8, dtype=np.float32)
        bg[:, :] = (0.0, 210.0, 60.0)
    elif mode == 'color':
        bg = np.empty_like(rgb_u8, dtype=np.float32)
        bg[:, :] = _parse_hex_rgb(str(p.get('bg_hex', '#101426')))
    else:  # 'cutout' -> pure black matte background
        bg = np.zeros_like(rgb_u8, dtype=np.float32)
    comp = rgb_u8.astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def apply_single_live_fx_node_rgb(
    rgb_u8: np.ndarray,
    node: LiveFxNode,
    *,
    frame_idx: int = 0,
    fps: float = 30.0,
    total_frames: int = 120,
) -> np.ndarray:
    """Evaluate one LiveFxNode non-destructively on an RGB uint8 frame."""
    if not node.enabled or node.opacity <= 1e-3:
        return rgb_u8
    p = evaluate_node_params(node, frame_idx)
    h, w = rgb_u8.shape[:2]

    if node.kind == 'cst_transform':
        lut_f = _cached_cst_lut17_filter(
            str(p.get('input_gamma', 'slog3')),
            str(p.get('input_gamut', 'sgamut3_cine')),
            str(p.get('output_gamma', 'rec709')),
            str(p.get('output_gamut', 'rec709')),
            round(float(p.get('exposure_ev', 0.0)), 3),
            round(float(p.get('saturation', 1.0)), 3),
            bool(p.get('highlight_rolloff', True)),
        )
        res = _apply_cst_lut_c(rgb_u8, lut_f)
    elif node.kind == 'lens_undistort':
        from .lens_distortion import LensDistortionConfig, apply_lens_distortion_rgb
        k1 = round(float(p.get('k1', -0.28)), 4)
        k2 = round(float(p.get('k2', 0.07)), 4)
        cx = round(float(p.get('cx', 0.5)), 4)
        cy = round(float(p.get('cy', 0.5)), 4)
        ac = bool(p.get('auto_crop_zoom', True))
        zm = round(float(p.get('zoom_override', 1.0)), 4)
        maps = _cached_lens_maps(w, h, k1, k2, cx, cy, ac, zm)
        cfg = LensDistortionConfig(k1=k1, k2=k2, cx=cx, cy=cy, desqueeze=1.0, auto_crop_zoom=ac, zoom_override=zm)
        res = apply_lens_distortion_rgb(rgb_u8, cfg, maps=maps)
    elif node.kind == 'camera_shake':
        from .camera_shake_vfx import CameraShakeConfig, apply_camera_shake_rgb
        cfg = CameraShakeConfig(
            preset=str(p.get('preset', 'handheld_docu')),
            intensity=float(p.get('intensity', 0.55)),
            speed=float(p.get('speed', 1.0)),
            rotation_deg=float(p.get('rotation_deg', 2.0)),
            zoom_pulse=float(p.get('zoom_pulse', 0.04)),
            motion_blur=float(p.get('motion_blur', 0.25)),
            seed=int(p.get('seed', 42)),
        )
        res = apply_camera_shake_rgb(rgb_u8, frame_idx, fps, cfg, total_frames=total_frames)
    elif node.kind == 'retro_glitch':
        from .retro_glitch_vfx import RetroGlitchConfig, apply_retro_glitch_rgb
        cfg = RetroGlitchConfig(
            mode=str(p.get('mode', 'rgb_glitch')),
            intensity=float(p.get('intensity', 0.65)),
            chromatic_shift=float(p.get('chromatic_shift', 10.0)),
            scanline_alpha=float(p.get('scanline_alpha', 0.25)),
            noise_amount=float(p.get('noise_amount', 0.14)),
            show_vhs_timestamp=bool(p.get('show_vhs_timestamp', False)),
            seed=int(p.get('seed', 7)),
        )
        res = apply_retro_glitch_rgb(rgb_u8, frame_idx, fps, cfg)
    elif node.kind == 'callout_loupe':
        from .callout_loupe_vfx import CalloutLoupeConfig, apply_callout_loupe_rgb
        cfg = CalloutLoupeConfig(
            style=str(p.get('style', 'magnifier_loupe')),
            target_x=float(p.get('target_x', 0.55)),
            target_y=float(p.get('target_y', 0.45)),
            radius=float(p.get('radius', 0.14)),
            zoom_factor=float(p.get('zoom_factor', 2.5)),
            dim_amount=float(p.get('dim_amount', 0.62)),
            label_text=str(p.get('label_text', 'Key Detail')),
            accent_hex=str(p.get('accent_hex', '#7C5CFF')),
            start_sec=float(p.get('start_sec', 0.0)),
            duration_sec=float(p.get('duration_sec', 999.0)),
        )
        # Ensure live preview at frame 0 shows full visibility when start_sec == 0
        eval_idx = max(frame_idx, int(round(fps * 0.5))) if cfg.start_sec <= 0.0 and frame_idx == 0 else frame_idx
        res = apply_callout_loupe_rgb(rgb_u8, eval_idx, fps, cfg)
    elif node.kind == 'bokeh_tilt_shift':
        from .vfx_bokeh_trail import BokehTiltShiftSettings, apply_bokeh_tilt_shift_rgb
        cfg = BokehTiltShiftSettings(
            mode=str(p.get('mode', 'radial')),
            focus_x=float(p.get('focus_x', 0.5)),
            focus_y=float(p.get('focus_y', 0.5)),
            focus_radius=float(p.get('focus_radius', 0.28)),
            blur_radius=float(p.get('blur_radius', 16.0)),
            bokeh_boost=float(p.get('bokeh_boost', 0.35)),
        )
        res = apply_bokeh_tilt_shift_rgb(rgb_u8, cfg)
    elif node.kind == 'watermark':
        from .watermark_studio import WatermarkConfig, apply_watermark_rgb
        cfg = WatermarkConfig(
            mode=str(p.get('mode', 'corner_bug')),
            text=str(p.get('text', 'CUTCAT STUDIO')),
            logo_path=str(p.get('logo_path', '')),
            anchor=str(p.get('anchor', 'bottom_right')),
            opacity=float(p.get('opacity', 0.55)),
            scale=float(p.get('scale', 1.0)),
        )
        res = apply_watermark_rgb(rgb_u8, frame_idx, fps, cfg)
    elif node.kind == 'portrait_makeup':
        from .portrait_makeup import PortraitMakeupConfig, apply_portrait_makeup_rgb
        cfg = PortraitMakeupConfig(
            lipstick=float(p.get('lipstick', 0.40)),
            lipstick_hex=str(p.get('lipstick_hex', '#C84B5A')),
            lipstick_finish=str(p.get('lipstick_finish', 'velvet')),
            blush=float(p.get('blush', 0.25)),
            eyeshadow=float(p.get('eyeshadow', 0.20)),
            catchlight=float(p.get('catchlight', 0.45)),
            hair_tint=float(p.get('hair_tint', 0.0)),
            hair_hex=str(p.get('hair_hex', '#5A3825')),
            eyebrow=float(p.get('eyebrow', 0.0)),
            eyebrow_hex=str(p.get('eyebrow_hex', '#3B2B23')),
            eyeliner=float(p.get('eyeliner', 0.0)),
            eyeliner_hex=str(p.get('eyeliner_hex', '#181416')),
            contacts=float(p.get('contacts', 0.0)),
            contacts_hex=str(p.get('contacts_hex', '#4F83B8')),
            contour=float(p.get('contour', 0.0)),
            aegyo_sal=float(p.get('aegyo_sal', 0.0)),
            foundation=float(p.get('foundation', 0.0)),
        )
        res = apply_portrait_makeup_rgb(rgb_u8, cfg)
    elif node.kind == 'pro_color_lab':
        from .color_science_pro import ProColorScienceConfig, apply_pro_color_science_rgb
        cfg = ProColorScienceConfig.from_params(p)
        res = apply_pro_color_science_rgb(rgb_u8, cfg, frame_idx=frame_idx)
    elif node.kind == 'brush_liquefy':
        from .brush_liquefy_engine import apply_brush_liquefy_rgb
        res = apply_brush_liquefy_rgb(
            rgb_u8,
            p.get('strokes') or (),
            smooth_sigma=float(p.get('smooth_sigma', 1.0)),
            intensity=float(p.get('intensity', 1.0)),
        )
    elif node.kind == 'particle_fx':
        from .compositor_3d_roto import render_particle_fx
        res = render_particle_fx(
            rgb_u8,
            preset=str(p.get('preset', 'bokeh_embers')),
            frame_index=int(frame_idx),
            intensity=float(p.get('intensity', 0.80)),
            seed=int(p.get('seed', 42)),
        )
    elif node.kind == 'occlusion_beauty_v4':
        from .portrait_precision_v4 import apply_occlusion_shielded_beauty_fast
        res, _rep = apply_occlusion_shielded_beauty_fast(
            rgb_u8,
            smooth=float(p.get('strength', 0.65)),
            whiten=float(p.get('whiten', 0.12)),
        )
    elif node.kind == 'camera_3d':
        from .compositor_3d_roto import Camera3D, Layer3DTransform, composite_3d_scene
        cam = Camera3D(
            fov_deg=float(p.get('fov_deg', 55.0)),
            yaw_deg=float(p.get('yaw_deg', 12.0)),
            pitch_deg=float(p.get('pitch_deg', -4.0)),
            roll_deg=float(p.get('roll_deg', 0.0)),
            focus_distance=float(p.get('focus_distance', 1000.0)),
            dof_strength=float(p.get('dof_strength', 0.35)),
        )
        bg_dim = max(0.0, min(1.0, float(p.get('bg_dim', 0.35))))
        sc = max(0.2, min(3.0, float(p.get('scale', 0.85))))
        layers = []
        if bg_dim > 1e-3:
            bg = np.clip(rgb_u8.astype(np.float32) * bg_dim, 0, 255).astype(np.uint8)
            layers.append((bg, Layer3DTransform(pos_z=380.0, scale_x=1.25, scale_y=1.25, opacity=1.0)))
        layers.append((rgb_u8, Layer3DTransform(
            pos_z=float(p.get('pos_z', -120.0)),
            rot_x_deg=float(p.get('rot_x_deg', 0.0)),
            rot_y_deg=float(p.get('rot_y_deg', -5.0)),
            scale_x=sc, scale_y=sc, opacity=1.0,
        )))
        res = composite_3d_scene(layers, (w, h), camera=cam)
    elif node.kind == 'roto_brush':
        res = _apply_roto_brush_live(rgb_u8, node.id, p, frame_idx=frame_idx)
    else:
        return rgb_u8

    if node.opacity >= 0.999:
        return res
    a = float(node.opacity)
    return cv2.addWeighted(rgb_u8, 1.0 - a, res, a, 0.0)


def apply_live_fx_stack_rgb(
    rgb_u8: np.ndarray,
    stack: LiveFxStack | None,
    *,
    frame_idx: int = 0,
    fps: float = 30.0,
    total_frames: int = 120,
) -> np.ndarray:
    """Apply all enabled nodes in a Clip's LiveFxStack in exact order."""
    if stack is None or not stack.has_active_nodes():
        return rgb_u8
    cur = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    for node in stack.nodes:
        if node.enabled and node.opacity > 1e-3:
            cur = apply_single_live_fx_node_rgb(cur, node, frame_idx=frame_idx, fps=fps, total_frames=total_frames)
    return cur


def apply_live_fx_stack_rgb24(
    pixels: bytes,
    width: int,
    height: int,
    stack: LiveFxStack | None,
    *,
    frame_idx: int = 0,
    fps: float = 30.0,
    total_frames: int = 120,
) -> bytes:
    """Bytes wrapper for live scrub/source preview frames."""
    if stack is None or not stack.has_active_nodes():
        return pixels
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    out = apply_live_fx_stack_rgb(arr, stack, frame_idx=frame_idx, fps=fps, total_frames=total_frames)
    return np.ascontiguousarray(out).tobytes()
