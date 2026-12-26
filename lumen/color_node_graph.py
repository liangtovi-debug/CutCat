"""True Multi-Node Color Grading Graph (Serial, Parallel, Layer & Outside Nodes with per-node Power Windows)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


COLOR_NODE_KINDS = ('serial', 'parallel', 'layer', 'outside')
COLOR_NODE_MASKS = ('none', 'ellipse', 'rectangle')
MAX_COLOR_NODES = 16


@dataclass
class ColorGraphNode:
    """One grading node inside a clip's Color Node Graph."""
    id: str
    name: str
    kind: str = 'serial'
    enabled: bool = True
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    temperature: float = 0.0
    tint: float = 0.0
    lift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gamma: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lut_path: str = ''
    lut_strength: float = 1.0
    mask_shape: str = 'none'
    mask_cx: float = 0.5
    mask_cy: float = 0.5
    mask_rx: float = 0.35
    mask_ry: float = 0.35
    mask_feather: float = 0.12
    mask_invert: bool = False
    blend_weight: float = 1.0

    def __post_init__(self):
        self.lift = tuple(float(v) for v in self.lift)
        self.gamma = tuple(float(v) for v in self.gamma)
        self.gain = tuple(float(v) for v in self.gain)
        validate_color_node(self)

    def to_dict(self) -> dict[str, Any]:
        validate_color_node(self)
        d = asdict(self)
        d['lift'] = list(self.lift)
        d['gamma'] = list(self.gamma)
        d['gain'] = list(self.gain)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColorGraphNode:
        if not isinstance(data, dict) or 'id' not in data or 'name' not in data:
            raise ValueError('Invalid color graph node')
        d = dict(data)
        for k in ('lift', 'gamma', 'gain'):
            if k in d:
                d[k] = tuple(float(v) for v in d[k])
        return cls(**d)


def validate_color_node(node: ColorGraphNode) -> None:
    if not isinstance(node, ColorGraphNode):
        raise ValueError('Invalid color graph node')
    if not isinstance(node.id, str) or not node.id.strip():
        raise ValueError('Invalid color graph node id')
    if node.kind not in COLOR_NODE_KINDS:
        raise ValueError('Color node kind must be serial, parallel, layer, or outside')
    if node.mask_shape not in COLOR_NODE_MASKS:
        raise ValueError('Color node mask shape must be none, ellipse, or rectangle')
    for k in ('exposure', 'contrast', 'saturation', 'temperature', 'tint', 'lut_strength',
              'mask_cx', 'mask_cy', 'mask_rx', 'mask_ry', 'mask_feather', 'blend_weight'):
        val = getattr(node, k)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f'Non-finite color node parameter: {k}')


def validate_color_node_graph(nodes: list[ColorGraphNode]) -> None:
    if not isinstance(nodes, list) or len(nodes) > MAX_COLOR_NODES:
        raise ValueError('Color node graph must be a list of at most 16 nodes')
    seen: set[str] = set()
    for n in nodes:
        validate_color_node(n)
        if n.id in seen:
            raise ValueError('Duplicate color node id')
        seen.add(n.id)


def _node_mask_alpha(node: ColorGraphNode, h: int, w: int, *, force_invert: bool = False) -> np.ndarray:
    if node.mask_shape == 'none':
        return np.ones((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx + 0.5) / max(1.0, float(w))
    ny = (yy + 0.5) / max(1.0, float(h))
    rx = max(0.01, float(node.mask_rx))
    ry = max(0.01, float(node.mask_ry))
    dx = (nx - float(node.mask_cx)) / rx
    dy = (ny - float(node.mask_cy)) / ry
    dist = np.hypot(dx, dy) if node.mask_shape == 'ellipse' else np.maximum(np.abs(dx), np.abs(dy))
    f = max(0.005, float(node.mask_feather))
    alpha = np.clip((1.0 + f - dist) / (2.0 * f), 0.0, 1.0)
    invert = bool(node.mask_invert) ^ bool(force_invert)
    return (1.0 - alpha) if invert else alpha


def _apply_single_node(rgb: np.ndarray, node: ColorGraphNode) -> np.ndarray:
    out = rgb.astype(np.float32, copy=True)
    # Exposure (stops)
    if abs(node.exposure) > 1e-5:
        out = out * float(2.0 ** node.exposure)
    # Lift / Gain / Gamma primary wheels
    lift = np.asarray(node.lift, dtype=np.float32)[None, None, :]
    gain = np.asarray(node.gain, dtype=np.float32)[None, None, :]
    gamma = np.clip(np.asarray(node.gamma, dtype=np.float32), 0.1, 4.0)[None, None, :]
    out = out * gain + lift
    out = np.power(np.clip(out, 0.0, 10.0), 1.0 / gamma)
    # Contrast around 0.5 pivot
    if abs(node.contrast - 1.0) > 1e-5:
        out = (out - 0.5) * float(node.contrast) + 0.5
    # Temperature & tint white balance
    if abs(node.temperature) > 1e-5 or abs(node.tint) > 1e-5:
        t = float(node.temperature)
        g = float(node.tint)
        wb = np.array([1.0 + 0.18 * t, 1.0 - 0.14 * g, 1.0 - 0.18 * t], dtype=np.float32)[None, None, :]
        out = out * wb
    # Saturation (Rec.709 luma)
    if abs(node.saturation - 1.0) > 1e-5:
        luma = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
        out = luma + (out - luma) * float(node.saturation)
    # Optional per-node 3D .cube LUT
    if node.lut_path:
        try:
            from .color import apply_lut, load_cube
            lut = load_cube(node.lut_path)
            lut_out = apply_lut(np.clip(out, 0.0, 1.0), lut)
            s = float(np.clip(node.lut_strength, 0.0, 1.0))
            out = out * (1.0 - s) + lut_out * s
        except Exception:
            pass
    return np.clip(out, 0.0, 1.0)


def evaluate_color_node_graph(rgb: np.ndarray, nodes: list[ColorGraphNode]) -> np.ndarray:
    """Evaluate Serial, Parallel, Layer and Outside nodes in order on float32 RGB ``(H, W, 3)``."""
    if not nodes:
        return rgb
    h, w = rgb.shape[:2]
    current = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    prev_source = current
    prev_mask_node: ColorGraphNode | None = None
    i = 0
    while i < len(nodes):
        node = nodes[i]
        if not node.enabled:
            i += 1
            continue
        if node.kind == 'parallel':
            # Group consecutive parallel nodes fed from the same upstream ``current``
            group = []
            while i < len(nodes) and nodes[i].kind == 'parallel':
                if nodes[i].enabled:
                    group.append(nodes[i])
                i += 1
            if group:
                accum = np.zeros_like(current)
                wsum = 0.0
                for gnode in group:
                    graded = _apply_single_node(current, gnode)
                    m = _node_mask_alpha(gnode, h, w)[..., None]
                    blended = current * (1.0 - m) + graded * m
                    wt = max(0.05, float(gnode.blend_weight))
                    accum += blended * wt
                    wsum += wt
                prev_source = current
                current = np.clip(accum / max(1e-5, wsum), 0.0, 1.0)
                prev_mask_node = group[-1]
            continue
        if node.kind == 'outside':
            # Applies inverted mask of the previous masked node cleanly (key/outside split)
            ref = prev_mask_node if (prev_mask_node is not None and prev_mask_node.mask_shape != 'none') else node
            m = _node_mask_alpha(ref, h, w, force_invert=True)[..., None]
            graded = _apply_single_node(current, node)
            wt = float(np.clip(node.blend_weight, 0.0, 1.0))
            prev_source = current
            current = np.clip(current * (1.0 - m * wt) + graded * (m * wt), 0.0, 1.0)
            i += 1
            continue
        if node.kind == 'layer':
            # Layer mixer prioritizes the upper node's masked result over the upstream stack
            graded = _apply_single_node(prev_source, node)
            m = _node_mask_alpha(node, h, w)[..., None]
            wt = float(np.clip(node.blend_weight, 0.0, 1.0))
            current = np.clip(current * (1.0 - m * wt) + graded * (m * wt), 0.0, 1.0)
            prev_mask_node = node
            i += 1
            continue
        # Default: serial node
        graded = _apply_single_node(current, node)
        m = _node_mask_alpha(node, h, w)[..., None]
        wt = float(np.clip(node.blend_weight, 0.0, 1.0))
        prev_source = current
        current = np.clip(current * (1.0 - m * wt) + graded * (m * wt), 0.0, 1.0)
        prev_mask_node = node
        i += 1
    return current
