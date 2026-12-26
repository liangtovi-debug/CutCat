"""Color-Blindness Accessibility Proofing Simulator (Protan/Deutan/Tritan/Mono) & 4-Up Director Look Comparison Sheet."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .color_advanced import ChannelMixerSplitTone, apply_channel_mixer_split_tone


CVD_MODES: tuple[tuple[str, str], ...] = (
    ('normal', 'Normal Trichromatic Vision'),
    ('protanopia', 'Protanopia (Red-Blind Proofing)'),
    ('deuteranopia', 'Deuteranopia (Green-Blind Proofing)'),
    ('tritanopia', 'Tritanopia (Blue-Yellow Blind Proofing)'),
    ('achromatopsia', 'Achromatopsia (Monochrome Luminance Check)'),
)

# Canonical Viénot / Brettel linear-sRGB color vision deficiency simulation matrices
_CVD_MATRICES: dict[str, np.ndarray] = {
    'protanopia': np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281,  0.099216],
        [-0.003882, -0.048116, 1.051998],
    ], dtype=np.float32),
    'deuteranopia': np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501,  0.047413],
        [-0.011820, 0.042940, 0.968881],
    ], dtype=np.float32),
    'tritanopia': np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809,  0.147602],
        [0.004733,  0.691367,  0.303900],
    ], dtype=np.float32),
    'achromatopsia': np.array([
        [0.2126, 0.7152, 0.0722],
        [0.2126, 0.7152, 0.0722],
        [0.2126, 0.7152, 0.0722],
    ], dtype=np.float32),
}


def simulate_color_vision_rgb(rgb_u8: np.ndarray, mode: str = 'deuteranopia') -> np.ndarray:
    """Simulate color vision deficiency in linear Rec.709 light for broadcast accessibility QA."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    if mode not in _CVD_MATRICES:
        return img.copy()
    srgb = img.astype(np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    sim_lin = np.clip(np.einsum('...j,ij->...i', lin, _CVD_MATRICES[mode]), 0.0, 1.0)
    sim_srgb = np.where(sim_lin <= 0.0031308, sim_lin * 12.92, 1.055 * (sim_lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(sim_srgb * 255.0), 0, 255).astype(np.uint8)


def render_quad_look_comparison_png(
    frame_rgb_u8: np.ndarray,
    output_png: str | Path,
    *,
    cell_width: int = 640,
    cell_height: int = 360,
) -> Path:
    """Render a 2×2 Director Look Comparison Review Sheet PNG (Original + 3 Cinema Grades)."""
    base = cv2.resize(np.asarray(frame_rgb_u8, dtype=np.uint8), (cell_width, cell_height), interpolation=cv2.INTER_AREA)
    f = base.astype(np.float32) / 255.0

    looks: tuple[tuple[str, ChannelMixerSplitTone | None], ...] = (
        ('A | Original Uncorrected', None),
        ('B | Cinema Teal & Orange', ChannelMixerSplitTone(
            r_row=(1.08, -0.04, -0.04), g_row=(-0.02, 1.02, 0.0), b_row=(-0.06, 0.04, 1.02),
            shadow_rgb=(0.12, 0.56, 0.72), shadow_strength=0.40,
            highlight_rgb=(0.99, 0.72, 0.36), highlight_strength=0.35, balance=0.48,
        )),
        ('C | Warm Film Stock', ChannelMixerSplitTone(
            r_row=(1.05, 0.03, -0.04), g_row=(0.0, 1.0, 0.02), b_row=(0.02, -0.04, 0.94),
            shadow_rgb=(0.24, 0.20, 0.32), shadow_strength=0.26,
            highlight_rgb=(1.0, 0.86, 0.62), highlight_strength=0.32, balance=0.52,
        )),
        ('D | Silver Monochrome', ChannelMixerSplitTone(
            r_row=(0.30, 0.59, 0.11), g_row=(0.30, 0.59, 0.11), b_row=(0.30, 0.59, 0.11),
            shadow_rgb=(0.18, 0.24, 0.34), shadow_strength=0.20,
            highlight_rgb=(0.98, 0.94, 0.84), highlight_strength=0.16, balance=0.50,
        )),
    )

    gap = 6
    sheet = np.full((cell_height * 2 + gap, cell_width * 2 + gap, 3), (12, 14, 22), dtype=np.uint8)
    for idx, (label, spec) in enumerate(looks):
        cell = base.copy() if spec is None else np.clip(np.round(apply_channel_mixer_split_tone(f, spec) * 255.0), 0, 255).astype(np.uint8)
        cv2.rectangle(cell, (10, 10), (min(cell_width - 10, 265), 38), (12, 15, 24), -1)
        cv2.rectangle(cell, (10, 10), (min(cell_width - 10, 265), 38), (124, 92, 255), 1)
        cv2.putText(cell, label, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (242, 246, 255), 1, cv2.LINE_AA)
        row, col = divmod(idx, 2)
        y0 = row * (cell_height + gap)
        x0 = col * (cell_width + gap)
        sheet[y0:y0 + cell_height, x0:x0 + cell_width] = cell

    out = Path(output_png).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode('.png', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError('Failed to encode 4-Up Look Sheet PNG.')
    out.write_bytes(buf.tobytes())
    return out
