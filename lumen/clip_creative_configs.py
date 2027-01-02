"""Validated, serializable foundational creative configs for CutCat Studio:

1. ``CanvasBackgroundConfig`` (Project-level Blur / Solid / Gradient canvas fill)
2. ``ClipAnimationConfig`` (Non-destructive Rust In / Out / Combo clip animations + motion blur)
3. ``VoiceChangerConfig`` (Rust pitch-preserving time-stretch + 3-param formant voice changer)
4. ``FLOWER_TEXT_PRESETS`` (8 multi-layer styled subtitle cards)

All configs omit themselves from ``.lumen`` JSON when neutral/default to preserve
100% backward compatibility with existing v43 project round-trip contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import cv2
import numpy as np

from .rust_core import (
    COMBO_ANIM_IDS,
    COMBO_ANIM_PRESETS,
    IN_ANIM_IDS,
    IN_ANIM_PRESETS,
    OUT_ANIM_IDS,
    OUT_ANIM_PRESETS,
    rust_eval_clip_animation,
)

_HEX_RE = re.compile(r'^#[0-9a-fA-F]{6}$')

CANVAS_BG_MODES: tuple[str, ...] = ('black', 'blur', 'solid', 'gradient')
PRESERVE_PITCH_MODES: tuple[str, ...] = ('music', 'speech', 'hq', 'fast')

# (key, label_en, label_zh, pitch_st, formant_st, crispness, robot_mod)
RUST_VOICE_PRESETS: tuple[tuple[str, str, str, float, float, float, float], ...] = (
    ('', 'Original', '原声', 0.0, 0.0, 0.0, 0.0),
    ('male_to_female', 'Male -> Female', '男变女', 5.0, 2.6, 0.42, 0.0),
    ('female_to_male', 'Female -> Male', '女变男', -4.8, -2.5, 0.22, 0.0),
    ('youth_bright', 'Youth / Anime', '萝莉/少女', 4.2, 3.4, 0.65, 0.0),
    ('deep_uncle', 'Deep Baritone', '大叔/深沉', -4.0, -2.8, 0.28, 0.0),
    ('broadcast_polish', 'Broadcast Clear', '播音磁感', -1.2, -0.8, 0.50, 0.0),
    ('chipmunk', 'Chipmunk', '花栗鼠', 8.5, 4.8, 0.60, 0.0),
    ('monster_bass', 'Monster Bass', '怪兽低音', -8.0, -4.5, 0.15, 0.12),
    ('robot_cyborg', 'Sci-Fi Robot', '机器人', -1.5, -1.0, 0.40, 0.80),
)

RUST_VOICE_PRESETS_BY_KEY: dict[str, tuple[str, str, str, float, float, float, float]] = {
    p[0]: p for p in RUST_VOICE_PRESETS
}

# 8 studio Flower-Text (花字) multi-layer CaptionStyle presets
FLOWER_TEXT_PRESETS: tuple[dict[str, Any], ...] = (
    {
        'key': 'variety_yellow',
        'label': 'Variety Pop Yellow',
        'label_zh': '综艺醒目黄',
        'swatch': '#FFE14D',
        'color': '#FFE14D',
        'outline_color': '#1A0E2E',
        'outline_width': 5,
        'shadow_enabled': True,
        'shadow_color': '#000000',
        'shadow_offset': 4,
        'box_enabled': False,
        'karaoke_highlight_color': '#FF6B9D',
        'animation': 'pop_in',
    },
    {
        'key': 'neon_violet',
        'label': 'Neon Lavender Glow',
        'label_zh': '霓虹发光紫',
        'swatch': '#C49BFF',
        'color': '#F5EEFF',
        'outline_color': '#7C4DFF',
        'outline_width': 4,
        'shadow_enabled': True,
        'shadow_color': '#5E2BFF',
        'shadow_offset': 5,
        'box_enabled': False,
        'karaoke_highlight_color': '#4EF2D2',
        'animation': 'fade',
    },
    {
        'key': 'cinema_gold',
        'label': 'Cinema Black & Gold',
        'label_zh': '电影黑金描边',
        'swatch': '#F2C97D',
        'color': '#F7DBA7',
        'outline_color': '#1E160A',
        'outline_width': 3,
        'shadow_enabled': True,
        'shadow_color': '#000000',
        'shadow_offset': 3,
        'box_enabled': True,
        'box_color': '#0E0D14',
        'box_opacity': 0.72,
        'box_padding': 12,
        'karaoke_highlight_color': '#FFE082',
        'animation': 'fade',
    },
    {
        'key': 'cream_pill',
        'label': 'Soft Cream Card',
        'label_zh': '清新奶油底框',
        'swatch': '#FFF4E6',
        'color': '#262033',
        'outline_color': '#FFFFFF',
        'outline_width': 0,
        'shadow_enabled': False,
        'shadow_color': '#000000',
        'shadow_offset': 0,
        'box_enabled': True,
        'box_color': '#FFF7EC',
        'box_opacity': 0.92,
        'box_padding': 14,
        'karaoke_highlight_color': '#FF7E5F',
        'animation': 'slide_up',
    },
    {
        'key': 'cyber_cyan',
        'label': 'Cyber Mint Cyan',
        'label_zh': '赛博薄荷蓝',
        'swatch': '#38F2D6',
        'color': '#E8FFF9',
        'outline_color': '#00BFA5',
        'outline_width': 4,
        'shadow_enabled': True,
        'shadow_color': '#091826',
        'shadow_offset': 4,
        'box_enabled': True,
        'box_color': '#0B1626',
        'box_opacity': 0.65,
        'box_padding': 10,
        'karaoke_highlight_color': '#38F2D6',
        'animation': 'pop_in',
    },
    {
        'key': 'viral_crimson',
        'label': 'Viral Red Banner',
        'label_zh': '爆款红底白字',
        'swatch': '#E53955',
        'color': '#FFFFFF',
        'outline_color': '#5C0B1B',
        'outline_width': 2,
        'shadow_enabled': True,
        'shadow_color': '#1F0409',
        'shadow_offset': 3,
        'box_enabled': True,
        'box_color': '#D92B4B',
        'box_opacity': 0.90,
        'box_padding': 12,
        'karaoke_highlight_color': '#FFE66D',
        'animation': 'pop_in',
    },
    {
        'key': 'karaoke_mint',
        'label': 'Karaoke Word Highlight',
        'label_zh': '卡拉OK逐词亮',
        'swatch': '#50E3C2',
        'color': '#FFFFFF',
        'outline_color': '#161326',
        'outline_width': 4,
        'shadow_enabled': True,
        'shadow_color': '#000000',
        'shadow_offset': 3,
        'box_enabled': False,
        'karaoke_highlight_color': '#50E3C2',
        'animation': 'karaoke',
    },
    {
        'key': 'minimal_clean',
        'label': 'Minimal Doc Shadow',
        'label_zh': '极简白字柔影',
        'swatch': '#ECEFF6',
        'color': '#FFFFFF',
        'outline_color': '#101018',
        'outline_width': 2,
        'shadow_enabled': True,
        'shadow_color': '#000000',
        'shadow_offset': 3,
        'box_enabled': False,
        'karaoke_highlight_color': '#B89EFF',
        'animation': 'none',
    },
)


def _check_hex(val: Any, name: str) -> str:
    if not isinstance(val, str) or not _HEX_RE.match(val):
        raise ValueError(f'{name} must be a #RRGGBB hex color')
    return val.upper()


@dataclass(frozen=True)
class CanvasBackgroundConfig:
    """Project-level canvas background fill (Black / Blur / Solid / Gradient)."""
    mode: str = 'black'
    blur_strength: float = 0.55       # 0.1 .. 1.0 (Soft 0.25, Med 0.55, Heavy 0.80, Ultra 1.0)
    color_primary: str = '#181624'
    color_secondary: str = '#3A2D5C'
    gradient_angle_deg: float = 135.0
    dim_amount: float = 0.18          # 0.0 .. 0.85

    def __post_init__(self) -> None:
        validate_canvas_background(self)

    def is_default(self) -> bool:
        return self.mode == 'black'

    def to_dict(self) -> dict[str, Any]:
        return {
            'mode': self.mode,
            'blur_strength': round(float(self.blur_strength), 4),
            'color_primary': self.color_primary,
            'color_secondary': self.color_secondary,
            'gradient_angle_deg': round(float(self.gradient_angle_deg), 2),
            'dim_amount': round(float(self.dim_amount), 4),
        }

    @classmethod
    def from_dict(cls, data: Any) -> 'CanvasBackgroundConfig':
        if not isinstance(data, dict):
            raise ValueError('Invalid canvas_background config')
        return cls(
            mode=str(data.get('mode', 'black')),
            blur_strength=float(data.get('blur_strength', 0.55)),
            color_primary=str(data.get('color_primary', '#181624')),
            color_secondary=str(data.get('color_secondary', '#3A2D5C')),
            gradient_angle_deg=float(data.get('gradient_angle_deg', 135.0)),
            dim_amount=float(data.get('dim_amount', 0.18)),
        )


def validate_canvas_background(cfg: CanvasBackgroundConfig) -> None:
    if not isinstance(cfg, CanvasBackgroundConfig):
        raise ValueError('Invalid CanvasBackgroundConfig')
    if cfg.mode not in CANVAS_BG_MODES:
        raise ValueError(f'Unsupported canvas background mode: {cfg.mode}')
    if not (isinstance(cfg.blur_strength, (int, float)) and math.isfinite(cfg.blur_strength) and 0.0 <= cfg.blur_strength <= 1.0):
        raise ValueError('canvas_background.blur_strength must be in 0..1')
    _check_hex(cfg.color_primary, 'canvas_background.color_primary')
    _check_hex(cfg.color_secondary, 'canvas_background.color_secondary')
    if not (isinstance(cfg.gradient_angle_deg, (int, float)) and math.isfinite(cfg.gradient_angle_deg) and -360.0 <= cfg.gradient_angle_deg <= 360.0):
        raise ValueError('canvas_background.gradient_angle_deg must be in -360..360')
    if not (isinstance(cfg.dim_amount, (int, float)) and math.isfinite(cfg.dim_amount) and 0.0 <= cfg.dim_amount <= 0.85):
        raise ValueError('canvas_background.dim_amount must be in 0..0.85')


@dataclass(frozen=True)
class ClipAnimationConfig:
    """Non-destructive clip-level In / Out / Combo animation presets (evaluated in Rust)."""
    in_preset: str = ''
    in_duration_frames: int = 15
    out_preset: str = ''
    out_duration_frames: int = 15
    combo_preset: str = ''

    def __post_init__(self) -> None:
        validate_clip_animation(self)

    def is_default(self) -> bool:
        return not (self.in_preset or self.out_preset or self.combo_preset)

    def to_dict(self) -> dict[str, Any]:
        return {
            'in_preset': self.in_preset,
            'in_duration_frames': int(self.in_duration_frames),
            'out_preset': self.out_preset,
            'out_duration_frames': int(self.out_duration_frames),
            'combo_preset': self.combo_preset,
        }

    @classmethod
    def from_dict(cls, data: Any) -> 'ClipAnimationConfig':
        if not isinstance(data, dict):
            raise ValueError('Invalid clip_animation config')
        return cls(
            in_preset=str(data.get('in_preset', '')),
            in_duration_frames=int(data.get('in_duration_frames', 15)),
            out_preset=str(data.get('out_preset', '')),
            out_duration_frames=int(data.get('out_duration_frames', 15)),
            combo_preset=str(data.get('combo_preset', '')),
        )


def validate_clip_animation(cfg: ClipAnimationConfig) -> None:
    if not isinstance(cfg, ClipAnimationConfig):
        raise ValueError('Invalid ClipAnimationConfig')
    if cfg.in_preset not in IN_ANIM_IDS:
        raise ValueError(f'Unsupported in_preset: {cfg.in_preset}')
    if cfg.out_preset not in OUT_ANIM_IDS:
        raise ValueError(f'Unsupported out_preset: {cfg.out_preset}')
    if cfg.combo_preset not in COMBO_ANIM_IDS:
        raise ValueError(f'Unsupported combo_preset: {cfg.combo_preset}')
    if type(cfg.in_duration_frames) is not int or not 1 <= cfg.in_duration_frames <= 600:
        raise ValueError('in_duration_frames must be an integer in 1..600')
    if type(cfg.out_duration_frames) is not int or not 1 <= cfg.out_duration_frames <= 600:
        raise ValueError('out_duration_frames must be an integer in 1..600')


@dataclass(frozen=True)
class VoiceChangerConfig:
    """Rust WSOLA pitch-preserving stretch & 3-parameter formant voice changer config."""
    preset: str = ''
    pitch_semitones: float = 0.0        # -12.0 .. +12.0
    formant_semitones: float = 0.0      # -6.0 .. +6.0
    crispness: float = 0.0              # 0.0 .. 1.0
    robot_mod: float = 0.0              # 0.0 .. 1.0
    preserve_pitch_mode: str = 'music'  # 'music' | 'speech' | 'hq' | 'fast'

    def __post_init__(self) -> None:
        validate_voice_changer(self)

    def is_default(self) -> bool:
        return (
            not self.preset
            and abs(self.pitch_semitones) < 1e-4
            and abs(self.formant_semitones) < 1e-4
            and abs(self.crispness) < 1e-4
            and abs(self.robot_mod) < 1e-4
            and self.preserve_pitch_mode == 'music'
        )

    def is_voice_active(self) -> bool:
        return (
            abs(self.pitch_semitones) >= 1e-3
            or abs(self.formant_semitones) >= 1e-3
            or abs(self.crispness) >= 1e-3
            or abs(self.robot_mod) >= 1e-3
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'preset': self.preset,
            'pitch_semitones': round(float(self.pitch_semitones), 3),
            'formant_semitones': round(float(self.formant_semitones), 3),
            'crispness': round(float(self.crispness), 3),
            'robot_mod': round(float(self.robot_mod), 3),
            'preserve_pitch_mode': self.preserve_pitch_mode,
        }

    @classmethod
    def from_preset(cls, preset_key: str, *, preserve_pitch_mode: str = 'music') -> 'VoiceChangerConfig':
        p = RUST_VOICE_PRESETS_BY_KEY.get(str(preset_key or ''), RUST_VOICE_PRESETS[0])
        return cls(
            preset=p[0],
            pitch_semitones=p[3],
            formant_semitones=p[4],
            crispness=p[5],
            robot_mod=p[6],
            preserve_pitch_mode=preserve_pitch_mode,
        )

    @classmethod
    def from_dict(cls, data: Any) -> 'VoiceChangerConfig':
        if not isinstance(data, dict):
            raise ValueError('Invalid voice_changer config')
        return cls(
            preset=str(data.get('preset', '')),
            pitch_semitones=float(data.get('pitch_semitones', 0.0)),
            formant_semitones=float(data.get('formant_semitones', 0.0)),
            crispness=float(data.get('crispness', 0.0)),
            robot_mod=float(data.get('robot_mod', 0.0)),
            preserve_pitch_mode=str(data.get('preserve_pitch_mode', 'music')),
        )


def validate_voice_changer(cfg: VoiceChangerConfig) -> None:
    if not isinstance(cfg, VoiceChangerConfig):
        raise ValueError('Invalid VoiceChangerConfig')
    if cfg.preset and cfg.preset not in RUST_VOICE_PRESETS_BY_KEY:
        raise ValueError(f'Unsupported voice_changer preset: {cfg.preset}')
    for name, lo, hi in (
        ('pitch_semitones', -12.0, 12.0),
        ('formant_semitones', -6.0, 6.0),
        ('crispness', 0.0, 1.0),
        ('robot_mod', 0.0, 1.0),
    ):
        v = getattr(cfg, name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'voice_changer.{name} must be in {lo}..{hi}')
    if cfg.preserve_pitch_mode not in PRESERVE_PITCH_MODES:
        raise ValueError(f'Unsupported preserve_pitch_mode: {cfg.preserve_pitch_mode}')


def _parse_hex_rgb_u8(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip('#')
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def render_canvas_background_rgb(
    src_rgb_u8: np.ndarray | None,
    dst_w: int,
    dst_h: int,
    cfg: CanvasBackgroundConfig,
) -> np.ndarray:
    """CPU/Export exact-parity renderer for ``CanvasBackgroundConfig`` (matches GPU Stage-0 shader)."""
    w, h = max(2, int(dst_w)), max(2, int(dst_h))
    if cfg.mode == 'black' or (cfg.mode == 'blur' and src_rgb_u8 is None):
        return np.zeros((h, w, 3), dtype=np.uint8)
    if cfg.mode == 'solid':
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[:] = _parse_hex_rgb_u8(cfg.color_primary)
        return out
    if cfg.mode == 'gradient':
        c1 = np.array(_parse_hex_rgb_u8(cfg.color_primary), dtype=np.float32)
        c2 = np.array(_parse_hex_rgb_u8(cfg.color_secondary), dtype=np.float32)
        ang = math.radians(float(cfg.gradient_angle_deg))
        xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
        ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
        t = np.clip(xs * math.cos(ang) + ys * math.sin(ang) + 0.5, 0.0, 1.0)[..., None]
        return np.clip(np.rint(c1 * (1.0 - t) + c2 * t), 0, 255).astype(np.uint8)
    # mode == 'blur': aspect-fill cover crop + wide Gaussian blur + studio dim
    sh, sw = src_rgb_u8.shape[:2]
    scale = max(float(w) / float(max(1, sw)), float(h) / float(max(1, sh)))
    rw = max(w, int(round(sw * scale)))
    rh = max(h, int(round(sh * scale)))
    resized = cv2.resize(src_rgb_u8, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x0 = max(0, (rw - w) // 2)
    y0 = max(0, (rh - h) // 2)
    cropped = resized[y0:y0 + h, x0:x0 + w]
    # Fast downscale-blur-upscale matches wide 17-tap GPU Kawase blur cleanly at 4K
    blur_sigma = max(2.0, float(cfg.blur_strength) * 28.0)
    down_w, down_h = max(32, w // 4), max(32, h // 4)
    small = cv2.resize(cropped, (down_w, down_h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=blur_sigma * 0.35, borderType=cv2.BORDER_REPLICATE)
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    dim = 1.0 - float(np.clip(cfg.dim_amount, 0.0, 0.85))
    return np.clip(np.rint(bg * dim), 0, 255).astype(np.uint8)


def apply_clip_animation_rgb(
    frame_rgb_u8: np.ndarray,
    cfg: ClipAnimationConfig,
    *,
    local_frame: int,
    total_frames: int,
    fps: float,
    backdrop_rgb_u8: np.ndarray | None = None,
) -> np.ndarray:
    """CPU/Export exact-parity Rust clip animation renderer (affine + opacity + directional blur)."""
    if cfg is None or cfg.is_default():
        return frame_rgb_u8
    pose = rust_eval_clip_animation(
        float(local_frame), float(max(1, total_frames)), float(max(1.0, fps)),
        in_preset=cfg.in_preset, in_frames=float(cfg.in_duration_frames),
        out_preset=cfg.out_preset, out_frames=float(cfg.out_duration_frames),
        combo_preset=cfg.combo_preset,
    )
    if pose.is_identity():
        return frame_rgb_u8
    h, w = frame_rgb_u8.shape[:2]
    src = frame_rgb_u8
    # Optional directional motion blur matching GPU shader
    if abs(pose.blur_dx) > 1e-3 or abs(pose.blur_dy) > 1e-3:
        acc = src.astype(np.float32)
        for k in (-2, -1, 1, 2):
            ox = pose.blur_dx * w * (k / 2.0)
            oy = pose.blur_dy * h * (k / 2.0)
            M_b = np.float32([[1.0, 0.0, ox], [0.0, 1.0, oy]])
            acc += cv2.warpAffine(src, M_b, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        src = np.clip(np.rint(acc * 0.2), 0, 255).astype(np.uint8)

    cx, cy = w * 0.5, h * 0.5
    ang = math.radians(pose.rot_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    sx, sy = max(0.02, pose.scale_x), max(0.02, pose.scale_y)
    tx, ty = pose.dx * w, pose.dy * h
    # Forward affine around center
    a00 = ca * sx
    a01 = -sa * sy
    a10 = sa * sx
    a11 = ca * sy
    b0 = cx + tx - (a00 * cx + a01 * cy)
    b1 = cy + ty - (a10 * cx + a11 * cy)
    M = np.float32([[a00, a01, b0], [a10, a11, b1]])

    rgba = cv2.cvtColor(src, cv2.COLOR_RGB2RGBA)
    warped = cv2.warpAffine(
        rgba, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = (warped[:, :, 3:4].astype(np.float32) / 255.0) * float(np.clip(pose.opacity, 0.0, 1.0))
    bg = backdrop_rgb_u8.astype(np.float32) if backdrop_rgb_u8 is not None else np.zeros((h, w, 3), dtype=np.float32)
    out = warped[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
