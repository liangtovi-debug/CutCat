"""Project canvas aspect ratios, resolution tiers, frame rates, and auto-match helpers.

Provides independent selectable Aspect Ratio x Resolution x Frame Rate matrices
plus deterministic snapping when a default project auto-matches the first video
clip added to its timeline.
"""
from __future__ import annotations

from fractions import Fraction
import math


# (key, display_label, width_ratio, height_ratio)
PROJECT_ASPECT_RATIOS: tuple[tuple[str, str, float, float], ...] = (
    ('16:9', '16:9 (Widescreen)', 16.0, 9.0),
    ('9:16', '9:16 (Portrait / Reels)', 9.0, 16.0),
    ('1:1', '1:1 (Square)', 1.0, 1.0),
    ('4:3', '4:3 (Classic)', 4.0, 3.0),
    ('3:4', '3:4 (Vertical Card)', 3.0, 4.0),
    ('21:9', '21:9 (Ultrawide)', 21.0, 9.0),
    ('2.39:1', '2.39:1 (Cinema Scope)', 2.39, 1.0),
)

# (key, display_label, base_short_edge)
PROJECT_RESOLUTION_TIERS: tuple[tuple[str, str, int], ...] = (
    ('720p', '720p (HD)', 720),
    ('1080p', '1080p (Full HD)', 1080),
    ('2k', '2K (1440p)', 1440),
    ('4k', '4K UHD (2160p)', 2160),
)

# Exact lookup overrides for industry-standard pixel grids so common combos
# match broadcast/cinema conventions (even integers, <= 7680).
_STANDARD_DIMENSIONS: dict[tuple[str, str], tuple[int, int]] = {
    ('16:9', '720p'): (1280, 720),
    ('16:9', '1080p'): (1920, 1080),
    ('16:9', '2k'): (2560, 1440),
    ('16:9', '4k'): (3840, 2160),
    ('9:16', '720p'): (720, 1280),
    ('9:16', '1080p'): (1080, 1920),
    ('9:16', '2k'): (1440, 2560),
    ('9:16', '4k'): (2160, 3840),
    ('1:1', '720p'): (720, 720),
    ('1:1', '1080p'): (1080, 1080),
    ('1:1', '2k'): (1440, 1440),
    ('1:1', '4k'): (2160, 2160),
    ('4:3', '720p'): (960, 720),
    ('4:3', '1080p'): (1440, 1080),
    ('4:3', '2k'): (1920, 1440),
    ('4:3', '4k'): (2880, 2160),
    ('3:4', '720p'): (720, 960),
    ('3:4', '1080p'): (1080, 1440),
    ('3:4', '2k'): (1440, 1920),
    ('3:4', '4k'): (2160, 2880),
    ('21:9', '720p'): (1680, 720),
    ('21:9', '1080p'): (2520, 1080),
    ('21:9', '2k'): (3360, 1440),
    ('21:9', '4k'): (5040, 2160),
    ('2.39:1', '720p'): (1720, 720),
    ('2.39:1', '1080p'): (2580, 1080),
    ('2.39:1', '2k'): (3442, 1440),
    ('2.39:1', '4k'): (5162, 2160),
}

# (key, display_label, fps_num, fps_den)
PROJECT_FRAME_RATES: tuple[tuple[str, str, int, int], ...] = (
    ('23.976', '23.976 fps (Cinema NTSC)', 24000, 1001),
    ('24', '24 fps (Cinema)', 24, 1),
    ('25', '25 fps (PAL)', 25, 1),
    ('29.97', '29.97 fps (NTSC)', 30000, 1001),
    ('30', '30 fps (Standard)', 30, 1),
    ('50', '50 fps (PAL Smooth)', 50, 1),
    ('59.94', '59.94 fps (NTSC Smooth)', 60000, 1001),
    ('60', '60 fps (High Frame Rate)', 60, 1),
    ('120', '120 fps (Ultra Smooth)', 120, 1),
)

_ASPECT_BY_KEY = {k: (wr, hr) for k, _, wr, hr in PROJECT_ASPECT_RATIOS}
_RES_BY_KEY = {k: short_edge for k, _, short_edge in PROJECT_RESOLUTION_TIERS}
_FPS_BY_KEY = {k: (num, den) for k, _, num, den in PROJECT_FRAME_RATES}


def _even_clamped(value: float, low: int = 2, high: int = 7680) -> int:
    v = int(round(value / 2.0) * 2)
    return max(low, min(high, v))


def resolve_project_dimensions(aspect_key: str, resolution_key: str) -> tuple[int, int]:
    """Return validated even (width, height) pixels for an Aspect x Resolution pair."""
    ak = str(aspect_key or '16:9')
    rk = str(resolution_key or '1080p').lower()
    if (ak, rk) in _STANDARD_DIMENSIONS:
        return _STANDARD_DIMENSIONS[(ak, rk)]
    wr, hr = _ASPECT_BY_KEY.get(ak, (16.0, 9.0))
    short_edge = _RES_BY_KEY.get(rk, 1080)
    if wr >= hr:
        h = short_edge
        w = h * (wr / hr)
    else:
        w = short_edge
        h = w * (hr / wr)
    return _even_clamped(w), _even_clamped(h)


def resolve_project_fps(fps_key: str) -> tuple[int, int]:
    """Return (fps_num, fps_den) for a frame-rate key."""
    return _FPS_BY_KEY.get(str(fps_key or '30'), (30, 1))


def infer_aspect_label(width: int, height: int) -> str:
    """Return a clean human aspect ratio tag (e.g. '16:9', '9:16', '2.39:1')."""
    w = max(1, int(width))
    h = max(1, int(height))
    ratio = w / h
    best_key = ''
    best_err = 0.045
    for key, _, wr, hr in PROJECT_ASPECT_RATIOS:
        target = wr / hr
        err = abs(ratio - target) / target
        if err < best_err:
            best_err = err
            best_key = key
    if best_key:
        return best_key
    g = math.gcd(w, h)
    rw, rh = w // g, h // g
    if rw <= 32 and rh <= 32:
        return f'{rw}:{rh}'
    if w >= h:
        return f'{ratio:.2f}:1'
    return f'1:{(h / w):.2f}'


def infer_resolution_key(width: int, height: int) -> str:
    short_edge = min(max(1, int(width)), max(1, int(height)))
    best = min(PROJECT_RESOLUTION_TIERS, key=lambda item: abs(item[2] - short_edge))
    return best[0]


def infer_fps_key(fps_num: int, fps_den: int) -> str:
    val = float(fps_num) / float(max(1, fps_den))
    best = min(PROJECT_FRAME_RATES, key=lambda item: abs((item[2] / item[3]) - val))
    return best[0]


def format_fps_short(fps_num: int, fps_den: int) -> str:
    val = float(fps_num) / float(max(1, fps_den))
    if abs(val - round(val)) < 0.005:
        return str(int(round(val)))
    return f'{val:.3f}'.rstrip('0').rstrip('.')


def snap_media_dimensions(width: int, height: int) -> tuple[int, int]:
    """Normalize arbitrary source clip dimensions into valid even project pixels (2..7680)."""
    w = max(2, int(width))
    h = max(2, int(height))
    longest = max(w, h)
    if longest > 7680:
        scale = 7680.0 / longest
        w = int(round(w * scale))
        h = int(round(h * scale))
    return _even_clamped(w), _even_clamped(h)


def normalize_media_fps(fps_num: int, fps_den: int) -> tuple[int, int]:
    """Snap source stream frame rate to clean standard rates or valid bounded rational."""
    if fps_num <= 0 or fps_den <= 0:
        return 30, 1
    val = float(fps_num) / float(fps_den)
    if not math.isfinite(val) or val < 1.0:
        return 30, 1
    if val > 120.0:
        return 120, 1
    # 24/30/60 also fall inside the tolerance of the preceding NTSC rate.
    # Never retime an exact source clock just because it appears later.
    for _, _, sn, sd in PROJECT_FRAME_RATES:
        if fps_num * sd == sn * fps_den:
            return sn, sd
    for _, _, sn, sd in PROJECT_FRAME_RATES:
        target = sn / sd
        if abs(val - target) <= max(0.03, target * 0.002):
            return sn, sd
    rounded = int(round(val))
    if 1 <= rounded <= 120 and abs(val - rounded) <= 0.05:
        return rounded, 1
    frac = Fraction(fps_num, fps_den).limit_denominator(1001)
    if frac < 1 or frac > 120:
        return max(1, min(120, rounded)), 1
    return int(frac.numerator), int(frac.denominator)
