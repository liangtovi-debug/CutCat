"""Industry-tuned 3-tier delivery bitrate recommendation matrix (Low / Recommended / High).

Covers 480p, 720p, 1080p, 1440p, and 2160p (4K) across H.264, H.265 (HEVC),
and AV1 codecs and standard broadcast/cinema frame rates (24–60 fps).
Orientation-invariant: portrait (e.g. 1080x1920) maps to the same tier as
landscape (1920x1080) based on the shorter edge and pixel area.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

from .color_output import (
    AV1_8BIT,
    H264_8BIT,
    H264_HW_8BIT,
    HEVC_8BIT,
    HEVC_HW_8BIT,
    HEVC_MAIN10,
    HEVC_MAIN10_SW,
)

BITRATE_TIERS: tuple[str, ...] = ('low', 'recommended', 'high')
RESOLUTION_TIERS: tuple[int, ...] = (480, 720, 1080, 1440, 2160)
FPS_BUCKETS: tuple[float, ...] = (24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0)

# Base H.264 3-tier Mbps table: (resolution_tier, fps_bucket) -> (low, recommended, high)
_H264_TABLE: dict[tuple[int, float], tuple[float, float, float]] = {
    # 480p
    (480, 24.0): (1.8, 2.5, 3.8),
    (480, 25.0): (1.8, 2.6, 4.0),
    (480, 29.97): (2.0, 3.0, 4.5),
    (480, 30.0): (2.0, 3.0, 4.5),
    (480, 50.0): (2.8, 4.0, 6.0),
    (480, 59.94): (3.0, 4.5, 6.5),
    (480, 60.0): (3.0, 4.5, 6.5),
    # 720p
    (720, 24.0): (4.0, 5.5, 8.0),
    (720, 25.0): (4.0, 5.8, 8.2),
    (720, 29.97): (4.5, 6.5, 9.5),
    (720, 30.0): (4.5, 6.5, 9.5),
    (720, 50.0): (6.5, 9.5, 13.5),
    (720, 59.94): (7.5, 11.0, 15.0),
    (720, 60.0): (7.5, 11.0, 15.0),
    # 1080p
    (1080, 24.0): (7.0, 10.0, 13.5),
    (1080, 25.0): (7.5, 10.5, 14.0),
    (1080, 29.97): (8.0, 12.0, 15.0),
    (1080, 30.0): (8.0, 12.0, 15.0),
    (1080, 50.0): (11.0, 16.0, 22.0),
    (1080, 59.94): (12.0, 18.0, 25.0),
    (1080, 60.0): (12.0, 18.0, 25.0),
    # 1440p (2K QHD)
    (1440, 24.0): (12.0, 17.5, 24.0),
    (1440, 25.0): (12.5, 18.0, 25.0),
    (1440, 29.97): (14.0, 20.0, 28.0),
    (1440, 30.0): (14.0, 20.0, 28.0),
    (1440, 50.0): (19.0, 28.0, 38.0),
    (1440, 59.94): (22.0, 32.0, 44.0),
    (1440, 60.0): (22.0, 32.0, 44.0),
    # 2160p (4K UHD)
    (2160, 24.0): (24.0, 35.0, 48.0),
    (2160, 25.0): (25.0, 36.0, 50.0),
    (2160, 29.97): (28.0, 42.0, 56.0),
    (2160, 30.0): (28.0, 42.0, 56.0),
    (2160, 50.0): (38.0, 56.0, 76.0),
    (2160, 59.94): (42.0, 62.0, 85.0),
    (2160, 60.0): (42.0, 62.0, 85.0),
}

# H.265 (HEVC) delivers comparable visual quality at ~15-20% lower bitrate than H.264.
_H265_TABLE: dict[tuple[int, float], tuple[float, float, float]] = {
    # 480p
    (480, 24.0): (1.5, 2.1, 3.2),
    (480, 25.0): (1.5, 2.2, 3.4),
    (480, 29.97): (1.7, 2.5, 3.8),
    (480, 30.0): (1.7, 2.5, 3.8),
    (480, 50.0): (2.3, 3.4, 5.0),
    (480, 59.94): (2.5, 3.8, 5.5),
    (480, 60.0): (2.5, 3.8, 5.5),
    # 720p
    (720, 24.0): (3.4, 4.7, 6.8),
    (720, 25.0): (3.4, 4.9, 7.0),
    (720, 29.97): (3.8, 5.5, 8.0),
    (720, 30.0): (3.8, 5.5, 8.0),
    (720, 50.0): (5.5, 8.2, 11.5),
    (720, 59.94): (6.4, 9.5, 13.0),
    (720, 60.0): (6.4, 9.5, 13.0),
    # 1080p
    (1080, 24.0): (6.0, 8.5, 11.5),
    (1080, 25.0): (6.4, 9.0, 12.0),
    (1080, 29.97): (7.0, 10.2, 13.5),
    (1080, 30.0): (7.0, 10.2, 13.5),
    (1080, 50.0): (9.5, 13.6, 18.5),
    (1080, 59.94): (10.2, 15.3, 21.0),
    (1080, 60.0): (10.2, 15.3, 21.0),
    # 1440p
    (1440, 24.0): (10.0, 14.8, 20.0),
    (1440, 25.0): (10.5, 15.3, 21.0),
    (1440, 29.97): (11.8, 17.0, 23.5),
    (1440, 30.0): (11.8, 17.0, 23.5),
    (1440, 50.0): (16.0, 23.8, 32.0),
    (1440, 59.94): (18.5, 27.0, 37.0),
    (1440, 60.0): (18.5, 27.0, 37.0),
    # 2160p (4K UHD)
    (2160, 24.0): (20.0, 29.5, 40.0),
    (2160, 25.0): (21.0, 30.5, 42.0),
    (2160, 29.97): (23.5, 35.0, 47.0),
    (2160, 30.0): (23.5, 35.0, 47.0),
    (2160, 50.0): (32.0, 47.5, 64.0),
    (2160, 59.94): (35.0, 52.0, 72.0),
    (2160, 60.0): (35.0, 52.0, 72.0),
}

_AV1_SCALE = 0.78  # AV1 efficiency relative to H.264 baseline


@dataclass(frozen=True)
class BitrateRecommendation:
    resolution_tier: int
    codec_family: str
    fps_bucket: float
    low_mbps: float
    recommended_mbps: float
    high_mbps: float

    def mbps_for(self, tier: str) -> float:
        t = str(tier or 'recommended').strip().lower()
        if t == 'low':
            return self.low_mbps
        if t == 'high':
            return self.high_mbps
        if t == 'recommended':
            return self.recommended_mbps
        raise ValueError(f'Unsupported bitrate tier: {tier}')

    def kbps_for(self, tier: str) -> int:
        return max(100, min(200_000, int(round(self.mbps_for(tier) * 1000.0))))

    def formatted_mbps(self, tier: str) -> str:
        val = self.mbps_for(tier)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f'{val:.1f}'


def codec_family_for_profile(profile_key: str) -> str:
    key = str(profile_key or H264_8BIT.key).strip().lower()
    if key in (HEVC_8BIT.key, HEVC_HW_8BIT.key, HEVC_MAIN10.key, HEVC_MAIN10_SW.key, 'hevc', 'h265', 'h.265'):
        return 'h265'
    if key in (AV1_8BIT.key, 'av1'):
        return 'av1'
    if key in (H264_8BIT.key, H264_HW_8BIT.key, 'h264', 'h.264'):
        return 'h264'
    return 'h264'


def nearest_resolution_tier(width: int, height: int) -> int:
    """Map arbitrary (width, height) cleanly to the closest standard tier (orientation-invariant)."""
    w = max(32, int(width))
    h = max(32, int(height))
    # Use effective 16:9 equivalent height from pixel area, bounded by short edge
    # so 1080x1920 -> 1080, 1920x1080 -> 1080, 1080x1080 -> ~810 -> 720/1080 smoothly.
    eq_h = math.sqrt((w * h) * (9.0 / 16.0))
    short_edge = min(w, h)
    effective_h = 0.5 * eq_h + 0.5 * short_edge
    return min(RESOLUTION_TIERS, key=lambda tier: abs(tier - effective_h))


def nearest_fps_bucket(fps: float | int | Fraction) -> float:
    rate = float(fps) if fps else 30.0
    if rate <= 0.0:
        rate = 30.0
    return min(FPS_BUCKETS, key=lambda bucket: abs(bucket - rate))


def recommend_export_bitrates(
    width: int,
    height: int,
    fps: float | int | Fraction,
    profile_key: str = H264_8BIT.key,
) -> BitrateRecommendation:
    """Return 3-tier (low / recommended / high) target video bitrates in Mbps."""
    res_tier = nearest_resolution_tier(width, height)
    fps_bucket = nearest_fps_bucket(fps)
    codec = codec_family_for_profile(profile_key)

    if codec == 'h265':
        low, rec, high = _H265_TABLE[(res_tier, fps_bucket)]
    elif codec == 'av1':
        b_low, b_rec, b_high = _H264_TABLE[(res_tier, fps_bucket)]
        low = round(max(0.5, b_low * _AV1_SCALE), 1)
        rec = round(max(0.8, b_rec * _AV1_SCALE), 1)
        high = round(max(1.2, b_high * _AV1_SCALE), 1)
    else:
        low, rec, high = _H264_TABLE[(res_tier, fps_bucket)]

    # Clamp safely into CutCat's delivery validator bounds [0.1, 200.0] Mbps
    low = float(min(200.0, max(0.1, low)))
    rec = float(min(200.0, max(low, rec)))
    high = float(min(200.0, max(rec, high)))
    return BitrateRecommendation(
        resolution_tier=res_tier,
        codec_family=codec,
        fps_bucket=fps_bucket,
        low_mbps=low,
        recommended_mbps=rec,
        high_mbps=high,
    )


def matrix_cell_count() -> int:
    """Total number of H.264 + H.265 resolution × codec × fps cells in the core table."""
    return len(_H264_TABLE) + len(_H265_TABLE)
