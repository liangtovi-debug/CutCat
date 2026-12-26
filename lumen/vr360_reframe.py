"""360-Degree Equirectangular VR Reframe, Virtual Camera Pan/Tilt/FOV & Tiny Planet Stereographic Projection."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


VR360_PROJECTIONS: tuple[tuple[str, str], ...] = (
    ('flat', 'Flat Rectilinear Virtual Camera'),
    ('sg', 'Tiny Planet (Stereographic Orb)'),
    ('fisheye', 'Ultra-Wide Action Fisheye'),
)


def preview_vr360_reframe_rgb(
    equirect_rgb_u8: np.ndarray,
    *,
    projection: str = 'flat',
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    fov_deg: float = 95.0,
    out_width: int = 400,
    out_height: int = 225,
) -> np.ndarray:
    """Fast pure-NumPy/OpenCV live spherical projection preview from an equirectangular frame."""
    src = np.asarray(equirect_rgb_u8, dtype=np.uint8)
    sh, sw = src.shape[:2]
    ow, oh = max(64, int(out_width)), max(64, int(out_height))

    # Normalized output pixel coordinates centered at 0
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    nx = (xx - (ow - 1) * 0.5) / max(1.0, float(ow) * 0.5)
    ny = (yy - (oh - 1) * 0.5) / max(1.0, float(ow) * 0.5)  # square pixel aspect

    fov_rad = math.radians(max(30.0, min(160.0, float(fov_deg))))
    if projection == 'sg':
        # Stereographic "Tiny Planet" projection
        scale = math.tan(fov_rad * 0.25) * 2.2
        u = nx * scale
        v = ny * scale
        r2 = u * u + v * v
        denom = r2 + 1.0
        vx = (2.0 * u) / denom
        vy = (2.0 * v) / denom
        vz = (1.0 - r2) / denom
    elif projection == 'fisheye':
        r = np.hypot(nx, ny)
        theta = r * (fov_rad * 0.55)
        phi = np.arctan2(ny, nx)
        vx = np.sin(theta) * np.cos(phi)
        vy = np.sin(theta) * np.sin(phi)
        vz = np.cos(theta)
    else:
        # Flat rectilinear pinhole virtual camera
        f = 1.0 / max(0.15, math.tan(fov_rad * 0.5))
        vx = nx
        vy = ny
        vz = np.full_like(nx, f)
        norm = np.sqrt(vx * vx + vy * vy + vz * vz)
        vx, vy, vz = vx / norm, vy / norm, vz / norm

    # Apply Roll -> Pitch -> Yaw camera rotation matrices
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))

    # Roll around Z
    x1 = vx * cr - vy * sr
    y1 = vx * sr + vy * cr
    z1 = vz
    # Pitch around X
    x2 = x1
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp
    # Yaw around Y
    rx = x2 * cy + z2 * sy
    ry = y2
    rz = -x2 * sy + z2 * cy

    lon = np.arctan2(rx, rz)                       # -pi .. +pi
    lat = np.arcsin(np.clip(ry, -1.0, 1.0))        # -pi/2 .. +pi/2
    map_x = ((lon / math.pi) * 0.5 + 0.5) * (sw - 1)
    map_y = ((lat / (math.pi * 0.5)) * 0.5 + 0.5) * (sh - 1)
    return cv2.remap(src, map_x.astype(np.float32), map_y.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def render_vr360_reframe_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    projection: str = 'flat',
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    fov_deg: float = 95.0,
    out_width: int = 1280,
    out_height: int = 720,
) -> Path:
    """Render full-quality 360° equirectangular VR reframe MP4 via FFmpeg ``v360`` preserving audio."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source 360° video file not found.')
    proj = projection if projection in ('flat', 'sg', 'fisheye') else 'flat'
    w, h = max(160, int(out_width) & ~1), max(90, int(out_height) & ~1)
    fov = max(30.0, min(160.0, float(fov_deg)))
    out = Path(output_mp4).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    if proj == 'flat':
        vf = f'v360=e:flat:w={w}:h={h}:h_fov={fov:.1f}:yaw={float(yaw_deg):.1f}:pitch={float(pitch_deg):.1f}:roll={float(roll_deg):.1f}:interp=cubic,format=yuv420p'
    elif proj == 'sg':
        vf = f'v360=e:sg:w={w}:h={h}:h_fov={min(150.0, fov + 25.0):.1f}:v_fov={min(150.0, fov + 25.0):.1f}:yaw={float(yaw_deg):.1f}:pitch={float(pitch_deg):.1f}:roll={float(roll_deg):.1f}:interp=cubic,format=yuv420p'
    else:
        vf = f'v360=e:fisheye:w={w}:h={h}:h_fov={min(175.0, fov + 35.0):.1f}:v_fov={min(175.0, fov + 35.0):.1f}:yaw={float(yaw_deg):.1f}:pitch={float(pitch_deg):.1f}:roll={float(roll_deg):.1f}:interp=cubic,format=yuv420p'

    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', '-i', str(src),
        '-vf', vf, '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'360° VR reframe failed: {res.stderr[:240]}')
    return out
