"""Procedural Handheld Camera Shake, Earthquake & Action Impact Synthesizer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


SHAKE_PRESETS: tuple[tuple[str, str], ...] = (
    ('handheld_docu', 'Handheld Documentary'),
    ('action_impact', 'Action Punch Impact'),
    ('earthquake', 'Earthquake Tremor'),
    ('breathing', 'Subtle Tripod Breathing'),
    ('sprint_pov', 'Handheld Sprint POV'),
    ('whip_beat', 'Whip-Zoom Beat Pulse'),
)


@dataclass(frozen=True)
class CameraShakeConfig:
    preset: str = 'handheld_docu'
    intensity: float = 0.55       # 0.0 .. 1.5
    speed: float = 1.0            # 0.25 .. 3.0 frequency multiplier
    rotation_deg: float = 2.0     # 0.0 .. 12.0 max roll degrees
    zoom_pulse: float = 0.04      # 0.0 .. 0.25 zoom breathing/kick
    motion_blur: float = 0.30     # 0.0 .. 1.0 directional blur
    edge_mode: str = 'overscan'   # 'overscan' (auto-zoom no border) | 'reflect'
    seed: int = 42


def _octave_wave(t: float, seed: int, freqs: tuple[float, ...], amps: tuple[float, ...]) -> float:
    total = 0.0
    for i, (f, a) in enumerate(zip(freqs, amps)):
        phase = ((seed * 31 + i * 17) % 360) * (math.pi / 180.0)
        total += a * math.sin(2.0 * math.pi * f * t + phase)
    return total


def evaluate_shake_transform(
    frame_idx: int,
    fps: float,
    cfg: CameraShakeConfig,
    *,
    total_frames: int = 120,
) -> tuple[float, float, float, float]:
    """Return deterministic (tx_norm, ty_norm, rot_deg, extra_zoom) for a given frame."""
    t = (float(frame_idx) / max(1.0, float(fps))) * max(0.1, float(cfg.speed))
    amp = max(0.0, min(2.0, float(cfg.intensity)))
    preset = cfg.preset
    s = int(cfg.seed)

    if preset == 'action_impact':
        dur = max(0.25, float(total_frames) / max(1.0, float(fps)))
        env = math.exp(-5.5 * (float(frame_idx) / max(1.0, float(fps))) / max(0.35, min(1.2, dur)))
        tx = 0.055 * amp * env * _octave_wave(t, s + 1, (7.5, 14.0, 23.0), (0.6, 0.3, 0.15))
        ty = 0.055 * amp * env * _octave_wave(t, s + 9, (8.2, 16.5, 25.0), (0.6, 0.3, 0.15))
        rot = cfg.rotation_deg * amp * env * 1.4 * math.sin(2.0 * math.pi * 11.0 * t + s)
        zoom = cfg.zoom_pulse * amp * env * 1.8
    elif preset == 'earthquake':
        tx = 0.048 * amp * _octave_wave(t, s + 3, (4.3, 9.7, 17.3, 27.1), (0.45, 0.35, 0.25, 0.15))
        ty = 0.045 * amp * _octave_wave(t, s + 11, (5.1, 11.2, 19.4, 29.0), (0.45, 0.35, 0.25, 0.15))
        rot = cfg.rotation_deg * amp * _octave_wave(t, s + 19, (3.8, 8.9, 15.1), (0.5, 0.35, 0.2))
        zoom = cfg.zoom_pulse * amp * abs(_octave_wave(t, s + 27, (2.4, 6.1), (0.6, 0.4)))
    elif preset == 'breathing':
        tx = 0.012 * amp * _octave_wave(t, s + 5, (0.28, 0.61), (0.7, 0.3))
        ty = 0.016 * amp * _octave_wave(t, s + 13, (0.33, 0.72), (0.75, 0.25))
        rot = cfg.rotation_deg * 0.45 * amp * math.sin(2.0 * math.pi * 0.24 * t + s)
        zoom = cfg.zoom_pulse * amp * (0.5 + 0.5 * math.sin(2.0 * math.pi * 0.30 * t))
    elif preset == 'sprint_pov':
        tx = 0.026 * amp * _octave_wave(t, s + 7, (1.9, 3.8, 7.6), (0.6, 0.3, 0.15))
        ty = 0.042 * amp * (0.7 * abs(math.sin(math.pi * 2.4 * t)) - 0.35 + 0.3 * _octave_wave(t, s + 15, (4.8, 9.1), (0.6, 0.4)))
        rot = cfg.rotation_deg * amp * math.sin(2.0 * math.pi * 1.2 * t + s)
        zoom = cfg.zoom_pulse * amp * abs(math.sin(math.pi * 2.4 * t))
    elif preset == 'whip_beat':
        beat_phase = (t * 2.0) % 1.0
        kick = math.exp(-7.5 * beat_phase)
        tx = 0.042 * amp * kick * math.sin(2.0 * math.pi * 6.0 * t + s)
        ty = 0.028 * amp * kick * math.cos(2.0 * math.pi * 5.0 * t + s)
        rot = cfg.rotation_deg * amp * kick * 1.1 * (1.0 if int(t * 2.0) % 2 == 0 else -1.0)
        zoom = cfg.zoom_pulse * amp * 2.2 * kick
    else:  # handheld_docu
        tx = 0.024 * amp * _octave_wave(t, s + 2, (0.55, 1.35, 2.95, 5.40), (0.52, 0.28, 0.14, 0.08))
        ty = 0.022 * amp * _octave_wave(t, s + 17, (0.63, 1.52, 3.18, 5.90), (0.52, 0.28, 0.14, 0.08))
        rot = cfg.rotation_deg * amp * _octave_wave(t, s + 29, (0.47, 1.22, 2.71), (0.6, 0.28, 0.12))
        zoom = cfg.zoom_pulse * amp * (0.5 + 0.5 * math.sin(2.0 * math.pi * 0.65 * t + s))
    return tx, ty, rot, max(0.0, zoom)


def _directional_motion_blur(img: np.ndarray, vx: float, vy: float, strength: float) -> np.ndarray:
    mag = math.hypot(vx, vy) * float(np.clip(strength, 0.0, 1.0)) * 0.65
    klen = int(round(mag))
    if klen < 3:
        return img
    klen = min(21, klen | 1)
    kernel = np.zeros((klen, klen), dtype=np.float32)
    c = klen // 2
    angle = math.atan2(vy, vx)
    dx, dy = math.cos(angle), math.sin(angle)
    for step in np.linspace(-c, c, klen * 2 + 1):
        ix = int(round(c + dx * step))
        iy = int(round(c + dy * step))
        if 0 <= ix < klen and 0 <= iy < klen:
            kernel[iy, ix] += 1.0
    s = float(kernel.sum())
    if s <= 1e-6:
        return img
    kernel /= s
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def apply_camera_shake_rgb(
    rgb_u8: np.ndarray,
    frame_idx: int,
    fps: float,
    cfg: CameraShakeConfig,
    *,
    total_frames: int = 120,
) -> np.ndarray:
    """Apply procedural handheld/impact camera shake to an RGB uint8 frame with zero black borders."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    tx, ty, rot_deg, extra_zoom = evaluate_shake_transform(frame_idx, fps, cfg, total_frames=total_frames)

    # Compute base overscan so corners never leave source frame
    max_shift = 0.065 * max(0.0, float(cfg.intensity))
    max_rad = math.radians(abs(float(cfg.rotation_deg)) * max(0.0, float(cfg.intensity)) * 1.4)
    base_scale = (1.0 + 2.0 * max_shift + math.sin(min(0.45, max_rad)) * 0.75) if cfg.edge_mode == 'overscan' else 1.0
    scale = base_scale + extra_zoom

    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, scale)
    M[0, 2] += tx * w
    M[1, 2] += ty * h
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    if cfg.motion_blur > 0.02 and frame_idx > 0:
        ptx, pty, _, _ = evaluate_shake_transform(frame_idx - 1, fps, cfg, total_frames=total_frames)
        vx = (tx - ptx) * w
        vy = (ty - pty) * h
        warped = _directional_motion_blur(warped, vx, vy, cfg.motion_blur)
    return warped


def render_camera_shake_video(
    source_video: str | Path,
    output_mp4: str | Path,
    cfg: CameraShakeConfig,
    *,
    max_frames: int = 600,
    cancel=None,
    progress=None,
) -> Path:
    """Render procedural camera shake onto an MP4 preserving original audio."""
    src = Path(source_video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for camera shake VFX')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_shake_') as td:
        raw_v = Path(td) / 'shake.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        idx = 0
        try:
            assert proc.stdin is not None
            while idx < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Camera shake cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_camera_shake_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx, fps, cfg, total_frames=total)
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f'Camera shake encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=90)
        if mux.returncode != 0:
            raise RuntimeError(f'Camera shake audio mux failed: {mux.stderr[:200]}')
    if progress:
        progress(1.0)
    return out_path
