"""Procedural Atmospheric Weather, Bokeh Particles, Film Dust & Anime Speed-Lines VFX."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


PARTICLE_STYLES: tuple[tuple[str, str], ...] = (
    ('snow', 'Falling Soft Snowflakes'),
    ('rain', 'Cinematic Wind-Driven Rain'),
    ('bokeh_orbs', 'Floating Golden Bokeh Orbs'),
    ('film_dust', 'Vintage Film Dust & Scratches'),
    ('anime_speedlines', 'Anime Radial Action Speed-Lines'),
)


def apply_particles_frame_rgb(
    rgb_u8: np.ndarray,
    frame_idx: int,
    *,
    style: str = 'snow',
    density: float = 0.6,
    intensity: float = 0.75,
) -> np.ndarray:
    """Composite procedural deterministic particles or speed-lines onto an RGB uint8 frame."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    dens = max(0.1, min(1.0, float(density)))
    strength = max(0.1, min(1.0, float(intensity)))
    t = float(frame_idx) / 30.0
    layer = np.zeros((h, w, 3), dtype=np.uint8)

    if style == 'snow':
        count = int(45 + dens * 125)
        rng = np.random.default_rng(101)
        x0 = rng.uniform(0, w, count)
        y0 = rng.uniform(0, h, count)
        spd = rng.uniform(35.0, 140.0, count) * (h / 720.0)
        rad = rng.uniform(1.5, 5.2, count) * (h / 720.0)
        sway = rng.uniform(10.0, 35.0, count)
        phase = rng.uniform(0, 6.28, count)
        xs = (x0 + np.sin(t * 1.4 + phase) * sway) % w
        ys = (y0 + t * spd) % h
        for x, y, r in zip(xs, ys, rad):
            val = int(175 + min(80, r * 16))
            cv2.circle(layer, (int(x), int(y)), max(1, int(round(r))), (val, val, min(255, val + 10)), -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=max(0.8, h / 600.0))

    elif style == 'rain':
        count = int(70 + dens * 180)
        rng = np.random.default_rng(202 + frame_idx * 7)
        xs = rng.uniform(0, w, count)
        ys = rng.uniform(0, h, count)
        length = rng.uniform(18.0, 44.0, count) * (h / 720.0)
        wind_x = -0.22
        for x, y, ln in zip(xs, ys, length):
            p0 = (int(x), int(y))
            p1 = (int(x + ln * wind_x), int(y + ln))
            cv2.line(layer, p0, p1, (175, 200, 232), 1, cv2.LINE_AA)

    elif style == 'bokeh_orbs':
        count = int(14 + dens * 32)
        rng = np.random.default_rng(303)
        x0 = rng.uniform(0, w, count)
        y0 = rng.uniform(0, h, count)
        vx = rng.uniform(-16.0, 16.0, count) * (w / 1280.0)
        vy = rng.uniform(-24.0, -6.0, count) * (h / 720.0)
        rad = rng.uniform(8.0, 32.0, count) * (h / 720.0)
        cols = ((255, 210, 128), (255, 172, 105), (195, 160, 255), (140, 225, 255))
        for idx in range(count):
            x = int((x0[idx] + t * vx[idx]) % w)
            y = int((y0[idx] + t * vy[idx]) % h)
            r = max(4, int(rad[idx]))
            col = cols[idx % len(cols)]
            cv2.circle(layer, (x, y), r, col, -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=max(3.0, h / 140.0))

    elif style == 'film_dust':
        rng = np.random.default_rng(404 + frame_idx * 13)
        specks = int(12 + dens * 48)
        for _ in range(specks):
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))
            r = int(rng.integers(1, max(2, int(3 * h / 720.0) + 1)))
            cv2.circle(layer, (x, y), r, (215, 208, 195), -1, cv2.LINE_AA)
        if rng.random() < 0.45 * dens:
            sx = int(rng.integers(int(w * 0.08), int(w * 0.92)))
            cv2.line(layer, (sx, 0), (sx + int(rng.integers(-3, 4)), h), (195, 190, 178), 1)

    else:
        # Anime Radial Action Speed-Lines around outer edges leaving center clear
        cx, cy = w * 0.5, h * 0.5
        max_r = math.hypot(cx, cy)
        n_lines = int(42 + dens * 90)
        rng = np.random.default_rng(505 + (frame_idx // 2) * 19)
        for _ in range(n_lines):
            ang = float(rng.uniform(0, 2.0 * math.pi))
            r_in = float(rng.uniform(0.36, 0.58)) * min(w, h)
            p0 = (int(round(cx + math.cos(ang) * r_in)), int(round(cy + math.sin(ang) * r_in)))
            p1 = (int(round(cx + math.cos(ang) * max_r * 1.1)), int(round(cy + math.sin(ang) * max_r * 1.1)))
            thick = int(rng.integers(1, max(2, int(3 * h / 720.0) + 1)))
            cv2.line(layer, p0, p1, (245, 248, 255), thick, cv2.LINE_AA)

    # Screen blend keeps highlights glowing organically without clipping
    base_f = img.astype(np.float32) / 255.0
    ov_f = (layer.astype(np.float32) / 255.0) * strength
    out = 1.0 - (1.0 - base_f) * (1.0 - ov_f)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def render_particles_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    style: str = 'snow',
    density: float = 0.6,
    intensity: float = 0.75,
    max_frames: int = 450,
    cancel=None,
    progress=None,
) -> Path:
    """Render procedural weather / bokeh / dust / speed-lines VFX offline preserving audio."""
    src = Path(source_video).expanduser()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for particle VFX.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_part_') as td:
        raw_v = Path(td) / 'part.mp4'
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
                    raise InterruptedError('Particles render cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = apply_particles_frame_rgb(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx,
                    style=style, density=density, intensity=intensity,
                )
                proc.stdin.write(rgb.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Particles encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Particles audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
