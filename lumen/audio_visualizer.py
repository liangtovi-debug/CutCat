"""Reactive Audio Visualizer Video Generator (Radial Spectrum Ring, 32-Band Mirror Bars & Stereo Oscilloscope)."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


VISUALIZER_STYLES: tuple[tuple[str, str], ...] = (
    ('radial_ring', 'Circular Radial Spectrum Ring'),
    ('bars_mirror', 'Mirrored 32-Band Frequency Bars'),
    ('wave_neon', 'Luminous Waveform Oscilloscope'),
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.strip().lstrip('#')
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        except ValueError:
            pass
    return (124, 92, 255)


def render_audio_visualizer_frame(
    bands_01: np.ndarray,
    wave_samples: np.ndarray,
    width: int,
    height: int,
    *,
    style: str = 'radial_ring',
    accent_rgb: tuple[int, int, int] = (124, 92, 255),
    bg_rgb: tuple[int, int, int] = (10, 12, 20),
    cover_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Render one smooth reactive RGB uint8 visualizer frame from normalized 32-band FFT & waveform."""
    w, h = max(160, int(width)), max(90, int(height))
    canvas = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    ar, ag, ab = accent_rgb
    sec = (min(255, int(ar * 0.45 + 60)), min(255, int(ag * 0.85 + 90)), min(255, int(ab * 0.75 + 110)))
    n_bands = len(bands_01)
    bass = float(np.mean(bands_01[:max(1, n_bands // 6)])) if n_bands else 0.0

    # Subtle ambient radial glow keyed to bass energy
    glow = np.zeros((h, w, 3), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    pulse_r = int(min(w, h) * (0.24 + 0.10 * bass))
    cv2.circle(glow, (cx, cy), max(8, pulse_r), (int(ar * 0.35), int(ag * 0.35), int(ab * 0.35)), -1)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=max(12.0, min(w, h) * 0.09))
    canvas = cv2.add(canvas, glow)

    if style == 'radial_ring':
        base_r = min(w, h) * (0.22 + 0.03 * bass)
        max_bar = min(w, h) * 0.21
        if cover_rgb is not None:
            rad_i = max(12, int(base_r * 0.90))
            diam = rad_i * 2
            ch, cw = cover_rgb.shape[:2]
            side = min(ch, cw)
            cy0 = max(0, (ch - side) // 2)
            cx0 = max(0, (cw - side) // 2)
            sq = cover_rgb[cy0:cy0 + side, cx0:cx0 + side, :3]
            cov = cv2.resize(sq, (diam, diam), interpolation=cv2.INTER_AREA)
            cmask = np.zeros((diam, diam), dtype=np.uint8)
            cv2.circle(cmask, (rad_i, rad_i), rad_i - 1, 255, -1, cv2.LINE_AA)
            y0, x0 = cy - rad_i, cx - rad_i
            if y0 >= 0 and x0 >= 0 and y0 + diam <= h and x0 + diam <= w:
                roi = canvas[y0:y0 + diam, x0:x0 + diam]
                roi[cmask > 0] = cov[cmask > 0]
        cv2.circle(canvas, (cx, cy), int(base_r), sec, 2, cv2.LINE_AA)
        bars = max(16, n_bands * 2)
        for i in range(bars):
            val = float(bands_01[i % n_bands])
            ang = (2.0 * math.pi * i) / bars - math.pi * 0.5
            r0 = base_r + 3.0
            r1 = r0 + max(4.0, val * max_bar)
            p0 = (int(round(cx + math.cos(ang) * r0)), int(round(cy + math.sin(ang) * r0)))
            p1 = (int(round(cx + math.cos(ang) * r1)), int(round(cy + math.sin(ang) * r1)))
            col = (
                int(ar * (1.0 - val * 0.4) + 255 * val * 0.4),
                int(ag * (1.0 - val * 0.3) + 230 * val * 0.3),
                int(ab * (1.0 - val * 0.2) + 255 * val * 0.2),
            )
            cv2.line(canvas, p0, p1, col, max(2, w // 220), cv2.LINE_AA)

    elif style == 'bars_mirror':
        margin_x = int(w * 0.08)
        usable_w = max(32, w - 2 * margin_x)
        step = usable_w / max(1, n_bands)
        bar_w = max(3, int(step * 0.68))
        max_h = int(h * 0.38)
        cv2.line(canvas, (margin_x, cy), (w - margin_x, cy), (48, 56, 78), 1)
        for i, val in enumerate(bands_01):
            bh = max(3, int(float(val) * max_h))
            x0 = int(margin_x + i * step)
            x1 = min(w - 2, x0 + bar_w)
            t = i / max(1, n_bands - 1)
            col = (
                int(ar * (1.0 - t) + sec[0] * t),
                int(ag * (1.0 - t) + sec[1] * t),
                int(ab * (1.0 - t) + sec[2] * t),
            )
            cv2.rectangle(canvas, (x0, cy - bh), (x1, cy - 2), col, -1)
            dim = (int(col[0] * 0.45), int(col[1] * 0.45), int(col[2] * 0.45))
            cv2.rectangle(canvas, (x0, cy + 2), (x1, cy + bh // 2 + 2), dim, -1)
            cv2.rectangle(canvas, (x0, max(2, cy - bh - 5)), (x1, max(3, cy - bh - 2)), (240, 245, 255), -1)

    else:
        # Luminous Stereo Waveform Oscilloscope
        n_pts = min(len(wave_samples), 240)
        if n_pts >= 2:
            idx = np.linspace(0, len(wave_samples) - 1, n_pts).astype(np.int32)
            xs = np.linspace(int(w * 0.06), int(w * 0.94), n_pts).astype(np.int32)
            ys = np.clip(cy - wave_samples[idx] * (h * 0.36), 8, h - 9).astype(np.int32)
            pts = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
            trace = np.zeros_like(canvas)
            cv2.polylines(trace, [pts], False, accent_rgb, max(4, h // 110), cv2.LINE_AA)
            trace = cv2.GaussianBlur(trace, (0, 0), sigmaX=6.0)
            canvas = cv2.add(canvas, trace)
            cv2.polylines(canvas, [pts], False, (242, 246, 255), max(2, h // 260), cv2.LINE_AA)

    return canvas


def render_audio_visualizer_video(
    source_audio: str | Path,
    output_mp4: str | Path,
    *,
    style: str = 'radial_ring',
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    accent_hex: str = '#7C5CFF',
    cover_image: str | Path | None = None,
    max_duration_sec: float = 120.0,
    cancel=None,
    progress=None,
) -> Path:
    """Decode audio PCM offline via FFmpeg, render reactive spectrum/waveform MP4 and mux exact source audio."""
    src = Path(source_audio).expanduser()
    if not src.is_file():
        raise ValueError('Source audio/video file not found.')
    sr = 24000
    pcm_cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-t', f'{max(0.5, float(max_duration_sec)):.3f}',
        '-i', str(src), '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', 'pipe:1',
    ]
    pcm_proc = subprocess.run(pcm_cmd, capture_output=True, timeout=60)
    if pcm_proc.returncode != 0 or len(pcm_proc.stdout) < 512:
        raise ValueError('Could not decode audio stream for reactive visualizer.')
    samples = np.frombuffer(pcm_proc.stdout, dtype=np.float32)
    dur_sec = min(float(max_duration_sec), len(samples) / float(sr))
    fps_i = max(12, min(60, int(fps)))
    total_frames = max(1, int(round(dur_sec * fps_i)))
    w, h = max(160, int(width) & ~1), max(90, int(height) & ~1)
    accent = _hex_to_rgb(accent_hex)

    cover_rgb = None
    if cover_image and Path(cover_image).is_file():
        cbgr = cv2.imread(str(cover_image))
        if cbgr is not None:
            cover_rgb = cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB)

    n_bands = 32
    fft_n = 1024
    win = np.hanning(fft_n).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_n, d=1.0 / sr)
    band_edges = np.geomspace(45.0, min(11000.0, sr * 0.48), n_bands + 1)
    smooth_bands = np.zeros(n_bands, dtype=np.float32)
    hop = max(1, int(round(sr / fps_i)))

    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_vis_') as td:
        raw_v = Path(td) / 'vis_raw.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps_i),
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            if cancel is not None and cancel():
                proc.kill()
                raise InterruptedError('Audio visualizer render cancelled.')
            pos = f_idx * hop
            seg = samples[pos:pos + fft_n]
            if len(seg) < fft_n:
                seg = np.pad(seg, (0, fft_n - len(seg)))
            mag = np.abs(np.fft.rfft(seg * win)) / (fft_n * 0.25)
            cur = np.zeros(n_bands, dtype=np.float32)
            for b_idx in range(n_bands):
                m = (freqs >= band_edges[b_idx]) & (freqs <= band_edges[b_idx + 1])
                if np.any(m):
                    cur[b_idx] = min(1.0, float(np.sqrt(np.max(mag[m])) * 1.45))
            # Fast attack, smooth visual decay
            smooth_bands = np.maximum(cur, smooth_bands * 0.78)
            frame = render_audio_visualizer_frame(
                smooth_bands, seg, w, h, style=style, accent_rgb=accent, cover_rgb=cover_rgb,
            )
            proc.stdin.write(frame.tobytes())
            if progress:
                progress(0.85 * (f_idx + 1) / total_frames)
        proc.stdin.close()
        _, err = proc.communicate(timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f'Visualizer encode failed: {err.decode("utf-8", "replace")[:220]}')

        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-t', f'{dur_sec:.3f}', '-i', str(src),
            '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
            '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f'Visualizer audio mux failed: {mux.stderr[:220]}')
        if progress:
            progress(1.0)
    return out_path
