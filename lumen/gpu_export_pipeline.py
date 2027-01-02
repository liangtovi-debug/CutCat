"""Full-GPU Offscreen 7-Stage OpenGL 3.3 Hardware-Encoded Fast Export Pipeline.

Composites frames directly on the GPU via `RealtimeNativeGpuEngine` (7-stage OpenGL 3.3
FBO pipeline: Canvas Blur/Solid/Gradient fill, Rust In/Out/Combo clip animations, GPU
Chroma Key, 16-bit OffsetMap Liquefy, Perceptual Color + 33^3 3D LUT, Beauty, Transitions,
and Stage-6 Premultiplied Flower-Text/Sticker overlay), mixes full-fidelity 48 kHz stereo
audio through CutCat's Rust v2 multi-track mixer + WSOLA voice changer, and pipes frames
into FFmpeg hardware encoder (`h264_nvenc` / `h264_amf` / `h264_qsv` / `h264_videotoolbox`
with automatic `libx264` fallback) under strictly bounded memory (zero OOM!).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile
import time
import wave
from typing import Callable

import numpy as np

from .color_output import build_hardware_encoder_args
from .media import ffmpeg_binary
from .realtime_audio_player import (
    SAMPLE_RATE,
    _BoundedPcmCache,
    render_project_audio_block_rust,
)
from .realtime_gpu_player import RealtimeNativeGpuEngine


@dataclass(frozen=True)
class GpuExportReport:
    output_path: Path
    frames_exported: int
    width: int
    height: int
    fps: float
    encoder_used: str
    elapsed_sec: float
    fps_achieved: float
    has_audio: bool


def _detect_fast_h264_encoder() -> tuple[str, list[str]]:
    """Probe the fastest working H.264 encoder (NVENC / AMF / QSV / VideoToolbox / libx264)."""
    ff = ffmpeg_binary()
    candidates = ('h264_nvenc', 'h264_amf', 'h264_qsv', 'h264_videotoolbox')
    try:
        out = subprocess.run(
            [ff, '-hide_banner', '-encoders'],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10, check=False,
        ).stdout or ''
    except Exception:
        out = ''
    for enc in candidates:
        if enc in out:
            # Quick 1-frame hardware sanity probe so broken/headless drivers fall back cleanly
            try:
                args = build_hardware_encoder_args(enc, quality='fast')
            except Exception:
                args = ['-c:v', enc]
            probe_cmd = [
                ff, '-y', '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.05:r=30',
                *args, '-f', 'null', '-',
            ]
            try:
                r = subprocess.run(probe_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8, check=False)
                if r.returncode == 0:
                    return enc, list(args)
            except Exception:
                continue
    return 'libx264', ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p']


def _render_full_rust_audio_wav(project, wav_path: Path) -> bool:
    """Render entire timeline audio through Rust v2 multi-track mixer in bounded 1-second chunks."""
    fps = max(1.0, float(project.fps))
    total_dur_sec = max(0.0, float(project.duration_frames) / fps)
    total_samples = int(round(total_dur_sec * SAMPLE_RATE))
    if total_samples <= 0:
        return False
    pcm_cache = _BoundedPcmCache()
    has_any_audio = any(
        getattr(m, 'has_audio', False)
        for m in getattr(project, 'media', ())
    )
    if not has_any_audio:
        return False
    chunk = SAMPLE_RATE  # 1.0 s bounded streaming chunk -> tiny RAM footprint!
    try:
        with wave.open(str(wav_path), 'wb') as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            cursor = 0
            while cursor < total_samples:
                n = min(chunk, total_samples - cursor)
                block, _meter = render_project_audio_block_rust(project, cursor, n, pcm_cache)
                pcm16 = np.clip(np.rint(block * 32767.0), -32768, 32767).astype('<i2').tobytes()
                wf.writeframes(pcm16)
                cursor += n
        return True
    finally:
        pcm_cache.clear()


def export_project_gpu_fast(
    project,
    output_path: str | Path,
    *,
    prefer_hardware_encoder: bool = True,
    overlay_provider: Callable[[int, int, int], np.ndarray | None] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> GpuExportReport:
    """Export `project` end-to-end via Full-GPU 7-stage OpenGL 3.3 FBO + Rust v2 Audio + HW Encoder."""
    t0 = time.perf_counter()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(project.duration_frames))
    w = max(16, int(project.width) & ~1)
    h = max(16, int(project.height) & ~1)
    fps = max(1.0, float(project.fps))

    if prefer_hardware_encoder:
        enc_name, enc_args = _detect_fast_h264_encoder()
    else:
        enc_name, enc_args = 'libx264', ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p']

    eng = RealtimeNativeGpuEngine()
    with tempfile.TemporaryDirectory(prefix='cutcat_gpu_exp_') as td:
        wav_path = Path(td) / 'rust_mix.wav'
        has_audio = _render_full_rust_audio_wav(project, wav_path)

        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{w}x{h}', '-r', f'{fps:.6f}', '-i', 'pipe:0',
        ]
        if has_audio:
            cmd.extend(['-i', str(wav_path)])
        cmd.extend(enc_args)
        if '-pix_fmt' not in enc_args:
            cmd.extend(['-pix_fmt', 'yuv420p'])
        if has_audio:
            cmd.extend(['-c:a', 'aac', '-b:a', '192k', '-ar', str(SAMPLE_RATE), '-ac', '2', '-shortest'])
        cmd.extend(['-movflags', '+faststart', str(out)])

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        written = 0
        try:
            assert proc.stdin is not None
            for f in range(total_frames):
                ov = overlay_provider(f, w, h) if overlay_provider is not None else None
                rgba = eng.render_frame_rgba_offscreen(project, f, max_preview_dim=max(w, h), overlay_rgba_u8=ov)
                if rgba is None:
                    raise RuntimeError('GPU offscreen compositor unavailable on this display context')
                if rgba.shape[0] != h or rgba.shape[1] != w:
                    import cv2
                    rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(np.ascontiguousarray(rgba, dtype=np.uint8).tobytes())
                written += 1
                if progress_cb is not None and (written % 5 == 0 or written == total_frames):
                    progress_cb(written, total_frames)
            proc.stdin.close()
            stderr_out = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
            rc = proc.wait(timeout=180)
            if rc != 0:
                raise RuntimeError(f'GPU fast export FFmpeg failed ({enc_name}, rc={rc}): {stderr_out[:300]}')
        finally:
            eng.close()
            if proc.poll() is None:
                proc.kill()

    elapsed = max(1e-4, time.perf_counter() - t0)
    return GpuExportReport(
        output_path=out,
        frames_exported=written,
        width=w,
        height=h,
        fps=fps,
        encoder_used=enc_name,
        elapsed_sec=round(elapsed, 3),
        fps_achieved=round(written / elapsed, 2),
        has_audio=has_audio,
    )
