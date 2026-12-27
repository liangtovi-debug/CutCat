"""Bidirectional Optical-Flow & Optional DirectML/ONNX Super Slow-Motion Engine (2x / 4x / 8x)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


SLOWMO_FACTORS: tuple[tuple[int, str], ...] = (
    (2, '2x Silky Optical-Flow Slow Motion (50% Speed)'),
    (4, '4x Cinema Super Slow Motion (25% Speed)'),
    (8, '8x Ultra-Slow Action Freeze Motion (12.5% Speed)'),
)


@dataclass(frozen=True)
class SuperSlowMoResult:
    output_mp4: Path
    engine_used: str          # 'onnx_directml_rife' | 'bidirectional_optical_flow'
    source_frames: int
    output_frames: int
    slow_factor: int


def _warp_with_flow(img: np.ndarray, flow: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x - flow[:, :, 0] * np.float32(scale)
    map_y = grid_y - flow[:, :, 1] * np.float32(scale)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def interpolate_frame_pair_optical_flow(
    f0_rgb: np.ndarray,
    f1_rgb: np.ndarray,
    t: float,
    *,
    flow_fwd: np.ndarray | None = None,
    flow_bwd: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize intermediate RGB frame at normalized time t in (0, 1) via bidirectional Farneback optical flow."""
    u = float(np.clip(t, 0.0, 1.0))
    if u <= 1e-4:
        return f0_rgb
    if u >= 1.0 - 1e-4:
        return f1_rgb
    h, w = f0_rgb.shape[:2]

    if flow_fwd is None or flow_bwd is None:
        flow_fwd, flow_bwd = compute_bidirectional_flow(f0_rgb, f1_rgb)

    # Warp f0 forward to t and f1 backward to (1 - t), then blend cleanly
    w0 = _warp_with_flow(f0_rgb, flow_fwd, u)
    w1 = _warp_with_flow(f1_rgb, flow_bwd, 1.0 - u)
    return cv2.addWeighted(w0, 1.0 - u, w1, u, 0.0)


def compute_bidirectional_flow(f0_rgb: np.ndarray, f1_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward & backward dense optical flow (half-res accelerated on HD/4K)."""
    h, w = f0_rgb.shape[:2]
    ds = 2 if min(h, w) >= 540 else 1
    if ds > 1:
        sw, sh = max(32, w // ds), max(32, h // ds)
        g0 = cv2.cvtColor(cv2.resize(f0_rgb, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(cv2.resize(f1_rgb, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    else:
        g0 = cv2.cvtColor(f0_rgb, cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(f1_rgb, cv2.COLOR_RGB2GRAY)

    fb_params = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    fwd = cv2.calcOpticalFlowFarneback(g0, g1, None, **fb_params)
    bwd = cv2.calcOpticalFlowFarneback(g1, g0, None, **fb_params)
    if ds > 1:
        fwd = cv2.resize(fwd, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(ds)
        bwd = cv2.resize(bwd, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(ds)
    return fwd, bwd


def _atempo_chain(factor: int) -> str:
    """Build valid FFmpeg chained atempo filter (each stage >= 0.5)."""
    target = 1.0 / max(1, int(factor))
    stages: list[str] = []
    cur = target
    while cur < 0.5:
        stages.append('atempo=0.5')
        cur *= 2.0
    stages.append(f'atempo={max(0.5, min(2.0, cur)):.4f}')
    return ','.join(stages)


def render_super_slowmo_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    slow_factor: int = 2,
    preserve_audio: bool = False,
    max_source_frames: int = 240,
    use_neural_onnx: bool = True,
    neural_model_path: str | Path | None = None,
    cancel=None,
    progress=None,
) -> SuperSlowMoResult:
    """Render smooth 2x / 4x / 8x slow-motion MP4 (DirectML/ONNX RIFE if installed, else Optical Flow)."""
    src = Path(source_video)
    factor = 8 if slow_factor >= 6 else (4 if slow_factor >= 3 else 2)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for optical-flow slow motion')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_source_frames), int(max_source_frames))

    # Optional DirectML / ONNX RIFE neural frame interpolation (zero-error fallback to Optical Flow)
    onnx_session = None
    engine_used = 'bidirectional_optical_flow'
    if use_neural_onnx:
        try:
            from .neural_onnx_bridge import (
                detect_onnx_runtime_status, discover_neural_models, load_onnx_session, run_rife_onnx_interp,
            )
            rt = detect_onnx_runtime_status()
            if rt.available:
                mpath = Path(neural_model_path) if neural_model_path else None
                if mpath is None or not mpath.is_file():
                    rec = discover_neural_models().get('rife')
                    mpath = rec.path if rec is not None else None
                if mpath is not None and mpath.is_file():
                    onnx_session = load_onnx_session(mpath)
                    engine_used = 'onnx_directml_rife' if rt.gpu_accelerated else 'onnx_cpu_rife'
        except Exception:
            onnx_session = None
            engine_used = 'bidirectional_optical_flow'

    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_frames = 0
    out_frames = 0

    with tempfile.TemporaryDirectory(prefix='cutcat_slowmo_') as td:
        raw_v = Path(td) / 'slowmo.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        prev_rgb = None
        try:
            assert proc.stdin is not None
            while src_frames < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Super slow-motion cancelled')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                cur_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                src_frames += 1
                if prev_rgb is not None:
                    fwd = bwd = None
                    for step in range(1, factor):
                        u = step / float(factor)
                        interp = None
                        if onnx_session is not None:
                            try:
                                from .neural_onnx_bridge import run_rife_onnx_interp
                                interp = run_rife_onnx_interp(onnx_session, prev_rgb, cur_rgb, u)
                            except Exception:
                                onnx_session = None
                                engine_used = 'bidirectional_optical_flow'
                                interp = None
                        if interp is None:
                            if fwd is None or bwd is None:
                                fwd, bwd = compute_bidirectional_flow(prev_rgb, cur_rgb)
                            interp = interpolate_frame_pair_optical_flow(prev_rgb, cur_rgb, u, flow_fwd=fwd, flow_bwd=bwd)
                        proc.stdin.write(np.ascontiguousarray(interp).tobytes())
                        out_frames += 1
                proc.stdin.write(np.ascontiguousarray(cur_rgb).tobytes())
                out_frames += 1
                prev_rgb = cur_rgb
                if progress and total > 0:
                    progress(0.85 * src_frames / total)
            _, err = proc.communicate(timeout=240)
            if proc.returncode != 0 or out_frames == 0:
                raise RuntimeError(f'Slow-motion encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()

        if preserve_audio:
            af = _atempo_chain(factor)
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
                '-c:v', 'copy', '-af', af, '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
            ], capture_output=True, text=True, timeout=120)
            if mux.returncode != 0:
                # Gracefully fallback to video-only when clip has no audio stream
                raw_v.replace(out_path)
        else:
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(raw_v), '-c:v', 'copy', '-movflags', '+faststart', str(out_path),
            ], capture_output=True, text=True, timeout=60)
            if mux.returncode != 0:
                raw_v.replace(out_path)
    if progress:
        progress(1.0)
    return SuperSlowMoResult(
        output_mp4=out_path,
        engine_used=engine_used,
        source_frames=src_frames,
        output_frames=out_frames,
        slow_factor=factor,
    )
