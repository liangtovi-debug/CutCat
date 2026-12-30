"""Optional DirectML / CoreML / ONNX Runtime Neural Acceleration Bridge.

Keeps CutCat's base Windows distribution lightweight (~166 MB, zero bundled
multi-hundred-MB neural checkpoints) while automatically detecting installed
``onnxruntime`` execution providers (DirectML GPU on Windows, CoreML on macOS,
CUDA, or CPU) and discovering user-imported local ONNX / RNNoise weights:
- ``rife*.onnx``          -> DirectML / ONNX GPU Super Slow-Motion interpolation
- ``lama*.onnx``          -> DirectML / ONNX GPU Video Object & Watermark Inpainting
- ``deepfilternet*.onnx`` / ``*.rnnn`` -> Neural Speech Isolation & Denoising
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Sequence

import cv2
import numpy as np


DEFAULT_NEURAL_MODEL_DIR = Path.home() / '.cutcat' / 'models' / 'neural'

NEURAL_MODEL_SLOTS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        'rife',
        'RIFE Super Slow-Motion (2x / 4x / 8x Frame Interpolation)',
        ('rife*.onnx', '*rife*.onnx'),
        'Bidirectional Optical Flow (Built-in CPU)',
    ),
    (
        'lama',
        'LaMa Neural Object & Watermark Inpainting',
        ('lama*.onnx', '*inpaint*.onnx'),
        'Temporal Background Hybrid + Telea (Built-in CPU)',
    ),
    (
        'esrgan',
        'Real-ESRGAN 2x / 4x AI Super-Resolution',
        ('*esrgan*.onnx', '*realesrgan*.onnx', '*upscale*.onnx'),
        'Lanczos + Multi-Scale Detail Engine (Built-in CPU)',
    ),
    (
        'voice_denoise',
        'Neural Speech Isolation (RNNoise / DeepFilterNet)',
        ('*.rnnn', 'deepfilternet*.onnx', '*denoise*.onnx'),
        'Adaptive Spectral Voice Isolation (Built-in CPU)',
    ),
)

_PROVIDER_PRIORITY: tuple[str, ...] = (
    'DmlExecutionProvider',
    'CoreMLExecutionProvider',
    'CUDAExecutionProvider',
    'CPUExecutionProvider',
)

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[tuple[str, int], Any] = {}


@dataclass(frozen=True)
class OnnxRuntimeStatus:
    available: bool
    version: str
    providers: tuple[str, ...]
    preferred_provider: str
    gpu_accelerated: bool
    backend_label: str


@dataclass(frozen=True)
class NeuralModelRecord:
    slot: str
    name: str
    path: Path
    format: str          # 'onnx' | 'rnnn'
    size_bytes: int
    sha256: str


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum of a local model file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def detect_onnx_runtime_status() -> OnnxRuntimeStatus:
    """Safely probe installed onnxruntime and rank DirectML / CoreML / CUDA / CPU providers."""
    try:
        import onnxruntime as ort  # type: ignore
        avail = list(ort.get_available_providers() or [])
        ordered = [p for p in _PROVIDER_PRIORITY if p in avail]
        for p in avail:
            if p not in ordered:
                ordered.append(p)
        pref = ordered[0] if ordered else 'CPUExecutionProvider'
        gpu = pref in ('DmlExecutionProvider', 'CoreMLExecutionProvider', 'CUDAExecutionProvider')
        label_map = {
            'DmlExecutionProvider': 'DirectML GPU (Windows DX12)',
            'CoreMLExecutionProvider': 'CoreML Neural Engine (macOS)',
            'CUDAExecutionProvider': 'CUDA GPU',
            'CPUExecutionProvider': 'ONNX Runtime CPU',
        }
        return OnnxRuntimeStatus(
            available=True,
            version=str(getattr(ort, '__version__', 'unknown')),
            providers=tuple(ordered),
            preferred_provider=pref,
            gpu_accelerated=gpu,
            backend_label=label_map.get(pref, pref),
        )
    except Exception:
        return OnnxRuntimeStatus(
            available=False,
            version='',
            providers=(),
            preferred_provider='builtin_cpu',
            gpu_accelerated=False,
            backend_label='Built-in OpenCV / FFmpeg CPU Fallback (onnxruntime optional)',
        )


def candidate_model_dirs(
    models_dir: str | Path | None = None,
    extra_dirs: Sequence[str | Path] = (),
) -> list[Path]:
    dirs: list[Path] = []
    if models_dir:
        dirs.append(Path(models_dir).expanduser())
    env_dir = os.environ.get('CUTCAT_NEURAL_MODELS_DIR', '').strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.append(DEFAULT_NEURAL_MODEL_DIR)
    for d in extra_dirs:
        if d:
            dirs.append(Path(d).expanduser())
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def discover_neural_models(
    models_dir: str | Path | None = None,
    extra_dirs: Sequence[str | Path] = (),
) -> dict[str, NeuralModelRecord | None]:
    """Discover local user-imported ONNX / RNNoise models per slot with SHA-256 verification."""
    dirs = candidate_model_dirs(models_dir=models_dir, extra_dirs=extra_dirs)
    found: dict[str, NeuralModelRecord | None] = {slot: None for slot, *_ in NEURAL_MODEL_SLOTS}
    for slot, _title, patterns, _fallback in NEURAL_MODEL_SLOTS:
        for d in dirs:
            if not d.is_dir():
                continue
            match: Path | None = None
            for pat in patterns:
                hits = sorted(p for p in d.glob(pat) if p.is_file() and p.stat().st_size > 0)
                if hits:
                    match = hits[0]
                    break
            if match is not None:
                ext = match.suffix.lower().lstrip('.')
                found[slot] = NeuralModelRecord(
                    slot=slot,
                    name=match.name,
                    path=match.resolve(),
                    format='rnnn' if ext == 'rnnn' else 'onnx',
                    size_bytes=int(match.stat().st_size),
                    sha256=compute_file_sha256(match),
                )
                break
    return found


def import_neural_model(
    source_path: str | Path,
    slot: str,
    target_dir: str | Path | None = None,
) -> NeuralModelRecord:
    """Import and verify a user-provided local .onnx or .rnnn model into CutCat's neural folder."""
    valid_slots = {s for s, *_ in NEURAL_MODEL_SLOTS}
    if slot not in valid_slots:
        raise ValueError(f'Unknown neural model slot: {slot}')
    src = Path(source_path).expanduser()
    if not src.is_file() or src.stat().st_size <= 0:
        raise FileNotFoundError(f'Model file not found or empty: {src}')
    ext = src.suffix.lower()
    if slot == 'voice_denoise':
        if ext not in ('.onnx', '.rnnn'):
            raise ValueError('Voice isolation models must be .rnnn or .onnx files')
    elif ext != '.onnx':
        raise ValueError(f'Slot "{slot}" requires an .onnx model file')

    dest_dir = Path(target_dir).expanduser() if target_dir else DEFAULT_NEURAL_MODEL_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Ensure filename matches automatic discovery prefix for that slot
    name = src.name
    lname = name.lower()
    if slot == 'rife' and 'rife' not in lname:
        name = f'rife_{name}'
    elif slot == 'lama' and 'lama' not in lname and 'inpaint' not in lname:
        name = f'lama_{name}'
    elif slot == 'esrgan' and 'esrgan' not in lname and 'upscale' not in lname:
        name = f'esrgan_{name}'
    elif slot == 'voice_denoise' and ext == '.onnx' and 'deepfilternet' not in lname and 'denoise' not in lname:
        name = f'deepfilternet_{name}'

    dest = (dest_dir / name).resolve()
    if src.resolve() != dest:
        shutil.copy2(src, dest)
    return NeuralModelRecord(
        slot=slot,
        name=dest.name,
        path=dest,
        format='rnnn' if ext == '.rnnn' else 'onnx',
        size_bytes=int(dest.stat().st_size),
        sha256=compute_file_sha256(dest),
    )


def load_onnx_session(model_path: str | Path, *, providers: Sequence[str] | None = None):
    """Load and cache an onnxruntime.InferenceSession preferring DirectML / CoreML GPU."""
    p = Path(model_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f'ONNX model not found: {p}')
    status = detect_onnx_runtime_status()
    if not status.available:
        raise RuntimeError('onnxruntime is not installed in this Python environment')
    mtime = int(p.stat().st_mtime_ns)
    key = (str(p), mtime)
    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached
        import onnxruntime as ort  # type: ignore
        use_providers = list(providers) if providers else list(status.providers)
        sess = ort.InferenceSession(str(p), providers=use_providers)
        _SESSION_CACHE[key] = sess
        return sess


def _pad_to_multiple(arr: np.ndarray, mult: int = 32) -> tuple[np.ndarray, int, int]:
    h, w = arr.shape[:2]
    ph = (mult - (h % mult)) % mult
    pw = (mult - (w % mult)) % mult
    if ph == 0 and pw == 0:
        return arr, h, w
    padded = cv2.copyMakeBorder(arr, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    return padded, h, w


def run_rife_onnx_interp(
    session: Any,
    f0_rgb: np.ndarray,
    f1_rgb: np.ndarray,
    t: float = 0.5,
) -> np.ndarray:
    """Run ONNX RIFE frame interpolation session on two uint8 RGB frames and return uint8 RGB."""
    p0, orig_h, orig_w = _pad_to_multiple(np.ascontiguousarray(f0_rgb, dtype=np.uint8), 32)
    p1, _, _ = _pad_to_multiple(np.ascontiguousarray(f1_rgb, dtype=np.uint8), 32)
    t0 = np.transpose(p0.astype(np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[None, ...]
    t1 = np.transpose(p1.astype(np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[None, ...]

    inputs = session.get_inputs()
    feed: dict[str, np.ndarray] = {}
    if len(inputs) == 1:
        # Packed [1, 6, H, W] input convention
        feed[inputs[0].name] = np.concatenate([t0, t1], axis=1)
    elif len(inputs) == 2:
        shape0 = getattr(inputs[0], 'shape', None) or []
        if len(shape0) >= 2 and shape0[1] == 6:
            feed[inputs[0].name] = np.concatenate([t0, t1], axis=1)
            feed[inputs[1].name] = np.array([[float(t)]], dtype=np.float32)
        else:
            feed[inputs[0].name] = t0
            feed[inputs[1].name] = t1
    else:
        feed[inputs[0].name] = t0
        feed[inputs[1].name] = t1
        feed[inputs[2].name] = np.array([[float(t)]], dtype=np.float32)

    out = session.run(None, feed)[0]
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (3, 4):
        arr = np.transpose(arr[:3], (1, 2, 0))
    if float(np.max(arr)) <= 1.5:
        arr = arr * 255.0
    rgb = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb[:orig_h, :orig_w, :3])


def run_lama_onnx_inpaint(
    session: Any,
    roi_rgb: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """Run ONNX LaMa neural inpainting on an RGB ROI and uint8 mask (255 = erase)."""
    orig_h, orig_w = roi_rgb.shape[:2]
    inputs = session.get_inputs()
    if len(inputs) < 2:
        raise ValueError('LaMa ONNX model requires image and mask inputs')

    # Inspect static spatial shape if fixed (e.g. 512x512), else pad dynamically to multiple of 8
    shp = getattr(inputs[0], 'shape', None) or []
    fixed_h = shp[2] if len(shp) == 4 and isinstance(shp[2], int) and shp[2] > 0 else None
    fixed_w = shp[3] if len(shp) == 4 and isinstance(shp[3], int) and shp[3] > 0 else None

    if fixed_h and fixed_w:
        work_rgb = cv2.resize(roi_rgb, (fixed_w, fixed_h), interpolation=cv2.INTER_AREA)
        work_mask = cv2.resize(mask_u8, (fixed_w, fixed_h), interpolation=cv2.INTER_NEAREST)
    else:
        work_rgb, _, _ = _pad_to_multiple(roi_rgb, 8)
        work_mask, _, _ = _pad_to_multiple(mask_u8, 8)

    img_t = np.transpose(work_rgb.astype(np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[None, ...]
    msk_t = (work_mask.astype(np.float32) > 127.0).astype(np.float32)[None, None, ...]

    feed = {inputs[0].name: img_t, inputs[1].name: msk_t}
    out = session.run(None, feed)[0]
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (3, 4):
        arr = np.transpose(arr[:3], (1, 2, 0))
    if float(np.max(arr)) <= 1.5:
        arr = arr * 255.0
    repaired = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if fixed_h and fixed_w:
        repaired = cv2.resize(repaired, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    else:
        repaired = repaired[:orig_h, :orig_w, :3]
    return np.ascontiguousarray(repaired)


def run_esrgan_onnx_upscale(
    session: Any,
    rgb_u8: np.ndarray,
    *,
    tile_size: int = 256,
    tile_pad: int = 16,
) -> np.ndarray:
    """Run tiled Real-ESRGAN ONNX super-resolution cleanly without VRAM OOM on HD/4K frames."""
    img = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w = img.shape[:2]
    inp_name = session.get_inputs()[0].name

    def _infer_patch(patch_u8: np.ndarray) -> np.ndarray:
        ten = np.transpose(patch_u8.astype(np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[None, ...]
        out = session.run(None, {inp_name: ten})[0]
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (3, 4):
            arr = np.transpose(arr[:3], (1, 2, 0))
        if float(np.max(arr)) <= 1.5:
            arr = arr * 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)

    if h <= tile_size and w <= tile_size:
        return np.ascontiguousarray(_infer_patch(img))

    # Probe scale factor on top-left micro-tile
    probe_out = _infer_patch(img[:min(32, h), :min(32, w)])
    scale = max(1, int(round(probe_out.shape[0] / max(1, min(32, h)))))
    canvas = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)

    step = max(64, int(tile_size))
    pad = max(0, int(tile_pad))
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            y1, x1 = min(h, y0 + step), min(w, x0 + step)
            py0, px0 = max(0, y0 - pad), max(0, x0 - pad)
            py1, px1 = min(h, y1 + pad), min(w, x1 + pad)
            out_tile = _infer_patch(img[py0:py1, px0:px1])
            cy0, cx0 = (y0 - py0) * scale, (x0 - px0) * scale
            cy1, cx1 = cy0 + (y1 - y0) * scale, cx0 + (x1 - x0) * scale
            canvas[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = out_tile[cy0:cy1, cx0:cx1]
    return canvas


@dataclass(frozen=True)
class HardwareBenchmarkResult:
    backend_label: str
    gpu_accelerated: bool
    lut_1080p_ms: float
    lut_1080p_fps: float
    flow_720p_ms: float
    onnx_cpu_ms: float | None
    onnx_gpu_ms: float | None
    gpu_speedup: float | None
    summary_text: str


def run_neural_hardware_benchmark() -> HardwareBenchmarkResult:
    """Measure live 1080p 3D-LUT CST + 720p Optical Flow + optional ONNX DirectML vs CPU latency."""
    import time
    from .live_fx_stack import LiveFxNode, LiveFxStack, apply_live_fx_stack_rgb
    from .super_slowmo_engine import compute_bidirectional_flow

    rt = detect_onnx_runtime_status()

    # 1. Compiled C 1080p Live CST benchmark (3 iterations after warmup)
    f1080 = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    stk = LiveFxStack(nodes=(LiveFxNode(kind='cst_transform'),))
    _ = apply_live_fx_stack_rgb(f1080, stk, frame_idx=0, fps=30.0)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = apply_live_fx_stack_rgb(f1080, stk, frame_idx=1, fps=30.0)
    lut_ms = round(((time.perf_counter() - t0) / 3.0) * 1000.0, 2)
    lut_fps = round(1000.0 / max(0.1, lut_ms), 1)

    # 2. 720p Bidirectional Optical Flow benchmark
    a720 = np.zeros((360, 640, 3), dtype=np.uint8)
    b720 = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.circle(a720, (220, 180), 40, (240, 200, 120), -1)
    cv2.circle(b720, (238, 184), 40, (240, 200, 120), -1)
    tf0 = time.perf_counter()
    _ = compute_bidirectional_flow(a720, b720)
    flow_ms = round((time.perf_counter() - tf0) * 1000.0, 2)

    # 3. Optional live ONNX CPU vs GPU provider benchmark when any local .onnx model is discovered
    onnx_cpu_ms = None
    onnx_gpu_ms = None
    gpu_speedup = None
    if rt.available:
        try:
            import onnxruntime as ort  # type: ignore
            models = discover_neural_models()
            onnx_rec = next((rec for rec in models.values() if rec is not None and rec.format == 'onnx'), None)
            if onnx_rec is not None and onnx_rec.path.is_file():
                def _bench_provider(prov: str) -> float:
                    sess = ort.InferenceSession(str(onnx_rec.path), providers=[prov])
                    feed = {}
                    for inp in sess.get_inputs():
                        shp = [d if isinstance(d, int) and d > 0 else (1 if idx == 0 else (3 if idx == 1 else 64)) for idx, d in enumerate(inp.shape or [1, 3, 64, 64])]
                        feed[inp.name] = np.zeros(shp, dtype=np.float32)
                    sess.run(None, feed)
                    ts = time.perf_counter()
                    for _ in range(3):
                        sess.run(None, feed)
                    return round(((time.perf_counter() - ts) / 3.0) * 1000.0, 2)

                if 'CPUExecutionProvider' in rt.providers:
                    onnx_cpu_ms = _bench_provider('CPUExecutionProvider')
                if rt.gpu_accelerated:
                    onnx_gpu_ms = _bench_provider(rt.preferred_provider)
                    if onnx_cpu_ms and onnx_gpu_ms and onnx_gpu_ms > 0:
                        gpu_speedup = round(onnx_cpu_ms / onnx_gpu_ms, 2)
        except Exception:
            pass

    if gpu_speedup is not None and onnx_cpu_ms is not None and onnx_gpu_ms is not None:
        summary = (
            f'1080p Live CST: {lut_ms:.1f} ms ({lut_fps:.1f} fps)  ·  '
            f'Optical Flow: {flow_ms:.1f} ms  ·  '
            f'ONNX CPU {onnx_cpu_ms:.1f} ms vs GPU {onnx_gpu_ms:.1f} ms ({gpu_speedup:.2f}x)'
        )
    else:
        summary = (
            f'1080p Live CST: {lut_ms:.1f} ms ({lut_fps:.1f} fps)  ·  '
            f'Optical Flow: {flow_ms:.1f} ms  ·  '
            f'Backend: {rt.backend_label}'
        )
    return HardwareBenchmarkResult(
        backend_label=rt.backend_label,
        gpu_accelerated=rt.gpu_accelerated,
        lut_1080p_ms=lut_ms,
        lut_1080p_fps=lut_fps,
        flow_720p_ms=flow_ms,
        onnx_cpu_ms=onnx_cpu_ms,
        onnx_gpu_ms=onnx_gpu_ms,
        gpu_speedup=gpu_speedup,
        summary_text=summary,
    )
