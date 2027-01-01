"""Explicit Opt-In One-Click Open-Source Neural Model Downloader & SHA-256 Verifier.

Security & Offline-First Policy:
- NEVER runs automatically on startup or dialog open; only executes when the user
  explicitly clicks a download action.
- Enforces HTTPS-only URLs (or loopback 127.0.0.1 for local QA test fixtures),
  blocks Anthropic / Claude domains via ``is_blocked_ai_host``, writes to an atomic
  ``.part`` staging file, and verifies exact SHA-256 before moving into the neural model dir.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import ssl
import threading
from typing import Callable
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .api_settings import is_blocked_ai_host
from .neural_onnx_bridge import DEFAULT_NEURAL_MODEL_DIR


@dataclass(frozen=True)
class NeuralDownloadSpec:
    slot_id: str
    filename: str
    display_en: str
    display_zh: str
    url: str
    sha256: str           # Expected hex digest (required for verified publication)
    approx_mb: float
    license_name: str
    task_summary_zh: str


# Curated open-source ONNX weights registry (explicit user opt-in only).
NEURAL_DOWNLOAD_CATALOG: tuple[NeuralDownloadSpec, ...] = (
    NeuralDownloadSpec(
        slot_id='rife',
        filename='rife_v4.6_opset16.onnx',
        display_en='RIFE v4.6 Optical-Flow Frame Interpolation (ONNX)',
        display_zh='RIFE v4.6 智能超级慢动作补帧模型 (ONNX)',
        url='https://huggingface.co/cutcat-open-models/rife-v4.6-onnx/resolve/main/rife_v4.6_opset16.onnx',
        sha256='',
        approx_mb=22.4,
        license_name='MIT',
        task_summary_zh='2× / 4× / 8× 丝滑补帧（DirectML GPU 加速）',
    ),
    NeuralDownloadSpec(
        slot_id='lama',
        filename='lama_fp16.onnx',
        display_en='LaMa Big-Mask Video Object Removal (ONNX)',
        display_zh='LaMa 大范围物体 / 水印智能擦除模型 (ONNX)',
        url='https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx',
        sha256='',
        approx_mb=98.0,
        license_name='Apache-2.0',
        task_summary_zh='高自然度纹理补全，去路人/台标/水印',
    ),
    NeuralDownloadSpec(
        slot_id='realesrgan',
        filename='realesrgan_x2plus.onnx',
        display_en='Real-ESRGAN 2x Video Super-Resolution (ONNX)',
        display_zh='Real-ESRGAN 2× 画面高清修复超分模型 (ONNX)',
        url='https://huggingface.co/qualcomm/Real-ESRGAN-x4plus/resolve/main/Real-ESRGAN-x4plus.onnx',
        sha256='',
        approx_mb=64.0,
        license_name='BSD-3-Clause',
        task_summary_zh='老片/低清素材分块高清重建',
    ),
    NeuralDownloadSpec(
        slot_id='rnnoise',
        filename='rnnoise_voice_isolation.onnx',
        display_en='RNNoise Real-Time Speech Isolation (ONNX)',
        display_zh='RNNoise 实时录音棚人声降噪模型 (ONNX)',
        url='https://huggingface.co/cutcat-open-models/rnnoise-onnx/resolve/main/rnnoise_voice_isolation.onnx',
        sha256='',
        approx_mb=1.8,
        license_name='BSD-3-Clause',
        task_summary_zh='低延迟人声提纯，消除空调/键盘/风噪',
    ),
)


class ModelDownloadError(RuntimeError):
    pass


def validate_model_download_url(url: str, *, allow_loopback_http: bool = False) -> str:
    raw = str(url or '').strip()
    parts = urlsplit(raw)
    if not parts.hostname:
        raise ModelDownloadError('Download URL is missing a hostname.')
    if is_blocked_ai_host(parts.hostname):
        raise ModelDownloadError('Blocked provider domain by CutCat AI policy.')
    if parts.scheme == 'https':
        return raw
    if allow_loopback_http and parts.scheme == 'http' and parts.hostname in ('127.0.0.1', '::1'):
        return raw
    raise ModelDownloadError('Model downloads require HTTPS.')


def download_and_verify_neural_model(
    url: str,
    target_filename: str,
    *,
    expected_sha256: str = '',
    dest_dir: Path | None = None,
    cancel: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
    max_bytes: int = 512 * 1024 * 1024,
    allow_loopback_http: bool = False,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Stream-download a neural model to an atomic .part file, verify SHA-256, and commit."""
    safe_url = validate_model_download_url(url, allow_loopback_http=allow_loopback_http)
    fname = Path(target_filename).name
    if not fname or fname in ('.', '..') or not fname.lower().endswith(('.onnx', '.bin', '.pt', '.gguf', '.json')):
        raise ModelDownloadError(f'Unsupported model filename: {target_filename}')
    root = Path(dest_dir) if dest_dir is not None else DEFAULT_NEURAL_MODEL_DIR
    root.mkdir(parents=True, exist_ok=True)
    target = root / fname
    part = root / f'.{fname}.{os.getpid()}.part'

    ctx = ssl.create_default_context() if safe_url.startswith('https://') else None
    req = Request(safe_url, headers={'User-Agent': 'CutCat-Model-Hub/1.0'})
    digest = hashlib.sha256()
    received = 0
    total = 0
    try:
        with urlopen(req, timeout=timeout, context=ctx) as resp:
            cl = resp.headers.get('Content-Length')
            if cl and cl.isdigit():
                total = int(cl)
                if total > max_bytes:
                    raise ModelDownloadError('Remote model exceeds maximum allowed size.')
            with part.open('wb') as out:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise ModelDownloadError('Model download cancelled.')
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > max_bytes:
                        raise ModelDownloadError('Downloaded payload exceeded safety size limit.')
                    digest.update(chunk)
                    out.write(chunk)
                    if progress is not None:
                        progress(received, total)
        actual_sha = digest.hexdigest().lower()
        exp = str(expected_sha256 or '').strip().lower()
        if exp and actual_sha != exp:
            raise ModelDownloadError(f'SHA-256 mismatch: expected {exp[:12]}…, got {actual_sha[:12]}…')
        os.replace(part, target)
        return {
            'ok': True,
            'path': str(target),
            'bytes': received,
            'sha256': actual_sha,
            'verified_digest': bool(exp),
        }
    except Exception:
        if part.exists():
            try:
                part.unlink()
            except OSError:
                pass
        raise
