"""One-Click Studio Voice Isolation & Neural/Adaptive Speech-Cleaner (RNNoise Optional + Offline DSP)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


VOICE_ISOLATION_PRESETS: tuple[tuple[str, str], ...] = (
    ('gentle_studio', 'Gentle Studio Polish (Light Room & Fan Cleanup)'),
    ('street_cafe', 'Street & Cafe Voice Isolation (Strong Background Suppression)'),
    ('extreme_rescue', 'Extreme Crowd & Wind Rescue (Max Dialogue Focus)'),
)


@dataclass(frozen=True)
class VoiceIsolationResult:
    output_path: Path
    engine_used: str       # 'rnnoise_neural' | 'adaptive_spectral_isolation'
    preset: str
    noise_floor_reduction_db: float


def build_voice_isolation_filter_chain(
    preset: str = 'street_cafe',
    *,
    strength: float = 0.80,
    rnnoise_model_path: str | Path | None = None,
    normalize_lufs: float = -16.0,
) -> tuple[str, str]:
    """Build ordered FFmpeg audio isolation filtergraph; auto-uses local RNNoise model if provided."""
    s = max(0.1, min(1.0, float(strength)))
    filters: list[str] = []
    engine = 'adaptive_spectral_isolation'

    # Stage 1: Remove wind/handling sub-bass rumble & ultrasonic hiss
    hp_hz = 110 if preset == 'extreme_rescue' else (90 if preset == 'street_cafe' else 75)
    lp_hz = 9500 if preset == 'extreme_rescue' else 13500
    filters.append(f'highpass=f={hp_hz}:poles=2')
    filters.append(f'lowpass=f={lp_hz}:poles=2')

    # Stage 2: Neural RNNoise model when available locally (explicit or auto-discovered), otherwise adaptive spectral noise suppressor
    model_p = Path(rnnoise_model_path).expanduser() if rnnoise_model_path else None
    if model_p is None:
        try:
            from .neural_onnx_bridge import discover_neural_models
            rec = discover_neural_models().get('voice_denoise')
            if rec is not None and rec.format == 'rnnn' and rec.path.is_file():
                model_p = rec.path
        except Exception:
            model_p = None
    if model_p is not None and model_p.is_file():
        esc = str(model_p).replace('\\', '/').replace(':', '\\:')
        filters.append(f"arnndn=m='{esc}':mix={s:.2f}")
        engine = 'rnnoise_neural'
    else:
        nr_db = round(10.0 + s * (26.0 if preset == 'extreme_rescue' else (18.0 if preset == 'street_cafe' else 10.0)), 1)
        nf_db = -32.0 if preset == 'extreme_rescue' else (-38.0 if preset == 'street_cafe' else -44.0)
        filters.append(f'afftdn=nr={nr_db}:nf={nf_db}:tn=1')

    # Stage 3: Speech-formant clarity EQ + de-mud cut
    filters.append('equalizer=f=240:t=q:w=1.2:g=-2.5')
    filters.append(f'equalizer=f=3200:t=q:w=1.1:g={round(1.5 + 2.0 * s, 2)}')

    # Stage 4: Adaptive dialogue expander/gate suppresses gaps between spoken words
    gate_thr = 0.028 if preset == 'extreme_rescue' else (0.016 if preset == 'street_cafe' else 0.008)
    gate_range = 0.08 if preset == 'extreme_rescue' else (0.16 if preset == 'street_cafe' else 0.30)
    filters.append(f'agate=threshold={gate_thr:.4f}:ratio=3.5:attack=8:release=140:range={gate_range:.3f}')

    # Stage 5: Broadcast vocal leveler & target loudness
    filters.append('acompressor=threshold=-18dB:ratio=2.8:attack=10:release=120:makeup=2')
    if normalize_lufs < -1.0:
        filters.append(f'loudnorm=I={float(normalize_lufs):.1f}:TP=-1.0:LRA=9')
    return ','.join(filters), engine


def _measure_quiet_floor_db(media_path: Path, sr: int = 16000) -> float:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin', '-t', '12',
        '-i', str(media_path), '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or len(proc.stdout) < 640:
        return -60.0
    x = np.frombuffer(proc.stdout, dtype=np.float32)
    win = 800
    n = max(1, x.size // win)
    frames = x[:n * win].reshape(n, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p15 = float(np.percentile(rms, 15))
    return float(20.0 * np.log10(max(p15, 1e-6)))


def render_isolated_voice(
    source_media: str | Path,
    output_path: str | Path,
    *,
    preset: str = 'street_cafe',
    strength: float = 0.80,
    rnnoise_model_path: str | Path | None = None,
    normalize_lufs: float = -16.0,
) -> VoiceIsolationResult:
    """Clean & isolate spoken dialogue from noisy street/room audio (WAV or video copy MP4)."""
    src = Path(source_media)
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    before_floor = _measure_quiet_floor_db(src)

    af, engine = build_voice_isolation_filter_chain(
        preset=preset, strength=strength,
        rnnoise_model_path=rnnoise_model_path, normalize_lufs=normalize_lufs,
    )
    if out.suffix.lower() in {'.wav', '.flac'}:
        cmd = [ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-i', str(src), '-vn', '-af', af, '-ar', '48000', '-ac', '2', str(out)]
    else:
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-c:v', 'copy', '-af', af, '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(out),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f'Voice isolation render failed: {proc.stderr[:240]}')

    after_floor = _measure_quiet_floor_db(out)
    reduction = round(max(0.0, before_floor - after_floor), 2)
    return VoiceIsolationResult(
        output_path=out,
        engine_used=engine,
        preset=preset,
        noise_floor_reduction_db=reduction,
    )
