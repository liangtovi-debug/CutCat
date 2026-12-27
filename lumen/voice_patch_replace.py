"""Dialogue Word-Patch Seamless Replacer: RMS Loudness + Room-Tone Matching + Cosine Crossfade Splicer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import wave

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class VoicePatchResult:
    output_path: Path
    matched_gain_db: float
    room_tone_level_db: float
    patched_duration_sec: float


def _decode_stereo_f32(path: str | Path, sr: int = 48000) -> np.ndarray:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-i', str(path), '-vn', '-ac', '2', '-ar', str(sr), '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=90)
    if proc.returncode != 0 or len(proc.stdout) < 32:
        raise ValueError(f'Could not decode audio stream from {Path(path).name}')
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    n = arr.size // 2
    return arr[:n * 2].reshape(n, 2).copy()


def _write_stereo_wav(stereo: np.ndarray, path: Path, sr: int = 48000) -> Path:
    pcm = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def splice_dialogue_patch_pcm(
    base_stereo: np.ndarray,
    patch_stereo: np.ndarray,
    *,
    start_sec: float,
    end_sec: float,
    sr: int = 48000,
    crossfade_ms: float = 45.0,
    match_loudness: bool = True,
    match_room_tone: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Splice ``patch_stereo`` cleanly into ``base_stereo`` [start_sec..end_sec] matching loudness & room tone."""
    n_base = base_stereo.shape[0]
    i0 = max(0, min(n_base - 1, int(round(max(0.0, start_sec) * sr))))
    i1 = max(i0 + 1, min(n_base, int(round(max(start_sec + 0.05, end_sec) * sr))))
    slot_len = i1 - i0

    # Measure surrounding dialogue RMS & ambient room-tone floor from base track
    ctx_a = base_stereo[max(0, i0 - sr * 2):i0]
    ctx_b = base_stereo[i1:min(n_base, i1 + sr * 2)]
    ctx = np.concatenate([ctx_a, ctx_b], axis=0) if (ctx_a.size + ctx_b.size) > 0 else base_stereo
    base_rms = float(np.sqrt(np.mean(ctx * ctx) + 1e-12))

    # Estimate quiet room-tone RMS (15th percentile of short blocks)
    blk = 960
    nb = max(1, ctx.shape[0] // blk)
    b_rms = np.sqrt(np.mean(ctx[:nb * blk].reshape(nb, blk, 2) ** 2, axis=(1, 2)) + 1e-12)
    room_rms = float(np.percentile(b_rms, 15))
    room_db = float(20.0 * np.log10(max(room_rms, 1e-6)))

    patch = patch_stereo.copy()
    patch_rms = float(np.sqrt(np.mean(patch * patch) + 1e-12))
    gain_db = 0.0
    if match_loudness and patch_rms > 1e-5 and base_rms > 1e-5:
        gain = float(np.clip(base_rms / patch_rms, 0.25, 4.0))
        patch = patch * np.float32(gain)
        gain_db = float(20.0 * np.log10(gain))

    # Fit patch neatly into slot length (pad gently with matched room-tone or trim cleanly)
    if patch.shape[0] < slot_len:
        pad_n = slot_len - patch.shape[0]
        pad_l = pad_n // 2
        pad_r = pad_n - pad_l
        patch = np.concatenate([np.zeros((pad_l, 2), dtype=np.float32), patch, np.zeros((pad_r, 2), dtype=np.float32)], axis=0)
    elif patch.shape[0] > slot_len:
        patch = patch[:slot_len]

    if match_room_tone and room_rms > 1e-5:
        rng = np.random.default_rng(19)
        bed = rng.normal(0.0, room_rms * 0.65, size=patch.shape).astype(np.float32)
        patch = patch + bed

    # Equal-power cosine crossfades on both left & right seams
    xf = max(16, min(slot_len // 3, int(round((crossfade_ms / 1000.0) * sr))))
    out = base_stereo.copy()
    t = np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32)[:, None]
    fade_in = np.sin(t)
    fade_out = np.cos(t)

    seg = patch.copy()
    seg[:xf] = base_stereo[i0:i0 + xf] * fade_out + patch[:xf] * fade_in
    seg[-xf:] = patch[-xf:] * fade_out + base_stereo[i1 - xf:i1] * fade_in
    out[i0:i1] = np.clip(seg, -0.99, 0.99)
    return out, round(gain_db, 2), round(room_db, 2)


def render_dialogue_word_patch(
    base_media: str | Path,
    patch_audio: str | Path,
    output_path: str | Path,
    *,
    start_sec: float,
    end_sec: float,
    crossfade_ms: float = 45.0,
) -> VoicePatchResult:
    """Seamlessly replace a spoken mistake window in an audio or video clip with a correction recording."""
    base_p = Path(base_media)
    patch_p = Path(patch_audio)
    out_p = Path(output_path).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sr = 48000
    base_pcm = _decode_stereo_f32(base_p, sr=sr)
    patch_pcm = _decode_stereo_f32(patch_p, sr=sr)
    stitched, gain_db, room_db = splice_dialogue_patch_pcm(
        base_pcm, patch_pcm,
        start_sec=start_sec, end_sec=end_sec,
        sr=sr, crossfade_ms=crossfade_ms,
    )

    if out_p.suffix.lower() == '.wav':
        _write_stereo_wav(stitched, out_p, sr=sr)
    else:
        with tempfile.TemporaryDirectory(prefix='cutcat_vpatch_') as td:
            tmp_wav = _write_stereo_wav(stitched, Path(td) / 'patched.wav', sr=sr)
            mux = subprocess.run([
                ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
                '-i', str(base_p), '-i', str(tmp_wav), '-map', '0:v?', '-map', '1:a:0',
                '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_p),
            ], capture_output=True, text=True, timeout=120)
            if mux.returncode != 0:
                raise RuntimeError(f'Dialogue patch mux failed: {mux.stderr[:220]}')

    return VoicePatchResult(
        output_path=out_p,
        matched_gain_db=gain_db,
        room_tone_level_db=room_db,
        patched_duration_sec=round(max(0.05, end_sec - start_sec), 3),
    )
