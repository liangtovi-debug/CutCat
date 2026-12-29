"""Pro Parametric Formant Voice Changer, Musical Scale Auto-Tune, Harmonic Exciter & DJ Vinyl Scratch.

100% clean-room pure-NumPy speech & music DSP:
- Cepstral vocal-tract spectral-envelope separation allows independent Pitch (semitones)
  and Formant (vocal-tract size) shifting without cartoonish speed-up artifacts.
- Autocorrelation F0 tracker + 12-TET Major / Minor / Pentatonic scale snapping for
  natural vocal tuning or hard-tuned electro vocals.
- High-frequency Harmonic Exciter (crispness), Robot Ring-Modulator, DJ Turntable
  Vinyl Scratch modulation, and Lookahead Peak Limiter (-1.0 dBFS ceiling).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
import wave

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


SCALE_KEYS: tuple[str, ...] = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    'major': (0, 2, 4, 5, 7, 9, 11),
    'minor': (0, 2, 3, 5, 7, 8, 10),
    'pentatonic': (0, 2, 4, 7, 9),
}

# (key, label, pitch_st, formant_st, crispness, autotune, metallic, scratch)
VOICE_FORMANT_PRESETS: tuple[tuple[str, str, float, float, float, float, float, float], ...] = (
    ('studio_polish', 'Studio Vocal Exciter & Limiter', 0.0, 0.0, 0.55, 0.0, 0.0, 0.0),
    ('male_to_female', 'Male -> Female (Natural Formant)', 5.5, 2.8, 0.45, 0.0, 0.0, 0.0),
    ('female_to_male', 'Female -> Male (Deep Formant)', -5.0, -2.6, 0.20, 0.0, 0.0, 0.0),
    ('deep_baritone', 'Deep Radio Baritone Narrator', -3.5, -2.0, 0.35, 0.0, 0.0, 0.0),
    ('bright_anime', 'Bright Anime / Youth Voice', 3.5, 3.2, 0.70, 0.0, 0.0, 0.0),
    ('warm_podcast', 'Warm Broadcast Host', -1.0, -0.8, 0.40, 0.0, 0.0, 0.0),
    ('hard_autotune', 'Electro Hard Auto-Tune (C Major)', 0.0, 0.5, 0.50, 0.92, 0.0, 0.0),
    ('soft_pitch_fix', 'Natural Vocal Pitch Correction', 0.0, 0.0, 0.30, 0.45, 0.0, 0.0),
    ('monster_bass', 'Cinema Monster Bass', -8.0, -4.5, 0.15, 0.0, 0.12, 0.0),
    ('chipmunk_comedy', 'Comedy High-Pitch Character', 8.5, 4.5, 0.65, 0.0, 0.0, 0.0),
    ('robot_vocoder', 'Sci-Fi Robot Cyborg', -1.5, -1.0, 0.45, 0.60, 0.75, 0.0),
    ('dj_vinyl_scratch', 'DJ Turntable Scratch Break', 0.0, 0.0, 0.30, 0.0, 0.0, 0.80),
)

VOICE_PRESETS_BY_KEY = {p[0]: p for p in VOICE_FORMANT_PRESETS}


@dataclass(frozen=True)
class VocalFormantConfig:
    pitch_semitones: float = 0.0         # -12.0 .. +12.0
    formant_semitones: float = 0.0       # -6.0 .. +6.0
    crispness: float = 0.0               # 0.0 .. 1.0 harmonic exciter
    autotune_strength: float = 0.0       # 0.0 .. 1.0 scale snap strength
    scale_key: str = 'C'
    scale_mode: str = 'major'            # 'major' | 'minor' | 'pentatonic'
    metallic_mod: float = 0.0            # 0.0 .. 1.0 robot ring modulation
    vinyl_scratch: float = 0.0           # 0.0 .. 1.0 DJ scratch burst
    limiter_ceiling_db: float = -1.0     # -6.0 .. 0.0 dBFS

    @classmethod
    def from_preset(cls, preset_key: str) -> 'VocalFormantConfig':
        p = VOICE_PRESETS_BY_KEY.get(preset_key)
        if p is None:
            return cls()
        return cls(
            pitch_semitones=p[2],
            formant_semitones=p[3],
            crispness=p[4],
            autotune_strength=p[5],
            metallic_mod=p[6],
            vinyl_scratch=p[7],
        )


def estimate_f0_autocorr(mono_frame: np.ndarray, sample_rate: int, fmin: float = 75.0, fmax: float = 520.0) -> float:
    """Fast autocorrelation fundamental pitch estimator returning Hz (or 0.0 if unvoiced)."""
    x = mono_frame.astype(np.float64)
    x = x - np.mean(x)
    energy = float(np.dot(x, x))
    if energy < 1e-6:
        return 0.0
    n = x.size
    fft_n = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=fft_n)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_n)[:n]
    ac = ac / max(ac[0], 1e-12)

    lag_min = max(2, int(sample_rate / fmax))
    lag_max = min(n - 2, int(sample_rate / fmin))
    if lag_max <= lag_min:
        return 0.0
    seg = ac[lag_min:lag_max]
    best_rel = int(np.argmax(seg))
    peak = float(seg[best_rel])
    if peak < 0.35:
        return 0.0
    lag = lag_min + best_rel
    # Parabolic peak refinement
    if 0 < lag < n - 1:
        y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            lag = lag + 0.5 * (y0 - y2) / denom
    return float(sample_rate / max(1.0, lag))


def snap_frequency_to_scale(freq_hz: float, scale_key: str = 'C', scale_mode: str = 'major') -> float:
    """Quantize a detected vocal frequency (Hz) onto the nearest 12-TET note in the chosen musical scale."""
    if freq_hz <= 20.0:
        return freq_hz
    midi = 69.0 + 12.0 * math.log2(freq_hz / 440.0)
    root = SCALE_KEYS.index(scale_key) if scale_key in SCALE_KEYS else 0
    intervals = SCALE_INTERVALS.get(scale_mode, SCALE_INTERVALS['major'])

    # Find nearest allowed pitch class across neighboring octaves
    base_oct = int(math.floor(midi / 12.0))
    best_midi = midi
    best_err = 1e9
    for oct_i in (base_oct - 1, base_oct, base_oct + 1):
        for iv in intervals:
            cand = oct_i * 12 + root + iv
            err = abs(cand - midi)
            if err < best_err:
                best_err = err
                best_midi = float(cand)
    return 440.0 * (2.0 ** ((best_midi - 69.0) / 12.0))


def _cepstral_envelope(mag: np.ndarray, lifter_order: int = 36) -> np.ndarray:
    """Extract smooth vocal-tract spectral envelope from one-sided magnitude spectrum via real cepstrum."""
    log_mag = np.log(np.maximum(mag, 1e-6))
    ceps = np.fft.irfft(log_mag, axis=0)
    n = ceps.shape[0]
    win = np.zeros(n, dtype=np.float64)
    lo = min(lifter_order, n // 2)
    win[0] = 1.0
    win[1:lo] = 2.0
    if lo < n:
        win[lo] = 1.0
    env_log = np.fft.rfft(ceps * win[:, None], axis=0).real[:mag.shape[0]]
    return np.exp(np.clip(env_log, -14.0, 14.0))


def _resample_spectrum_axis(arr: np.ndarray, ratio: float) -> np.ndarray:
    """Warp one-sided spectrum along frequency bin axis by ``ratio`` (>1 shifts upward)."""
    n_bins = arr.shape[0]
    if abs(ratio - 1.0) < 1e-4:
        return arr
    dst_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = dst_idx / max(0.25, float(ratio))
    out = np.zeros_like(arr)
    valid = src_idx < (n_bins - 1)
    si = src_idx[valid]
    i0 = np.floor(si).astype(np.int64)
    frac = (si - i0)[:, None]
    out[valid] = arr[i0] * (1.0 - frac) + arr[i0 + 1] * frac
    return out


def apply_vinyl_scratch_pcm(stereo_f32: np.ndarray, sample_rate: int, strength: float = 0.75) -> np.ndarray:
    """Apply DJ turntable back-and-forth scratch modulation around the clip's midpoint."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-3 or stereo_f32.shape[0] < 2048:
        return stereo_f32
    out = stereo_f32.copy()
    n = out.shape[0]
    # Scratch a ~0.45s window centered at 50% of clip
    win_n = min(n - 16, int(round(sample_rate * 0.45)))
    start = max(0, (n - win_n) // 2)
    t = np.linspace(0.0, 1.0, win_n, dtype=np.float64)
    # 3 quick rhythmic turntable pulls back & forward
    osc = np.sin(2.0 * np.pi * 3.0 * t) * (win_n * 0.16 * s)
    idx = np.clip(start + np.arange(win_n, dtype=np.float64) + osc, 0.0, float(n - 1))
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(n - 1, i0 + 1)
    frac = (idx - i0).astype(np.float32)[:, None]
    scratched = stereo_f32[i0] * (1.0 - frac) + stereo_f32[i1] * frac
    # Smooth crossfade edges so there is no click
    fade = np.minimum(np.minimum(np.arange(win_n), np.arange(win_n)[::-1]) / max(1.0, win_n * 0.08), 1.0).astype(np.float32)[:, None]
    out[start:start + win_n] = out[start:start + win_n] * (1.0 - fade) + scratched * fade
    return out


def apply_harmonic_exciter_and_limiter(
    stereo_f32: np.ndarray,
    sample_rate: int,
    *,
    crispness: float = 0.0,
    ceiling_db: float = -1.0,
) -> np.ndarray:
    """High-frequency harmonic exciter (presence sparkle) + smooth lookahead soft limiter."""
    x = np.asarray(stereo_f32, dtype=np.float32).copy()
    if crispness > 1e-3 and x.shape[0] > 8:
        # 1-pole high-pass difference accentuates air & consonant clarity above ~3 kHz
        hp = np.empty_like(x)
        hp[0] = 0.0
        hp[1:] = x[1:] - np.float32(0.82) * x[:-1]
        harm = np.tanh(hp * np.float32(2.4)) * np.float32(0.28 * np.clip(crispness, 0.0, 1.0))
        x = x + harm

    # Smooth lookahead peak limiter
    ceil_lin = float(10.0 ** (np.clip(ceiling_db, -6.0, 0.0) / 20.0))
    peak_env = np.max(np.abs(x), axis=1)
    win_n = max(16, int(round(sample_rate * 0.005)))
    # Fast sliding max via stride/conv approximation
    kernel = np.ones(win_n, dtype=np.float32) / float(win_n)
    smooth_env = np.maximum(peak_env, np.convolve(peak_env, kernel, mode='same'))
    gain = np.where(smooth_env > ceil_lin, ceil_lin / np.maximum(smooth_env, 1e-6), np.float32(1.0))
    return np.clip(x * gain[:, None], -ceil_lin, ceil_lin).astype(np.float32)


def process_vocal_formant_pcm(
    stereo_f32: np.ndarray,
    sample_rate: int,
    cfg: VocalFormantConfig,
) -> np.ndarray:
    """Process stereo float32 PCM through Formant/Pitch Shifter, Auto-Tune, Exciter, Ring-Mod & DJ Scratch."""
    arr = np.asarray(stereo_f32, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    n_in, ch = arr.shape
    sr = max(8000, int(sample_rate))

    need_stft = (
        abs(cfg.pitch_semitones) > 0.02
        or abs(cfg.formant_semitones) > 0.02
        or cfg.autotune_strength > 0.02
    )
    out = arr.copy()

    if need_stft and n_in >= 1024:
        n_fft = 1024
        hop = 256
        win = np.hanning(n_fft).astype(np.float32)
        win_sq = win * win
        padded = np.pad(arr, ((0, n_fft), (0, 0)), mode='constant')
        buf = np.zeros((n_in + n_fft, ch), dtype=np.float32)
        norm = np.zeros(n_in + n_fft, dtype=np.float32)

        base_pitch_ratio = 2.0 ** (float(np.clip(cfg.pitch_semitones, -12.0, 12.0)) / 12.0)
        formant_ratio = 2.0 ** (float(np.clip(cfg.formant_semitones, -6.0, 6.0)) / 12.0)
        at_str = float(np.clip(cfg.autotune_strength, 0.0, 1.0))

        prev_phase = np.zeros((n_fft // 2 + 1, ch), dtype=np.float64)
        phase_acc = np.zeros((n_fft // 2 + 1, ch), dtype=np.float64)
        omega = 2.0 * np.pi * np.arange(n_fft // 2 + 1, dtype=np.float64) / float(n_fft)
        first = True

        for pos in range(0, n_in, hop):
            frame = padded[pos:pos + n_fft] * win[:, None]
            spec = np.fft.rfft(frame, axis=0)
            mag = np.abs(spec)
            phase = np.angle(spec)

            # Determine per-frame pitch ratio (base pitch * optional musical auto-tune snap)
            cur_pitch_ratio = base_pitch_ratio
            if at_str > 0.02:
                mono = np.mean(frame, axis=1)
                f0 = estimate_f0_autocorr(mono, sr)
                if f0 > 40.0:
                    target_f0 = snap_frequency_to_scale(f0 * base_pitch_ratio, cfg.scale_key, cfg.scale_mode)
                    snap_ratio = target_f0 / max(1.0, f0)
                    # Interpolate in log-pitch space by autotune_strength
                    cur_pitch_ratio = base_pitch_ratio * ((snap_ratio / max(1e-4, base_pitch_ratio)) ** at_str)

            # Decouple vocal-tract envelope from fine harmonic excitation via real cepstrum
            env = _cepstral_envelope(mag, lifter_order=36)
            exc = mag / np.maximum(env, 1e-6)
            warped_exc = _resample_spectrum_axis(exc, cur_pitch_ratio)
            warped_env = _resample_spectrum_axis(env, formant_ratio)
            new_mag = warped_exc * warped_env

            if first:
                phase_acc = phase.copy()
                first = False
            else:
                dp = phase - prev_phase - omega[:, None] * hop
                dp = dp - 2.0 * np.pi * np.round(dp / (2.0 * np.pi))
                inst_freq = omega[:, None] + dp / float(hop)
                phase_acc = phase_acc + inst_freq * float(hop) * cur_pitch_ratio
            prev_phase = phase

            synth = np.fft.irfft(new_mag * np.exp(1j * phase_acc), n=n_fft, axis=0).real.astype(np.float32)
            buf[pos:pos + n_fft] += synth * win[:, None]
            norm[pos:pos + n_fft] += win_sq

        out = buf[:n_in] / np.maximum(norm[:n_in], 1e-4)[:, None]

    # Optional Sci-Fi Robot Ring Modulator
    if cfg.metallic_mod > 1e-3:
        m = float(np.clip(cfg.metallic_mod, 0.0, 1.0))
        t = np.arange(n_in, dtype=np.float32) / float(sr)
        carrier = np.sin(2.0 * np.pi * np.float32(110.0) * t)[:, None]
        out = out * (1.0 - m * 0.65) + (out * carrier) * (m * 0.85)

    # Optional DJ Turntable Vinyl Scratch burst
    if cfg.vinyl_scratch > 1e-3:
        out = apply_vinyl_scratch_pcm(out, sr, cfg.vinyl_scratch)

    # Harmonic Exciter + Lookahead True-Peak Limiter
    out = apply_harmonic_exciter_and_limiter(out, sr, crispness=cfg.crispness, ceiling_db=cfg.limiter_ceiling_db)
    return out


def render_vocal_formant_fx(
    source_media: str | Path,
    output_path: str | Path,
    cfg: VocalFormantConfig,
) -> Path:
    """Apply Formant Voice Changer / Auto-Tune / Exciter / DJ Scratch to WAV or MP4 (video stream-copied)."""
    src = Path(source_media).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    dec = subprocess.run([
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-i', str(src), '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', 'pipe:1',
    ], capture_output=True, timeout=180)
    if dec.returncode != 0 or len(dec.stdout) < 1024:
        raise RuntimeError('Source media has no decodable audio stream for Vocal Formant FX')
    aud_in = np.frombuffer(dec.stdout, dtype=np.float32).reshape(-1, 2)
    aud_out = process_vocal_formant_pcm(aud_in, 48000, cfg)

    i16 = np.clip(np.rint(aud_out * 32767.0), -32768, 32767).astype('<i2')
    if out.suffix.lower() == '.wav':
        with wave.open(str(out), 'wb') as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(i16.tobytes())
        return out

    with tempfile.TemporaryDirectory(prefix='cutcat_vocalfx_') as td:
        tmp_wav = Path(td) / 'processed.wav'
        with wave.open(str(tmp_wav), 'wb') as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(i16.tobytes())
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-i', str(tmp_wav), '-map', '0:v:0?', '-map', '1:a:0',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out),
        ], capture_output=True, text=True, timeout=180)
        if mux.returncode != 0:
            raise RuntimeError(f'Vocal Formant FX mux failed: {mux.stderr[:220]}')
    return out
