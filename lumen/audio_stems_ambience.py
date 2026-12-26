"""Offline Vocal/Accompaniment Stem Splitter & Procedural Foley / Ambience Room-Tone Generator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


AMBIENCE_PRESETS: tuple[tuple[str, str], ...] = (
    ('rain_window', 'Gentle Rain on Window'),
    ('vinyl_crackle', 'Warm Vinyl Crackle & Lo-Fi Dust'),
    ('ocean_surf', 'Ocean Surf & Coastal Wind'),
    ('room_tone', 'Clean Studio Broadcast Room Tone'),
    ('night_crickets', 'Night Forest Breeze & Crickets'),
)


@dataclass(frozen=True)
class StemSplitResult:
    instrumental_wav: Path
    vocals_wav: Path


def split_vocal_instrumental_offline(
    source_media: str | Path,
    output_dir: str | Path,
    *,
    stem_name: str = 'track',
) -> StemSplitResult:
    """Offline Mid/Side spectral separation producing Karaoke Instrumental WAV & Isolated Center Vocal WAV."""
    src = Path(source_media).expanduser()
    if not src.is_file():
        raise ValueError('Source audio/video file not found.')
    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    clean = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in (stem_name or src.stem))

    inst_wav = out_root / f'{clean}_instrumental.wav'
    vox_wav = out_root / f'{clean}_vocals.wav'

    # 1) Karaoke / Instrumental: attenuate center-panned vocal band (240 Hz..4.2 kHz) via stereotools + side retention
    inst_cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', '-i', str(src), '-vn',
        '-af', 'aformat=channel_layouts=stereo,stereotools=mlev=0.18:slev=1.25:mode=ms>lr,equalizer=f=1400:t=q:w=0.9:g=-7,alimiter=limit=0.95:level=disabled',
        '-c:a', 'pcm_s24le', '-ar', '48000', str(inst_wav),
    ]
    r1 = subprocess.run(inst_cmd, capture_output=True, text=True, timeout=180)
    if r1.returncode != 0 or not inst_wav.is_file():
        raise RuntimeError(f'Instrumental stem split failed: {r1.stderr[:220]}')

    # 2) Isolated Center Vocals: extract mono Mid channel + vocal formant bandpass (180 Hz..6.5 kHz) + gentle presence
    vox_cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', '-i', str(src), '-vn',
        '-af', 'aformat=channel_layouts=stereo,stereotools=mlev=1.15:slev=0.12:mode=ms>lr,highpass=f=180,lowpass=f=6800,equalizer=f=2800:t=q:w=1.2:g=3.0,alimiter=limit=0.95:level=disabled',
        '-c:a', 'pcm_s24le', '-ar', '48000', str(vox_wav),
    ]
    r2 = subprocess.run(vox_cmd, capture_output=True, text=True, timeout=180)
    if r2.returncode != 0 or not vox_wav.is_file():
        raise RuntimeError(f'Vocal stem split failed: {r2.stderr[:220]}')

    return StemSplitResult(instrumental_wav=inst_wav, vocals_wav=vox_wav)


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """Fast spectral 1/f pink noise synthesis via rFFT shaping."""
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = 1.0 / np.maximum(np.sqrt(np.maximum(freqs, 1e-4)), 1e-3)
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    peak = float(np.max(np.abs(pink))) or 1.0
    return pink / peak


def generate_ambience_bed_wav(
    preset_key: str,
    output_wav: str | Path,
    *,
    duration_sec: float = 10.0,
    level_db: float = -18.0,
    seed: int = 42,
) -> Path:
    """Synthesize a clean 48 kHz 16-bit stereo procedural ambience / foley / room-tone WAV bed offline."""
    sr = 48000
    dur = max(1.0, min(180.0, float(duration_sec)))
    n = int(round(sr * dur))
    rng = np.random.default_rng(int(seed))
    t = np.arange(n, dtype=np.float32) / float(sr)

    l = _pink_noise(rng, n)
    r = _pink_noise(rng, n)

    if preset_key == 'rain_window':
        # Soft steady rain bed + randomized stereo raindrop ticks
        env = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.14 * t)
        l = l * env * 0.45
        r = r * env * 0.45
        drops = rng.integers(0, n - 400, size=max(8, int(dur * 18)))
        k = np.exp(-np.arange(320, dtype=np.float32) / 55.0) * np.sin(np.arange(320, dtype=np.float32) * 0.28)
        for idx, pos in enumerate(drops):
            amp = float(rng.uniform(0.10, 0.32))
            if idx % 2 == 0:
                l[pos:pos + 320] += k * amp
                r[pos:pos + 320] += k * (amp * 0.4)
            else:
                r[pos:pos + 320] += k * amp
                l[pos:pos + 320] += k * (amp * 0.4)
    elif preset_key == 'vinyl_crackle':
        # Subtle warm analog hiss + crisp lo-fi vinyl dust ticks
        l = l * 0.12 + 0.03 * np.sin(2.0 * np.pi * 55.0 * t)
        r = r * 0.12 + 0.03 * np.sin(2.0 * np.pi * 55.0 * t + 0.3)
        clicks = rng.integers(0, n - 64, size=max(10, int(dur * 24)))
        for pos in clicks:
            amp = float(rng.uniform(0.18, 0.65)) * (1.0 if rng.random() > 0.5 else -1.0)
            decay = np.exp(-np.arange(48, dtype=np.float32) / 6.0)
            l[pos:pos + 48] += decay * amp
            r[pos:pos + 48] += decay * (amp * float(rng.uniform(0.5, 1.0)))
    elif preset_key == 'ocean_surf':
        # Slow rolling coastal wave swell with left-right stereo sweep
        swell_l = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.11 * t)) ** 1.8
        swell_r = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.11 * t - 0.45)) ** 1.8
        # Low-pass via moving average for warm surf rumble
        kern = np.ones(16, dtype=np.float32) / 16.0
        l = np.convolve(l, kern, mode='same') * swell_l * 1.4
        r = np.convolve(r, kern, mode='same') * swell_r * 1.4
    elif preset_key == 'night_crickets':
        # Gentle breeze + pulsing 4.2 kHz stereo night cricket chirps
        breeze = 0.18 * l
        chirp_env = (np.sin(2.0 * np.pi * 1.8 * t) > 0.45).astype(np.float32) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 38.0 * t))
        carrier = np.sin(2.0 * np.pi * 4250.0 * t)
        l = breeze + 0.22 * chirp_env * carrier
        r = 0.18 * r + 0.16 * np.roll(chirp_env, 12000) * np.sin(2.0 * np.pi * 4380.0 * t)
    else:
        # Clean studio broadcast room tone (low-level warm brown/pink noise floor)
        kern = np.ones(12, dtype=np.float32) / 12.0
        l = np.convolve(l, kern, mode='same') * 0.5
        r = np.convolve(r, kern, mode='same') * 0.5

    # Smooth 0.15s fade-in/out so bed loops or splices click-free
    fade_n = min(n // 4, int(sr * 0.15))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        l[:fade_n] *= ramp; r[:fade_n] *= ramp
        l[-fade_n:] *= ramp[::-1]; r[-fade_n:] *= ramp[::-1]

    gain = float(10.0 ** (max(-48.0, min(-1.0, float(level_db))) / 20.0))
    peak = max(float(np.max(np.abs(l))), float(np.max(np.abs(r))), 1e-5)
    l = np.clip((l / peak) * gain, -0.99, 0.99)
    r = np.clip((r / peak) * gain, -0.99, 0.99)

    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.round(l * 32767.0).astype(np.int16)
    inter[1::2] = np.round(r * 32767.0).astype(np.int16)

    out = Path(output_wav).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())
    return out
