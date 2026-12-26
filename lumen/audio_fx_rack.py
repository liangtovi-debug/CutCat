"""Pro Audio DSP Rack: 5-Band Parametric EQ + De-Esser + Noise Gate + Reverb + Voice FX + VST3/AU Discovery."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


DEFAULT_EQ_FREQS = (80.0, 250.0, 1000.0, 4000.0, 10000.0)
REVERB_PRESETS = ('none', 'room', 'hall', 'plate', 'stadium')
VOICE_EFFECT_PRESETS = ('none', 'chipmunk', 'deep', 'robot', 'radio', 'telephone', 'cave')


@dataclass(frozen=True)
class AudioEqBand:
    freq_hz: float
    gain_db: float = 0.0
    q: float = 1.2


@dataclass
class AudioFxRack:
    """Per-clip Pro Audio DSP chain compiled into deterministic FFmpeg audio filters."""
    enabled: bool = False
    eq_bands: list[AudioEqBand] = field(default_factory=lambda: [AudioEqBand(f, 0.0, 1.2) for f in DEFAULT_EQ_FREQS])
    deesser_amount: float = 0.0
    noise_gate_db: float = -80.0
    reverb_preset: str = 'none'
    reverb_mix: float = 0.25
    voice_effect: str = 'none'
    pitch_semitones: float = field(default=0.0, kw_only=True)
    pan: float = field(default=0.0, kw_only=True)
    spatial_width: float = field(default=0.0, kw_only=True)

    def __post_init__(self):
        self.eq_bands = [
            b if isinstance(b, AudioEqBand) else AudioEqBand(**b)
            for b in self.eq_bands
        ]
        validate_audio_fx_rack(self)

    def is_default(self) -> bool:
        return (
            not self.enabled
            and all(abs(b.gain_db) < 1e-4 for b in self.eq_bands)
            and self.deesser_amount == 0.0
            and self.noise_gate_db <= -79.5
            and self.reverb_preset == 'none'
            and self.voice_effect == 'none'
            and abs(self.pitch_semitones) < 1e-4
            and abs(self.pan) < 1e-4
            and abs(self.spatial_width) < 1e-4
        )

    def to_dict(self) -> dict[str, Any]:
        validate_audio_fx_rack(self)
        data: dict[str, Any] = {
            'enabled': bool(self.enabled),
            'eq_bands': [asdict(b) for b in self.eq_bands],
            'deesser_amount': float(self.deesser_amount),
            'noise_gate_db': float(self.noise_gate_db),
            'reverb_preset': self.reverb_preset,
            'reverb_mix': float(self.reverb_mix),
            'voice_effect': self.voice_effect,
        }
        if abs(self.pitch_semitones) >= 1e-4:
            data['pitch_semitones'] = float(self.pitch_semitones)
        if abs(self.pan) >= 1e-4:
            data['pan'] = float(self.pan)
        if abs(self.spatial_width) >= 1e-4:
            data['spatial_width'] = float(self.spatial_width)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioFxRack:
        if not isinstance(data, dict):
            raise ValueError('Invalid audio FX rack')
        return cls(**data)


def validate_audio_fx_rack(rack: AudioFxRack) -> None:
    if not isinstance(rack, AudioFxRack):
        raise ValueError('Invalid audio FX rack')
    if type(rack.enabled) is not bool:
        raise ValueError('Audio FX rack enabled must be boolean')
    if not isinstance(rack.eq_bands, list) or not 1 <= len(rack.eq_bands) <= 8:
        raise ValueError('Audio FX rack requires 1..8 parametric EQ bands')
    for b in rack.eq_bands:
        if not (20.0 <= float(b.freq_hz) <= 20000.0 and -18.0 <= float(b.gain_db) <= 18.0 and 0.3 <= float(b.q) <= 10.0):
            raise ValueError('Parametric EQ band parameters out of range')
    if not 0.0 <= float(rack.deesser_amount) <= 1.0:
        raise ValueError('De-esser amount must be in 0..1')
    if not -80.0 <= float(rack.noise_gate_db) <= 0.0:
        raise ValueError('Noise gate threshold must be in -80..0 dB')
    if rack.reverb_preset not in REVERB_PRESETS:
        raise ValueError('Unsupported reverb preset')
    if not 0.0 <= float(rack.reverb_mix) <= 1.0:
        raise ValueError('Reverb mix must be in 0..1')
    if rack.voice_effect not in VOICE_EFFECT_PRESETS:
        raise ValueError('Unsupported voice effect preset')
    if not math.isfinite(rack.pitch_semitones) or not -12.0 <= float(rack.pitch_semitones) <= 12.0:
        raise ValueError('Audio pitch shift must be in -12..+12 semitones')
    if not math.isfinite(rack.pan) or not -1.0 <= float(rack.pan) <= 1.0:
        raise ValueError('Audio stereo pan must be in -1..+1')
    if not math.isfinite(rack.spatial_width) or not 0.0 <= float(rack.spatial_width) <= 1.0:
        raise ValueError('Spatial 3D stereo width must be in 0..1')


def compile_audio_fx_rack(rack: AudioFxRack | None) -> list[str]:
    """Compile an active AudioFxRack into ordered FFmpeg audio filter expressions."""
    if rack is None or not rack.enabled:
        return []
    validate_audio_fx_rack(rack)
    filters: list[str] = []

    # 1) Noise Gate (suppress background room floor below threshold)
    if rack.noise_gate_db > -79.0:
        lin_thr = max(0.0001, min(1.0, 10.0 ** (rack.noise_gate_db / 20.0)))
        filters.append(f'agate=threshold={lin_thr:.6f}:ratio=4:attack=12:release=180')

    # 2) 5-Band Parametric EQ
    for b in rack.eq_bands:
        if abs(b.gain_db) >= 0.05:
            filters.append(f'equalizer=f={b.freq_hz:.1f}:t=q:w={b.q:.2f}:g={b.gain_db:.2f}')

    # 3) De-Esser (targeted 6.2 kHz–8.5 kHz sibilance attenuation)
    if rack.deesser_amount > 0.01:
        cut_db = -9.0 * float(rack.deesser_amount)
        filters.append(f'equalizer=f=6800:t=q:w=2.2:g={cut_db:.2f}')
        filters.append(f'equalizer=f=8400:t=q:w=2.6:g={cut_db * 0.65:.2f}')

    # 4) Voice Changer Effects
    ve = rack.voice_effect
    if ve == 'chipmunk':
        filters.extend(['asetrate=48000*1.38', 'aresample=48000', 'atempo=0.7246'])
    elif ve == 'deep':
        filters.extend(['asetrate=48000*0.76', 'aresample=48000', 'atempo=1.3158'])
    elif ve == 'robot':
        filters.append('flanger=delay=4:depth=3:regen=60:width=85:speed=2.5')
    elif ve == 'radio':
        filters.extend(['highpass=f=420', 'lowpass=f=3200', 'acrusher=bits=10:mode=log:aa=1'])
    elif ve == 'telephone':
        filters.extend(['highpass=f=340', 'lowpass=f=2800', 'compand=attacks=0.01:decays=0.1:points=-80/-80|-30/-18|0/-6'])
    elif ve == 'cave':
        filters.append('aecho=0.8:0.88:90|180:0.45|0.3')

    # 5) Algorithmic Reverb Presets
    rp = rack.reverb_preset
    mix = float(np.clip(rack.reverb_mix, 0.05, 0.9))
    if rp == 'room':
        filters.append(f'aecho=0.9:0.85:28|56:{mix * 0.35:.2f}|{mix * 0.22:.2f}')
    elif rp == 'hall':
        filters.append(f'aecho=0.85:0.88:65|135|210:{mix * 0.45:.2f}|{mix * 0.30:.2f}|{mix * 0.18:.2f}')
    elif rp == 'plate':
        filters.append(f'aecho=0.88:0.9:42|95:{mix * 0.48:.2f}|{mix * 0.28:.2f}')
    elif rp == 'stadium':
        filters.append(f'aecho=0.82:0.9:110|240|390:{mix * 0.50:.2f}|{mix * 0.35:.2f}|{mix * 0.20:.2f}')

    # 6) Duration-preserving Semitone Pitch Shift
    if abs(float(rack.pitch_semitones)) >= 0.05:
        ratio = 2.0 ** (float(rack.pitch_semitones) / 12.0)
        new_sr = max(12000, min(192000, int(round(48000.0 * ratio))))
        inv = 48000.0 / float(new_sr)
        filters.append(f'asetrate={new_sr}')
        filters.append('aresample=48000')
        rem = inv
        while rem > 2.0:
            filters.append('atempo=2.0')
            rem /= 2.0
        while rem < 0.5:
            filters.append('atempo=0.5')
            rem /= 0.5
        filters.append(f'atempo={rem:.6f}')

    # 7) Constant-Power Stereo Pan (-1.0 Left .. +1.0 Right)
    if abs(float(rack.pan)) >= 0.01:
        p = max(-1.0, min(1.0, float(rack.pan)))
        angle = (p + 1.0) * (math.pi * 0.25)
        filters.append(f'pan=stereo|c0={math.cos(angle):.4f}*c0|c1={math.sin(angle):.4f}*c1')

    # 8) 3D Spatial Stereo Widening (Mid/Side enhancement + spatial soundstage)
    if float(rack.spatial_width) >= 0.02:
        sw = max(0.0, min(1.0, float(rack.spatial_width)))
        slev = 1.0 + 1.5 * sw
        extra = 1.0 + 0.65 * sw
        filters.append(f'stereotools=mlev=1:slev={slev:.3f}:sbal=0')
        filters.append(f'extrastereo=m={extra:.3f}:c=0')

    return filters


def compute_audio_fft_spectrum(
    media_path: str | Path,
    *,
    time_sec: float = 0.0,
    duration_sec: float = 2.0,
    bins: int = 48,
) -> tuple[list[float], list[float]]:
    """Compute log-spaced FFT magnitude spectrum (20 Hz–20 kHz, dBFS) for visual EQ overlay."""
    freqs = np.geomspace(25.0, 18000.0, max(16, int(bins)))
    src = Path(media_path).expanduser()
    if not src.is_file() or not ffmpeg_available():
        return freqs.tolist(), [-60.0] * len(freqs)
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-ss', f'{max(0.0, float(time_sec)):.3f}', '-t', f'{max(0.2, min(4.0, float(duration_sec))):.3f}',
        '-i', str(src), '-vn', '-ac', '1', '-ar', '48000', '-f', 'f32le', 'pipe:1',
    ]
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=4.0, creationflags=creationflags)
        if proc.returncode != 0 or len(proc.stdout) < 4096:
            return freqs.tolist(), [-60.0] * len(freqs)
        samples = np.frombuffer(proc.stdout, dtype=np.float32)
        n_fft = 4096
        hop = 2048
        win = np.hanning(n_fft).astype(np.float32)
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        count = 0
        for start in range(0, max(1, len(samples) - n_fft + 1), hop):
            seg = samples[start:start + n_fft]
            if len(seg) < n_fft:
                break
            mag = np.abs(np.fft.rfft(seg * win)) / (n_fft * 0.5)
            acc += mag
            count += 1
        if count == 0:
            return freqs.tolist(), [-60.0] * len(freqs)
        avg_mag = acc / count
        fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / 48000.0)
        db_vals = []
        for lo, hi in zip(freqs * 0.88, freqs * 1.12):
            mask = (fft_freqs >= lo) & (fft_freqs <= hi)
            val = float(np.max(avg_mag[mask])) if np.any(mask) else 1e-6
            db = max(-60.0, min(0.0, 20.0 * math.log10(max(val, 1e-6))))
            db_vals.append(db)
        return freqs.tolist(), db_vals
    except Exception:
        return freqs.tolist(), [-60.0] * len(freqs)


@dataclass(frozen=True)
class ExternalAudioPlugin:
    name: str
    fmt: str
    path: str


def discover_external_audio_plugins() -> list[ExternalAudioPlugin]:
    """Read-only discovery of installed system VST3 / CLAP / AU audio plugins (never loads untrusted binaries)."""
    roots: list[tuple[str, Path]] = []
    if sys.platform == 'win32':
        common = Path(os.environ.get('COMMONPROGRAMFILES', r'C:\Program Files\Common Files'))
        roots.extend([
            ('VST3', common / 'VST3'),
            ('CLAP', common / 'CLAP'),
            ('VST3', Path.home() / 'AppData/Local/Programs/Common/VST3'),
        ])
    elif sys.platform == 'darwin':
        roots.extend([
            ('VST3', Path('/Library/Audio/Plug-Ins/VST3')),
            ('AU', Path('/Library/Audio/Plug-Ins/Components')),
            ('CLAP', Path('/Library/Audio/Plug-Ins/CLAP')),
            ('VST3', Path.home() / 'Library/Audio/Plug-Ins/VST3'),
        ])
    else:
        roots.extend([
            ('VST3', Path('/usr/lib/vst3')),
            ('VST3', Path.home() / '.vst3'),
            ('CLAP', Path.home() / '.clap'),
        ])
    found: list[ExternalAudioPlugin] = []
    seen: set[str] = set()
    ext_map = {'VST3': '.vst3', 'CLAP': '.clap', 'AU': '.component'}
    for fmt, root in roots:
        if not root.is_dir():
            continue
        suffix = ext_map[fmt]
        try:
            for item in sorted(root.iterdir()):
                if item.suffix.lower() == suffix and str(item) not in seen:
                    seen.add(str(item))
                    found.append(ExternalAudioPlugin(name=item.stem, fmt=fmt, path=str(item)))
        except OSError:
            continue
    return found
