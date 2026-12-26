"""Broadcast Audio Repair & Mastering Bus: De-Hum (50/60Hz), De-Click, De-Reverb, Phase/Mono, Multiband Comp, Limiter & EBU R128."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import media_process as subprocess
from .media import ffmpeg_binary


LOUDNESS_TARGETS: tuple[tuple[float, str], ...] = (
    (0.0, 'Off (Preserve Dynamic Loudness)'),
    (-14.0, '-14 LUFS · Streaming & Online Video Standard'),
    (-16.0, '-16 LUFS · Podcast & Mobile Dialogue'),
    (-23.0, '-23 LUFS · EBU R128 Broadcast TV'),
    (-24.0, '-24 LUFS · ATSC A/85 Cinema & Broadcast'),
)

PHASE_MODES: tuple[tuple[str, str], ...] = (
    ('none', 'Normal Stereo Phase'),
    ('left', 'Invert Left Channel Polarity'),
    ('right', 'Invert Right Channel Polarity'),
    ('both', 'Invert Both Channels (180°)'),
)


@dataclass(frozen=True)
class AudioRepairMasterSpec:
    dehum_hz: int = 0                 # 0 (off) | 50 | 60
    dehum_strength: float = 0.7       # 0..1 notch attenuation
    declick: bool = False             # FFmpeg adeclick impulse repair
    dereverb_amount: float = 0.0      # 0..1 room-tail tightening
    phase_invert: str = 'none'        # 'none' | 'left' | 'right' | 'both'
    mono_sum: bool = False            # collapse stereo to mono compatibility bus
    multiband_comp: bool = False      # 3-band broadcast multiband compression
    limiter_ceiling_db: float = -1.0  # -6.0 .. -0.1 dBTP brickwall ceiling
    enable_limiter: bool = False
    target_lufs: float = 0.0          # 0 (off) or -24..-10 LUFS


def compile_audio_repair_master_filters(spec: AudioRepairMasterSpec) -> list[str]:
    """Compile broadcast audio repair & mastering bus into ordered FFmpeg audio filters."""
    filters: list[str] = []

    # 1) Mains De-Hum (fundamental 50/60 Hz + harmonics 2x, 3x, 4x)
    if spec.dehum_hz in (50, 60) and float(spec.dehum_strength) > 0.05:
        cut = -18.0 * max(0.1, min(1.0, float(spec.dehum_strength)))
        for mult, scale in ((1, 1.0), (2, 0.78), (3, 0.55), (4, 0.35)):
            freq = spec.dehum_hz * mult
            filters.append(f'equalizer=f={freq}:t=q:w=12:g={cut * scale:.2f}')

    # 2) De-Click / Impulse Pop Repair
    if spec.declick:
        filters.append('adeclick=window=55:overlap=75:threshold=2.0')

    # 3) De-Reverb / Room Tail Tightener
    dr = max(0.0, min(1.0, float(spec.dereverb_amount)))
    if dr >= 0.05:
        filters.append('highpass=f=85')
        thr = 0.008 + 0.045 * dr
        ratio = 2.0 + 3.0 * dr
        filters.append(f'agate=threshold={thr:.4f}:ratio={ratio:.2f}:attack=6:release=95:knee=3')
        filters.append(f'equalizer=f=320:t=q:w=1.4:g={-3.5 * dr:.2f}')

    # 4) Polarity / Phase Invert & Mono Compatibility Sum (normalize layout to stereo first so mono/5.1 sources never fail)
    if spec.phase_invert in ('left', 'right', 'both') or spec.mono_sum:
        filters.append('aformat=channel_layouts=stereo')
    if spec.phase_invert == 'left':
        filters.append('aeval=-val(0)|val(1):c=stereo')
    elif spec.phase_invert == 'right':
        filters.append('aeval=val(0)|-val(1):c=stereo')
    elif spec.phase_invert == 'both':
        filters.append('aeval=-val(0)|-val(1):c=stereo')

    if spec.mono_sum:
        filters.append('pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1')

    # 5) 3-Band Multiband Broadcast Compressor
    if spec.multiband_comp:
        filters.append(
            "mcompand=args='0.005,0.1 6 -47/-40,-34/-34,-17/-22,0/-8 200 | "
            "0.003,0.08 6 -47/-40,-34/-32,-17/-20,0/-7 2500 | "
            "0.002,0.05 6 -47/-40,-34/-32,-17/-18,0/-6 20000'"
        )

    # 6) True-Peak Brickwall Limiter
    ceiling = max(-6.0, min(-0.1, float(spec.limiter_ceiling_db)))
    if spec.enable_limiter:
        lin = max(0.0625, min(1.0, 10.0 ** (ceiling / 20.0)))
        filters.append(f'alimiter=limit={lin:.4f}:attack=3:release=45:level=disabled')

    # 7) EBU R128 / ATSC A/85 Loudness Normalization
    if -30.0 <= float(spec.target_lufs) <= -8.0:
        filters.append(f'loudnorm=I={float(spec.target_lufs):.1f}:TP={ceiling:.1f}:LRA=11')

    return filters


def render_audio_repair_master(
    source_media: str | Path,
    output_path: str | Path,
    spec: AudioRepairMasterSpec,
) -> Path:
    """Apply broadcast audio repair & mastering chain offline, preserving video stream when outputting MP4/MOV."""
    src = Path(source_media).expanduser()
    if not src.is_file():
        raise ValueError('Source media file not found.')
    filters = compile_audio_repair_master_filters(spec)
    if not filters:
        raise ValueError('Enable at least one audio repair or mastering stage.')

    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    audio_only = out.suffix.lower() in ('.wav', '.mp3', '.flac', '.m4a', '.aac')
    af = ','.join(filters)
    if audio_only:
        codec = ['-c:a', 'pcm_s24le'] if out.suffix.lower() == '.wav' else ['-c:a', 'aac', '-b:a', '256k']
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe', '-i', str(src),
            '-vn', '-af', af, '-ar', '48000', *codec, str(out),
        ]
    else:
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe', '-i', str(src),
            '-c:v', 'copy', '-af', af, '-c:a', 'aac', '-b:a', '256k', '-ar', '48000',
            '-movflags', '+faststart', str(out),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'Audio mastering render failed: {res.stderr[:240]}')
    return out
