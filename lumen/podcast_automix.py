"""One-Click Podcast & Narration Auto-Mix Master (Voice EQ, Leveler, Auto-Ducked BGM & -16 LUFS Loudness)."""
from __future__ import annotations

from pathlib import Path

from . import media_process as subprocess
from .media import ffmpeg_binary


def render_podcast_automix_wav(
    voice_path: str | Path,
    output_wav: str | Path,
    *,
    bgm_path: str | Path | None = None,
    bgm_level_db: float = -16.0,
    target_lufs: float = -16.0,
    warmth_boost: bool = True,
) -> Path:
    """Master a broadcast-ready podcast WAV: voice EQ + leveler + optional sidechain-ducked BGM + LUFS norm."""
    vox = Path(voice_path).expanduser()
    if not vox.is_file():
        raise ValueError('Voice narration source file not found.')
    out = Path(output_wav).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    lufs = max(-24.0, min(-12.0, float(target_lufs)))

    voice_chain = [
        'aformat=channel_layouts=stereo',
        'highpass=f=80',
        'equalizer=f=200:t=q:w=1.2:g=2.2' if warmth_boost else 'equalizer=f=200:t=q:w=1.2:g=0.0',
        'equalizer=f=3400:t=q:w=1.4:g=2.5',
        'equalizer=f=7200:t=q:w=2.4:g=-3.5',  # gentle de-esser
        'dynaudnorm=f=150:g=11:p=0.92',       # broadcast dialogue leveler
    ]

    if bgm_path and Path(bgm_path).expanduser().is_file():
        bgm = Path(bgm_path).expanduser()
        bgm_vol = max(-36.0, min(-4.0, float(bgm_level_db)))
        fc = (
            f"[0:a]{','.join(voice_chain)},asplit=2[v_mix][v_key];"
            f"[1:a]aformat=channel_layouts=stereo,volume={bgm_vol:.1f}dB[bgm_lvl];"
            f"[bgm_lvl][v_key]sidechaincompress=threshold=0.03:ratio=5:attack=18:release=320[bgm_duck];"
            f"[v_mix][bgm_duck]amix=inputs=2:duration=first:normalize=0,"
            f"alimiter=limit=0.90:level=disabled,loudnorm=I={lufs:.1f}:TP=-1.0:LRA=11[aout]"
        )
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe',
            '-i', str(vox), '-stream_loop', '-1', '-i', str(bgm),
            '-filter_complex', fc, '-map', '[aout]',
            '-c:a', 'pcm_s24le', '-ar', '48000', str(out),
        ]
    else:
        af = ','.join(voice_chain + ['alimiter=limit=0.90:level=disabled', f'loudnorm=I={lufs:.1f}:TP=-1.0:LRA=11'])
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe', '-i', str(vox), '-vn',
            '-af', af, '-c:a', 'pcm_s24le', '-ar', '48000', str(out),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'Podcast auto-mix failed: {res.stderr[:240]}')
    return out
