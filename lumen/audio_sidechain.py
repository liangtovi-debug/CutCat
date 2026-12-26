"""True FFmpeg Sidechain Compression Ducking (Dialogue dynamically ducks BGM syllable-by-syllable)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class SidechainDuckSettings:
    threshold: float = 0.025   # linear detection threshold (0.005 .. 0.25)
    ratio: float = 6.0         # ducking compression ratio (2.0 .. 20.0)
    attack_ms: float = 18.0    # fast attack when voice enters
    release_ms: float = 320.0  # smooth release when voice pauses
    makeup_db: float = 0.0


def compile_sidechain_duck_filter(settings: SidechainDuckSettings) -> str:
    """Build deterministic FFmpeg ``sidechaincompress`` graph segment for `[0:a][1:a]`."""
    thr = max(0.001, min(0.5, float(settings.threshold)))
    ratio = max(1.5, min(20.0, float(settings.ratio)))
    att = max(1.0, min(500.0, float(settings.attack_ms)))
    rel = max(20.0, min(3000.0, float(settings.release_ms)))
    makeup = max(0.5, min(4.0, 10.0 ** (float(settings.makeup_db) / 20.0)))
    return (
        f"[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[bgm];"
        f"[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[vox];"
        f"[bgm][vox]sidechaincompress=threshold={thr:.4f}:ratio={ratio:.2f}:"
        f"attack={att:.1f}:release={rel:.1f}:makeup={makeup:.3f}[ducked]"
    )


def render_sidechain_ducked_bgm(
    bgm_path: str | Path,
    voice_path: str | Path,
    output_wav: str | Path,
    settings: SidechainDuckSettings | None = None,
) -> Path:
    """Render a smoothly voice-ducked BGM stereo 48 kHz WAV using FFmpeg ``sidechaincompress``."""
    cfg = settings or SidechainDuckSettings()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    graph = compile_sidechain_duck_filter(cfg)
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-protocol_whitelist', 'file,pipe', '-i', str(bgm_path),
        '-protocol_whitelist', 'file,pipe', '-i', str(voice_path),
        '-filter_complex', graph,
        '-map', '[ducked]',
        '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2',
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f'Sidechain ducking failed: {res.stderr[:220]}')
    return out
