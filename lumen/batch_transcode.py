"""Batch Media Transcoder / Ingest Queue (ProRes 422 HQ, H.264 CFR, Vertical 9:16, 720p Proxy, 48 kHz WAV)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class TranscodePreset:
    key: str
    label: str
    suffix: str
    description: str
    ffmpeg_args: tuple[str, ...]


TRANSCODE_PRESETS: tuple[TranscodePreset, ...] = (
    TranscodePreset(
        key='prores_422_hq',
        label='ProRes 422 HQ 10-bit Master (.mov)',
        suffix='.mov',
        description='High-bitrate 10-bit 4:2:2 editorial mezzanine master for grading and archiving.',
        ffmpeg_args=(
            '-c:v', 'prores_ks', '-profile:v', '3', '-pix_fmt', 'yuv422p10le',
            '-c:a', 'pcm_s24le', '-ar', '48000',
        ),
    ),
    TranscodePreset(
        key='h264_1080p_cfr',
        label='H.264 1080p 30fps CFR Delivery (.mp4)',
        suffix='.mp4',
        description='Universal constant-frame-rate 1920x1080 H.264 MP4 with 192 kbps AAC audio.',
        ffmpeg_args=(
            '-vf', 'scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black',
            '-r', '30', '-fps_mode', 'cfr',
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart',
        ),
    ),
    TranscodePreset(
        key='vertical_9_16_1080',
        label='Vertical 9:16 1080x1920 Social (.mp4)',
        suffix='.mp4',
        description='Center-cropped 1080x1920 vertical delivery ready for short-form social feeds.',
        ffmpeg_args=(
            '-vf', 'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart',
        ),
    ),
    TranscodePreset(
        key='proxy_720p',
        label='Fast 720p Editing Proxy (.mp4)',
        suffix='.mp4',
        description='Lightweight 1280x720 low-latency editing proxy for smooth multi-track scrubbing.',
        ffmpeg_args=(
            '-vf', 'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:black',
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22', '-g', '15', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k', '-ar', '48000', '-movflags', '+faststart',
        ),
    ),
    TranscodePreset(
        key='pcm_wav_48k',
        label='Uncompressed 48 kHz 24-bit Audio (.wav)',
        suffix='.wav',
        description='Extract studio-grade uncompressed PCM WAV audio tracks from video files.',
        ffmpeg_args=(
            '-vn', '-c:a', 'pcm_s24le', '-ar', '48000', '-ac', '2',
        ),
    ),
)

_PRESET_MAP = {p.key: p for p in TRANSCODE_PRESETS}


def get_transcode_preset(preset_key: str) -> TranscodePreset:
    if preset_key not in _PRESET_MAP:
        raise ValueError(f'Unknown transcode preset: {preset_key}')
    return _PRESET_MAP[preset_key]


@dataclass(frozen=True)
class TranscodeResult:
    source_path: Path
    output_path: Path | None
    ok: bool
    error: str = ''
    bytes_written: int = 0


def batch_transcode_files(
    paths: Iterable[str | Path],
    output_dir: str | Path,
    preset_key: str,
    *,
    overwrite: bool = False,
    cancel=None,
    progress=None,
) -> list[TranscodeResult]:
    """Batch transcode multiple media files offline using FFmpeg."""
    preset = get_transcode_preset(preset_key)
    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    src_list = [Path(p).expanduser() for p in paths]
    total = max(1, len(src_list))
    results: list[TranscodeResult] = []

    for idx, src in enumerate(src_list):
        if cancel is not None and cancel():
            raise InterruptedError('Batch transcode cancelled.')
        if not src.is_file():
            results.append(TranscodeResult(src, None, False, 'Source file does not exist.'))
            continue

        dest = out_root / f'{src.stem}_{preset.key}{preset.suffix}'
        if dest.exists() and not overwrite:
            n = 1
            while (out_root / f'{src.stem}_{preset.key}_{n}{preset.suffix}').exists():
                n += 1
            dest = out_root / f'{src.stem}_{preset.key}_{n}{preset.suffix}'

        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe',
            '-i', str(src),
            *preset.ffmpeg_args,
            str(dest),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0 or not dest.is_file():
                results.append(TranscodeResult(src, None, False, (proc.stderr or 'Transcode failed')[:240]))
            else:
                results.append(TranscodeResult(src, dest, True, '', dest.stat().st_size))
        except Exception as exc:
            results.append(TranscodeResult(src, None, False, str(exc)[:240]))
        if progress:
            progress((idx + 1) / total)
    return results
