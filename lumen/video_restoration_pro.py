"""Broadcast Video Restoration & Film Grain Finishing: BWDIF Deinterlace, Temporal Denoise & Organic Grain Synth."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import media_process as subprocess
from .media import ffmpeg_binary


GRAIN_PRESETS: tuple[tuple[str, str, float], ...] = (
    ('none', 'No Film Grain', 0.0),
    ('35mm_fine', '35mm Fine Cinema Stock', 7.0),
    ('16mm_organic', '16mm Organic Documentary', 14.0),
    ('super8_heavy', 'Super-8 Heavy Vintage', 24.0),
)

_GRAIN_BASE = {k: amp for k, _lbl, amp in GRAIN_PRESETS}


@dataclass(frozen=True)
class VideoRestorationProSpec:
    deinterlace: bool = False
    deinterlace_mode: str = 'send_frame'  # 'send_frame' | 'send_field'
    denoise_strength: float = 0.0         # 0..1
    denoise_mode: str = 'hqdn3d'          # 'hqdn3d' (fast temporal) | 'nlmeans' (archival)
    grain_preset: str = 'none'            # key in GRAIN_PRESETS
    grain_strength: float = 0.5           # 0..1 multiplier on preset amplitude


def compile_video_restoration_filters(spec: VideoRestorationProSpec) -> list[str]:
    """Compile restoration & organic grain settings into ordered FFmpeg video filters."""
    filters: list[str] = []
    if spec.deinterlace:
        mode = 'send_field' if spec.deinterlace_mode == 'send_field' else 'send_frame'
        filters.append(f'bwdif=mode={mode}:parity=auto:deint=all')

    dn = max(0.0, min(1.0, float(spec.denoise_strength)))
    if dn >= 0.02:
        if spec.denoise_mode == 'nlmeans':
            s_val = 1.5 + dn * 6.5
            filters.append(f'nlmeans=s={s_val:.2f}:p=5:r=9')
        else:
            luma_s = 1.5 + dn * 6.5
            chroma_s = 1.2 + dn * 5.0
            luma_t = 2.0 + dn * 8.0
            chroma_t = 1.5 + dn * 6.0
            filters.append(f'hqdn3d={luma_s:.2f}:{chroma_s:.2f}:{luma_t:.2f}:{chroma_t:.2f}')

    base_amp = _GRAIN_BASE.get(spec.grain_preset, 0.0)
    gs = max(0.0, min(1.0, float(spec.grain_strength)))
    if base_amp > 0.0 and gs >= 0.05:
        amp = max(2, min(40, int(round(base_amp * (0.4 + 1.2 * gs)))))
        # Temporal uniform+averaged film grain (avoids harsh digital salt-and-pepper)
        filters.append(f'noise=c0s={amp}:c1s={max(1, amp // 3)}:c0f=t+a:c1f=t')
    return filters


def render_video_restoration_pro(
    source_video: str | Path,
    output_mp4: str | Path,
    spec: VideoRestorationProSpec,
) -> Path:
    """Render deinterlaced / temporally denoised / film-grained MP4 preserving audio."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    filters = compile_video_restoration_filters(spec)
    if not filters:
        raise ValueError('Enable at least one restoration or film grain stage.')
    out = Path(output_mp4).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe',
        '-i', str(src),
        '-vf', ','.join(filters),
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'copy', '-movflags', '+faststart', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'Video restoration render failed: {res.stderr[:240]}')
    return out
