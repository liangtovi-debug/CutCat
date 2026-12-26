"""Smart Target File-Size Video Compressor (Exact MB Budget Calculator + 2-Pass VBR Shrink)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

from . import media_process as subprocess
from .media import ffmpeg_binary, probe


@dataclass(frozen=True)
class BitratePlan:
    duration_sec: float
    target_mb: float
    video_kbps: int
    audio_kbps: int
    estimated_mb: float


def compute_target_bitrate_plan(
    duration_sec: float,
    target_mb: float,
    *,
    audio_kbps: int = 128,
    overhead_pct: float = 0.06,
) -> BitratePlan:
    """Calculate exact safe 2-pass video & audio bitrate budget to stay cleanly under ``target_mb``."""
    dur = max(0.5, float(duration_sec))
    t_mb = max(0.5, float(target_mb))
    usable_kbits = t_mb * 8192.0 * (1.0 - max(0.02, min(0.20, float(overhead_pct))))
    total_kbps = usable_kbits / dur
    a_kbps = min(int(audio_kbps), max(48, int(total_kbps * 0.22)))
    v_kbps = max(120, int(total_kbps - a_kbps))
    est = ((v_kbps + a_kbps) * dur) / 8192.0 / (1.0 - overhead_pct)
    return BitratePlan(
        duration_sec=round(dur, 2),
        target_mb=round(t_mb, 2),
        video_kbps=v_kbps,
        audio_kbps=a_kbps,
        estimated_mb=round(est, 2),
    )


def compress_video_to_target_mb(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    target_mb: float = 10.0,
    max_width: int = 1280,
    audio_kbps: int = 128,
) -> tuple[Path, BitratePlan]:
    """Run clean 2-pass libx264 compression targeting ``target_mb`` at maximum visual fidelity."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    meta = probe(src)
    plan = compute_target_bitrate_plan(meta.duration, target_mb, audio_kbps=audio_kbps)
    out = Path(output_mp4).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    mw = max(320, min(3840, int(max_width) & ~1))
    vf = f"scale='min({mw},iw)':-2:flags=lanczos,format=yuv420p"

    with tempfile.TemporaryDirectory(prefix='cutcat_2pass_') as td:
        passlog = str(Path(td) / 'passlog')
        null_sink = 'NUL' if Path('C:/').exists() else '/dev/null'
        # Pass 1: analysis
        p1 = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe', '-i', str(src),
            '-vf', vf, '-c:v', 'libx264', '-preset', 'medium',
            '-b:v', f'{plan.video_kbps}k', '-maxrate', f'{int(plan.video_kbps * 1.25)}k',
            '-bufsize', f'{int(plan.video_kbps * 2)}k',
            '-pass', '1', '-passlogfile', passlog, '-an', '-f', 'null', null_sink,
        ], capture_output=True, text=True, timeout=300)
        if p1.returncode != 0:
            raise RuntimeError(f'2-pass analysis failed: {p1.stderr[:220]}')

        # Pass 2: exact bitrate encode
        p2 = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-protocol_whitelist', 'file,pipe', '-i', str(src),
            '-vf', vf, '-c:v', 'libx264', '-preset', 'medium',
            '-b:v', f'{plan.video_kbps}k', '-maxrate', f'{int(plan.video_kbps * 1.25)}k',
            '-bufsize', f'{int(plan.video_kbps * 2)}k',
            '-pass', '2', '-passlogfile', passlog,
            '-c:a', 'aac', '-b:a', f'{plan.audio_kbps}k', '-ar', '48000',
            '-movflags', '+faststart', str(out),
        ], capture_output=True, text=True, timeout=300)
        if p2.returncode != 0 or not out.is_file():
            raise RuntimeError(f'2-pass compression failed: {p2.stderr[:220]}')
    return out, plan
