"""Time-VFX Clip Generators: Boomerang / Ping-Pong Loop, Seamless Crossfade Loop & Retro Strobe Cadence."""
from __future__ import annotations

from pathlib import Path
import tempfile

from . import media_process as subprocess
from .media import ffmpeg_binary, probe


def render_boomerang_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 1.5,
    cycles: int = 2,
    speed: float = 1.25,
) -> Path:
    """Render a smooth Forward -> Reverse Boomerang / Ping-Pong loop MP4 (cycles 1..6)."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    start_s = max(0.0, float(start_sec))
    dur_s = max(0.3, min(8.0, float(duration_sec)))
    spd = max(0.5, min(2.5, float(speed)))
    cyc = max(1, min(6, int(cycles)))

    out = Path(output_mp4).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Build 1 forward + 1 reverse ping-pong pair, then repeat `cyc` times cleanly
    vf = (
        f"[0:v]trim=start={start_s:.3f}:duration={dur_s:.3f},setpts=(PTS-STARTPTS)/{spd:.4f},split=2[fwd][rev_in];"
        f"[rev_in]reverse,setpts=PTS-STARTPTS[rev];"
        f"[fwd][rev]concat=n=2:v=1:a=0[pair]"
    )
    if cyc > 1:
        splits = ''.join(f'[p{i}]' for i in range(cyc))
        vf += f";[pair]split={cyc}{splits};{splits}concat=n={cyc}:v=1:a=0,format=yuv420p[vout]"
    else:
        vf += ";[pair]format=yuv420p[vout]"

    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', '-i', str(src),
        '-filter_complex', vf, '-map', '[vout]',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'Boomerang render failed: {res.stderr[:240]}')
    return out


def render_seamless_loop_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    crossfade_sec: float = 0.4,
    repeats: int = 2,
) -> Path:
    """Create a jump-free seamless crossfaded B-roll / background loop MP4."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    meta = probe(src)
    dur = max(0.5, float(meta.duration))
    xf = max(0.15, min(dur * 0.35, float(crossfade_sec)))
    rep = max(2, min(6, int(repeats)))

    out = Path(output_mp4).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Chain `rep` copies via xfade so every seam dissolves smoothly
    inputs: list[str] = []
    for _ in range(rep):
        inputs.extend(['-i', str(src)])
    parts: list[str] = []
    prev_lbl = '[0:v]'
    cur_dur = dur
    for idx in range(1, rep):
        offset = max(0.05, cur_dur - xf)
        out_lbl = '[vout]' if idx == rep - 1 else f'[xf{idx}]'
        parts.append(f'{prev_lbl}[{idx}:v]xfade=transition=fade:duration={xf:.3f}:offset={offset:.3f}{out_lbl}')
        prev_lbl = out_lbl
        cur_dur = offset + dur

    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', *inputs,
        '-filter_complex', ';'.join(parts), '-map', '[vout]',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'Seamless loop render failed: {res.stderr[:240]}')
    return out


def render_strobe_cadence_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    target_fps: float = 8.0,
) -> Path:
    """Render stop-motion / retro anime step-frame strobe cadence preserving audio & duration."""
    src = Path(source_video).expanduser()
    if not src.is_file():
        raise ValueError('Source video file not found.')
    cadence = max(2.0, min(24.0, float(target_fps)))
    out = Path(output_mp4).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f'fps={cadence:.2f},fps=30,format=yuv420p'
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-protocol_whitelist', 'file,pipe', '-i', str(src),
        '-vf', vf, '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'copy', '-movflags', '+faststart', str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not out.is_file():
        raise RuntimeError(f'Strobe cadence render failed: {res.stderr[:240]}')
    return out
