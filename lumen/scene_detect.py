"""Offline visual scene/shot cut detection via FFmpeg scene-score analysis.

Decodes the clip's source window downscaled to 320x180 with multi-threaded
FFmpeg and evaluates `select='gt(scene,threshold)',showinfo` to locate shot
boundaries in a fraction of a second, mapping timestamps to project frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re

from . import media_process as subprocess
from .media import ffmpeg_binary

_PTS_TIME_RE = re.compile(r'pts_time:(-?\d+(?:\.\d+)?)')


@dataclass(frozen=True)
class SceneDetectionResult:
    cut_frames: tuple[int, ...]
    cut_seconds: tuple[float, ...]


def parse_showinfo_pts_times(stderr_text: str) -> list[float]:
    """Extract sorted unique positive timestamps (seconds) from FFmpeg showinfo output."""
    times: list[float] = []
    for match in _PTS_TIME_RE.finditer(stderr_text):
        t = float(match.group(1))
        if t > 0.05:
            times.append(t)
    return sorted(set(times))


def detect_clip_scene_cuts(
    project,
    clip,
    *,
    threshold: float = 0.30,
    min_shot_seconds: float = 0.4,
    max_cuts: int = 200,
    timeout: float = 45.0,
    cancel=None,
    local_only=False,
) -> SceneDetectionResult:
    """Detect visual shot cuts inside a video clip and return timeline split frames."""
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None or not media.has_video:
        raise ValueError('Selected clip has no video stream for scene cut detection.')
    fps = float(project.fps)
    source_in_sec = float(Fraction(clip.source_in)) / fps
    source_out_sec = float(Fraction(clip.source_out)) / fps
    source_dur = max(0.0, source_out_sec - source_in_sec)
    if source_dur <= 0.5:
        return SceneDetectionResult((), ())

    thr = max(0.05, min(0.95, float(threshold)))
    vf = f"scale=320:-2,select='gt(scene,{thr:.3f})',showinfo"
    cmd = [
        ffmpeg_binary(), '-nostdin', '-v', 'info', '-threads', '4',
        '-ss', f'{max(0.0, source_in_sec):.6f}',
        '-t', f'{source_dur:.6f}',
        '-i', str(media.path),
        '-an', '-vf', vf,
        '-fps_mode', 'vfr', '-f', 'null', '-',
    ]
    if local_only:
        cmd[1:1] = ['-protocol_whitelist', 'file,pipe']
        cmd[cmd.index('-an'):cmd.index('-an')] = ['-map', '0:v:0']
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        _, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.wait()
        raise RuntimeError('Scene cut detection timed out.') from exc
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Scene cut detection cancelled.')
    text = stderr.decode('utf-8', errors='replace')
    if proc.returncode != 0:
        raise RuntimeError(f'Scene cut detection failed: {text[-300:].strip()}')
    raw_times = parse_showinfo_pts_times(text)

    # Filter cuts closer than min_shot_seconds apart
    filtered_secs: list[float] = []
    last_t = 0.0
    for t in raw_times:
        if t - last_t >= min_shot_seconds and t < source_dur - 0.15:
            filtered_secs.append(t)
            last_t = t
            if len(filtered_secs) >= max_cuts:
                break

    speed = float(Fraction(clip.speed)) if hasattr(clip, 'speed') else 1.0
    if speed <= 0:
        speed = 1.0

    frames: list[int] = []
    seen: set[int] = set()
    for sec in filtered_secs:
        frame = clip.start + int(round((sec / speed) * fps))
        if clip.start < frame < clip.end and frame not in seen:
            seen.add(frame)
            frames.append(frame)

    return SceneDetectionResult(tuple(frames), tuple(filtered_secs[:len(frames)]))
