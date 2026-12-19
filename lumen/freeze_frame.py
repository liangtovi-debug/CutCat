"""1-click Freeze Frame generator (matches CapCut 定格 / Pr Frame Hold / FCP Option+F).

Extracts the exact playhead frame from the selected video clip and synthesizes a
CFR project-matched MP4 clip so it works seamlessly with CutCat's color grading,
motion keyframes, transitions, scrubbing, and hardware export pipelines.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import tempfile
import time
from functools import partial

from . import media_process as subprocess
from .media import ffmpeg_binary, probe
from .derived_media import mark_generated


def generate_freeze_frame_asset(
    project,
    clip,
    playhead: int,
    *,
    duration_seconds: float = 2.0,
    output_dir: str | Path | None = None,
    timeout: float = 30.0,
    cancel=None,
):
    """Extract the exact frame at `playhead` and return a probed Media asset of `duration_seconds`."""
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None or not media.has_video:
        raise ValueError('Selected clip has no video stream for freeze frame.')
    if not clip.start <= playhead < clip.end:
        raise ValueError('Playhead must be inside the selected clip to create a freeze frame.')

    fps = float(project.fps)
    local_frame = playhead - clip.start
    speed = float(Fraction(clip.speed)) if hasattr(clip, 'speed') else 1.0
    source_frame = float(Fraction(clip.source_in)) + local_frame * speed
    source_sec = max(0.0, source_frame / fps)

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError('Freeze frame cancelled.')
        if time.monotonic() >= deadline:
            raise RuntimeError('Freeze frame generation timed out.')

    deadline = time.monotonic() + timeout
    run = partial(subprocess.run_cancellable, check_cancel=check_cancel)
    with tempfile.TemporaryDirectory(prefix='cutcat-freeze-') as folder:
        still_png = Path(folder) / 'frame.png'
        out_mp4 = Path(folder) / 'freeze.mp4'
        extract = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-n',
                   '-ss', f'{source_sec:.9f}', '-protocol_whitelist', 'file,pipe', '-i', str(media.path),
                   '-an', '-frames:v', '1', str(still_png)]
        result = run(extract, capture_output=True, timeout=timeout)
        if result.returncode or not still_png.is_file():
            raise RuntimeError('Could not extract video frame for freeze frame.')

        rate = f'{project.fps_num}/{project.fps_den}'
        vf = ('sws_flags=lanczos+accurate_rnd+full_chroma_int,'
              f'scale={project.width}:{project.height}:force_original_aspect_ratio=decrease,'
              f'pad={project.width}:{project.height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1')
        encode = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-n',
                  '-loop', '1', '-framerate', rate, '-i', str(still_png),
                  '-frames:v', str(max(1, round(float(duration_seconds) * fps))),
                  '-vf', vf, '-r', rate, '-c:v', 'libx264', '-preset', 'medium', '-crf', '10',
                  '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_mp4)]
        result = run(encode, capture_output=True, timeout=timeout)
        if result.returncode or not out_mp4.is_file():
            raise RuntimeError('Could not encode freeze frame clip.')
        asset = probe(str(out_mp4), run_process=run)
        asset.name = f'{media.name} (freeze frame)'
        return mark_generated(asset, directory=output_dir, cancel=cancel)
