"""Podcast & Interview Auto-Speaker Multicam Switcher (Audio Energy + Hysteresis Cut Engine)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class SpeakerCutSegment:
    start_sec: float
    end_sec: float
    camera_index: int
    camera_name: str
    avg_rms_db: float


def _decode_mono_envelope(media_path: str | Path, *, sr: int = 16000, window_sec: float = 0.10, max_sec: float = 600.0) -> np.ndarray:
    """Decode mono float32 audio and compute per-window RMS energy in dBFS."""
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-t', f'{max(0.5, float(max_sec)):.2f}',
        '-i', str(media_path), '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=90)
    if proc.returncode != 0 or len(proc.stdout) < 64:
        return np.full(10, -80.0, dtype=np.float32)
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    win = max(160, int(round(sr * window_sec)))
    n_win = max(1, samples.size // win)
    trimmed = samples[:n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return db.astype(np.float32)


def compute_speaker_cut_plan(
    envelopes_db: Sequence[np.ndarray],
    camera_names: Sequence[str] | None = None,
    *,
    window_sec: float = 0.10,
    min_shot_sec: float = 2.0,
    silence_threshold_db: float = -42.0,
    switch_margin_db: float = 3.5,
    wide_angle_index: int | None = None,
) -> list[SpeakerCutSegment]:
    """Compute smooth, anti-ping-pong multicam switching plan from per-camera audio RMS envelopes."""
    if not envelopes_db:
        return []
    n_cams = len(envelopes_db)
    names = list(camera_names) if camera_names and len(camera_names) == n_cams else [f'Camera {i + 1}' for i in range(n_cams)]
    n_win = min(len(e) for e in envelopes_db)
    if n_win <= 0:
        return []
    mat = np.stack([np.asarray(e[:n_win], dtype=np.float32) for e in envelopes_db], axis=0)  # (C, T)

    min_hold = max(1, int(round(max(0.4, float(min_shot_sec)) / max(0.02, float(window_sec)))))
    fallback_cam = int(wide_angle_index) if (wide_angle_index is not None and 0 <= wide_angle_index < n_cams) else 0

    chosen = np.zeros(n_win, dtype=np.int32)
    cur_cam = int(np.argmax(mat[:, 0])) if float(np.max(mat[:, 0])) > silence_threshold_db else fallback_cam
    hold_cnt = 0

    for t in range(n_win):
        vals = mat[:, t]
        loudest = int(np.argmax(vals))
        loudest_db = float(vals[loudest])
        cur_db = float(vals[cur_cam])
        hold_cnt += 1

        if loudest_db < silence_threshold_db:
            # Nobody speaking strongly -> optionally hold or return to wide safety shot after min_hold
            if wide_angle_index is not None and cur_cam != fallback_cam and hold_cnt >= min_hold:
                cur_cam = fallback_cam
                hold_cnt = 0
        elif loudest != cur_cam and hold_cnt >= min_hold and (loudest_db >= cur_db + switch_margin_db):
            cur_cam = loudest
            hold_cnt = 0
        chosen[t] = cur_cam

    # Merge contiguous windows into clean edit segments
    segments: list[SpeakerCutSegment] = []
    seg_start = 0
    for t in range(1, n_win + 1):
        if t == n_win or chosen[t] != chosen[seg_start]:
            cam_i = int(chosen[seg_start])
            avg_db = float(np.mean(mat[cam_i, seg_start:t]))
            segments.append(SpeakerCutSegment(
                start_sec=round(seg_start * window_sec, 3),
                end_sec=round(t * window_sec, 3),
                camera_index=cam_i,
                camera_name=names[cam_i],
                avg_rms_db=round(avg_db, 2),
            ))
            seg_start = t
    return segments


def analyze_multicam_files(
    camera_paths: Sequence[str | Path],
    *,
    min_shot_sec: float = 2.0,
    silence_threshold_db: float = -42.0,
    switch_margin_db: float = 3.5,
    wide_angle_index: int | None = None,
) -> list[SpeakerCutSegment]:
    """Decode audio tracks of 2..N camera files and return automatic active-speaker cut plan."""
    paths = [Path(p) for p in camera_paths]
    if len(paths) < 2:
        raise ValueError('At least 2 camera clips are required for auto-speaker multicam switching.')
    envelopes = [_decode_mono_envelope(p) for p in paths]
    names = [p.stem for p in paths]
    return compute_speaker_cut_plan(
        envelopes, names,
        min_shot_sec=min_shot_sec,
        silence_threshold_db=silence_threshold_db,
        switch_margin_db=switch_margin_db,
        wide_angle_index=wide_angle_index,
    )


def render_switched_multicam_mp4(
    camera_paths: Sequence[str | Path],
    segments: Sequence[SpeakerCutSegment],
    output_mp4: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
) -> Path:
    """Render the auto-switched multicam edit to an MP4 with continuous mixed audio across all cameras."""
    paths = [Path(p) for p in camera_paths]
    if not paths or not segments:
        raise ValueError('Camera paths and non-empty cut segments are required.')
    w = max(320, int(width) - (int(width) % 2))
    h = max(180, int(height) - (int(height) % 2))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inputs: list[str] = []
    for p in paths:
        inputs += ['-i', str(p)]

    v_parts: list[str] = []
    v_labels: list[str] = []
    for idx, seg in enumerate(segments):
        ci = max(0, min(len(paths) - 1, seg.camera_index))
        dur = max(0.05, seg.end_sec - seg.start_sec)
        v_parts.append(
            f'[{ci}:v]trim=start={seg.start_sec:.3f}:duration={dur:.3f},setpts=PTS-STARTPTS,'
            f'scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,'
            f'fps={fps:.4f},setsar=1[vseg{idx}]'
        )
        v_labels.append(f'[vseg{idx}]')

    total_dur = max(0.2, segments[-1].end_sec)
    v_concat = ''.join(v_labels) + f'concat=n={len(segments)}:v=1:a=0[vout]'
    a_mix_in = ''.join(f'[{i}:a]' for i in range(len(paths)))
    a_mix = f'{a_mix_in}amix=inputs={len(paths)}:duration=shortest:normalize=1,atrim=0:{total_dur:.3f}[aout]'
    fc = ';'.join(v_parts + [v_concat, a_mix])

    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        *inputs, '-filter_complex', fc, '-map', '[vout]', '-map', '[aout]',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f'Multicam switch render failed: {proc.stderr[:240]}')
    return out_path
