"""Rust-Accelerated Audio Export Pre-Processor (Curve Speed, Reverse, & 3-Param Formant Voice Changer).

Materializes a clip's exact 48 kHz stereo timeline audio segment via native Rust
``cutcat_rust_core.dll`` (``rust_audio_stretch_and_voice`` + ``rust_curve_speed_map_times``)
into a cached lossless WAV file so ``render.py`` / ``AudioMixBuilder`` renders bit-exact
final MP4/MOV/WAV audio matching real-time preview with zero FFmpeg filter limitations.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from . import media_process as subprocess
from .audio_timing import SAMPLE_RATE
from .media import ffmpeg_binary
from .rust_core import rust_audio_stretch_and_voice, rust_curve_speed_map_times
from .timing import sample_boundary


def clip_needs_rust_audio(clip) -> bool:
    """True when clip uses Rust voice changer, non-destructive curve speed, or reverse playback."""
    vc = getattr(clip, 'voice_changer', None)
    if vc is not None and hasattr(vc, 'is_voice_active') and vc.is_voice_active():
        return True
    if getattr(clip, 'curve_speed_points', ()):
        return True
    if getattr(clip, 'reversed', False):
        return True
    return False


def materialize_rust_audio_wav(
    source_path: str | Path,
    clip,
    project_fps: Fraction,
    cache_dir: Path,
    *,
    audio_offset: float = 0.0,
    timeout: float = 120.0,
) -> Path:
    """Decode clip's source audio slice, process through native Rust WSOLA/Voice DSP, and write 48kHz stereo WAV."""
    src = Path(source_path).expanduser().resolve(strict=True)
    stat = src.stat()
    fps_f = float(project_fps)
    mapping = clip.timing
    src_in_sec = max(0.0, float(mapping.source_in) / fps_f + float(audio_offset))
    src_out_sec = max(src_in_sec + 1e-4, float(mapping.source_out) / fps_f + float(audio_offset))
    src_dur_sec = max(1e-3, src_out_sec - src_in_sec)

    out_start_s = sample_boundary(clip.start, project_fps, SAMPLE_RATE)
    out_end_s = sample_boundary(clip.end, project_fps, SAMPLE_RATE)
    target_samples = max(1, int(out_end_s - out_start_s))

    vc = getattr(clip, 'voice_changer', None)
    vc_dict = vc.to_dict() if vc is not None else {}
    curve_pts = tuple(getattr(clip, 'curve_speed_points', ()) or ())
    rev = bool(getattr(clip, 'reversed', False))

    fp = [
        str(src), stat.st_size, stat.st_mtime_ns,
        round(src_in_sec, 6), round(src_dur_sec, 6), target_samples,
        vc_dict, list(curve_pts), rev, 'rust-audio-dsp-v1',
    ]
    digest = hashlib.sha256(json.dumps(fp, sort_keys=True).encode('utf-8')).hexdigest()
    target_wav = cache_dir / f'rust_audio_{digest}.wav'
    if target_wav.is_file() and target_wav.stat().st_size > 44:
        return target_wav

    # Decode exact source slice to 48 kHz stereo float32 PCM via FFmpeg
    cmd = [
        ffmpeg_binary(), '-v', 'error',
        '-protocol_whitelist', 'file,pipe',
        '-ss', f'{src_in_sec:.6f}',
        '-t', f'{src_dur_sec:.6f}',
        '-i', str(src),
        '-vn', '-sn', '-dn',
        '-ac', '2', '-ar', str(SAMPLE_RATE),
        '-f', 'f32le', 'pipe:1',
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=True)
    raw = proc.stdout
    n_floats = (len(raw) // 8) * 2
    if n_floats <= 0:
        pcm = np.zeros((max(1, int(round(src_dur_sec * SAMPLE_RATE))), 2), dtype=np.float32)
    else:
        pcm = np.frombuffer(raw[: n_floats * 4], dtype=np.float32).reshape((-1, 2)).copy()

    if rev and pcm.shape[0] > 1:
        pcm = np.ascontiguousarray(pcm[::-1, :], dtype=np.float32)

    src_map = None
    if curve_pts and len(curve_pts) >= 2:
        t_out = np.linspace(0.0, target_samples / float(SAMPLE_RATE), target_samples, dtype=np.float64)
        _, src_sec_arr, _ = rust_curve_speed_map_times(curve_pts, pcm.shape[0] / float(SAMPLE_RATE), t_out)
        src_map = np.clip(src_sec_arr * float(SAMPLE_RATE), 0.0, float(max(0, pcm.shape[0] - 1)))

    pitch_st = float(vc.pitch_semitones) if vc is not None else 0.0
    formant_st = float(vc.formant_semitones) if vc is not None else 0.0
    crisp = float(vc.crispness) if vc is not None else 0.0
    robot = float(vc.robot_mod) if vc is not None else 0.0
    fast_mode = bool(vc is not None and vc.preserve_pitch_mode == 'fast')

    processed = rust_audio_stretch_and_voice(
        pcm,
        target_samples,
        SAMPLE_RATE,
        source_frame_map=src_map,
        pitch_semitones=pitch_st,
        formant_semitones=formant_st,
        crispness=crisp,
        robot_mod=robot,
        limiter_db=-1.0,
        fast_mode=fast_mode,
    )

    # Write clean 16-bit PCM WAV (universally readable by FFmpeg with exact sample length)
    pcm_i16 = np.clip(np.rint(processed * 32767.0), -32768, 32767).astype(np.int16)
    tmp_wav = target_wav.with_suffix('.tmp.wav')
    with wave.open(str(tmp_wav), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_i16.tobytes())
    tmp_wav.replace(target_wav)
    return target_wav
