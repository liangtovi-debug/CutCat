"""Real-Time Rust-Powered Multi-Track Audio Master Clock & Playback Engine.

Streams 48 kHz stereo PCM directly to the OS audio device (WASAPI / CoreAudio via
PySide6 ``QAudioSink``) while mixing every unmuted/unsoloed audio & A/V clip in real
time through CutCat's compiled Rust v2 audio engine:
  - Sample-accurate clip positioning, trim, fade-in/out, volume dB & keyframe envelopes
  - Real-time Rust WSOLA pitch-preserving speed / curve-speed & 3-param formant voice changer
  - Per-track Rust 3-band parametric EQ, noise gate, soft-knee compressor, pan & limiter
  - Live Peak / RMS / Momentary LUFS meter callback per rendered audio block
  - Strictly memory-bounded LRU decoded PCM cache (<= 96 MiB) -> guaranteed zero OOM
  - Graceful headless/no-audio-device fallback using monotonic clock so CI/headless never fails
"""
from __future__ import annotations

from collections import OrderedDict
import math
import subprocess
import threading
from time import monotonic
from typing import Callable

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QTimer, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

from .media import ffmpeg_binary
from .rust_core import (
    AudioMeterReading,
    rust_apply_volume_envelope,
    rust_audio_stretch_and_voice,
    rust_curve_speed_map_times,
    rust_mix_add_stereo_ramp,
    rust_process_track_dsp,
)

SAMPLE_RATE = 48000
CHANNELS = 2
MAX_PCM_CACHE_BYTES = 96 * 1024 * 1024  # 96 MiB strict memory ceiling


class _BoundedPcmCache:
    """Thread-safe LRU cache for decoded 48 kHz stereo float32 audio clips (<= 96 MiB)."""

    def __init__(self, max_bytes: int = MAX_PCM_CACHE_BYTES):
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._max_bytes = max(8 * 1024 * 1024, int(max_bytes))

    def get_source_pcm(self, media_path: str, *, max_seconds: float = 180.0) -> np.ndarray | None:
        key = ('raw', str(media_path))
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        try:
            cmd = [
                ffmpeg_binary(), '-hide_banner', '-loglevel', 'error',
                '-i', str(media_path),
                '-t', f'{max(1.0, float(max_seconds)):.3f}',
                '-vn', '-ac', '2', '-ar', str(SAMPLE_RATE),
                '-f', 'f32le', 'pipe:1',
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20, check=False)
            if proc.returncode != 0 or not proc.stdout:
                return None
            n_floats = (len(proc.stdout) // 8) * 2
            if n_floats <= 0:
                return None
            arr = np.frombuffer(proc.stdout[:n_floats * 4], dtype=np.float32).reshape(-1, 2).copy()
            return self._store(key, arr)
        except Exception:
            return None

    def get_processed_clip_pcm(self, clip, media_path: str, fps: float) -> np.ndarray | None:
        vc = getattr(clip, 'voice_changer', None)
        curve = tuple(tuple(p) for p in (getattr(clip, 'curve_speed_points', None) or ()))
        reversed_flag = bool(getattr(clip, 'reversed', False))
        speed = float(getattr(clip, 'speed', 1.0) or 1.0)
        needs_rust_dsp = (
            (vc is not None and not vc.is_default())
            or len(curve) >= 2
            or reversed_flag
            or abs(speed - 1.0) > 1e-3
        )
        raw = self.get_source_pcm(media_path)
        if raw is None or raw.shape[0] == 0:
            return None
        src_start = max(0, int(round((float(getattr(clip, 'source_in', 0)) / max(1.0, fps)) * SAMPLE_RATE)))
        src_dur_frames = max(1, int(round((float(getattr(clip, 'source_span_frames', clip.duration)) / max(1.0, fps)) * SAMPLE_RATE)))
        seg = raw[src_start:min(raw.shape[0], src_start + src_dur_frames)]
        if seg.shape[0] == 0:
            return None
        if not needs_rust_dsp:
            return seg

        vc_key = vc.to_dict() if (vc is not None and not vc.is_default()) else None
        key = ('proc', str(clip.id), str(media_path), int(getattr(clip, 'source_in', 0)), int(clip.duration), round(speed, 4), reversed_flag, curve, str(vc_key))
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit

        if reversed_flag:
            seg = np.ascontiguousarray(seg[::-1], dtype=np.float32)
        out_samples = max(1, int(round((float(clip.duration) / max(1.0, fps)) * SAMPLE_RATE)))
        frame_map = None
        if len(curve) >= 2:
            src_len_sec = seg.shape[0] / float(SAMPLE_RATE)
            t_queries = np.linspace(0.0, float(clip.duration) / max(1.0, fps), out_samples, dtype=np.float64)
            _tot, src_times, _ = rust_curve_speed_map_times(curve, src_len_sec, t_queries)
            frame_map = src_times * float(SAMPLE_RATE)

        pitch_st = float(getattr(vc, 'pitch_semitones', 0.0)) if vc is not None else 0.0
        formant_st = float(getattr(vc, 'formant_semitones', 0.0)) if vc is not None else 0.0
        crisp = float(getattr(vc, 'crispness', 0.0)) if vc is not None else 0.0
        robot = float(getattr(vc, 'robot_mod', 0.0)) if vc is not None else 0.0
        fast_mode = (getattr(vc, 'preserve_pitch_mode', 'music') == 'fast') if vc is not None else False
        processed = rust_audio_stretch_and_voice(
            seg,
            out_frames=out_samples,
            sample_rate=SAMPLE_RATE,
            source_frame_map=frame_map,
            pitch_semitones=pitch_st,
            formant_semitones=formant_st,
            crispness=crisp,
            robot_mod=robot,
            limiter_db=-0.5,
            fast_mode=fast_mode,
        )
        return self._store(key, processed)

    def _store(self, key: tuple, arr: np.ndarray) -> np.ndarray:
        nbytes = int(arr.nbytes)
        if nbytes > self._max_bytes:
            return arr
        with self._lock:
            self._cache[key] = arr
            self._cache.move_to_end(key)
            self._bytes += nbytes
            while self._bytes > self._max_bytes and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._bytes -= int(old.nbytes)
        return arr

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._bytes = 0


def render_project_audio_block_rust(
    project,
    start_sample: int,
    n_samples: int,
    pcm_cache: _BoundedPcmCache,
    *,
    master_muted: bool = False,
    master_volume: float = 1.0,
) -> tuple[np.ndarray, AudioMeterReading]:
    """Mix one exact `[start_sample, start_sample + n_samples)` 48 kHz stereo block via Rust v2."""
    out = np.zeros((max(1, int(n_samples)), 2), dtype=np.float32)
    if project is None or n_samples <= 0 or master_muted or master_volume <= 1e-4:
        return out, AudioMeterReading()

    fps = max(1.0, float(project.fps))
    block_start_sec = float(start_sample) / float(SAMPLE_RATE)
    block_end_sec = float(start_sample + n_samples) / float(SAMPLE_RATE)
    media_by_id = {m.id: m for m in getattr(project, 'media', ())}
    solo_tid = getattr(project, 'solo_track_id', None)
    track_dsp_map = getattr(project, 'track_audio_dsp', None) or {}

    # Group active audio-bearing clips by track so per-track Rust EQ/Comp/Pan applies cleanly
    clips_by_track: dict[int, list] = {}
    for clip in getattr(project, 'clips', ()):
        if not getattr(clip, 'enabled', True) or getattr(clip, 'muted', False):
            continue
        if solo_tid is not None and clip.track != solo_tid:
            continue
        m = media_by_id.get(clip.media_id)
        if m is None or not getattr(m, 'has_audio', False):
            continue
        c_start_sec = float(clip.start) / fps
        c_end_sec = float(clip.end) / fps
        if c_end_sec <= block_start_sec or c_start_sec >= block_end_sec:
            continue
        clips_by_track.setdefault(int(clip.track), []).append((clip, m, c_start_sec, c_end_sec))

    for track_id, items in clips_by_track.items():
        track_buf = np.zeros((n_samples, 2), dtype=np.float32)
        has_signal = False
        for clip, m, c_start_sec, c_end_sec in items:
            pcm = pcm_cache.get_processed_clip_pcm(clip, str(m.path), fps)
            if pcm is None or pcm.shape[0] == 0:
                continue
            ov_s = max(block_start_sec, c_start_sec)
            ov_e = min(block_end_sec, c_end_sec)
            dst_i0 = max(0, int(round((ov_s - block_start_sec) * SAMPLE_RATE)))
            dst_i1 = min(n_samples, int(round((ov_e - block_start_sec) * SAMPLE_RATE)))
            src_i0 = max(0, int(round((ov_s - c_start_sec) * SAMPLE_RATE)))
            count = min(dst_i1 - dst_i0, pcm.shape[0] - src_i0)
            if count <= 0:
                continue

            slice_pcm = np.ascontiguousarray(pcm[src_i0:src_i0 + count], dtype=np.float32).copy()
            # Apply clip audio_gain_keyframes (48 kHz AudioGainKeyframe) via Rust if present
            vol_keys = getattr(clip, 'audio_gain_keyframes', None) or ()
            if vol_keys:
                kt = [float(k.sample) / float(SAMPLE_RATE) for k in vol_keys]
                kd = [float(k.offset_db) for k in vol_keys]
                rust_apply_volume_envelope(
                    slice_pcm,
                    sample_rate=SAMPLE_RATE,
                    block_start_sec=(ov_s - c_start_sec),
                    key_times_sec=kt,
                    key_dbs=kd,
                )

            clip_db = float(getattr(clip, 'gain_db', 0.0) or 0.0)
            base_gain = float(10.0 ** (max(-60.0, min(24.0, clip_db)) / 20.0))
            g0 = base_gain
            g1 = base_gain
            # Smooth audio fade-in / fade-out ramp across this block
            fade_in_sec = float(getattr(clip, 'audio_fade_in', 0) or 0) / fps
            fade_out_sec = float(getattr(clip, 'audio_fade_out', 0) or 0) / fps
            clip_dur_sec = max(1e-4, c_end_sec - c_start_sec)
            rel_s = ov_s - c_start_sec
            rel_e = rel_s + (count / float(SAMPLE_RATE))
            if fade_in_sec > 1e-4:
                if rel_s < fade_in_sec:
                    g0 *= max(0.0, min(1.0, rel_s / fade_in_sec))
                if rel_e < fade_in_sec:
                    g1 *= max(0.0, min(1.0, rel_e / fade_in_sec))
            if fade_out_sec > 1e-4:
                rem_s = clip_dur_sec - rel_s
                rem_e = clip_dur_sec - rel_e
                if rem_s < fade_out_sec:
                    g0 *= max(0.0, min(1.0, rem_s / fade_out_sec))
                if rem_e < fade_out_sec:
                    g1 *= max(0.0, min(1.0, rem_e / fade_out_sec))

            rust_mix_add_stereo_ramp(
                slice_pcm,
                track_buf[dst_i0:dst_i0 + count],
                gain_start=g0,
                gain_end=g1,
                pan=0.0,
            )
            has_signal = True

        if not has_signal:
            continue

        # Apply per-track Rust 3-band EQ / Gate / Compressor / Pan
        dsp = track_dsp_map.get(str(track_id)) or track_dsp_map.get(track_id)
        if dsp is not None:
            g = lambda k, d: dsp.get(k, d) if isinstance(dsp, dict) else getattr(dsp, k, d)
            if bool(g('enabled', True)):
                track_buf, _ = rust_process_track_dsp(
                    track_buf,
                    sample_rate=SAMPLE_RATE,
                    gain_db=float(g('gain_db', 0.0)),
                    pan=float(g('pan', 0.0)),
                    low_db=float(g('eq_low_db', g('low_db', 0.0))),
                    mid_db=float(g('eq_mid_db', g('mid_db', 0.0))),
                    high_db=float(g('eq_high_db', g('high_db', 0.0))),
                    gate_thresh_db=float(g('gate_threshold_db', -96.0)) if bool(g('gate_enabled', False)) else -96.0,
                    comp_thresh_db=float(g('comp_threshold_db', 0.0)) if bool(g('comp_enabled', False)) else 0.0,
                    comp_ratio=float(g('comp_ratio', 1.0)) if bool(g('comp_enabled', False)) else 1.0,
                    limiter_db=-0.3,
                )
        out += track_buf

    master_db = float(getattr(project, 'master_gain_db', 0.0) or 0.0) + (
        20.0 * math.log10(max(1e-4, float(master_volume)))
    )
    mixed, meter = rust_process_track_dsp(
        out,
        sample_rate=SAMPLE_RATE,
        gain_db=master_db,
        pan=0.0,
        limiter_db=-0.5,
    )
    return mixed, meter


class RealtimeAudioPlaybackBridge(QObject):
    """Live WASAPI/CoreAudio ``QAudioSink`` Master Clock backed by Rust v2 multi-track mixing."""

    meter_updated = Signal(object)  # emits AudioMeterReading

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pcm_cache = _BoundedPcmCache()
        self._sink: QAudioSink | None = None
        self._io: QIODevice | None = None
        self._project = None
        self._active = False
        self._start_sample = 0
        self._cursor_sample = 0
        self._t0_monotonic = 0.0
        self._master_muted = False
        self._master_volume = 1.0
        self._last_meter = AudioMeterReading()
        self._pump = QTimer(self)
        self._pump.setInterval(18)
        self._pump.timeout.connect(self._feed_audio_device)

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def last_meter(self) -> AudioMeterReading:
        return self._last_meter

    def set_volume(self, volume: float, *, muted: bool = False) -> None:
        self._master_volume = max(0.0, min(2.0, float(volume)))
        self._master_muted = bool(muted)

    def start(self, project, start_frame: int, *, volume: float = 1.0, muted: bool = False) -> bool:
        self.stop()
        if project is None:
            return False
        self._project = project
        self._master_volume = max(0.0, min(2.0, float(volume)))
        self._master_muted = bool(muted)
        fps = max(1.0, float(project.fps))
        self._start_sample = max(0, int(round((float(start_frame) / fps) * SAMPLE_RATE)))
        self._cursor_sample = self._start_sample
        self._t0_monotonic = monotonic()
        self._active = True

        try:
            dev = QMediaDevices.defaultAudioOutput()
            if not dev.isNull():
                fmt = QAudioFormat()
                fmt.setSampleRate(SAMPLE_RATE)
                fmt.setChannelCount(CHANNELS)
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
                if dev.isFormatSupported(fmt):
                    self._sink = QAudioSink(dev, fmt, self)
                    self._sink.setBufferSize(SAMPLE_RATE * 4 // 5)  # 200 ms low-latency ring
                    self._io = self._sink.start()
                    self._feed_audio_device()
                    self._pump.start()
        except Exception:
            self._sink = None
            self._io = None
        return True

    def _feed_audio_device(self) -> None:
        if not self._active or self._sink is None or self._io is None or self._project is None:
            return
        try:
            free_bytes = int(self._sink.bytesFree())
            if free_bytes < 2048:
                return
            n_samples = min(4096, free_bytes // 4)
            if n_samples <= 0:
                return
            block, meter = render_project_audio_block_rust(
                self._project,
                self._cursor_sample,
                n_samples,
                self._pcm_cache,
                master_muted=self._master_muted,
                master_volume=self._master_volume,
            )
            self._cursor_sample += n_samples
            self._last_meter = meter
            pcm16 = np.clip(np.rint(block * 32767.0), -32768, 32767).astype('<i2').tobytes()
            self._io.write(pcm16)
            self.meter_updated.emit(meter)
        except Exception:
            pass

    def current_playhead_sec(self) -> float:
        """Authoritative A/V Master Clock timestamp in seconds."""
        if not self._active:
            return 0.0
        base_sec = float(self._start_sample) / float(SAMPLE_RATE)
        if self._sink is not None:
            try:
                us = int(self._sink.processedUSecs())
                if us > 0:
                    return base_sec + (us / 1_000_000.0)
            except Exception:
                pass
        return base_sec + max(0.0, monotonic() - self._t0_monotonic)

    def stop(self) -> None:
        self._active = False
        self._pump.stop()
        if self._sink is not None:
            try:
                self._sink.stop()
                self._sink.deleteLater()
            except Exception:
                pass
        self._sink = None
        self._io = None
        self._project = None

    def clear_cache(self) -> None:
        self._pcm_cache.clear()
