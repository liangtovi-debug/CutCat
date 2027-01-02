"""Real-time Playhead Audio Scrubbing (click-free 65ms Hann-windowed PCM grains)."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import struct

from PySide6.QtCore import QBuffer, QIODevice, QObject

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


SCRUB_SAMPLE_RATE = 48000
SCRUB_CHANNELS = 2
_MAX_CACHE_ENTRIES = 96


def apply_hann_edge_taper(pcm16_stereo: bytes, *, taper_samples: int = 240) -> bytes:
    """Apply a smooth cosine taper on both ends of stereo int16 PCM to avoid scrub clicks."""
    total_vals = len(pcm16_stereo) // 2
    frames = total_vals // 2
    if frames <= 4:
        return pcm16_stereo
    vals = list(struct.unpack(f'<{frames * 2}h', pcm16_stereo[: frames * 4]))
    edge = min(taper_samples, frames // 3)
    if edge > 0:
        for i in range(edge):
            g = 0.5 * (1.0 - math.cos(math.pi * i / edge))
            vals[i * 2] = int(vals[i * 2] * g)
            vals[i * 2 + 1] = int(vals[i * 2 + 1] * g)
            j = frames - 1 - i
            vals[j * 2] = int(vals[j * 2] * g)
            vals[j * 2 + 1] = int(vals[j * 2 + 1] * g)
    return struct.pack(f'<{frames * 2}h', *vals)


def extract_audio_scrub_grain(
    media_path: str | Path,
    time_sec: float,
    *,
    duration_ms: int = 65,
    gain_db: float = 0.0,
) -> bytes:
    """Decode one bounded 48 kHz stereo PCM16 audio scrub grain at ``time_sec``."""
    src = Path(media_path).expanduser()
    if not src.is_file() or not ffmpeg_available():
        return b''
    t = max(0.0, float(time_sec))
    dur_s = max(0.025, min(0.25, duration_ms / 1000.0))
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
        '-ss', f'{t:.4f}', '-t', f'{dur_s:.4f}',
        '-i', str(src), '-vn', '-sn', '-dn',
    ]
    if abs(gain_db) > 0.05:
        cmd.extend(['-af', f'volume={gain_db:.2f}dB'])
    cmd.extend(['-ac', str(SCRUB_CHANNELS), '-ar', str(SCRUB_SAMPLE_RATE), '-f', 's16le', 'pipe:1'])
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=2.0, creationflags=creationflags)
        if proc.returncode != 0 or not proc.stdout:
            return b''
        return apply_hann_edge_taper(proc.stdout)
    except Exception:
        return b''


class PlayheadAudioScrubber(QObject):
    """Non-blocking playhead scrub audio player with Zero-Lag RAM PCM cache + real-time DSP + FFmpeg fallback."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.enabled: bool = False
        self._cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
        self._sink = None
        self._buf: QBuffer | None = None
        self._last_key: tuple[str, int] | None = None
        from .realtime_audio_dsp import RealtimeAudioDspParams, ZeroLagAudioScrubber
        self._ram_scrubber = ZeroLagAudioScrubber(max_cache_bytes=32 * 1024 * 1024)
        self.dsp_params = RealtimeAudioDspParams()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.stop()

    def set_dsp_params(self, params) -> None:
        self.dsp_params = params

    def preload_media(self, media_path: str | Path, *, max_seconds: float = 30.0) -> bool:
        """Decode bounded stereo PCM16 into RAM for sub-millisecond zero-lag playhead scrubbing."""
        return self._ram_scrubber.preload_media(media_path, max_seconds=max_seconds)

    def clear_cache(self) -> None:
        self._cache.clear()
        self._ram_scrubber.clear()
        self._last_key = None

    def _grain_for(self, path: str, time_sec: float, gain_db: float) -> bytes:
        from dataclasses import replace
        # Fast path: sub-millisecond RAM PCM slice with live DSP chain (EQ / Gate / Comp / Pan / Limiter)
        if self._ram_scrubber.has_media(path):
            params = replace(self.dsp_params, gain_db=float(self.dsp_params.gain_db) + float(gain_db))
            key = str(Path(path).expanduser())
            ram_pcm = self._ram_scrubber.extract_grain_pcm16(key, time_sec, duration_ms=65, dsp_params=params)
            if not ram_pcm:
                ram_pcm = self._ram_scrubber.extract_grain_pcm16(path, time_sec, duration_ms=65, dsp_params=params)
            if ram_pcm:
                return ram_pcm
        bucket = int(round(max(0.0, time_sec) * 24.0))
        gain_key = int(round(gain_db * 2.0))
        key = (path, bucket, gain_key)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        pcm = extract_audio_scrub_grain(path, bucket / 24.0, gain_db=gain_db)
        if pcm and not self.dsp_params.is_neutral():
            try:
                import numpy as np
                from .realtime_audio_dsp import RealtimeAudioDspChain
                raw = np.frombuffer(pcm, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0
                dsp = RealtimeAudioDspChain(replace(self.dsp_params, gain_db=0.0))
                out = np.clip(dsp.process_block(raw) * 32767.0, -32768.0, 32767.0).astype(np.int16)
                pcm = out.tobytes()
            except Exception:
                pass
        if pcm:
            self._cache[key] = pcm
            if len(self._cache) > _MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return pcm

    def scrub_project_frame(self, project, frame: int) -> bool:
        """Play a short audio grain for the audible clip under ``frame`` when enabled."""
        if not self.enabled or not project.clips:
            return False
        media_map = {m.id: m for m in project.media}
        fps = float(project.fps) or 30.0
        target_clip = None
        target_media = None
        for clip in reversed(project.clips):
            if clip.start <= frame < clip.end and not clip.muted and clip.source_audio_enabled:
                m = media_map.get(clip.media_id)
                if m is not None and m.has_audio and not getattr(m, 'compound_id', ''):
                    target_clip, target_media = clip, m
                    break
        if target_clip is None or target_media is None:
            return False
        local_f = frame - target_clip.start
        src_sec = (float(target_clip.source_in) + local_f * float(target_clip.speed)) / fps
        dedup = (target_media.path, int(round(src_sec * 24.0)))
        if dedup == self._last_key:
            return False
        self._last_key = dedup
        track_dsp_dict = (getattr(project, 'track_audio_dsp', None) or {}).get(target_clip.track)
        prev_dsp = self.dsp_params
        if track_dsp_dict and self.dsp_params.is_neutral():
            from .realtime_audio_dsp import RealtimeAudioDspParams
            self.dsp_params = RealtimeAudioDspParams.from_dict(track_dsp_dict)
        try:
            pcm = self._grain_for(target_media.path, src_sec, float(target_clip.gain_db) + float(project.master_gain_db))
        finally:
            self.dsp_params = prev_dsp
        if not pcm:
            return False
        return self._play_pcm(pcm)

    def _play_pcm(self, pcm: bytes) -> bool:
        try:
            from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
            dev = QMediaDevices.defaultAudioOutput()
            if dev is None or dev.isNull():
                return False
            if self._sink is None:
                fmt = QAudioFormat()
                fmt.setSampleRate(SCRUB_SAMPLE_RATE)
                fmt.setChannelCount(SCRUB_CHANNELS)
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
                self._sink = QAudioSink(dev, fmt, self)
            else:
                self._sink.stop()
            if self._buf is not None:
                self._buf.close()
            self._buf = QBuffer(self)
            self._buf.setData(pcm)
            self._buf.open(QIODevice.OpenModeFlag.ReadOnly)
            self._sink.start(self._buf)
            return True
        except Exception:
            return False

    def stop(self) -> None:
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
