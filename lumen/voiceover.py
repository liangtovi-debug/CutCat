"""Timeline Voiceover Recording backend (48 kHz 16-bit PCM WAV + live peak dB meter)."""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import struct
import wave

from PySide6.QtCore import QBuffer, QIODevice, QObject, QTimer, Signal


SAMPLE_RATE = 48000
CHANNELS = 1


def compute_pcm16_peak_db(chunk: bytes) -> float:
    """Compute peak dBFS in ``[-60.0, 0.0]`` from little-endian 16-bit signed PCM bytes."""
    n = len(chunk) // 2
    if n <= 0:
        return -60.0
    samples = struct.unpack(f'<{n}h', chunk[: n * 2])
    peak = max((abs(s) for s in samples), default=0)
    if peak <= 0:
        return -60.0
    return max(-60.0, min(0.0, 20.0 * math.log10(peak / 32768.0)))


def write_wav_pcm16(pcm_bytes: bytes, destination: str | Path, *, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> Path:
    """Write raw 16-bit signed little-endian PCM bytes to a standard WAV file."""
    out = Path(destination).expanduser().absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = channels * 2
    usable = len(pcm_bytes) - (len(pcm_bytes) % frame_bytes)
    with wave.open(str(out), 'wb') as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[:usable])
    return out


def list_audio_input_devices() -> list[tuple[str, object]]:
    """Return ``[(display_name, QAudioDevice), ...]`` or empty list if QtMultimedia unavailable."""
    try:
        from PySide6.QtMultimedia import QMediaDevices
        return [(dev.description(), dev) for dev in QMediaDevices.audioInputs()]
    except Exception:
        return []


def default_voiceover_path(base_dir: str | Path) -> Path:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    folder = Path(base_dir).expanduser().absolute()
    folder.mkdir(parents=True, exist_ok=True)
    candidate = folder / f'voiceover_{stamp}.wav'
    idx = 1
    while candidate.exists():
        candidate = folder / f'voiceover_{stamp}_{idx}.wav'
        idx += 1
    return candidate


class TimelineVoiceoverRecorder(QObject):
    """Streaming 48 kHz microphone recorder with live dB level metering."""

    level_changed = Signal(float)
    elapsed_changed = Signal(float)
    error_occurred = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source = None
        self._io = None
        self._chunks: list[bytes] = []
        self._recording = False
        self._paused = False
        self._sample_rate = SAMPLE_RATE
        self._channels = CHANNELS
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(45)
        self._poll_timer.timeout.connect(self._drain)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def recorded_seconds(self) -> float:
        total_bytes = sum(len(c) for c in self._chunks)
        bps = self._sample_rate * self._channels * 2
        return total_bytes / max(1, bps)

    def start(self, device=None) -> bool:
        if self._recording:
            return True
        try:
            from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
        except Exception as exc:
            self.error_occurred.emit(f'QtMultimedia audio input unavailable: {exc}')
            return False
        dev = device or QMediaDevices.defaultAudioInput()
        if dev is None or dev.isNull():
            self.error_occurred.emit('No microphone input device detected.')
            return False
        fmt = QAudioFormat()
        fmt.setSampleRate(SAMPLE_RATE)
        fmt.setChannelCount(CHANNELS)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not dev.isFormatSupported(fmt):
            fmt = dev.preferredFormat()
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self._sample_rate = max(8000, int(fmt.sampleRate() or SAMPLE_RATE))
        self._channels = max(1, int(fmt.channelCount() or CHANNELS))
        self._chunks.clear()
        self._source = QAudioSource(dev, fmt, self)
        self._io = self._source.start()
        if self._io is None:
            self._source = None
            self.error_occurred.emit('Failed to open the selected microphone.')
            return False
        self._recording = True
        self._paused = False
        self._poll_timer.start()
        return True

    def pause(self) -> None:
        if self._recording and not self._paused and self._source is not None:
            self._source.suspend()
            self._paused = True

    def resume(self) -> None:
        if self._recording and self._paused and self._source is not None:
            self._source.resume()
            self._paused = False

    def _drain(self) -> None:
        if not self._recording or self._io is None:
            return
        data = bytes(self._io.readAll())
        if data:
            if not self._paused:
                self._chunks.append(data)
            self.level_changed.emit(compute_pcm16_peak_db(data))
            self.elapsed_changed.emit(self.recorded_seconds)

    def stop_and_save(self, destination: str | Path) -> Path | None:
        if not self._recording:
            return None
        self._poll_timer.stop()
        self._drain()
        if self._source is not None:
            self._source.stop()
            self._source.deleteLater()
            self._source = None
        self._io = None
        self._recording = False
        self._paused = False
        payload = b''.join(self._chunks)
        if len(payload) < 1600:
            return None
        return write_wav_pcm16(payload, destination, sample_rate=self._sample_rate, channels=self._channels)

    def abort(self) -> None:
        self._poll_timer.stop()
        if self._source is not None:
            self._source.stop()
            self._source.deleteLater()
            self._source = None
        self._io = None
        self._chunks.clear()
        self._recording = False
        self._paused = False
