"""Zero-dependency local microphone voice capture & speech-to-command transcription.

Powers CutCat's Freefall-inspired "Talk-to-Edit" workflow:
1. Captures 16 kHz mono 16-bit PCM WAV natively via PySide6 QAudioSource (no extra deps).
2. Transcribes locally via CutCat's verified offline Whisper runtime when installed,
   or via the user's explicitly configured OpenAI-compatible /audio/transcriptions API.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import struct
import tempfile
import uuid
from urllib.request import HTTPRedirectHandler, Request, build_opener
import wave

from PySide6.QtCore import QBuffer, QIODevice, QObject, QTimer, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices

from .api_settings import ApiSettingsSession


MAX_VOICE_SECONDS = 30


class VoiceCaptureError(RuntimeError):
    pass


def _write_pcm16_wav(pcm_bytes: bytes, path: Path, sample_rate: int = 16000) -> Path:
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return path


class VoiceCommandRecorder(QObject):
    """Lightweight Qt microphone recorder capped at 30 seconds (16 kHz mono PCM16)."""

    stateChanged = Signal(bool)
    autoStopped = Signal()

    def __init__(self, parent: QObject | None = None, *, max_seconds: int = MAX_VOICE_SECONDS) -> None:
        super().__init__(parent)
        self._max_seconds = max(3, min(60, int(max_seconds)))
        self._source: QAudioSource | None = None
        self._buffer: QBuffer | None = None
        self._recording = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timeout)

    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        if self._recording:
            return
        device = QMediaDevices.defaultAudioInput()
        if device.isNull():
            raise VoiceCaptureError('No microphone input device was detected on this computer.')
        fmt = QAudioFormat()
        fmt.setSampleRate(16000)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(fmt):
            fmt = device.preferredFormat()
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self._sample_rate = max(8000, int(fmt.sampleRate() or 16000))
        self._buffer = QBuffer(self)
        self._buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        self._source = QAudioSource(device, fmt, self)
        self._source.start(self._buffer)
        self._recording = True
        self._timer.start(self._max_seconds * 1000)
        self.stateChanged.emit(True)

    def _on_timeout(self) -> None:
        if self._recording:
            self.autoStopped.emit()

    def stop_to_wav(self, directory: Path | None = None) -> Path | None:
        if not self._recording:
            return None
        self._timer.stop()
        self._recording = False
        pcm = b''
        try:
            if self._source is not None:
                self._source.stop()
                self._source.deleteLater()
            if self._buffer is not None:
                self._buffer.close()
                pcm = bytes(self._buffer.data())
                self._buffer.deleteLater()
        finally:
            self._source = None
            self._buffer = None
            self.stateChanged.emit(False)
        if len(pcm) < 640:
            return None
        base = Path(directory) if directory is not None else Path(tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        out = base / f'cutcat-voice-{os.getpid()}-{uuid.uuid4().hex[:8]}.wav'
        return _write_pcm16_wav(pcm, out, sample_rate=getattr(self, '_sample_rate', 16000))


def _transcribe_with_local_whisper(wav_path: Path) -> str | None:
    try:
        from .asr_builtin import packaged_asr_config
        from . import media_process as subprocess
        cfg = packaged_asr_config()
    except Exception:
        return None
    with tempfile.TemporaryDirectory(prefix='cutcat-voice-asr-') as td:
        out_prefix = Path(td) / 'transcript'
        cmd = [
            str(cfg.executable), '-m', str(cfg.model), '-f', str(wav_path),
            '-l', 'auto', '-t', str(cfg.threads), '-otxt', '-of', str(out_prefix),
            '--no-timestamps',
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        if res.returncode != 0:
            return None
        txt_file = out_prefix.with_suffix('.txt')
        if txt_file.is_file():
            text = txt_file.read_text(encoding='utf-8', errors='replace').strip()
            if text:
                return ' '.join(text.splitlines()).strip()
        stdout = (res.stdout or b'').decode('utf-8', errors='replace').strip()
        return ' '.join(stdout.splitlines()).strip() or None


def _transcribe_with_api(wav_path: Path, session: ApiSettingsSession) -> str | None:
    if not session.base_url:
        return None
    from urllib.parse import urlsplit
    from .api_settings import is_blocked_ai_host, is_blocked_ai_model, is_blocked_ai_protocol
    if (is_blocked_ai_protocol(session.protocol) or is_blocked_ai_model(session.model)
            or is_blocked_ai_host(urlsplit(session.base_url).hostname)):
        raise VoiceCaptureError('Claude / Anthropic endpoints and models are blocked by CutCat Studio policy.')
    base = session.base_url.rstrip('/')
    if base.endswith('/chat/completions'):
        base = base[: -len('/chat/completions')]
    if not base.endswith('/v1') and base.startswith('https://api.openai.com'):
        url = base + '/v1/audio/transcriptions'
    else:
        url = base + '/audio/transcriptions'

    boundary = f'----CutCatVoice{uuid.uuid4().hex}'
    wav_bytes = wav_path.read_bytes()
    body = io.BytesIO()
    for field_name, value in (('model', 'whisper-1'), ('response_format', 'json')):
        body.write(f'--{boundary}\r\n'.encode('ascii'))
        body.write(f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n{value}\r\n'.encode('utf-8'))
    body.write(f'--{boundary}\r\n'.encode('ascii'))
    body.write(b'Content-Disposition: form-data; name="file"; filename="voice.wav"\r\nContent-Type: audio/wav\r\n\r\n')
    body.write(wav_bytes)
    body.write(f'\r\n--{boundary}--\r\n'.encode('ascii'))

    headers = {'Content-Type': f'multipart/form-data; boundary={boundary}'}
    if session.api_key:
        headers['Authorization'] = f'Bearer {session.api_key}'

    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise ValueError('Redirects are disabled to protect API credentials.')

    req = Request(url, data=body.getvalue(), headers=headers, method='POST')
    opener = build_opener(_NoRedirect())
    with opener.open(req, timeout=25) as resp:
        data = json.loads(resp.read().decode('utf-8', errors='replace'))
    text = str(data.get('text') or '').strip()
    return text or None


def transcribe_voice_command(
    wav_path: Path,
    *,
    api_session: ApiSettingsSession | None = None,
) -> tuple[str, str]:
    """Transcribe a recorded voice command WAV via offline Whisper or configured API.

    Returns ``(transcript_text, backend_name)`` or raises ``VoiceCaptureError``.
    """
    path = Path(wav_path)
    if not path.is_file() or path.stat().st_size < 128:
        raise VoiceCaptureError('Voice recording was too short or empty.')
    local_text = _transcribe_with_local_whisper(path)
    if local_text:
        return local_text, 'local-whisper'
    if api_session is not None and api_session.base_url:
        try:
            api_text = _transcribe_with_api(path, api_session)
            if api_text:
                return api_text, 'api-whisper'
        except Exception as exc:
            raise VoiceCaptureError(f'Speech API transcription failed: {exc}') from exc
    raise VoiceCaptureError(
        'Voice-to-Edit needs either the local offline Whisper speech model (Settings > Download local AI models) '
        'or a configured OpenAI-compatible API endpoint.'
    )
