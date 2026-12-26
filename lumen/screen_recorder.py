"""Built-in Offline Screen & Microphone Recorder using local FFmpeg capture backends.

Uses ``gdigrab`` (+ optional ``dshow`` microphone) on Windows and ``avfoundation``
on macOS. Zero cloud dependencies; recordings import cleanly into the Media Bin.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys

from . import media_process as subprocess
from .media import ffmpeg_binary


@dataclass(frozen=True)
class ScreenCaptureConfig:
    output_mp4: Path
    fps: int = 30
    region: tuple[int, int, int, int] | None = None  # (x, y, w, h) or None for full desktop
    audio_device: str = ''                           # optional microphone device name
    screen_index: int = 0                            # macOS avfoundation screen index


def list_capture_audio_devices() -> list[str]:
    """Discover local microphone devices via FFmpeg DirectShow (Windows) or AVFoundation (macOS)."""
    if sys.platform == 'win32':
        cmd = [ffmpeg_binary(), '-hide_banner', '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy']
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        devices: list[str] = []
        in_audio = False
        for line in (res.stderr or '').splitlines():
            if '(audio)' in line:
                m = re.search(r'"([^"]+)"', line)
                if m:
                    devices.append(m.group(1))
            elif 'DirectShow audio devices' in line:
                in_audio = True
            elif 'DirectShow video devices' in line:
                in_audio = False
            elif in_audio:
                m = re.search(r'"([^"]+)"', line)
                if m and not m.group(1).startswith('@device'):
                    devices.append(m.group(1))
        return list(dict.fromkeys(devices))
    if sys.platform == 'darwin':
        cmd = [ffmpeg_binary(), '-hide_banner', '-f', 'avfoundation', '-list_devices', 'true', '-i', '']
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        devices = []
        in_audio = False
        for line in (res.stderr or '').splitlines():
            if 'AVFoundation audio devices' in line:
                in_audio = True
            elif 'AVFoundation video devices' in line:
                in_audio = False
            elif in_audio:
                m = re.search(r'\[\d+\]\s+(.+)$', line)
                if m:
                    devices.append(m.group(1).strip())
        return devices
    return []


def build_screen_record_command(cfg: ScreenCaptureConfig) -> list[str]:
    """Build deterministic local FFmpeg desktop capture command for Windows or macOS."""
    fps = max(10, min(60, int(cfg.fps)))
    out = Path(cfg.output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error']

    if sys.platform == 'win32':
        cmd += ['-f', 'gdigrab', '-framerate', str(fps)]
        if cfg.region is not None:
            x, y, w, h = cfg.region
            w = max(64, (int(w) // 2) * 2)
            h = max(64, (int(h) // 2) * 2)
            cmd += ['-offset_x', str(max(0, int(x))), '-offset_y', str(max(0, int(y))), '-video_size', f'{w}x{h}']
        cmd += ['-i', 'desktop']
        if cfg.audio_device:
            cmd += ['-f', 'dshow', '-i', f'audio={cfg.audio_device}']
    elif sys.platform == 'darwin':
        v_in = f'{int(cfg.screen_index)}'
        a_in = f':{cfg.audio_device}' if cfg.audio_device else ':none'
        cmd += ['-f', 'avfoundation', '-framerate', str(fps), '-i', f'{v_in}{a_in}']
    else:
        cmd += ['-f', 'x11grab', '-framerate', str(fps), '-i', ':0.0']

    cmd += [
        '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '20',
        '-pix_fmt', 'yuv420p',
    ]
    if cfg.audio_device:
        cmd += ['-c:a', 'aac', '-b:a', '160k', '-ar', '48000', '-ac', '2']
    cmd += ['-movflags', '+faststart', str(out)]
    return cmd


class ScreenRecorderSession:
    """Manages an active background FFmpeg desktop recording process cleanly."""

    def __init__(self, cfg: ScreenCaptureConfig):
        self.cfg = cfg
        self._proc = None

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.is_recording:
            return
        cmd = build_screen_record_command(self.cfg)
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def stop(self) -> Path:
        if self._proc is None:
            return self.cfg.output_mp4
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                # Graceful 'q' finalizes MP4 moov atom cleanly
                try:
                    self._proc.stdin.write(b'q\n')
                    self._proc.stdin.flush()
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=8)
                except Exception:
                    self._proc.terminate()
                    self._proc.wait(timeout=4)
        finally:
            self._proc = None
        return self.cfg.output_mp4
