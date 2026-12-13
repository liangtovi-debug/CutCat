"""Tests for Studio Audio quick-polish controls and visual dB gain meter."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.ui import MainWindow


def _make_audio_clip(path: Path) -> Path:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=2.0',
        '-c:a', 'pcm_s16le', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def test_audio_polish_gain_presets_fades_and_enable_states(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        # Initially no clip selected -> audio polish controls disabled
        assert not w.audio_normalize_btn.isEnabled()
        assert not w.audio_duck_btn.isEnabled()
        assert not w.audio_gain_meter._has_audio

        wav = _make_audio_clip(tmp_path / 'tone.wav')
        media = probe(str(wav)); media.id = 'm_bgm'
        w.editor.add_media(media)
        clip = w.editor.add_clip(media.id, 2, start=0)  # A1 audio track
        w.changed()
        w.select_clip(clip.id)

        assert w.audio_gain_meter._has_audio and not w.audio_gain_meter._muted
        assert w.audio_normalize_btn.isEnabled() and w.audio_duck_btn.isEnabled()
        assert w.audio_beat_btn.isEnabled() and w.audio_silence_btn.isEnabled()

        # Apply BGM Soft (-12 dB) preset -> updates clip & meter in 1 undo step
        w.audio_gain_preset.setCurrentIndex(1)
        assert w.selected_clip().gain_db == pytest.approx(-12.0)
        assert w.audio_gain_meter._gain_db == pytest.approx(-12.0)
        w.undo()
        assert w.selected_clip().gain_db == pytest.approx(0.0)

        # Quick 0.5s fade -> 15 frames at 30fps, then clear -> 0
        w.audio_fade_half_btn.click()
        assert w.selected_clip().fade_in == 15 and w.selected_clip().fade_out == 15
        w.audio_fade_clear_btn.click()
        assert w.selected_clip().fade_in == 0 and w.selected_clip().fade_out == 0
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()
