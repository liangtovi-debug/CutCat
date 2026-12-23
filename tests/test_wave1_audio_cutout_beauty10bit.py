"""Wave 1 tests: Audio Denoise + Built-in Vocal/BGM Split + Inline Mixer + Mask AI Cutout + 3-Band Beauty & 10-bit ProRes Beauty."""
from __future__ import annotations

from fractions import Fraction
import wave
import numpy as np
import pytest

from lumen.audio_bus import AudioStrip, track_key
from lumen.beauty import BeautySettings
from lumen.beauty_detail import combine_bilateral_strength
from lumen.local_voice_stems import process_clip_audio
from lumen.media import probe
from lumen.model import Clip, Project
from lumen.render import RenderEngine


def _write_stereo_wav(path, sr=48000, seconds=1.0):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    # Center-panned 600 Hz vocal-like tone + side-panned 220 Hz accompaniment
    vocal = 0.35 * np.sin(2.0 * np.pi * 600.0 * t)
    bgm = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    left = vocal + bgm
    right = vocal - bgm
    pcm = np.rint(np.clip(np.stack((left, right), axis=1), -1.0, 1.0) * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_audio_strip_denoise_filter_and_bounds():
    strip = AudioStrip(denoise_db=14.0, bass_db=3.0, ratio=2.5)
    flt = strip.filters()
    assert 'highpass=f=80' in flt
    assert any(f.startswith('afftdn=nr=14') for f in flt)
    assert any('equalizer=f=100' in f for f in flt)
    with pytest.raises(ValueError):
        AudioStrip(denoise_db=-1.0)
    with pytest.raises(ValueError):
        AudioStrip(denoise_db=35.0)


def test_builtin_spectral_vocal_split_and_fft_denoise(tmp_path):
    src = _write_stereo_wav(tmp_path / 'mix.wav', seconds=0.6)
    media = probe(src)
    clip = Clip(id='c1', media_id=media.id, track=2, start=0, duration=18, source_in=0)
    stems = process_clip_audio(media, clip, Fraction(30, 1), tmp_path / 'cache', 'spectral_vocal')
    assert len(stems) == 2
    names = [s.name for s in stems]
    assert any('vocals' in n for n in names) and any('instrumental' in n for n in names)
    denoised = process_clip_audio(media, clip, Fraction(30, 1), tmp_path / 'cache', 'fft_denoise')
    assert len(denoised) == 1 and 'denoised' in denoised[0].name


def test_combine_bilateral_strength_and_deadzone():
    assert combine_bilateral_strength(0.0005, 0.0) == 0.0
    assert combine_bilateral_strength(0.6, 0.0) == pytest.approx(0.6)
    assert combine_bilateral_strength(0.0, -0.4) == pytest.approx(-0.4)
    assert combine_bilateral_strength(0.6, 0.2) == pytest.approx(0.4)


def test_prores_10bit_export_supports_portrait_beauty(tmp_path):
    import subprocess
    from lumen.media import ffmpeg_binary
    src = tmp_path / 'clip.mp4'
    subprocess.run([
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', 'color=c=#d8a88a:s=320x180:r=24:d=0.25',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(src),
    ], check=True)
    media = probe(src)
    project = Project(width=320, height=180, fps_num=24, fps_den=1, media=[media], clips=[
        Clip(id='v1', media_id=media.id, track=0, start=0, duration=6, source_in=0,
             beauty=BeautySettings(enabled=True, smooth=0.5, whiten=0.3)),
    ])
    out = tmp_path / 'beauty_prores.mov'
    engine = RenderEngine()
    try:
        engine.render(project, out, export_profile='prores_422_hq_10bit')
    finally:
        engine.close()
    info = probe(out)
    assert info.has_video and info.width == 320 and info.height == 180


def test_ui_inline_audio_mixer_and_mask_ai_cutout(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    import subprocess
    from lumen.media import ffmpeg_binary
    from lumen.ui import MainWindow

    monkeypatch.setattr(QMessageBox, 'warning', lambda *_: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / 'settings'))
    app = QApplication.instance() or QApplication([])
    src = tmp_path / 'av.mp4'
    subprocess.run([
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', 'color=c=#224466:s=320x180:r=24:d=0.5',
        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.5',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(src),
    ], check=True)
    w = MainWindow()
    try:
        m = probe(src)
        w.edit(lambda: w.editor.import_media_batch([m]))
        w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))
        app.processEvents()
        clip = w.project.clips[0]
        w.select_clip(clip.id)
        app.processEvents()

        # 1. Inline audio mixer denoise commits to project.audio_strips in 1 Undo
        w.audio_strip_sliders['denoise_db'].committed.emit(12.0)
        app.processEvents()
        assert w.project.audio_strips[track_key(clip.track)].denoise_db == 12.0
        w.undo()
        app.processEvents()
        assert track_key(clip.track) not in w.project.audio_strips

        # 2. Mask tab 1-click AI Portrait Cutout toggles portrait_cutout effect in 1 Undo
        w.mk_cutout_toggle.setChecked(True)
        app.processEvents()
        c_now = w.selected_clip()
        assert any(e.kind == 'portrait_cutout' and e.enabled for e in c_now.effects)
        w.undo()
        app.processEvents()
        assert not any(e.kind == 'portrait_cutout' and e.enabled for e in w.selected_clip().effects)
    finally:
        w.dirty = False
        w.close()
