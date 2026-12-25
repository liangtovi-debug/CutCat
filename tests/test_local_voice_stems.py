"""Local source-audio extraction, stereo decomposition and optional backend contracts."""
from pathlib import Path
import shutil
import subprocess
from threading import Event
import wave

import numpy as np
import pytest

from lumen import local_voice_stems as stems
from lumen.audio_media_import import AudioImportError
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project
from test_ui import app, window, pump_until


@pytest.fixture
def voice(tmp_path):
    src = tmp_path / 'test.wav'
    x = np.arange(96000) / 48000.
    pcm = np.column_stack((np.sin(x*440*2*np.pi), np.sin(x*660*2*np.pi)))
    pcm = np.rint(pcm*12000).astype('<i2')
    with wave.open(str(src),'wb') as wav:
        wav.setparams((2, 2, 48000, 0, 'NONE', ''))
        wav.writeframes(pcm.tobytes())
    m = probe(src)
    return m, Clip('audio', m.id, 2, 0, 15, 30, gain_db=-20.), Project().fps, pcm[24000:72000]/32768.


def test_mid_side_reconstructs_the_source_selection_before_gain(voice, tmp_path):
    m, c, fps, expected = voice
    target = tmp_path/'cache'
    result = stems.process_clip_audio(m, c, fps, target, 'mid_side')
    assert len(result) == 2
    assert all(entry.has_audio and not entry.has_video for entry in result)
    def decode(item):
        output = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i', item.path,
                                          '-f', 'f32le', 'pipe:1'], timeout=10)
        return np.frombuffer(output,'<f4').reshape(-1,2)
    mid, side = map(decode, result)
    np.testing.assert_allclose(mid[:,0], mid[:,1], atol=1e-6)
    np.testing.assert_allclose(side[:,0], -side[:,1], atol=1e-6)
    np.testing.assert_allclose(mid + side, expected, atol=1e-6)
    assert not list(target.glob('.voice-*'))


def test_demucs_uses_only_selected_local_model_and_verified_outputs(voice,tmp_path,monkeypatch):
    m, c, fps, _ = voice
    backend = tmp_path/'demucs.exe'
    model = tmp_path/'955717e8-example.th'
    backend.write_bytes(b'unexecuted test binary')
    model.write_bytes(b'unexecuted test model')
    run = stems._run
    def fake_backend(args, folder, cancel, **kwargs):
        if args[0] != str(backend):
            return run(args, folder, cancel, **kwargs)
        assert args[-1] == 'input.wav' and str(m.path) not in args
        repo = Path(args[args.index('--repo')+1])
        assert list(repo.iterdir()) == [repo/model.name]
        assert args[args.index('-n')+1] == '955717e8'
        out = folder/'out'/'955717e8'/'input'
        out.mkdir(parents=True)
        for name in ('vocals.wav','no_vocals.wav'):
            shutil.copyfile(folder/'input.wav', out/name)
    monkeypatch.setattr(stems, '_run', fake_backend)
    result = stems.process_clip_audio(m,c,fps,tmp_path/'cache','demucs',model=model,executable=backend,
                                      model_stamp=stems.local_stamp(model), executable_stamp=stems.local_stamp(backend))
    assert len(result)==2 and all(Path(item.path).is_file() for item in result)


@pytest.mark.parametrize('mode', ('demucs','rnnoise'))
def test_missing_model_cancellation_and_no_silent_fallback(voice,tmp_path,mode):
    m, c, fps, _ = voice
    target = tmp_path / 'cache'
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m,c,fps,target,mode)
    stop = Event()
    stop.set()
    with pytest.raises(AudioImportError):
        stems.process_clip_audio(m,c,fps,target,mode,cancel=stop)
    assert not list(target.iterdir())


def test_incorrect_model_checksum_stops_before_backend_launch(tmp_path,monkeypatch):
    backend = tmp_path/'demucs.exe'
    model = tmp_path/'955717e8-8726e21a.th'
    backend.write_bytes(b'no process may start')
    model.write_bytes(b'incomplete model')
    monkeypatch.setattr(stems, '_run', lambda *a, **k: pytest.fail('checkpoint mismatch'))
    with pytest.raises(AudioImportError, match='checksum'):
        stems._demucs(backend, model, tmp_path, None, model_stamp=stems.local_stamp(model),
                       executable_stamp=stems.local_stamp(backend))


def test_mid_side_button_imports_both_stems_in_one_undo(window,app,voice,tmp_path,monkeypatch):
    from PySide6.QtWidgets import QInputDialog
    from lumen.i18n import tr
    m, c, fps, _ = voice
    window.editor.add_media(m)
    current = window.editor.add_clip(m.id, 2)
    window.changed()
    window.select_clip(current.id)
    monkeypatch.setattr(window, '_audio_import_cache_dir', lambda: tmp_path/'library')
    monkeypatch.setattr(QInputDialog, 'getItem', lambda w, t, p, choices, *args: (
        next(x for x in choices if 'Mid / Side' in x), True))
    assert window.voice_stems_button.isEnabled()
    before = window.project.to_dict()
    window.voice_stems_button.click()
    pump_until(app, lambda: not window.jobs, timeout=12)
    assert not window.test_warnings
    assert len(window.project.media) == 3 and len(window.project.clips)==1
    assert [item.name.rsplit(' · ', 1)[-1] for item in window.project.media[1:]] == [
        tr('Mid channel'), tr('Side channel')]
    window.undo()
    assert window.project.to_dict() == before
