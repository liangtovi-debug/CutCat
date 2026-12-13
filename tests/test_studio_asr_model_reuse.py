"""Select a verified installed subtitle pack without network or repair."""
import hashlib
import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMessageBox

from lumen import asr, asr_builtin as builtin
from lumen.media import probe
from lumen.model import Clip
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


BASE = 'ggml-base-q5_1.bin'
SMALL = 'ggml-small-q5_1.bin'


@pytest.mark.parametrize('outcome', ['verified-alternative', 'invalid-only', 'missing-runtime',
                                      'absent', 'cancelled'])
def test_ranked_candidate_selection_preserves_verification(tmp_path, monkeypatch, outcome):
    root = tmp_path.resolve()
    monkeypatch.setattr(builtin, 'configured_root', lambda: root)
    monkeypatch.setattr(builtin, 'ranked_models', lambda: (SMALL, BASE))
    data = {BASE: b'valid alternate', SMALL: b'complete small', 'whisper-cli.exe': b'approved'}
    pins = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
    monkeypatch.setattr(builtin, '_RUNTIME', {'whisper-cli.exe': pins['whisper-cli.exe']})
    monkeypatch.setattr(builtin, '_MODELS', {k: pins[k] for k in (SMALL, BASE)})
    if outcome == 'cancelled':
        from threading import Event
        cancel = Event()
        cancel.set()
        with pytest.raises(asr.ASRCancelled):
            builtin.packaged_asr_config(cancel)
        return

    if outcome != 'absent':
        preferred = root / 'managed-v1-ggml-small-q5_1'
        preferred.mkdir()
        (preferred / SMALL).write_bytes(b'truncated')
        if outcome != 'missing-runtime':
            (preferred / 'whisper-cli.exe').write_bytes(data['whisper-cli.exe'])
    if outcome == 'verified-alternative':
        (root / BASE).write_bytes(data[BASE])
        (root / 'whisper-cli.exe').write_bytes(data['whisper-cli.exe'])
        cfg = builtin.packaged_asr_config()
        assert cfg.model_path == root / BASE
        assert cfg.runtime_path == root / 'whisper-cli.exe'
        assert (preferred / SMALL).read_bytes() == b'truncated'
    else:
        with pytest.raises(asr.ASRError) as err:
            builtin.packaged_asr_config()
        expected = builtin.INVALID if outcome == 'invalid-only' else builtin.MISSING
        assert str(err.value) == expected


@pytest.mark.skipif(not os.environ.get('CUTCAT_TEST_MANDARIN'),
                    reason='Requires the pinned public Mandarin fixture and verified Base pack')
def test_mandarin_timeline_uses_intact_alternate_instead_of_truncated_preference(
        app, make_editor, monkeypatch):
    page = make_editor()
    messages = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: messages.append(str(args[2])))
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    monkeypatch.setattr(builtin, 'ranked_models', lambda: (SMALL, BASE))
    selected = []
    original_transcribe = asr.transcribe

    def record(*args, **kwargs):
        selected.append(Path(args[1].model_path).name)
        return original_transcribe(*args, **kwargs)

    monkeypatch.setattr(asr, 'transcribe', record)
    path = Path(os.environ['CUTCAT_TEST_MANDARIN'])
    media = probe(path)
    frames = page.project.media_frames(media)
    page.project.media.append(media)
    page.project.clips.append(Clip('zh', media.id, page.project.audio_tracks[0], 15, 0, frames))
    page.project.validate()
    page.refresh()
    page.select_clip('zh')
    before = page.project.to_dict()
    page.asr_button.click()
    pump(app, lambda: not page.jobs, 'Recognition did not finish', timeout=60)
    assert not messages, messages
    assert selected == [BASE]
    cues = page.project.captions
    assert cues and all(15 <= cue.start < cue.end <= 15 + frames for cue in cues)
    assert any(any('\u4e00' <= c <= '\u9fff' for c in cue.text) for cue in cues)
    page.undo()
    assert page.project.to_dict() == before
