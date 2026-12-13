import errno
import hashlib
import os
import wave

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen import model
from lumen.model import Media, Project, SoundProvenance
from test_studio_playback_integration import app, make_editor


@pytest.fixture
def volume_root(tmp_path_factory):
    # The content-addressed WAV name adds 68 characters by itself.
    return tmp_path_factory.mktemp("cv")


def make_sound_project(root):
    source = root / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 4800)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    sound = SoundProvenance("test", "procedural", "CC0-1.0", digest, digest, 48000, 4800)
    return Project(media=[Media("sound", str(source), "Sound", .1, 0, 0, False, True,
                                sound_provenance=sound)]), source


def test_unsupported_copy_never_creates_managed_sidecars(volume_root, monkeypatch):
    tmp_path = volume_root
    project, source = make_sound_project(tmp_path)
    original = source.read_bytes()
    target = tmp_path / "Version.lumen"
    def unsupported(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "synthetic unsupported atomic publication")
    if os.name == "nt":
        monkeypatch.setattr(os, "rename", unsupported)
        monkeypatch.setattr(os, "link", unsupported)
    else:
        def mixed_link(src, dst, **kw):
            # The sound writer's own fallback can create a WAV independently.
            if str(dst).endswith(".wav"):
                raise OSError(errno.ENOTSUP, "synthetic unsupported sound hard link")
            unsupported()
        monkeypatch.setattr(os, "link", mixed_link)
    with pytest.raises(OSError) as raised:
        project.save(target, overwrite=False)
    assert {x.name for x in tmp_path.iterdir()} == {"source.wav"}
    assert source.read_bytes() == original
    assert isinstance(raised.value, model.ProjectCopyUnsupportedError)


def test_supported_copy_stays_portable_and_preserves_occupied_path(volume_root):
    tmp_path = volume_root
    project, source = make_sound_project(tmp_path)
    target = tmp_path / "Version.lumen"
    project.save(target, overwrite=False)
    snapshot = target.read_bytes()
    restored = Project.load(target)
    copied_sound = tmp_path / "Version.assets" / "sounds" / (restored.media[0].sound_provenance.output_sha256 + ".wav")
    assert restored.media[0].path == str(copied_sound) and copied_sound.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        Project(name="Collision").save(target, overwrite=False)
    assert target.read_bytes() == snapshot
    assert {x.name for x in tmp_path.iterdir()} == {"Version.assets", "Version.lumen", "source.wav"}


def test_unsupported_empty_project_copy_explains_how_to_continue(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    target = tmp_path / "Version.lumen"
    warnings = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    def unsupported(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "synthetic unsupported atomic publication")
    monkeypatch.setattr(os, "rename" if os.name == "nt" else "link", unsupported)
    w.shortcuts.actions["file.save_copy"].trigger()
    msg, = warnings
    assert "another drive" in msg.lower()
    assert not target.exists() and w.project_path is None
    assert not list(tmp_path.glob(".*.tmp"))

