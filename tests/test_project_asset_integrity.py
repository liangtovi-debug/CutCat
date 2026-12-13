import hashlib
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4
import wave

import pytest

from lumen import derived_media, model, project_recovery
from lumen.audio_export import export_project_audio
from lumen.freeze_frame import generate_freeze_frame_asset
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Caption, Clip, Media, Project, SoundProvenance, SpeechProvenance
from lumen.project_recovery import RecoveryStore
from lumen.reverse_clip import generate_reversed_clip_asset


def pcm(path, samples=48000, value=0):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(value.to_bytes(2, "little", signed=True) * samples)


def sound_project(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = SoundProvenance("fixture", "procedural", "CC0-1.0", digest, digest, 48000, 48000)
    item = Media("s", str(path), "original", 1, has_video=False, has_audio=True, sound_provenance=identity)
    return Project(media=[item], clips=[Clip("clip", "s", 2, 0, 0, 30)])


def test_saved_size_limit_preserves_previous_file_and_refuses_copy(tmp_path, monkeypatch):
    target = tmp_path / "saved.lumen"
    project = Project()
    project.save(target)
    before = target.read_bytes()
    monkeypatch.setattr(model, "MAX_PROJECT_BYTES", len(before) + 50)
    project.captions = [Caption("subtitle", 0, 30, "\u4e00" * 300)]
    with pytest.raises(ValueError, match="size|MiB"):
        project.save(target)
    with pytest.raises(ValueError, match="size|MiB"):
        project.save(tmp_path / "copy.lumen", overwrite=False)
    assert target.read_bytes() == before
    assert Project.load(target) == Project()
    assert sorted(tmp_path.iterdir()) == [target]


def test_save_copy_and_recovery_reuse_existing_sound_asset(tmp_path):
    source = tmp_path / "library.wav"
    pcm(source)
    project = sound_project(source)
    original = tmp_path / "first.lumen"
    project.save(original)
    source.unlink()
    copy = tmp_path / "different.lumen"
    project.save(copy, overwrite=False)
    assert not Project.load(copy).missing_media()
    assert (tmp_path / "different.assets") in Path(Project.load(copy).media[0].path).parents
    store = RecoveryStore(tmp_path / "recovery")
    try:
        entry = store.write(project, str(uuid4()), original)
        assert not store.load(entry).missing_media()
    finally:
        store.close()


def test_legacy_generated_reference_migrates_without_treating_other_imports_as_owned(tmp_path, monkeypatch):
    # Old releases used OS temp plus these exact filenames without a schema marker.
    monkeypatch.setattr(derived_media.tempfile, 'gettempdir', lambda: str(tmp_path))
    folder = tmp_path / 'cutcat-reversed'
    folder.mkdir()
    source = folder / 'rev_clip_abc123.wav'
    pcm(source)
    regular = tmp_path / source.name
    pcm(regular)
    project = Project(media=[
        Media('old', str(source), 'old edit', 1, has_video=False, has_audio=True),
        Media('user', str(regular), 'imported', 1, has_video=False, has_audio=True),
    ])
    original, duplicate = tmp_path / 'a.lumen', tmp_path / 'b.lumen'
    project.save(original)
    source.unlink()
    project.save(duplicate, overwrite=False)
    replay = Project.load(duplicate)
    assert not replay.missing_media()
    assert Path(replay.media[0].path).parent == tmp_path / 'b.assets' / 'derived'
    assert Path(replay.media[1].path) == regular


def test_changed_derived_file_does_not_replace_working_project(tmp_path):
    raw = tmp_path / 'temporary.wav'
    pcm(raw)
    item = Media('media', str(raw), 'reverse', 1, has_video=False, has_audio=True)
    derived_media.mark_generated(item, directory=tmp_path / 'generated')
    project = Project(media=[item])
    original = tmp_path / 'healthy.lumen'
    project.save(original)
    before = original.read_bytes()
    pcm(Path(item.path), value=100)
    with pytest.raises(ValueError, match='changed'):
        project.save(original)
    assert original.read_bytes() == before
    assert not Project.load(original).missing_media()


real_media = pytest.mark.skipif(not ffmpeg_available(), reason="requires ffmpeg and ffprobe")


@real_media
@pytest.mark.parametrize("kind", ["freeze", "reverse"])
def test_generated_media_survives_save_copy_and_crash_recovery(tmp_path, monkeypatch, kind):
    generated = tmp_path / "persistent" / "Generated Media"
    monkeypatch.setattr(derived_media, "generated_directory", lambda: generated)
    monkeypatch.setattr(project_recovery, "generated_directory", lambda: generated)
    video = tmp_path / "input.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=30:d=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)], check=True)
    media = probe(video)
    clip = Clip("c0", media.id, 0, 0, 0, 15)
    project = Project(width=64, height=64, media=[media], clips=[clip])
    # Call the production generators with a removable output location.
    scratch = tmp_path / "removable"
    if kind == "freeze":
        item = generate_freeze_frame_asset(project, clip, 3, duration_seconds=.5, output_dir=scratch)
    else:
        item = generate_reversed_clip_asset(project, clip, output_dir=scratch)
    project.media.append(item)
    project.clips.append(Clip("generated", item.id, 0, 15, 0, 10))
    original = tmp_path / "film.lumen"
    project.save(original)
    saved = Project.load(original)
    path = Path(saved.media[1].path)
    assert (tmp_path / "film.assets" / "derived") == path.parent
    expected = hashlib.sha256(path.read_bytes()).digest()
    assert saved.media[0].path == str(video)
    assert saved.clips == project.clips
    store = RecoveryStore(tmp_path / "snapshots")
    try:
        entry = store.write(project, str(uuid4()), original)
        shutil.rmtree(scratch)
        duplicate = tmp_path / "copy.lumen"
        project.save(duplicate, overwrite=False)
        assert Path(Project.load(duplicate).media[1].path).parent == tmp_path / "copy.assets" / "derived"
        assert not Project.load(duplicate).missing_media()
        shutil.rmtree(tmp_path / "film.assets")
        restored = store.load(entry)
        assert not restored.missing_media()
        assert hashlib.sha256(Path(restored.media[1].path).read_bytes()).digest() == expected
    finally:
        store.close()


@real_media
def test_mixdown_refuses_offline_paths_changed_audio_and_changed_sound(tmp_path):
    path = tmp_path / "source.wav"
    pcm(path)
    project = sound_project(path)
    destination = tmp_path / "mix.wav"
    missing = tmp_path / "offline.wav"
    project.media.append(Media("offline", str(missing), "offline", 1., has_video=False, has_audio=True))
    with pytest.raises(ValueError, match="input media"):
        export_project_audio(project, missing)
    assert not missing.exists()
    pcm(path, value=1000)
    with pytest.raises((ValueError, RuntimeError), match="changed"):
        export_project_audio(project, destination)
    assert not destination.exists()
    identity = project.media[0].sound_provenance.output_sha256
    project.media[0].sound_provenance = None
    project.media[0].speech_provenance = SpeechProvenance(
        'text', 'test', '1', 'a' * 64, 'b' * 64, 'c' * 64, 'voice', 1., 48000,
        '2026-01-01T00:00:00Z', 'caption', 0, 30, identity, sample_count=48000)
    with pytest.raises((ValueError, RuntimeError), match="changed"):
        export_project_audio(project, destination)
    assert not destination.exists()
    project.media[0].speech_provenance = None
    pcm(path, samples=12000)
    with pytest.raises(ValueError, match="duration"):
        export_project_audio(project, destination)
    assert not destination.exists()
