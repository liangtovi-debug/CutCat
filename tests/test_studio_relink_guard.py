import os
from pathlib import Path
import subprocess

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

import lumen.ui as ui
from lumen.model import Editor, Media, Project
from test_studio_playback_integration import app, make_editor


def offline_sources(w, tmp_path, names=("first", "second")):
    for i, name in enumerate(names):
        w.editor.add_media(Media(name, str(tmp_path / f"{name}.mp4"), name,
                                 8, 640, 360, True, False))
        clip = w.editor.add_clip(name, 0, i * 240)
        w.editor.trim_clip(clip.id, 12, 60)
    w.refresh()


def picker_events(fn):
    # A dialog runs a nested Qt event loop. Deliver this event while it is open,
    # rather than making the edit before the command starts.
    loop = QEventLoop()
    def event():
        try:
            fn()
        finally:
            loop.quit()
    QTimer.singleShot(0, event)
    loop.exec()


@pytest.fixture
def relink_setup(tmp_path, monkeypatch, make_editor):
    w = make_editor()
    offline_sources(w, tmp_path)
    picked = tmp_path / "recovered.mp4"
    picked.write_bytes(b"placeholder")
    probes, warnings = [], []
    def probe(path):
        probes.append(path)
        return Media("replacement", path, "Replacement", 12, 640, 360, True, False)
    monkeypatch.setattr(ui, "probe", probe)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    return w, str(picked), probes, warnings


def test_relink_stops_when_background_edit_finishes_inside_picker(relink_setup, monkeypatch):
    w, picked, probes, _ = relink_setup
    before = w.editor
    calls = []
    def pick(*args):
        calls.append(args[1])
        picker_events(lambda: w.edit(lambda: w.editor.set_track_edit_lock(1, True)))
        return picked, ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    w.relink_dialog()
    assert w.editor is before
    assert w.project.is_track_edit_locked(1) and w.editor.can_undo
    assert len(w.project.missing_media()) == 2 and not probes and len(calls) == 1
    assert "Project changed while relinking" in w.statusBar().currentMessage()


def test_relink_never_uses_old_dialog_for_a_new_project_with_same_media_id(
        relink_setup, tmp_path, monkeypatch):
    w, picked, probes, _ = relink_setup
    different = str(tmp_path / "different.mp4")
    new = Editor(Project(name="Another project"))
    new.add_media(Media("first", different, "Different source", 15, 1280, 720, True, False))
    def pick(_, title, *_args):
        if "second" in title:
            return "", ""
        picker_events(lambda: setattr(w, "editor", new))
        return picked, ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    w.relink_dialog()
    assert w.editor is new and w.project.media[0].path == different
    assert not probes


def test_real_edit_while_second_picker_open_keeps_first_relink(relink_setup, monkeypatch):
    w, picked, probes, _ = relink_setup
    def pick(*args):
        if "second" in args[1]:
            picker_events(lambda: w.edit(lambda: w.editor.set_track_edit_lock(1, True)))
        return picked, ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    w.relink_dialog()
    assert w.project.media[0].path == picked
    assert [m.id for m in w.project.missing_media()] == ["second"]
    assert probes == [picked] and w.editor.can_undo and w.project.is_track_edit_locked(1)


def test_moved_source_remount_during_picker_does_not_replace_original(relink_setup, monkeypatch):
    w, picked, probes, _ = relink_setup
    original = w.project.media[0].path
    def pick(*args):
        if "first" in args[1]:
            picker_events(lambda: Path(original).write_bytes(b"returned original"))
            return picked, ""
        return "", ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    w.relink_dialog()
    assert w.project.media[0].path == original and not probes and w.editor.can_undo


def test_relink_two_files_without_renumbering_timing_or_media_ids(relink_setup, tmp_path, monkeypatch):
    w, first, probes, warnings = relink_setup
    second = tmp_path / "second-returned.mp4"
    second.write_bytes(b"other placeholder")
    before = [(c.id, c.media_id, c.start, c.source_in, c.duration) for c in w.project.clips]
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda _, title, *_args: (first if "first" in title else str(second), ""))
    w.relink_dialog()
    assert [(c.id, c.media_id, c.start, c.source_in, c.duration) for c in w.project.clips] == before
    assert [m.path for m in w.project.media] == probes == [first, str(second)]
    assert not w.project.missing_media() and not warnings and not w.editor.can_undo


def test_edit_during_probe_never_proceeds_to_next_stale_picker(relink_setup, monkeypatch):
    w, picked, _, _ = relink_setup
    calls = []
    def pick(*args):
        calls.append(args[1])
        return picked, ""
    def probe(path):
        w.edit(lambda: w.editor.set_track_edit_lock(1, True))
        return Media("replacement", path, "Replacement", 12, 640, 360, True, False)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    monkeypatch.setattr(ui, "probe", probe)
    w.relink_dialog()
    assert len(calls) == 1 and len(w.project.missing_media()) == 2 and w.editor.can_undo


def test_actual_moved_mp4_relinks_both_timeline_uses_and_reopens(monkeypatch, tmp_path, make_editor):
    w = make_editor()
    original = tmp_path / "original.mp4"
    moved = tmp_path / "moved.mp4"
    subprocess.run([
        os.environ.get("LUMEN_FFMPEG", "ffmpeg"), "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=64x48:r=30:d=2",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", "-color_range", "tv", str(original)
    ], check=True, capture_output=True, timeout=15)
    source = w.editor.add_media(ui.probe(str(original)))
    first = w.editor.add_clip(source.id, 0, 0)
    w.editor.trim_clip(first.id, 6, 18)
    second = w.editor.add_clip(source.id, 1, 31)
    w.editor.trim_clip(second.id, 27, 12)
    before = w.project.to_dict()["clips"]
    w.project_path = tmp_path / "edit.lumen"
    w.refresh()
    original.rename(moved)
    assert w.project.missing_media()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(moved), ""))
    w.relink_dialog()
    assert not w.project.missing_media() and w.project.to_dict()["clips"] == before
    assert w.save_project()
    reopened = Project.load(w.project_path)
    assert [m.path for m in reopened.media] == [str(moved)]
    assert reopened.to_dict()["clips"] == before and not reopened.missing_media()


def test_relink_remembers_only_successful_replacement_folder(relink_setup, tmp_path, monkeypatch):
    w, _, probes, warnings = relink_setup
    w.editor.add_media(Media("third", str(tmp_path / "third.mp4"), "third", 8, 640, 360, True, False))
    originals = tmp_path / "originals"
    located = tmp_path / "relocated"
    refused = tmp_path / "wrong-folder"
    for directory in (originals, located, refused):
        directory.mkdir()
    for media in w.project.media:
        media.path = str(originals / f"{media.id}.mp4")
    first = located / "first-moved.mp4"
    second = refused / "second-incompatible.mp4"
    first.touch()
    second.touch()
    pick_dirs = []
    def pick(_, title, directory, _filter):
        pick_dirs.append(directory)
        if "first" in title:
            return str(first), ""
        if "second" in title:
            return str(second), ""
        return "", ""
    real_probe = ui.probe
    def probe(path):
        if path == str(second):
            raise ValueError("Incompatible replacement")
        return real_probe(path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    monkeypatch.setattr(ui, "probe", probe)
    w.relink_dialog()
    assert pick_dirs == [str(originals), str(located), str(located)]
    assert [m.id for m in w.project.missing_media()] == ["second", "third"]
    assert probes == [str(first)] and len(warnings) == 1
