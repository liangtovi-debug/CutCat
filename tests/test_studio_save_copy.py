import os
import sys

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.model import Media, Project
from lumen.shortcuts import default_bindings
from test_studio_playback_integration import app, make_editor


def edited(w, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture")
    w.editor.add_media(Media("source", str(source), "Source", 10, 640, 360, True, False))
    clip = w.editor.add_clip("source", 0, 0)
    w.editor.trim_clip(clip.id, 0, 30)
    w.refresh()
    w.select_clip(clip.id)
    return source, clip.id


@pytest.mark.parametrize("profile", ["windows", "macos"])
def test_copy_current_dirty_edit_without_switching_active_file(app, make_editor, tmp_path, monkeypatch, profile):
    w = make_editor(shortcut_platform=profile)
    source, clip = edited(w, tmp_path)
    original = tmp_path / "working.lumen"
    w.project_path = original
    assert w.save_project()
    original_bytes = original.read_bytes()
    w.edit(lambda: w.editor.trim_clip(clip, 6, 19))
    assert w.dirty
    fingerprint = w.saved_project_fingerprint
    revision = w.editor.revision
    case = tmp_path / "versions"
    case.mkdir()
    copy = case / "First draft.LUMEN"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_, **kw: (str(copy), ""))
    w.timeline.setFocus()
    app.processEvents()
    # The profiles represent physical Ctrl and Command, while Qt swaps
    # ControlModifier and MetaModifier on macOS. Verify both the binding
    # and actual dispatch without consulting the production mapper.
    primary = "Cmd" if profile == "macos" else "Ctrl"
    assert w.shortcuts.bindings["file.save_copy"] == (f"{primary}+Alt+S",)
    control = (profile == "macos") == (sys.platform == "darwin")
    key = Qt.KeyboardModifier.ControlModifier if control else Qt.KeyboardModifier.MetaModifier
    assert app.focusWidget() is w.timeline
    QTest.keyClick(w.timeline, Qt.Key.Key_S, key | Qt.KeyboardModifier.AltModifier)
    app.processEvents()
    assert copy.is_file()
    restored = Project.load(copy)
    assert restored.to_dict() == w.project.to_dict() and restored.media[0].path == str(source)
    assert original.read_bytes() == original_bytes and w.project_path == original
    assert w.dirty and w.saved_project_fingerprint == fingerprint and w.editor.revision == revision
    w.undo()
    assert not w.dirty and w.project_path == original


def test_cancel_or_existing_destination_never_changes_either_file(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    edited(w, tmp_path)
    action = w.shortcuts.actions["file.save_copy"]
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_, **kw: ("", ""))
    action.trigger()
    assert w.project_path is None and not warnings
    existing = tmp_path / "Another.lumen"
    existing.write_bytes(b"original bytes")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_, **kw: (str(tmp_path / "Another"), ""))
    action.trigger()
    assert existing.read_bytes() == b"original bytes" and w.project_path is None
    assert warnings and "already exists" in warnings[0].lower()


def test_copy_refuses_stale_save_dialog_after_project_edits(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    _, clip = edited(w, tmp_path)
    target = tmp_path / "copy.lumen"
    def pick(*_, **kw):
        w.edit(lambda: w.editor.trim_clip(clip, 6, 19))
        return str(target), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", pick)
    w.shortcuts.actions["file.save_copy"].trigger()
    assert not target.exists() and w.dirty and w.selected_clip().duration == 19
    assert "changed" in w.statusBar().currentMessage().lower()


def test_legacy_custom_binding_not_taken_by_save_copy(make_editor):
    prefs = {p: default_bindings(p) for p in ("windows", "macos")}
    for mapping in prefs.values():
        mapping.pop("file.save_copy", None)
    prefs["windows"]["file.save_as"] = ("Ctrl+Alt+S",)
    w = make_editor(prefs)
    assert w.shortcuts.bindings["file.save_as"] == ("Ctrl+Alt+S",)
    assert w.shortcuts.bindings["file.save_copy"] == ()


def test_project_copy_preserves_file_created_just_before_publish(monkeypatch, tmp_path):
    target = tmp_path / "copy.lumen"
    def contender(*args, **kwargs):
        target.write_bytes(b"concurrent file")
        return publish(*args, **kwargs)
    if os.name == "nt":
        publish = os.rename
        monkeypatch.setattr(os, "rename", contender)
    else:
        publish = os.link
        monkeypatch.setattr(os, "link", contender)
    with pytest.raises(FileExistsError):
        Project().save(target, overwrite=False)
    assert target.read_bytes() == b"concurrent file"
    assert not tuple(tmp_path.glob(".*.tmp"))

