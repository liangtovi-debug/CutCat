import json

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from project_schema_fixture import FUTURE_PROJECT_VERSION
from lumen.model import Caption, Project, SOUNDTRACK_BEAT_VERSION
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize("save_as", [False, True], ids=["first-save", "save-as"])
def test_late_transcription_requires_review_before_saving(make_editor, tmp_path, monkeypatch, save_as):
    w = make_editor()
    original = tmp_path / "original.lumen"
    target = tmp_path / "chosen.lumen"
    w.edit(lambda: w.editor.add_caption(0, 10, "Editor-approved words"))
    before = None
    if save_as:
        w.project_path = original
        assert w.save_project()
        before = original.read_bytes()
    initial_path = w.project_path

    def choose(*a, **kw):
        w.add_recognized_captions([Caption("new-asr", 20, 10, "Finished during chooser")])
        return str(target), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    w.shortcuts.actions["file.save_as" if save_as else "file.save"].trigger()
    assert not target.exists(), "a newer revision was saved through the stale chooser"
    assert "changed" in w.statusBar().currentMessage().lower()
    assert w.project_path == initial_path and w.dirty
    assert [c.text for c in w.project.captions] == [
        "Editor-approved words", "Finished during chooser"]

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(target), ""))
    w.shortcuts.actions["file.save_as" if save_as else "file.save"].trigger()
    assert w.project_path == target and not w.dirty
    assert Project.load(target).captions == w.project.captions
    if save_as:
        assert original.read_bytes() == before



def test_project_replaced_while_save_as_dialog_is_open_is_not_written_to_old_target(
        make_editor, tmp_path, monkeypatch):
    w = make_editor()
    a, b, target = (tmp_path / name for name in ("A.lumen", "B.lumen", "chosen.lumen"))
    w.edit(lambda: w.editor.add_caption(0, 10, "Project A"))
    w.project_path = a
    assert w.save_project()
    Project(captions=[Caption("b-title", 10, 8, "Project B")]).save(b)
    originals = (a.read_bytes(), b.read_bytes())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(b), ""))

    def choose(*a, **kw):
        w.open_project()
        assert w.project_path == b
        return str(target), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    w.shortcuts.actions["file.save_as"].trigger()
    assert not target.exists() and w.project_path == b and not w.dirty
    assert w.project.captions[0].text == "Project B"
    assert "changed" in w.statusBar().currentMessage().lower()
    assert (a.read_bytes(), b.read_bytes()) == originals

@pytest.mark.parametrize(
    "version,reason",
    [
        (FUTURE_PROJECT_VERSION, "Unsupported project format or version"),
        (SOUNDTRACK_BEAT_VERSION, "Version 44 projects require owned soundtrack beats"),
    ],
    ids=["unknown-future-format", "known-format-missing-beats"],
)
def test_failed_open_keeps_the_existing_project_and_pending_edit(
        make_editor, tmp_path, monkeypatch, version, reason):
    w = make_editor()
    current = tmp_path / "current.lumen"
    incoming = tmp_path / "unsupported.lumen"
    w.edit(lambda: w.editor.add_caption(0, 10, "Saved words"))
    w.project_path = current
    assert w.save_project()
    w.edit(lambda: w.editor.add_caption(20, 10, "Pending words"))
    candidate = Project().to_dict()
    candidate["version"] = version
    incoming.write_text(json.dumps(candidate), encoding="utf-8")
    file_bytes = current.read_bytes(), incoming.read_bytes()
    state = w.editor, w.project.to_dict(), w.editor.revision, w.revision, w.project_path
    warnings = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append((a[1], a[2])))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(incoming), ""))

    w.open_project()

    assert warnings == [("Could not open project", reason)]
    assert (w.editor, w.project.to_dict(), w.editor.revision, w.revision, w.project_path) == state
    assert w.dirty and w.editor.can_undo
    assert (current.read_bytes(), incoming.read_bytes()) == file_bytes
    w.undo()
    assert [caption.text for caption in w.project.captions] == ["Saved words"]
