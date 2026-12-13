
import os
from pathlib import Path
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox
from lumen.model import Project
from lumen import timeline_interchange as interchange
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize("suffix", [".fcpxml", ".edl"])
def test_existing_interchange_is_never_replaced(tmp_path, suffix):
    dest=tmp_path/("edit"+suffix)
    dest.write_bytes(b"previous validated export")
    with pytest.raises(FileExistsError, match="overwriting is disabled"):
        interchange.export_timeline_interchange(Project(), dest)
    assert dest.read_bytes()==b"previous validated export"
    assert list(tmp_path.iterdir())==[dest]


@pytest.mark.parametrize("suffix", [".fcpxml", ".edl"])
def test_success_preserves_formatter_bytes(tmp_path, suffix):
    project=Project(name="剪辑猫")
    formatter=(interchange.format_cmx3600_edl if suffix==".edl" else interchange.format_fcpxml)
    expected=tmp_path/("bytes"+suffix)
    expected.write_text(formatter(project),encoding="utf-8")
    dest=tmp_path/("edit"+suffix)
    assert interchange.export_timeline_interchange(project,dest)==dest
    assert dest.read_bytes()==expected.read_bytes()
    assert not list(tmp_path.glob(".cutcat-interchange-*"))


@pytest.mark.parametrize("suffix", [".fcpxml", ".edl"])
def test_competing_interchange_wins_without_overwrite(monkeypatch, tmp_path, suffix):
    dest=tmp_path/("edit"+suffix)
    name="rename" if os.name=="nt" else "link"
    old=getattr(os,name)
    attempts=[]
    def publish(source, target, *args, **kwargs):
        if Path(target)==dest:
            assert Path(source).read_text(encoding="utf-8")
            dest.write_bytes(b"other writer")
            attempts.append(dest)
        return old(source,target,*args,**kwargs)
    monkeypatch.setattr(os,name,publish)
    with pytest.raises(FileExistsError, match="overwriting is disabled"):
        interchange.export_timeline_interchange(Project(),dest)
    assert attempts==[dest] and dest.read_bytes()==b"other writer"
    assert list(tmp_path.iterdir())==[dest]


def test_interchange_ui_does_not_claim_success_on_existing_path(make_editor, tmp_path, monkeypatch):
    w=make_editor()
    path=tmp_path/"test.edl"
    path.write_bytes(b"previous")
    warning=[]
    monkeypatch.setattr(QMessageBox,"warning",lambda *args: warning.append(args[2]))
    assert w.export_timeline_interchange_ui(str(path)) is None
    assert warning and "overwriting is disabled" in warning[0]
    assert path.read_bytes()==b"previous"


def test_interchange_ui_cancel_in_flight_project_change(make_editor, tmp_path, monkeypatch):
    w=make_editor()
    output=tmp_path/"test.fcpxml"
    def select(*_,**kwargs):
        assert kwargs["options"]==QFileDialog.Option.DontConfirmOverwrite
        from lumen.model import Media
        w.editor.add_media(Media("media",str(tmp_path/"source.mp4"),"Fixture",10,640,360,True,True))
        return str(output),""
    monkeypatch.setattr(QFileDialog,"getSaveFileName",select)
    assert w.export_timeline_interchange_ui() is None
    assert not output.exists()
    assert "project changed" in w.statusBar().currentMessage()

