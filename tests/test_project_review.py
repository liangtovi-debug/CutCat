"""Local review handoff, duplicate, conflict and version protections."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from lumen.model import Editor, Project, Media, Clip
from lumen.project_review import Review, Note, import_markers
from test_ui import app, window


def source():
    media = Media('m','private-path/local.mov','private-source',5.,1280,720,True,True)
    return Project(name='private-project', media=[media], clips=[Clip('clip','m',0,0,0,90)])


def test_review_has_no_paths_or_project_titles_and_atomic_undo(tmp_path):
    ed = Editor(source())
    version = Review.capture(ed.project, 'v2', [Note(12,'Lin','看看开头'), Note(35,'Li','已完成',True)])
    path = tmp_path / 'review.json'
    path.write_text(version.encode(), encoding='utf8')
    assert 'private-' not in path.read_text(encoding='utf8')
    ed.project.media[0].path = 'relocated.mov'
    ed.add_timeline_marker('old', 8)
    old = deepcopy(ed.project)
    parsed = Review.read(path, ed.project)
    assert import_markers(ed,parsed) == 2
    assert [m.color for m in ed.project.timeline_markers] == ['yellow','orange','green']
    revision = ed.revision
    assert import_markers(ed,parsed) == 0 and ed.revision == revision
    ed.undo()
    assert ed.project == old
    ed.redo()
    assert len(ed.project.timeline_markers) == 3


def test_version_rejects_change_and_local_edit_is_not_overwritten():
    ed = Editor(source())
    review = Review.capture(ed.project, 'v1', [Note(0,'A','comment')])
    import_markers(ed, review)
    closed = replace(review, notes=(replace(review.notes[0], resolved=True),))
    assert import_markers(ed, closed) == 1
    item, = ed.project.timeline_markers
    assert item.color == 'green'
    ed.update_timeline_marker(item.id, name='mine', comment='keep', color='green', start_frame=1, end_frame=None)
    before = deepcopy(ed.project)
    with pytest.raises(ValueError, match='locally'):
        import_markers(ed, replace(review,notes=(Note(42,'A','additional'), *review.notes)))
    assert ed.project == before
    ed.update_clip('clip', gain_db=2)
    with pytest.raises(ValueError, match='version'):
        import_markers(ed, review)


@pytest.mark.parametrize('bad', [{'frame': 90}, {'author': ''}, {'resolved': 'true'}, {'path':'dummy'},
                                  {'frame':True}, {'text':'bad\nline'}])
def test_invalid_review_input_is_rejected(tmp_path,bad):
    project = source()
    blob = json.loads(Review.capture(project,'v3',[Note(0,'A','check')]).encode())
    blob['notes'][0].update(bad)
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(blob), encoding='utf8')
    with pytest.raises(ValueError):
        Review.read(path, project)


def test_review_window_comment_export_merge_jump_and_apply(window,app,monkeypatch,tmp_path):
    window.editor = Editor(source())
    window.refresh()
    window.review_notes_action.trigger()
    dialog = window.review_notes_dialog
    dialog.author.setText('A')
    dialog.version.setText('Cut 02')
    dialog.frame.setValue(14)
    dialog.text.setText('Edit this')
    dialog.add_note()
    assert not window.editor.can_undo
    path = tmp_path / 'notes.json'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *_: (str(path),''))
    dialog.save()
    assert path.exists()
    dialog.remove()
    assert not dialog.table.rowCount()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',lambda *_: (str(path),''))
    dialog.load()
    dialog.load()
    assert dialog.table.rowCount() == 1
    dialog.jump(dialog.table.item(0,0))
    assert window.timeline.playhead == 14
    dialog.table.item(0,3).setCheckState(Qt.CheckState.Checked)
    dialog.apply.click()
    assert window.project.timeline_markers[0].color == 'green'
    assert window.dirty
    dialog.close()
    window.undo()
    assert not window.project.timeline_markers
