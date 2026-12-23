"""Explicit, non-overwriting offline review collaboration. No external I/O."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from threading import Event
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen import review_folder as sharing
from lumen.project_review import Review, Note, import_markers
from lumen.model import Editor
from lumen.ui_review_folder import SharedReviewDialog
from test_project_review import source
from test_ui import window, app, pump_until


def initial():
    return Review.capture(source(),'Cut 04',[Note(13,'Bea','Look at this'),Note(13,'Lin','Look at this')])


def test_same_frame_distinct_authors_unrelated_versions_and_resolution_order(tmp_path):
    s=initial()
    empty=replace(s,notes=())
    a=sharing.Publication.prepare(s,'Bea')
    b=sharing.Publication.prepare(s,'Lin')
    a.publish(tmp_path)
    a.publish(tmp_path)
    b.publish(tmp_path)
    sharing.Publication.prepare(replace(s,version='Other'),'Bea').publish(tmp_path)
    (tmp_path/'unrelated.json').write_text('not a review')
    started=sharing.preview(tmp_path,empty)
    assert (started.files,started.participants,started.duplicate_count)==(3,2,1)
    assert started.review.notes==s.notes
    closed=replace(s,notes=(replace(s.notes[0],resolved=True),s.notes[1]))
    receipt=sharing.Publication.prepare(closed,'Editor').publish(tmp_path)
    assert 'Look at this' not in receipt.read_text(encoding='utf-8')
    a.publish(tmp_path)
    result=sharing.preview(tmp_path,s)
    assert result.review==closed and result.closed==1 and result.added==0
    assert result.orphan_resolutions==0
    ed=Editor(source())
    assert import_markers(ed,result.review)==2
    assert import_markers(ed,sharing.preview(tmp_path,empty).review)==0
    assert [m.color for m in ed.project.timeline_markers]==['green','orange']
    assert result.review.version_id==Review.capture(ed.project,'Cut 04').version_id
    ed.undo()
    assert not ed.project.timeline_markers


def test_scoped_publication_and_concurrent_writers_do_not_overwrite(tmp_path):
    s=replace(initial(),notes=(Note(14,'Me','share this'),Note(20,'Alice','private-comment')))
    publication=sharing.Publication.prepare(s,'Me')
    with ThreadPoolExecutor(max_workers=4) as pool:
        files=list(pool.map(lambda _:publication.publish(tmp_path),range(6)))
    assert len(set(files))==6 and len(list(tmp_path.iterdir()))==6
    for path in files:
        body=path.read_text(encoding='utf8')
        assert 'private' not in body and 'Alice' not in body and 'share this' in body
    reviewed=sharing.preview(tmp_path,replace(s,notes=()))
    assert reviewed.added==1 and reviewed.duplicate_count==5


def test_deterministic_version_identity_and_canceled_read_write(tmp_path):
    s=initial()
    assert replace(s,version='v2').version_id!=s.version_id
    assert replace(s,notes=()).version_id==s.version_id
    token=Event()
    token.set()
    with pytest.raises(InterruptedError):
        sharing.preview(tmp_path,s,token)
    with pytest.raises(InterruptedError):
        sharing.Publication.prepare(s,'Bea').publish(tmp_path,token)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('corrupt',['shape','owner','review','oversize','ack','frame','state','duplicate'])
def test_invalid_matching_file_rejects_whole_preview(tmp_path,corrupt):
    s=initial()
    sharing.Publication.prepare(s,'Bea').publish(tmp_path)
    path=sharing.Publication.prepare(s,'Lin').publish(tmp_path)
    record=json.loads(path.read_text(encoding='utf8'))
    if corrupt=='owner':
        record['publisher']='Somebody'
    if corrupt=='shape':
        record['unexpected_path']='file://must-not-read'
    if corrupt=='review':
        record['review']['version']='another version'
    if corrupt=='frame':
        record['review']['notes'][0]['frame']=90
    if corrupt=='ack':
        record['resolved']=['invalid ID']
    if corrupt=='state':
        record['review']['notes'][0]['resolved']='true'
    raw=json.dumps(record)
    if corrupt=='oversize':
        raw=' '* (sharing.LIMIT+1)
    if corrupt=='duplicate':
        raw=raw.replace('"publisher":','"publisher":"Lin","publisher":')
    path.write_text(raw,encoding='utf8')
    with pytest.raises(ValueError):
        sharing.preview(tmp_path,s)
    assert s==initial()


def test_collision_cannot_replace_existing_packet(tmp_path,monkeypatch):
    monkeypatch.setattr(sharing,'uuid4',lambda:SimpleNamespace(hex='a'*32))
    packet=sharing.Publication.prepare(initial(),'Lin')
    path=packet.publish(tmp_path)
    before=path.read_bytes()
    with pytest.raises(FileExistsError):
        packet.publish(tmp_path)
    assert path.read_bytes()==before and len(list(tmp_path.iterdir()))==1


def test_invalid_folder_refused_before_filesystem_access(monkeypatch):
    def blocked(*a,**kw):
        pytest.fail('remote URL should never reach filesystem')
    monkeypatch.setattr(sharing.Path,'lstat',blocked)
    with pytest.raises(ValueError):
        sharing.preview('https://example.invalid/share',initial())


def test_ui_no_automatic_access_confirm_publish_preview_merge_import_then_undo(tmp_path,window,app,monkeypatch):
    folder=tmp_path/'review'
    folder.mkdir()
    sender=sharing.Publication.prepare(initial(),'Bea')
    sender.publish(folder)
    before=list(folder.iterdir())
    window.editor=Editor(source())
    window.refresh()
    window.review_notes_action.trigger()
    main=window.review_notes_dialog
    main.version.setText('Cut 04')
    main.author.setText('Lin')
    main.text.setText('Local comment')
    main.frame.setValue(10)
    main.add_note()
    monkeypatch.setattr(QFileDialog,'getExistingDirectory',lambda *_:str(folder))
    main.shared.click()
    panel=main.findChild(SharedReviewDialog)
    assert panel is not None and panel.isVisible() and not panel.read.isEnabled()
    panel.choose.click()
    assert not window.jobs and panel.table.rowCount()==0 and list(folder.iterdir())==before
    monkeypatch.setattr(QMessageBox,'exec',lambda _:QMessageBox.StandardButton.Cancel)
    panel.send.click()
    assert not window.jobs and list(folder.iterdir())==before
    monkeypatch.setattr(QMessageBox,'exec',lambda _:QMessageBox.StandardButton.Yes)
    panel.send.click()
    pump_until(app,lambda:not window.jobs)
    assert len(list(folder.iterdir()))==2
    panel.read.click()
    pump_until(app,lambda:not window.jobs)
    assert panel.pending.added==1 and panel.merge.isEnabled()
    assert main.table.rowCount()==1 and not window.project.timeline_markers
    panel.merge.click()
    assert main.table.rowCount()==2 and not window.editor.can_undo
    main.apply.click()
    assert len(window.project.timeline_markers)==2
    main.close()
    window.undo()
    assert not window.project.timeline_markers and not window.test_warnings


def test_stale_merged_view_never_updates_changed_project(tmp_path,window,app):
    sharing.Publication.prepare(initial(),'Bea').publish(tmp_path)
    window.editor=Editor(source())
    window.refresh()
    window.review_notes_action.trigger()
    main=window.review_notes_dialog
    main.version.setText('Cut 04')
    main._review_folder=str(tmp_path)
    main.shared.click()
    panel=main.findChild(SharedReviewDialog)
    panel.scan()
    pump_until(app,lambda:not window.jobs)
    window.editor.update_clip('clip',gain_db=4)
    panel.merge.click()
    assert not main.table.rowCount() and not window.project.timeline_markers
    panel.close()
    main.close()
