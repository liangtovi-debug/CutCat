from dataclasses import replace

import pytest

from lumen.model import Clip, Media, Project
from lumen.timeline_markers import TimelineMarker
from lumen.ui_ripple_delete import open_ripple_delete
from test_studio_playback_integration import app, make_editor


def populate(w,tmp_path):
    p=w.project
    p.media.append(Media('music',str(tmp_path/'ripple.wav'),'Sound',20,0,0,False,True))
    track=p.audio_tracks[0]
    p.clips.extend([Clip('first','music',track,0,0,20), Clip('owner','music',track,20,0,80)])
    p.timeline_markers.extend([TimelineMarker('beat','Owned','auto-beat','cyan',90,None,'owner'),
                               TimelineMarker('manual','Manual','','yellow',55)])
    w.refresh()


def beat_frames(w):
    return {m.id: m.start_frame for m in w.project.timeline_markers}


@pytest.mark.parametrize('selected,wanted', [('first',{'beat':70,'manual':55}), ('owner',{'manual':55})])
def test_explicit_ripple_has_valid_preview_and_atomic_beat_state(app,make_editor,tmp_path,selected,wanted):
    w=make_editor()
    populate(w,tmp_path)
    w.select_clip(selected)
    before=w.project.to_dict()
    d=open_ripple_delete(w)
    d.preview_button.click()
    assert d.plan is not None, d.impact.text()
    assert w.project.to_dict()==before
    rev=w.editor.revision
    with pytest.raises(ValueError,match='plan was changed'):
        w.editor.apply_ripple_delete(replace(d.plan,candidate_signature='0'*64))
    assert w.project.to_dict()==before and w.editor.revision==rev
    d.apply_button.click()
    assert w.editor.revision==rev+1
    assert beat_frames(w)==wanted
    assert [(c.id,c.start) for c in w.project.clips]==(
        [('owner',0)] if selected=='first' else [('first',0)])
    after=w.project.to_dict()
    path=tmp_path/'ripple.json'
    w.project.save(path)
    assert Project.load(path).to_dict()==after
    w.undo()
    assert w.project.to_dict()==before
    w.redo()
    assert w.project.to_dict()==after


def test_normal_delete_already_reconciles_beats(app,make_editor,tmp_path):
    w=make_editor()
    populate(w,tmp_path)
    w.editor.delete_clip('owner')
    assert beat_frames(w)=={'manual':55}
    w.editor.undo()
    assert beat_frames(w)=={'beat':90,'manual':55}
