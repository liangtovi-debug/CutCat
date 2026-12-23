from threading import Event
from copy import deepcopy
import math
import pytest

from lumen.clip_transform import ClipTransform
from lumen.model import Clip, Editor, Project, Media, Caption
from lumen.tracking_motion import caption_keys, position, portrait_draft


def test_layers_and_lane_mute_remain_distinct_through_history():
    ed = Editor()
    v3 = ed.add_video_track()
    p = ed.project
    assert p.timeline_rows == [v3,1,0,2,3]
    assert [p.track_at_row(p.track_row_index(t)) for t in p.all_tracks] == p.all_tracks
    ed.add_media(Media('audio', 'song.wav', 'song', 1, has_video=False, has_audio=True))
    c = ed.add_clip('audio', 2)
    ed.update_clip(c.id, muted=True)
    regular = ed.add_clip('audio', 2)
    ed.set_track_muted(2, True)
    appended = ed.add_clip('audio', 2)
    assert all(x.muted for x in p.clips)
    assert p.clip_manually_muted(c) and not p.clip_manually_muted(regular)
    ed.solo_track(3)
    restored = Editor(Project.from_dict(p.to_dict()))
    restored.set_track_muted(2, False)
    assert all(x.muted for x in restored.project.clips)
    restored.solo_track(3)
    assert [x.muted for x in restored.project.clips] == [True, False, False]
    restored.undo()
    assert all(x.muted for x in restored.project.clips)
    ed.solo_track(3)
    ed.move_clip(appended.id, 0, track=3)
    assert not ed._clip(appended.id).muted


def test_multiple_text_layers_preserve_overlap_guard_and_tracking():
    ed = Editor()
    cap = ed.add_caption(5, 150, 'abcdefghijkl')
    title = ed.add_caption(5, 150, 'Title', layer=1)
    assert title.layer == 1 and title.pos_y is not None
    with pytest.raises(ValueError, match='overlap'):
        ed.add_caption(6,10,'overlap',layer=1)
    keys = [dict(frame=f,x=x,y=.6,interpolation='linear') for f,x in ((0,.1),(149,.85))]
    ed.update_caption(cap.id, pos_x=.3, pos_y=.54, tracking_keyframes=keys)
    before = deepcopy(ed.project)
    assert ed.auto_split_long_captions(max_chars=6)==1
    restored = Project.from_dict(ed.project.to_dict())
    for c in restored.captions:
        if c.layer: continue
        assert c.pos_x == .3 and c.pos_y == .54
        for i in range(c.duration):
            assert position(c.tracking_keyframes,i) == pytest.approx(position(keys,i+c.start-5))
    ed.undo()
    assert ed.project == before


def test_150_tracking_samples_are_bounded_and_follow_project_geometry():
    media = Media('m', 'src.mov', 'src', 6, 1920, 1080)
    clip = Clip('c','m',0,0,0,150,transform=ClipTransform(mirror_x=True, x=10))
    p = Project(media=[media],clips=[clip],width=1080,height=1920)
    samples = [(i,.25,.5+.1*math.sin(i/20),.2) for i in range(150)]
    keys = caption_keys(p,clip,media,0,samples)
    assert 2 <= len(keys) <= 96 and keys[-1]['frame']==149
    assert keys[0]['x']==pytest.approx(.75+10/1080)
    assert keys[0]['y']==pytest.approx(.5+.15*(1080/1920)**2)
    p.captions.append(Caption('cap',0,150,'Track',tracking_keyframes=keys))
    p.validate()


def test_portrait_reframe_is_a_separate_editable_draft(monkeypatch):
    from lumen import tracking_motion
    p=Project(media=[Media('m','src.mp4','src',6,1920,1080)],clips=[Clip('c','m',0,0,0,150)])
    before=p.to_dict()
    monkeypatch.setattr(tracking_motion,'follow_face',lambda *args:[(0,.2,.5,.2),(149,.8,.5,.2)])
    draft=portrait_draft(p,'c',Event(),lambda f:None)
    keys=draft.clips[0].motion_keyframes
    assert (draft.width,draft.height)==(1080,1920)
    assert keys[0].x > 0 > keys[1].x and keys[0].scale==pytest.approx((16/9)**2)
    assert p.to_dict()==before and Project.from_dict(draft.to_dict())==draft


from test_ui import window, app


def test_magnetic_reorder_is_atomic_and_carries_only_contained_items():
    m = Media('m','src.mp4','src',6,1920,1080,True,True)
    p = Project(media=[m], clips=[Clip('a','m',0,0,0,30),Clip('b','m',0,40,0,45),
                                   Clip('pip','m',1,10,0,8),Clip('bed','m',2,0,0,110)],
                captions=[Caption('cap',5,20,'Hello')])
    e = Editor(p)
    before = p.to_dict()
    proposed = e.magnetic_move('a', 60, preview=True)
    assert p.to_dict()==before and not e.can_undo
    assert {c.id:c.start for c in proposed} == {'a':45,'b':0,'pip':55}
    e.magnetic_move('a',60)
    assert p.captions[0].start==50 and e._clip('bed').start==0
    assert e._clip('pip').start==55 and e._clip('a').start==45
    e.undo()
    assert e.project.to_dict()==before
    e.set_track_edit_lock(1, True)
    state=e.project.to_dict()
    with pytest.raises(ValueError, match="locked"):
        e.magnetic_move('a',60)
    assert e.project.to_dict()==state


def test_magnetic_ui_drag_swaps_v1_and_keeps_v2_above(window, app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    w=window
    m=Media('m',str(tmp_path/'src.mov'),'clip',5,1280,720)
    w.editor=Editor(Project(media=[m],clips=[
        Clip('a','m',0,0,0,30), Clip('b','m',0,30,0,30), Clip('pip','m',1,0,0,6)]))
    w.refresh()
    w.show()
    app.processEvents()
    w.magnetic_action.setChecked(True)
    t=w.timeline
    first=t.rect_for(w.project.clips[0])
    assert t.rect_for(w.project.clips[2]).top()<first.top()
    start=first.center().toPoint()
    end=t.rect_for(w.project.clips[1]).center().toPoint()
    end.setX(end.x()+12)
    QTest.mousePress(t,Qt.MouseButton.LeftButton,pos=start)
    QTest.mouseMove(t,end)
    QTest.mouseRelease(t,Qt.MouseButton.LeftButton,pos=end)
    assert [c.start for c in w.project.clips]==[30,0,30]
    w.undo()
    assert [c.start for c in w.project.clips]==[0,30,0]
