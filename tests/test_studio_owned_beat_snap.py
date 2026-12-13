import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from lumen.model import Clip, Media
from lumen.timeline_markers import TimelineMarker
from test_studio_playback_integration import app, make_editor
from test_studio_tab_history import history


def point(window, cid):
    clip=next(c for c in window.project.clips if c.id==cid)
    return window.timeline.rect_for(clip).center().toPoint()


def gesture(window, start, delta, cancel=False):
    t=window.timeline
    end=start+QPoint(round(delta*t.scale),0)
    QTest.mousePress(t,Qt.MouseButton.LeftButton,pos=start)
    QTest.mouseMove(t,end)
    active=t.drag if t.drag is not None else t.trim_drag
    assert active is not None
    if t.drag is not None:
        assert active.dragged
    assert not active.error
    got=active.delta
    if cancel:
        QTest.keyClick(t,Qt.Key.Key_Escape)
    QTest.mouseRelease(t,Qt.MouseButton.LeftButton,pos=end)
    return got


def populate(w,tmp_path,picture=False):
    p=w.project
    p.media.append(Media('music',str(tmp_path/'synthetic.wav'),'Sample',20,0,0,False,True))
    p.clips.append(Clip('sound','music',p.audio_tracks[0],20,5,135 if picture else 90))
    if picture:
        p.media.append(Media('picture',str(tmp_path/'picture.mp4'),'Picture',20,96,64,True,False))
        p.clips.append(Clip('video','picture',p.video_tracks[0],100,0,36))
    p.timeline_markers=[TimelineMarker('own','Auto beat','auto-beat','cyan',108 if picture else 31,None,'sound')]
    w.refresh()
    assert w.timeline.snapping_enabled


def state(w):
    return ({c.id:(c.start,c.end) for c in w.project.clips},
            {m.id:m.start_frame for m in w.project.timeline_markers})


@pytest.mark.parametrize('mode,delta,marked',[('own',10,41),('manual',9,40),('off',10,41)])
def test_move_soundtrack_ignores_only_its_own_beat(app,make_editor,tmp_path,mode,delta,marked):
    w=make_editor()
    populate(w,tmp_path)
    if mode in ('manual','off'):
        w.editor.add_timeline_marker('Manual',29)
        w.refresh()
    if mode=='off':
        w.toggle_snapping()
    before=state(w)
    rev=w.editor.revision
    assert gesture(w,point(w,'sound'),10)==delta
    after=state(w)
    assert after[0]['sound']==(20+delta,110+delta)
    assert after[1]['own']==marked
    assert set(after[1].values())==({marked} if mode=='own' else {29,marked})
    assert w.editor.revision==rev+1
    history(w,app,w.shortcuts.profile)
    assert state(w)==before
    history(w,app,w.shortcuts.profile,redo=True)
    assert state(w)==after


@pytest.mark.parametrize('grouped',[True,False])
def test_picture_anchor_excludes_beat_only_if_its_soundtrack_also_moves(app,make_editor,tmp_path,grouped):
    w=make_editor()
    populate(w,tmp_path,picture=True)
    if grouped:
        QTest.mouseClick(w.timeline,Qt.MouseButton.LeftButton,pos=point(w,'sound'))
        QTest.mouseClick(w.timeline,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.ShiftModifier,
                         pos=point(w,'video'))
        assert set(w.selected_clip_ids)=={'sound','video'}
    before=state(w)
    assert gesture(w,point(w,'video'),7,cancel=True)==(7 if grouped else 8)
    assert state(w)==before
    assert gesture(w,point(w,'video'),7)==(7 if grouped else 8)
    after=state(w)
    if grouped:
        assert after==({'sound':(27,162),'video':(107,143)},{'own':115})
    else:
        assert after==({'sound':(20,155),'video':(108,144)},{'own':108})
    history(w,app,w.shortcuts.profile)
    assert state(w)==before
    history(w,app,w.shortcuts.profile,redo=True)
    assert state(w)==after


def test_trimming_stationary_soundtrack_can_still_snap_to_its_own_beat(app,make_editor,tmp_path):
    w=make_editor()
    populate(w,tmp_path)
    rect=w.timeline.rect_for(w.project.clips[0])
    press=QPoint(int(rect.left())+1,int(rect.center().y()))
    assert gesture(w,press,10)==11
    assert state(w)==({'sound':(31,110)},{'own':31})
